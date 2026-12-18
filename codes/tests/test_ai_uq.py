"""Tests for the reliability of the AI predictions (rficlib.ai_uq, ai_uq_report, ai_uq.py)."""

import importlib.util
import json

import numpy as np
import pytest
import tifffile
import torch

from rficlib import ensemble
from rficlib.ai_uq import (
    AIUQConfig,
    as_flow,
    consistency,
    load_processed_run,
    quantify,
    quantify_ensemble,
    round_trip_error,
    vector_spread,
)
from rficlib.ai_uq_report import ai_uq_markdown, save_ai_uq
from rficlib.ensemble import Ensemble, FieldSet, MemberSpec
from rficlib.paths import REPO_ROOT
from rficlib.synthetic import gaussian_dots
from rficlib.tiling import TorchFlowPredictor

SHAPE = (40, 60)


def _constant(u, v, shape=SHAPE):
    return np.stack([np.full(shape, u, np.float32), np.full(shape, v, np.float32)])


# ---- measurements ----------------------------------------------------------------------------


def test_exact_inverse_of_an_affine_field_has_no_error():
    """x' = A x: the backward field is (A^-1 - I) x', evaluated at the arrival point."""
    yy, xx = np.mgrid[0:40, 0:60].astype(float)
    g = np.array([[0.02, -0.01], [0.015, -0.03]])
    back = np.linalg.inv(np.eye(2) + g) - np.eye(2)
    p = np.stack([xx, yy])
    error = round_trip_error(np.tensordot(g, p, 1), np.tensordot(back, p, 1))
    assert np.isfinite(error).mean() > 0.9
    assert np.nanmax(error) < 1e-4
    # comparing at the same pixel instead of the arrival point would leave an error
    assert np.abs(np.tensordot(g, p, 1) + np.tensordot(back, p, 1)).max() > 0.01


def test_mismatch_score_and_review_at_the_tolerance():
    f, b = _constant(1.0, 0.0), _constant(-1.0, 0.0)
    b[0, :, 30:] += 0.5
    b[1, 20:] += 1.2
    uq = quantify(f, b, cfg=AIUQConfig(tau_px=0.5))
    m = uq.maps
    assert m["fb_px"][5, 5] == 0 and m["confidence"][5, 5] == 1
    assert m["fb_px"][5, 40] == 0.5 and m["confidence"][5, 40] == 0.5
    assert not m["review"][5, 40] and m["review"][30, 5]  # only above the tolerance
    assert m["fb_px"][30, 40] == pytest.approx(1.3)
    assert m["confidence"][30, 40] == pytest.approx(2 ** -(2.6**2), rel=1e-4)
    assert np.isnan(m["fb_px"][:, -1]).all() and not m["valid"][:, -1].any()  # leaves the image
    assert uq.metrics["valid_pixels"] == 40 * 59


def test_missing_values_do_not_become_confident():
    f, b = _constant(0.5, 0.0), _constant(-0.5, 0.0)
    f[0, 3, 3] = np.nan
    b[1, 10, 10] = np.nan
    roi = np.ones(SHAPE, bool)
    roi[20:] = False
    uq = quantify(f, b, roi)
    m = uq.maps
    for at in ((3, 3), (10, 9), (10, 10), (30, 30)):  # x = 9.5 and 10.5 both touch column 10
        assert np.isnan(m["fb_px"][at]) and np.isnan(m["confidence"][at])
        assert not m["valid"][at] and not m["review"][at]
    assert m["valid"][10, 12]
    assert uq.metrics["roi_pixels"] == 20 * 60
    empty = quantify(f, b, np.zeros(SHAPE, bool))
    assert empty.metrics["fb_median_px"] is None and empty.notes[0].startswith("WARNING")
    ai_uq_markdown(empty)


def test_shared_error_stays_invisible():
    """Why the score is no accuracy: both directions wrong by the same 3 px."""
    uq = quantify(_constant(3.0, 0.0), _constant(-3.0, 0.0))  # truth: no displacement
    assert uq.metrics["fb_p95_px"] == 0
    assert "not an accuracy" in ai_uq_markdown(uq)


def test_spread():
    flows = [_constant(0, 0), _constant(3, 0), _constant(0, 3)]
    expected = np.sqrt(np.var([0, 3, 0]) + np.var([0, 0, 3]))
    np.testing.assert_allclose(vector_spread(flows), expected, rtol=1e-6)
    flows[2][0, 4, 4] = np.nan
    assert np.isnan(vector_spread(flows)[4, 4])
    with pytest.raises(ValueError, match="two predictions"):
        vector_spread(flows[:1])
    uq = quantify(flows[0], flows[0], extra_forward=flows[1:])
    assert uq.metrics["n_models"] == 3
    assert uq.metrics["spread_median_px"] == pytest.approx(expected)


def test_field_layouts(tmp_path):
    a = np.random.default_rng(0).normal(size=(2, 5, 7)).astype(np.float32)
    np.save(tmp_path / "f.npy", np.moveaxis(a, 0, -1))
    for value in (a, a[None], np.moveaxis(a, 0, -1), torch.from_numpy(a), tmp_path / "f.npy"):
        np.testing.assert_array_equal(as_flow(value, (5, 7)), a)
    for bad in (a[0], a[:, :-1], np.zeros((3, 5, 7))):
        with pytest.raises(ValueError, match="displacement field"):
            as_flow(bad, (5, 7))
    for tau in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            AIUQConfig(tau_px=tau)
    assert np.isnan(consistency(np.array([np.nan]), 0.5))[0]


# ---- ensemble --------------------------------------------------------------------------------


class _Directional(TorchFlowPredictor):
    """Constant flow (u, v); with swapped images the opposite plus ``error``.

    The images are told apart by their mean, the reference is the darker one.
    """

    multiple_px = 8
    min_tile_px = 32
    default_tile_px = 64
    default_stride_px = 48
    default_batch_size = 8

    def __init__(self, u, v, error=0.0):
        super().__init__(torch.nn.Linear(1, 1), torch.device("cpu"))
        self.flow, self.error = (u, v), error
        self.provenance = {"label": "mock", "checkpoint": "/nowhere/mock.pth"}

    def _forward(self, r, t):
        b, _, h, w = r.shape
        u, v = self.flow if r.mean() < t.mean() else (-self.flow[0] + self.error, -self.flow[1])
        return torch.tensor([u, v], dtype=torch.float32).view(1, 2, 1, 1).expand(b, 2, h, w)


MEMBERS = [MemberSpec("m-good", "mock2", "good"), MemberSpec("m-bad", "mock2", "bad", "auto", 2.0)]


@pytest.fixture(autouse=True)
def mocks(monkeypatch):
    models = {"good": _Directional(0.25, -0.5), "bad": _Directional(0.75, -0.5, error=2.0)}
    monkeypatch.setitem(ensemble.LOADERS, "mock2", lambda key, device: models[key])
    for m in MEMBERS:
        monkeypatch.setitem(ensemble.MEMBERS, m.name, m)


def _pair(dx=6, dy=-4, rows=160, cols=192):
    big = 10 + 150 * gaussian_dots((rows + 40, cols + 40), 1.5, density=0.3, seed=1)
    big = np.clip(big, 0, 200)
    ref = big[20 : 20 + rows, 20 : 20 + cols]
    return ref, big[20 - dy :, 20 - dx :][:rows, :cols] + 40


def test_reverse_uses_the_same_crops_and_scale(monkeypatch):
    ref, cur = _pair()
    cur = np.round(cur / 60) * 60  # other dot size, would change the scale if measured again
    ens = Ensemble(MEMBERS, device="cpu", verbose=False)
    seen = []
    original = ensemble.predict_field
    monkeypatch.setattr(
        ensemble, "predict_field", lambda *a: seen.append((a[1], a[2])) or original(*a)
    )
    forward = ens(ref, cur, shift_px=(6, -4))
    backward = ens.reverse(ref, cur, forward)
    assert ens(cur, ref, shift_px=(-6, 4)).members[1].scale != forward.members[1].scale
    assert [m.scale for m in backward.members] == [m.scale for m in forward.members]
    assert backward.prealign.shift_px == (-6, 4)
    for one, two in zip(seen[:2], seen[2:4], strict=True):
        np.testing.assert_array_equal(one[0], two[1])
        np.testing.assert_array_equal(one[1], two[0])


def test_ensemble_is_compared_without_the_registration_offset():
    ref, cur = _pair()
    ens = Ensemble(MEMBERS, device="cpu", verbose=False)
    forward = ens(ref, cur)
    assert forward.prealign.shift_px == (6, -4)
    roi = np.ones(ref.shape, bool)
    roi[:, :50] = False
    before = forward.u_px.copy()
    uq = quantify_ensemble(forward, ens.reverse(ref, cur, forward), roi)
    np.testing.assert_array_equal(forward.u_px, before)
    assert uq.offset_xy_px == (6, -4) and uq.shape == ref.shape
    at = (80, 100)
    bad = forward.members[1].scale
    size = 186 / round(186 / bad)  # the mock works on the downsampled images
    np.testing.assert_allclose(uq.maps["u_px"][at], (0.25 + 0.75 * size) / 2, rtol=1e-3)
    good, worse = uq.members
    assert good["fb_p95_px"] == pytest.approx(0, abs=1e-4) and good["review_pct_valid"] == 0
    assert worse["fb_median_px"] == pytest.approx(2 * size, rel=1e-3)
    assert worse["review_pct_valid"] == 100
    assert uq.metrics["fb_median_px"] == pytest.approx(size, rel=1e-3)  # of the mean field
    assert uq.maps["member_fb_px"].shape == (2, *ref.shape)
    for key in ("fb_px", "confidence", "spread_px"):
        a = uq.maps[key]
        assert np.isfinite(a[at]) and np.isnan(a[:, :50]).all()
        assert np.isnan(a[:4]).all() and np.isnan(a[:, -6:]).all()  # outside the overlap
    with pytest.raises(ValueError, match="swapped"):
        quantify_ensemble(forward, forward)


def test_one_model_gives_consistency_only(tmp_path):
    ref, cur = _pair()
    ens = Ensemble(MEMBERS[:1], device="cpu", verbose=False)
    forward = ens(ref, cur)
    uq = quantify_ensemble(forward, ens.reverse(ref, cur, forward))
    assert uq.prediction == "m-good"
    assert "spread_px" not in uq.maps and "spread_median_px" not in uq.metrics
    out = save_ai_uq(uq, tmp_path / "out")
    assert {p.name for p in out.iterdir()} == {"ai_uq.json", "report.md", "maps.npz", "maps.png"}


# ---- saved preprocessing runs ----------------------------------------------------------------


@pytest.fixture
def run(tmp_path):
    """A run of prep_agent.py: registered by (6, -4) px, the border of cur filled with 0."""
    ref, cur = _pair()
    h, w = ref.shape
    moved = np.zeros_like(cur)
    moved[4:, : w - 6] = cur[: h - 4, 6:]
    folder = tmp_path / "run"
    folder.mkdir()
    tifffile.imwrite(folder / "processed_ref.tif", ref.astype(np.float32))
    tifffile.imwrite(folder / "processed_cur.tif", (moved + 60).astype(np.float32))
    tifffile.imwrite(folder / "roi_mask.tif", np.ones(ref.shape, np.uint8))
    transform = {"ref": {"kind": "identity"}, "cur": {"kind": "translation", "dx": 6, "dy": -4}}
    (folder / "transform.json").write_text(json.dumps(transform))
    image = {"path": str(tmp_path / "data" / "a.tif")}
    intensity = {"nominal_min": 0.0, "nominal_max": 255.0}
    (folder / "result.json").write_text(
        json.dumps({"pair": {"ref": image, "cur": image, "intensity": intensity}})
    )
    return folder


def test_saved_run(run):
    r = load_processed_run(run)
    assert r.offset_xy_px == (6, -4)
    assert all(0 <= a.min() and a.max() <= 255 for a in r.model_images())
    b = r.without_border(_constant(0, 0, r.roi.shape))
    assert np.isnan(b[:, :4]).all() and np.isnan(b[:, :, -6:]).all()
    assert np.isfinite(b[:, 4:, :-6]).all()
    (run / "transform.json").write_text(
        json.dumps({"ref": {"kind": "identity"}, "cur": {"kind": "translation", "dx": 0.5}})
    )
    with pytest.raises(ValueError, match="integer"):
        load_processed_run(run)
    (run / "processed_cur.tif").unlink()
    with pytest.raises(FileNotFoundError, match="with images"):
        load_processed_run(run)


def test_command_line(run, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "ai_uq_script", REPO_ROOT / "codes" / "scripts" / "ai_uq.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    for name, u in (("f", 1.0), ("b", -1.0), ("other", 2.0)):
        np.save(tmp_path / f"{name}.npy", np.moveaxis(_constant(u, 0, (160, 192)), 0, -1))
    saved = ["--forward", str(tmp_path / "f.npy"), "--backward", str(tmp_path / "b.npy")]
    base = ["--run", str(run)]

    out = tmp_path / "saved"
    extra = ["--extra-forward", str(tmp_path / "other.npy")]
    assert script.main([*base, *saved, *extra, "--out", str(out)]) == 0
    assert "not a probability" in capsys.readouterr().out
    d = json.loads((out / "ai_uq.json").read_text(), parse_constant=pytest.fail)
    assert d["metrics"]["fb_p95_px"] == 0 and d["metrics"]["spread_median_px"] == 0.5
    assert d["registration_offset_xy_px"] == [6, -4] and not d["offset_contained_in_fields"]

    out = tmp_path / "models"
    models = ["--members", "m-good,m-bad", "--device", "cpu"]
    assert script.main([*base, *models, "--out", str(out)]) == 0
    d = json.loads((out / "ai_uq.json").read_text())
    assert [m["name"] for m in d["members"]] == ["m-good", "m-bad"]
    assert d["registration_offset_xy_px"] == [6, -4]
    assert d["members"][0]["fb_p95_px"] == pytest.approx(0, abs=1e-4)
    fields = FieldSet.load(out / "forward.npz")
    assert fields.prealign.shift_px == (0, 0)  # stays on the processed grid
    with np.load(out / "maps.npz", allow_pickle=False) as npz:
        assert npz["member_fb_px"].shape == (2, 160, 192)
    assert (out / "members.png").is_file() and (out / "backward.npz").is_file()

    for bad in (
        base,
        [*base, *saved[:2]],
        [*base, *saved, *models],
        [*base, *models, *extra],
        [*base, *saved, "--tau-px", "0"],
        [*base, *saved, "--out", str(run / "x")],
        [*base, *saved, "--out", str(out)],
    ):
        with pytest.raises(SystemExit):
            script.main(bad)
    assert before == {p.name: p.read_bytes() for p in run.iterdir()}
