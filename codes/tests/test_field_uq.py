"""Tests for the displacement and strain uncertainty (field_uq, field_uq_run, field_uq.py)."""

import importlib.util
import json

import numpy as np
import pytest
import tifffile
import torch

from rficlib import ensemble
from rficlib.ensemble import Ensemble, MemberSpec
from rficlib.field_uq import FieldUQConfig, collect_nested, propagate
from rficlib.field_uq_report import field_uq_markdown, save_field_uq
from rficlib.field_uq_run import load_workflow, noise_of, propagate_run
from rficlib.fields import strain_small
from rficlib.paths import REPO_ROOT
from rficlib.prep.quality import noise_sigma
from rficlib.prep.synthetic import Degradation
from rficlib.synthetic import gaussian_dots
from rficlib.tiling import TorchFlowPredictor
from rficlib.workflow import run_pair

SHIFT = (6, -4)
CFG = FieldUQConfig(strain_window_px=7, tile_rows=16)


def _stack(flows, counts=None):
    """Fields (rows, columns, 2) as realizations; default all on the AI level."""
    a = np.stack(flows).astype(np.float64)
    return a.reshape(*(counts or (1, 1, len(a))), *a.shape[1:])


def _affine(shape=(30, 36)):
    y, x = np.mgrid[: shape[0], : shape[1]]
    return np.stack([0.01 * x + 0.02 * y, -0.03 * x + 0.04 * y], axis=-1)


# ---- propagation -----------------------------------------------------------------------------


def test_offsets_between_realizations_give_no_strain_uncertainty():
    d = _affine()
    uq = propagate(_stack([d, d + [0.2, -0.4], d + [-0.2, 0.4]]), cfg=CFG)
    m, ok = uq.maps, uq.maps["strain_valid"]
    assert ok[3:-3, 3:-3].all() and ok.sum() == 24 * 30
    for i, expected in enumerate((0.01, 0.04, -0.005)):
        np.testing.assert_allclose(m["strain_mean"][i][ok], expected, atol=1e-7)
    np.testing.assert_allclose(m["strain_std"][:, ok], 0, atol=1e-7)
    np.testing.assert_allclose(m["displacement_std"][0], 0.2, rtol=1e-6)
    np.testing.assert_allclose(m["displacement_std"][1], 0.4, rtol=1e-6)
    np.testing.assert_allclose(m["displacement_cov"][0], -0.08, rtol=1e-5)
    assert np.isnan(m["strain_std"][:, 0]).all()


def test_white_noise_gives_the_analytic_strain_uncertainty():
    """Slope of a plane fit in a w x w window: var = sigma^2 / (w * sum(k^2))."""
    rng = np.random.default_rng(0)
    sigma, w = 0.05, 7
    a = rng.normal(0, sigma, (1, 1, 200, 60, 60, 2))
    uq = propagate(a, cfg=CFG)
    k = np.arange(-(w // 2), w // 2 + 1)
    expected = sigma / np.sqrt(w * np.sum(k**2))
    assert uq.metrics["exx"]["std_median"] == pytest.approx(expected, rel=0.02)
    assert uq.metrics["eyy"]["std_median"] == pytest.approx(expected, rel=0.02)
    assert uq.metrics["exy"]["std_median"] == pytest.approx(expected / np.sqrt(2), rel=0.02)
    assert uq.metrics["u"]["std_median_px"] == pytest.approx(sigma, rel=0.02)


def test_variance_parts():
    r = np.array([-2.0, 2.0])[:, None, None, None, None, None]
    p = np.array([-3.0, 3.0])[None, :, None, None, None, None]
    m = np.array([-4.0, 4.0])[None, None, :, None, None, None]
    uq = propagate(np.broadcast_to(r + p + m, (2, 2, 2, 9, 11, 2)), cfg=CFG)
    for key, value in (("raw", 4), ("preprocessing", 9), ("ai", 16)):
        np.testing.assert_allclose(uq.maps[f"displacement_var_{key}"], value)
    np.testing.assert_allclose(uq.maps["displacement_std"] ** 2 * 7 / 8, 29, rtol=1e-6)
    np.testing.assert_allclose(uq.maps["displacement_std_noise"], np.sqrt(8), rtol=1e-6)
    assert uq.metrics["u"]["variance_share_pct"]["ai"] == pytest.approx(100 * 16 / 29)
    assert uq.not_explored == []


def test_statistics_against_direct_computation():
    """Random fields with gaps: compared with numpy on every field separately."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(3, 1, 4, 40, 33, 2))
    a[1, 0, 2, 20, 10, 1] = np.nan
    mask = np.ones((40, 33), bool)
    mask[:, 28] = False
    before = a.copy()
    uq = propagate(a, mask, CFG)
    np.testing.assert_array_equal(a, before)  # the caller's fields stay as they are
    flat = a.reshape(-1, 40, 33, 2).copy()
    valid = mask & np.isfinite(flat).all(axis=(0, 3))
    np.testing.assert_array_equal(uq.maps["displacement_valid"], valid)
    flat[:, ~valid] = np.nan
    e = np.stack([np.stack(strain_small(f[..., 0], f[..., 1], 7)) for f in flat])
    ok = np.isfinite(e).all(axis=(0, 1))
    np.testing.assert_array_equal(uq.maps["strain_valid"], ok)
    assert not ok[17:24, 7:14].any() and not ok[:, 25:].any() and ok[12, 10]
    for kind, values, where in (
        ("displacement", np.moveaxis(flat, -1, 1), valid),
        ("strain", e, ok),
    ):
        v = values[:, :, where]
        expected = {
            "mean": v.mean(0),
            "std": v.std(0, ddof=1),
            "q_low": np.quantile(v, 0.025, axis=0),
            "q_high": np.quantile(v, 0.975, axis=0),
            "std_noise": np.sqrt(v.reshape(3, 4, *v.shape[1:]).var(0, ddof=1).mean(0)),
        }
        for key, x in expected.items():
            np.testing.assert_allclose(uq.maps[f"{kind}_{key}"][:, where], x, rtol=1e-5, atol=1e-6)
            assert np.isnan(uq.maps[f"{kind}_{key}"][:, ~where]).all()
        parts = sum(uq.maps[f"{kind}_var_{k}"] for k in ("raw", "preprocessing", "ai"))
        np.testing.assert_allclose(parts[:, where], v.var(0), rtol=1e-5)


@pytest.mark.parametrize("rows", [1, 7, 39, 1000])
def test_block_size_does_not_matter(rows):
    a = np.random.default_rng(1).normal(size=(2, 1, 3, 41, 20, 2))
    one = propagate(a, cfg=CFG).maps
    two = propagate(a, cfg=FieldUQConfig(strain_window_px=7, tile_rows=rows)).maps
    assert one.keys() == two.keys()
    for key in one:
        np.testing.assert_allclose(one[key], two[key], atol=1e-6)


def test_inputs_are_checked_and_nothing_valid_is_reported():
    a = np.zeros((1, 1, 2, 20, 20, 2))
    for bad in (a[:, :, :1], a[0], a[..., :1], a[:, :, :, :5]):
        with pytest.raises(ValueError):
            propagate(bad, cfg=CFG)
    with pytest.raises(ValueError, match="boolean"):
        propagate(a, np.ones((20, 20)), CFG)
    for kwargs in ({"strain_window_px": 8}, {"quantiles": (0.9, 0.1)}, {"tile_rows": 0}):
        with pytest.raises(ValueError):
            FieldUQConfig(**kwargs)
    uq = propagate(a, np.zeros((20, 20), bool), CFG)
    assert uq.notes[0].startswith("WARNING") and uq.metrics["u"]["std_median_px"] is None
    field_uq_markdown(uq)


# ---- nested sampling -------------------------------------------------------------------------


def test_collect_nested_calls_order_and_seed(tmp_path):
    calls = [0, 0, 0]

    def raw(r, rng):
        calls[0] += 1
        return rng.normal()

    def prep(x, p, rng):
        calls[1] += 1
        return x + rng.normal()

    def predict(x, m, rng):
        calls[2] += 1
        return np.full((5, 7, 2), x + rng.normal())

    def run(name, seed):
        path = collect_nested(
            raw,
            prep,
            predict,
            counts=(2, 3, 4),
            output_file=tmp_path / name,
            seed=seed,
            scenario_description="offsets",
        )
        return np.load(path)

    a = run("a.npy", 1)
    assert calls == [2, 6, 24] and a.shape == (2, 3, 4, 5, 7, 2)
    np.testing.assert_array_equal(a, run("b.npy", 1))
    assert (a != run("c.npy", 2)).any()
    assert len(np.unique(a[..., 0, 0, 0])) == 24  # every draw has its own random numbers
    assert json.loads((tmp_path / "a.json").read_text())["scenario"] == "offsets"


def test_collect_nested_leaves_no_partial_file(tmp_path):
    def predict(x, m, rng):
        return np.zeros((5, 7 + m, 2))  # different grids

    def collect(counts=(1, 1, 2), text="x"):
        return collect_nested(
            lambda r, rng: 0,
            lambda x, p, rng: x,
            predict,
            counts=counts,
            output_file=tmp_path / "s.npy",
            scenario_description=text,
        )

    with pytest.raises(ValueError, match="common grid"):
        collect()
    assert not list(tmp_path.iterdir())
    for kwargs in ({"counts": (1, 1, 1)}, {"counts": (0, 1, 2)}, {"text": " "}):
        with pytest.raises(ValueError):
            collect(**kwargs)


# ---- workflow --------------------------------------------------------------------------------


class _NoiseSensitive(TorchFlowPredictor):
    """Constant flow that depends on the mean of the reference tile, so noise moves it a little."""

    multiple_px = 8
    min_tile_px = 32
    default_tile_px = 64
    default_stride_px = 48
    default_batch_size = 8

    def __init__(self, u):
        super().__init__(torch.nn.Linear(1, 1), torch.device("cpu"))
        self.u = u
        self.provenance = {"label": "mock", "checkpoint": "/nowhere/mock.pth"}

    def _forward(self, r, t):
        b, _, h, w = r.shape
        u = self.u + 0.01 * r.mean(dim=(1, 2, 3))
        return torch.stack([u, 0 * u], dim=1)[:, :, None, None].expand(b, 2, h, w)


MEMBERS = [MemberSpec("f-a", "mock3", "a"), MemberSpec("f-b", "mock3", "b")]


@pytest.fixture(autouse=True)
def mocks(monkeypatch):
    models = {"a": _NoiseSensitive(0.0), "b": _NoiseSensitive(0.5)}
    monkeypatch.setitem(ensemble.LOADERS, "mock3", lambda key, device: models[key])
    for m in MEMBERS:
        monkeypatch.setitem(ensemble.MEMBERS, m.name, m)


@pytest.fixture
def images(tmp_path):
    """Two 8-bit speckle images on disk, displaced by SHIFT, with white noise of 3 GL."""
    rows, cols = 200, 220
    big = gaussian_dots((rows + 40, cols + 40), 1.5, density=0.3, seed=1)
    big = 60 + 130 * (big - big.min()) / (big.max() - big.min())
    dx, dy = SHIFT
    crops = (big[20 : 20 + rows, 20 : 20 + cols], big[20 - dy :, 20 - dx :][:rows, :cols])
    rng = np.random.default_rng(5)
    folder = tmp_path / "data"
    folder.mkdir()
    paths = [folder / "ref.tif", folder / "cur.tif"]
    for path, img in zip(paths, crops, strict=True):
        tifffile.imwrite(path, np.round(img + rng.normal(0, 3, img.shape)).astype(np.uint8))
    return paths


def _run(paths, **kwargs):
    names = [m.name for m in MEMBERS]
    kwargs = {"prep_mode": "none", "members": names, "device": "cpu", "verbose": False, **kwargs}
    return run_pair(*paths, **kwargs)


def test_stage_in_the_workflow_changes_nothing(images, tmp_path):
    on, off = _run(images), _run(images, field_uq=FieldUQConfig(enabled=False))
    np.testing.assert_array_equal(on.fields.u_px, off.fields.u_px)
    np.testing.assert_array_equal(on.ref, off.ref)
    assert on.field_uq.counts == (1, 1, 2)
    assert on.info["field_uq"]["not_explored"] == ["raw", "preprocessing"]
    expected = 0.5 / np.sqrt(2)
    assert on.info["field_uq"]["u"]["std_median_px"] == pytest.approx(expected, rel=1e-4)
    assert on.info["field_uq"]["exx"]["std_median"] == pytest.approx(0, abs=1e-6)
    assert off.field_uq is None and off.info["field_uq"] is None
    files = {p.name for p in (on.save(tmp_path / "on") / "field_uq").iterdir()}
    assert files == {"field_uq.json", "report.md", "maps.npz", "displacement.png", "strain.png"}
    assert not (off.save(tmp_path / "off") / "field_uq").exists()
    assert _run(images, members=["f-a"]).field_uq is None  # one model has no spread


def test_subset_shares_the_models():
    ens = Ensemble([m.name for m in MEMBERS], device="cpu", verbose=False)
    part = ens.subset(["f-b"])
    assert part.names == ["f-b"] and ens.names == ["f-a", "f-b"]
    assert part.members[0][1] is ens.members[1][1]
    with pytest.raises(KeyError, match="nope"):
        ens.subset(["nope"])


@pytest.mark.parametrize("corr", [0.0, 0.8])
def test_noise_model_has_the_strength_and_direction_of_the_image(corr):
    texture = 120 + 60 * np.sin(np.arange(400) / 9)[:, None] * np.sin(np.arange(420) / 11)
    true = Degradation(noise_sigma=6.0, noise_corr_xy_px=(corr, 0.0))
    img = true.apply(texture, np.random.default_rng(0))
    noise, record = noise_of(img, 8)
    assert noise.noise_sigma == pytest.approx(6.0, rel=0.15)
    assert (noise.noise_corr_xy_px[0] > 0) == (corr > 0) and noise.noise_corr_xy_px[1] == 0
    again = noise_sigma(noise.apply(img, np.random.default_rng(1)))
    assert again == pytest.approx(np.sqrt(2) * record["measured_immerkaer_gl"], rel=0.1)


@pytest.mark.parametrize("crop", [None, (20, 30, 120, 140)])
def test_joint_propagation_of_a_saved_run(images, tmp_path, crop):
    run = _run(images, crop=crop).save(tmp_path / "run")
    before = [p.read_bytes() for p in images]
    kwargs = {"device": "cpu", "verbose": False}
    uq = propagate_run(run, 4, tmp_path / "j1", **kwargs)
    assert uq.counts == (4, 1, 2) and uq.members == ["f-a", "f-b"]
    assert uq.shape == ((200, 220) if crop is None else crop[2:])
    assert uq.not_explored == ["preprocessing"]
    share = uq.metrics["u"]["variance_share_pct"]
    assert 0 < share["raw"] < share["ai"] and share["preprocessing"] == 0
    assert 0 < uq.metrics["u"]["std_noise_median_px"] < 0.01 * 5  # moved by the noisy mean only
    inner = uq.maps["displacement_valid"]
    np.testing.assert_allclose(uq.maps["displacement_mean"][1][inner], SHIFT[1], atol=1e-5)
    drawn = uq.info["immerkaer_of_drawn_images_gl"]["ref"]
    assert drawn == pytest.approx(
        np.sqrt(2) * uq.info["noise"]["ref"]["measured_immerkaer_gl"], rel=0.1
    )
    assert max(uq.info["shift_of_the_mean_px"].values()) < 0.01
    single = uq.metrics["members_noise_median_px"]
    assert list(single) == ["f-a", "f-b"] and single["f-a"][1] == pytest.approx(0, abs=1e-6)
    again = propagate_run(run, 4, tmp_path / "j2", **kwargs)
    np.testing.assert_array_equal(uq.maps["displacement_std"], again.maps["displacement_std"])
    assert [p.read_bytes() for p in images] == before
    mask = np.ones((200, 220), bool)
    mask[:, 100:] = False
    masked = propagate_run(run, 2, tmp_path / "j3", mask=mask, **kwargs)
    start = 0 if crop is None else crop[1]
    assert not masked.maps["displacement_valid"][:, 100 - start :].any()
    text = (save_field_uq(uq, tmp_path / "j1") / "report.md").read_text()
    assert "not varied" in text and "Where it comes from" in text


def test_draws_keep_the_shift_and_scale_of_the_images_without_added_noise(
    images, tmp_path, monkeypatch
):
    """Noise makes the speckle look smaller; the automatic scale must not follow it."""
    auto = MemberSpec("f-auto", "mock3", "a", "auto", 2.0)
    monkeypatch.setitem(ensemble.MEMBERS, "f-auto", auto)
    run = _run(images, members=["f-auto", "f-b"]).save(tmp_path / "run")
    seen = []
    original = ensemble.predict_field
    monkeypatch.setattr(ensemble, "predict_field", lambda *a: seen.append(a[3]) or original(*a))
    uq = propagate_run(run, 3, tmp_path / "j", device="cpu", verbose=False)
    scales = uq.info["kept_from_the_images_without_added_noise"]["scales"]
    assert len(seen) == 2 * 4 and set(seen) == set(scales.values()) and scales["f-auto"] != 1


def test_changed_image_is_refused(images, tmp_path):
    run = _run(images).save(tmp_path / "run")
    tifffile.imwrite(images[1], np.zeros((200, 220), np.uint8))
    with pytest.raises(ValueError, match="SHA-256"):
        load_workflow(run)


def _script(name):
    spec = importlib.util.spec_from_file_location(
        f"{name}_script", REPO_ROOT / "codes" / "scripts" / f"{name}.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_command_line(images, tmp_path, capsys):
    run = tmp_path / "run"
    names = ",".join(m.name for m in MEMBERS)
    args = ["--prep", "none", "--members", names, "--device", "cpu", "--out", str(run)]
    assert _script("run_rfic").main([*map(str, images), *args, "--draws", "2"]) == 0
    joint = json.loads((run / "field_uq_joint" / "field_uq.json").read_text())
    assert joint["counts_raw_prep_ai"] == [2, 1, 2]
    assert (run / "field_uq_joint" / "joint_samples.npy").is_file()

    script = _script("field_uq")
    out = tmp_path / "a"
    assert script.main(["--fields", str(run / "fields.npz"), "--out", str(out)]) == 0
    assert "Displacement and strain uncertainty" in capsys.readouterr().out
    again = ["--run", str(run), "--draws", "2", "--device", "cpu", "--out"]
    for bad in (out, images[0].parent / "x"):  # refused before anything is computed
        with pytest.raises(SystemExit):
            script.main([*again, str(bad)])
    assert script.main([*again, str(tmp_path / "b")]) == 0
    a, b = (np.load(d / "maps.npz") for d in (run / "field_uq_joint", tmp_path / "b"))
    np.testing.assert_array_equal(a["strain_std"], b["strain_std"])  # same seed, same result
