"""Tests for the workflow from an image pair to the set of fields, with mock models."""

import importlib.util
import json

import numpy as np
import pytest
import tifffile
import torch

from rficlib import ensemble, workflow
from rficlib.ai_uq import AIUQConfig
from rficlib.ensemble import FieldSet, MemberSpec
from rficlib.paths import REPO_ROOT
from rficlib.prep.config import AgentConfig
from rficlib.prep.pipeline import REGISTRATION_OPS, Pipeline
from rficlib.prep.transforms import PairTransform, ScaleTransform
from rficlib.synthetic import gaussian_dots
from rficlib.tiling import TorchFlowPredictor
from rficlib.uncertainty import FinalField
from rficlib.workflow import check_output_dir, fields_to_source, load_config, run_pair

SHIFT = (6, -4)
RESIDUAL = (0.25, -0.5)
MEMBERS = (MemberSpec("m-a", "mock", "a"), MemberSpec("m-b", "mock", "b"))
QUICK = {
    "calibration": {"n_calibration": 1, "n_validation": 2, "crop_px": 112},
    "search": {"operators": ["gaussian"], "max_steps": 1, "top_k": 1},
    "budget": {"max_evaluations": 3, "refine_trials": 0},
    "proxy_max_side_px": 256,
}


class _Constant(TorchFlowPredictor):
    """Returns the same residual flow for every tile."""

    multiple_px = 8
    min_tile_px = 32
    default_tile_px = 64
    default_stride_px = 48
    default_batch_size = 8

    def __init__(self, u: float, v: float):
        super().__init__(torch.nn.Linear(1, 1), torch.device("cpu"))
        self.values = [u, v]
        self.provenance = {"label": "mock", "checkpoint": "/nowhere/mock.pth"}

    def _forward(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b, _, h, w = r.shape
        return torch.tensor(self.values, dtype=torch.float32).view(1, -1, 1, 1).expand(b, -1, h, w)


@pytest.fixture(autouse=True)
def mocks(monkeypatch):
    models = {"a": _Constant(*RESIDUAL), "b": _Constant(0.0, 0.0)}
    monkeypatch.setitem(ensemble.LOADERS, "mock", lambda key, device: models[key])


def _images(rows=288, cols=320):
    """8-bit speckle pair displaced by SHIFT, without wrap-around."""
    big = gaussian_dots((rows + 40, cols + 40), 1.5, density=0.3, seed=1)
    big = 20 + 200 * (big - big.min()) / (big.max() - big.min())
    dx, dy = SHIFT
    crops = (big[20 : 20 + rows, 20 : 20 + cols], big[20 - dy :, 20 - dx :][:rows, :cols])
    return [c.round().astype(np.uint8) for c in crops]


def _run(ref, cur, **kwargs):
    kwargs = {"prep_mode": "none", "members": MEMBERS, "device": "cpu", "verbose": False, **kwargs}
    return run_pair(ref, cur, **kwargs)


def _assert_shift(result, atol=1e-5):
    """Integer shift plus residual of mock a, inside the overlap of the two images."""
    u, v = result.fields.u_px, result.fields.v_px
    inner = np.s_[8:-8, 8:-8]
    np.testing.assert_allclose(u[0][inner], SHIFT[0] + RESIDUAL[0], atol=atol)
    np.testing.assert_allclose(v[0][inner], SHIFT[1] + RESIDUAL[1], atol=atol)
    np.testing.assert_allclose(u[1][inner], SHIFT[0], atol=atol)


def test_raw_images_give_the_ensemble_fields():
    ref, cur = _images()
    r = _run(ref, cur)
    assert r.fields.names == ["m-a", "m-b"] and r.fields.shape == ref.shape
    _assert_shift(r)
    assert np.isnan(r.fields.u_px[:, :, -SHIFT[0] :]).all()  # moved out of the image
    assert np.isnan(r.fields.u_px[:, : -SHIFT[1]]).all()
    np.testing.assert_allclose(r.ref, ref, atol=1e-4)
    assert r.pipeline.is_identity and r.screening is None and r.agent is None and r.mask is None
    assert r.info["coordinates"] == "raw image without data bar"
    assert r.info["raw_images"] == r.raw_uq.summary()  # in every mode, also without filters


def test_raw_stage_can_be_switched_off_and_changes_nothing(tmp_path):
    ref, cur = _images()
    on, off = (
        _run(ref, cur),
        _run(ref, cur, config=AgentConfig.from_dict({"raw_uq": {"enabled": False}})),
    )
    assert off.raw_uq is None and off.info["raw_images"] is None
    np.testing.assert_array_equal(on.fields.u_px, off.fields.u_px)
    np.testing.assert_array_equal(on.ref, off.ref)
    assert not (off.save(tmp_path / "off") / "raw_uq").exists()


@pytest.mark.parametrize("factor", [None, 2.0])
def test_predictions_are_checked_on_the_processed_grid(monkeypatch, tmp_path, factor):
    """The mocks return the same flow in both directions, so they miss the start by twice it."""
    ref, cur = _images()
    if factor:
        steps = Pipeline([("rescale", {"factor": factor})])
        monkeypatch.setattr(workflow, "_preprocess", lambda *a: (a[0], steps, None, None))
    on, off = _run(ref, cur), _run(ref, cur, ai_uq=AIUQConfig(enabled=False))
    np.testing.assert_array_equal(on.fields.u_px, off.fields.u_px)
    assert on.ai_uq.shape == on.ref.shape  # not the source grid after rescaling
    residual = np.hypot(*RESIDUAL)  # processed px, also after rescaling
    a, b = on.ai_uq.members
    assert a["fb_median_px"] == pytest.approx(2 * residual, rel=1e-4)
    assert b["fb_median_px"] == pytest.approx(0, abs=1e-5)
    m = on.info["ai_uq"]
    assert m["fb_median_px"] == pytest.approx(residual, rel=1e-4)  # mean of both models
    assert m["spread_median_px"] == pytest.approx(residual / 2, rel=1e-4)
    assert m["review_pct_valid"] == 100 and m["tau_px"] == 0.5
    assert off.ai_uq is None and off.backward is None and off.info["ai_uq"] is None
    assert not (off.save(tmp_path / "off") / "ai_uq").exists()


def test_artefacts_mode_leaves_clean_pair_alone():
    r = _run(*_images(), prep_mode="artefacts")
    _assert_shift(r)
    assert r.screening is not None and not r.info["preprocessing"]["artefacts_removed"]
    assert r.pipeline.is_identity


def test_artefacts_mode_corrects_the_images(monkeypatch):
    ref, cur = _images()
    fixed = []

    def remove(pair, screening):
        from dataclasses import replace

        fixed.append(replace(pair, ref=pair.ref + 1, cur=pair.cur + 1))
        return fixed[0]

    monkeypatch.setattr(workflow.prep, "remove_artefacts", remove)
    monkeypatch.setattr(workflow, "is_corrected", lambda pair: bool(fixed) and pair is fixed[0])
    r = _run(ref, cur, prep_mode="artefacts")
    np.testing.assert_allclose(r.ref, ref + 1.0, atol=1e-4)
    assert r.info["coordinates"].startswith("artefact-corrected image")


def test_agent_mode_filters_once_for_all_members_and_does_not_register_twice():
    ref, cur = _images()
    cfg = AgentConfig.from_dict(QUICK)
    r = _run(ref, cur, prep_mode="agent", config=cfg)
    _assert_shift(r)
    assert r.agent is not None
    frozen = [s for s in r.agent.calibrated.frozen.steps if s.name not in REGISTRATION_OPS]
    assert list(r.pipeline.steps) == frozen
    assert r.fields.prealign.shift_px == SHIFT  # the ensemble removed the shift itself
    assert r.info["options"]["estimator"] == "tvl1"
    json.dumps(r.info)
    assert r.info["preprocessing"]["uq"] == r.agent.uq.summary()
    assert cfg.estimator.name == AgentConfig().estimator.name  # caller's settings untouched


@pytest.mark.parametrize("crop", [None, (40, 30, 200, 220)])
def test_fields_come_back_to_source_pixels_after_rescaling(monkeypatch, crop):
    ref, cur = _images()
    factor = 2.0
    monkeypatch.setattr(
        workflow,
        "_preprocess",
        lambda pair, mode, cfg: (pair, Pipeline([("rescale", {"factor": factor})]), None, None),
    )
    r = _run(ref, cur, crop=crop)
    assert r.fields.shape == (ref.shape if crop is None else crop[2:])
    assert max(r.ref.shape) < max(r.fields.shape)
    inner = np.s_[12:-12, 12:-12]
    np.testing.assert_allclose(r.fields.u_px[1][inner], SHIFT[0], atol=1e-4)
    np.testing.assert_allclose(r.fields.v_px[1][inner], SHIFT[1], atol=1e-4)
    np.testing.assert_allclose(r.fields.u_px[0][inner], SHIFT[0] + factor * RESIDUAL[0], atol=1e-4)
    assert np.isnan(r.fields.u_px[:, :, -1]).all()


def test_fields_to_source_positions_and_sigma():
    """A linear field on a window of a downsampled image returns to the right source pixels."""
    f, crop, origin = 2.0, (10, 20, 40, 50), (4, 9)
    t = PairTransform(ScaleTransform(f), ScaleTransform(f))
    yy, xx = np.mgrid[0:24, 0:28]
    xs, ys = ScaleTransform(f).to_original(xx + origin[1], yy + origin[0])
    u, v = 0.01 * xs, -0.02 * ys  # source px
    fields = FieldSet(
        members=[_run(*_images()).fields.members[0]],
        u_px=(u / f)[None],
        v_px=(v / f)[None],
        sigma_px=np.full((1, 24, 28), 0.1),
        confidence=np.full((1, 24, 28), 0.7),
        prealign=None,
    )
    out = fields_to_source(fields, t, crop, origin)
    yo, xo = np.mgrid[10:50, 20:70]
    np.testing.assert_allclose(out.u_px[0], 0.01 * xo, atol=1e-5)
    np.testing.assert_allclose(out.v_px[0], -0.02 * yo, atol=1e-5)
    np.testing.assert_allclose(out.sigma_px, 0.2, rtol=1e-6)
    np.testing.assert_allclose(out.confidence, 0.7, rtol=1e-6)
    same = PairTransform.identity()
    assert fields_to_source(fields, same, (0, 0, 24, 28)) is fields


def test_crop_only_limits_the_ensemble():
    ref, cur = _images()
    r = _run(ref, cur, crop=(40, 30, 160, 200))
    assert r.fields.shape == (160, 200)
    np.testing.assert_allclose(r.ref, ref[40:200, 30:230], atol=1e-4)
    _assert_shift(r)
    with pytest.raises(ValueError, match="does not fit"):
        _run(ref, cur, crop=(200, 0, 160, 200))


def test_values_outside_the_grey_range_are_clipped_and_counted(monkeypatch):
    ref, cur = [255 - a for a in _images()]  # dark speckle on a bright background
    steps = Pipeline([("background", {"mode": "divide", "sigma_px": 4.0})])
    monkeypatch.setattr(workflow, "_preprocess", lambda *a: (a[0], steps, None, None))
    r = _run(ref, cur)
    assert r.ref.min() >= 0 and r.ref.max() <= 255
    assert r.ref.max() == 255
    assert 0 < r.info["preprocessing"]["pixels_clipped_fraction"]["ref"] < 0.5


@pytest.mark.parametrize("factor", [None, 2.0])
def test_final_field_is_the_most_consistent_model(monkeypatch, tmp_path, factor):
    """Mock b comes back to the start, mock a does not."""
    ref, cur = _images()
    if factor:
        steps = Pipeline([("rescale", {"factor": factor})])
        monkeypatch.setattr(workflow, "_preprocess", lambda *a: (a[0], steps, None, None))
    r = _run(ref, cur)
    assert r.final.model == "m-b" and r.info["final"]["model"] == "m-b"
    assert not r.info["final"]["forced"]
    np.testing.assert_array_equal(r.final.u_px, r.fields.u_px[1])  # unchanged, not a mean
    np.testing.assert_array_equal(r.final.v_px, r.fields.v_px[1])
    inner = np.s_[12:-12, 12:-12]
    np.testing.assert_allclose(r.final.confidence[inner], 1, atol=1e-6)
    # two models: the uncertainty is the distance to the other one
    apart = (factor or 1) * np.abs(RESIDUAL)
    for i in range(2):
        np.testing.assert_allclose(
            r.final.displacement_uncertainty_px[i][inner], apart[i], rtol=1e-3
        )
    out = r.save(tmp_path / "out")
    back = FinalField.load(out / "final" / "final.npz")
    np.testing.assert_array_equal(back.u_px, r.final.u_px)
    assert back.model == "m-b" and (out / "final" / "strain.png").is_file()
    with pytest.raises(ValueError, match="FinalField"):
        FinalField.load(out / "fields.npz")


def test_final_model_can_be_set_and_needs_a_reason(tmp_path):
    ref, cur = _images()
    r = _run(ref, cur, select="m-a")
    assert r.final.model == "m-a"
    assert r.info["final"]["forced"] and r.info["final"]["best_by_rule"] == "m-b"
    np.testing.assert_array_equal(r.final.u_px, r.fields.u_px[0])
    miss = 2 * np.hypot(*RESIDUAL)
    inner = np.s_[12:-12, 12:-12]
    np.testing.assert_allclose(r.final.confidence[inner], 2 ** -((miss / 0.5) ** 2), rtol=1e-3)
    off = AIUQConfig(enabled=False)
    nothing = _run(ref, cur, ai_uq=off)
    assert nothing.final is None and nothing.info["final"] is None
    assert not (nothing.save(tmp_path / "none") / "final").exists()
    forced = _run(ref, cur, ai_uq=off, select="m-a").final
    assert forced.model == "m-a" and np.isnan(forced.confidence).all()
    with pytest.raises(ValueError, match="not part of the ensemble"):
        _run(ref, cur, select="m-x")


def test_final_field_of_a_single_model():
    r = _run(*_images(), members=MEMBERS[:1])
    assert r.final.model == "m-a" and r.final.displacement_uncertainty_px is None


def test_command_line_with_noise_draws_updates_the_final_result(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "run_rfic", REPO_ROOT / "codes" / "scripts" / "run_rfic.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    for m in MEMBERS:
        monkeypatch.setitem(ensemble.MEMBERS, m.name, m)
    (tmp_path / "data").mkdir()
    paths = [tmp_path / "data" / n for n in ("ref.tif", "cur.tif")]
    for path, img in zip(paths, _images(), strict=True):
        tifffile.imwrite(path, img)
    out = tmp_path / "out"
    args = [*map(str, paths), "--members", "m-a,m-b", "--device", "cpu", "--prep", "none"]
    args += ["--draws", "2", "--out", str(out)]
    with pytest.raises(SystemExit):
        script.main([*args, "--select", "m-x"])
    assert script.main([*args, "--select", "m-a"]) == 0
    text = capsys.readouterr().out
    assert "chosen model: m-a (set by the user" in text and "best round trip has m-b" in text
    final = FinalField.load(out / "final" / "final.npz")
    assert final.metadata["uncertainty"] == {
        "source": "field_uq_joint",
        "counts_raw_prep_ai": [2, 1, 2],
    }
    # 2 of 4 fields are those of mock b, the others equal the chosen one
    expected = np.sqrt(2 / 3) * np.abs(RESIDUAL[0])
    inner = final.displacement_uncertainty_px[0][12:-12, 12:-12]
    np.testing.assert_allclose(inner, expected, rtol=1e-3)


def test_output_folder_must_be_new_and_not_beside_the_data(tmp_path):
    inputs = {"ref": tmp_path / "data" / "a.tif", "cur": None}
    for bad in ("data", "data/results"):
        with pytest.raises(ValueError, match="image folder"):
            check_output_dir(tmp_path / bad, inputs)
    (tmp_path / "old").mkdir()
    assert check_output_dir(tmp_path / "old", inputs) == (tmp_path / "old").resolve()
    (tmp_path / "old" / "x").write_text("keep")
    with pytest.raises(FileExistsError):
        check_output_dir(tmp_path / "old", inputs)


def test_default_settings_do_not_depend_on_the_ensemble():
    cfg = load_config()
    assert cfg.estimator.name == "tvl1"
    assert cfg.to_dict()["artefacts"]["enabled"]
    assert (
        load_config(estimator=None).estimator.name
        == AgentConfig.load(workflow.DEFAULT_CONFIG).estimator.name
    )


def test_unknown_mode():
    with pytest.raises(ValueError, match="prep_mode"):
        _run(*_images(), prep_mode="dictr")


def test_command_line(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "run_rfic", REPO_ROOT / "codes" / "scripts" / "run_rfic.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setitem(ensemble.MEMBERS, "m-a", MEMBERS[0])
    data = tmp_path / "data"
    data.mkdir()
    paths = [data / "ref image.tif", data / "cur.tif"]
    for path, img in zip(paths, _images(), strict=True):
        tifffile.imwrite(path, img)
    out = tmp_path / "out"
    args = [*map(str, paths), "--members", "m-a", "--device", "cpu", "--prep", "artefacts"]
    assert script.main([*args, "--out", str(out)]) == 0
    assert "chosen model: m-a (best round trip" in capsys.readouterr().out
    names = {p.name for p in out.iterdir()}
    files = {"fields.npz", "fields.png", "ref.tif", "cur.tif", "run.json"}
    assert names == files | {"raw_uq", "ai_uq", "final"}
    backward = FieldSet.load(out / "ai_uq" / "backward.npz")
    assert backward.prealign.shift_px == (-SHIFT[0], -SHIFT[1])
    fields = FieldSet.load(out / "fields.npz")
    assert fields.metadata["workflow"]["options"]["prep_mode"] == "artefacts"
    assert json.loads((out / "run.json").read_text())["inputs"]["ref_sha256"]
    assert {p.name for p in data.iterdir()} == {"ref image.tif", "cur.tif"}
    for bad in (str(out), str(data / "results")):  # refused before anything is computed
        with pytest.raises(SystemExit):
            script.main([*args, "--out", bad])
