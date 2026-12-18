"""Tests for the uncertainty of the preprocessing (rficlib.prep.uq, uq_report, prep_uq.py)."""

import importlib.util
import json
from dataclasses import replace

import numpy as np
import pytest
import tifffile

from rficlib import prep
from rficlib.paths import REPO_ROOT
from rficlib.prep.agent import PreprocessingAgent
from rficlib.prep.config import AgentConfig
from rficlib.prep.data import pair_from_arrays, sha256_file
from rficlib.prep.estimators import TVL1Flow
from rficlib.prep.optimize import ObjectiveConfig, StagedOptimizer, score
from rficlib.prep.pipeline import Pipeline
from rficlib.prep.transforms import IdentityTransform, PairTransform, TranslationTransform
from rficlib.prep.uq import (
    Endpoints,
    NotComparable,
    UQConfig,
    changes_images,
    load_run,
    quantify,
    spatial_summary,
    tile_measurements,
    validation_summary,
)
from rficlib.prep.uq_report import save_uq, tile_maps, uq_markdown
from rficlib.synthetic import gaussian_dots

SMALL = UQConfig(tile_px=8, draws=100)


def _validation(disp=(0.4, 0.5, 0.5, 0.625)):
    base = [
        {
            "case_id": i,
            "rmse_px": 1.0,
            "strain_rmse": 1.0,
            "valid_fraction": 1.0,
            "preprocess_s": 0.1,
            "estimate_s": 1.0,
            "megapixels": 1.0,
        }
        for i in range(len(disp))
    ]
    cand = [{**m, "rmse_px": d, "strain_rmse": 0.25 / d} for m, d in zip(base, disp, strict=True)]
    return {
        "baseline_cases": base,
        "candidate_cases": cand,
        "score": score(cand, base, ObjectiveConfig()),
        "n_cases": len(disp),
        "baseline": {"label": "identity"},
        "candidate": {"label": "lowpass"},
        "fraction_improved": 1.0,
        "sign_test_p": 0.0625,
        "disp_ratio_ci95": [0.4, 0.625],
    }


def _endpoints():
    """Shift (2, -1) px; the filters add 7 GL to the reference and 2 GL to the current image."""
    y, x = np.indices((32, 38))
    ref = (x + 2 * y).astype(np.float32)
    cur = ref + 10
    p, q = ref + 7, ref + 12  # q(x, y) = cur(x + 2, y - 1) + 2
    roi = np.ones(ref.shape, bool)
    roi[0] = roi[:, -2:] = roi[10, 12] = False
    p[10, 12] = 10000  # excluded pixel
    return Endpoints((ref, cur), (p, q), roi, (2, -1))


def _speckle(rows=160, cols=176, shift=(6, -4)):
    big = gaussian_dots((rows + 40, cols + 40), 1.5, density=0.3, seed=1)
    big = 30 + 180 * (big - big.min()) / (big.max() - big.min())
    big = big + np.random.default_rng(0).normal(0, 6, big.shape)
    dx, dy = shift
    crops = (big[20 : 20 + rows, 20 : 20 + cols], big[20 - dy :, 20 - dx :][:rows, :cols])
    return [np.clip(c, 0, 255).round().astype(np.uint8) for c in crops]


# ---- image changes ---------------------------------------------------------------------------


def test_same_pixels_are_compared():
    z = _endpoints()
    rows = tile_measurements(z, 8)
    assert sum(r["n_valid"] for r in rows) == 31 * 36 - 1
    assert all(r["ref_rms_change_gl"] == 7 and r["cur_rms_change_gl"] == 2 for r in rows)
    assert rows[0]["original_pair_zncc"] == pytest.approx(1)
    assert rows[0]["change_abs_mean_gap_gl"] == pytest.approx(-5)
    assert rows[0]["change_cur_contrast_gl"] == pytest.approx(0)
    summary = spatial_summary(rows, 8, draws=100)
    assert summary == spatial_summary(rows, 8, draws=100)
    means = {m["metric"]: m for m in summary}
    assert means["ref_mean_gl"]["ci95_low"] == pytest.approx(7)
    assert means["cur_mean_gl"]["ci95_high"] == pytest.approx(2)
    assert means["ref_mean_gl"]["n_clusters"] == 6


def test_other_shift_direction_does_not_wrap_and_flat_image_has_no_zncc():
    a = np.ones((8, 9))
    b = np.indices(a.shape)[1].astype(float)
    roi = np.ones(a.shape, bool)
    rows = tile_measurements(Endpoints((a, b), (a, b - 2), roi, (-2, 1)), 2)
    assert sum(r["n_valid"] for r in rows) == 49
    assert all(r.get("cur_rms_change_gl", 0) == 0 for r in rows)
    m = {r["metric"]: r for r in spatial_summary(rows, 2, group=10)}
    assert m["pair_zncc"]["n_tiles"] == 0 and m["pair_zncc"]["change"] is None
    assert m["cur_mean_gl"]["ci95_low"] is None  # one block only
    with pytest.raises(NotComparable, match="no pixel"):
        tile_measurements(Endpoints((a, b), (a, b), roi, (50, 1)), 4)


def test_local_intervals_ignore_masked_pixels():
    rows = tile_measurements(_endpoints(), 8, draws=200, seed=3)
    row = rows[6]  # contains the excluded extreme value
    assert row["n_valid"] == 63 and row["local_blocks"] == 16
    assert row["local_gap_gl_lo"] == pytest.approx(-5)
    assert row["local_gap_gl_hi"] == pytest.approx(-5)
    assert row["local_gap_gl_fraction"] == 1
    assert row["local_zncc_fraction"] == 0
    assert row["local_zncc_width"] == pytest.approx(0)
    assert rows[-1]["local_blocks"] == 8 and np.isfinite(rows[-1]["local_gap_gl_width"])
    few = tile_measurements(_endpoints(), 16, draws=100)[-1]
    assert few["local_blocks"] == 4 and np.isnan(few["local_gap_gl_width"])


def test_local_interval_shows_inconsistent_change():
    a = np.zeros((32, 32))
    b = a + 8
    end = b.copy()
    end[:16], end[16:] = 4, 12
    z = Endpoints((a, b), (a, end), np.ones(a.shape, bool), (0, 0))
    r = tile_measurements(z, 32, draws=500)[0]
    assert r["change_abs_mean_gap_gl"] == 0
    assert r["local_gap_gl_lo"] < 0 < r["local_gap_gl_hi"]
    assert 0.25 < r["local_gap_gl_fraction"] < 0.55
    assert np.isnan(r["local_zncc_fraction"])
    assert r["local_gap_gl_width"] == tile_measurements(z, 32, draws=500)[0]["local_gap_gl_width"]


def test_block_bootstrap_weights_tiles_by_pixels():
    vals = [1, 2, 3, 7, 9, 10, 12, 16, 19]
    rows = [
        {"x_px": i * 8, "y_px": 0, "n_valid": v, "original_x": 8.0, "final_x": v + 8.0}
        | {"change_x": float(v)}
        for i, v in enumerate(vals)
    ]
    row = spatial_summary(rows, 8, seed=10, draws=100)[0]
    assert row["n_clusters"] == 5
    assert row["change"] == pytest.approx(np.average(vals, weights=vals))
    assert row["ci95_low"] < row["change"] < row["ci95_high"]


def test_settings_are_checked():
    for bad in ({"tile_px": 1}, {"draws": 10}, {"group": 0}, {"seed": -1}):
        with pytest.raises(ValueError):
            UQConfig(**bad)
        with pytest.raises(ValueError):
            AgentConfig.from_dict({"uq": bad})
    assert AgentConfig.from_dict({"uq": {"enabled": False}}).uq.enabled is False


# ---- held-out cases --------------------------------------------------------------------------


def test_case_bootstrap():
    info, cases = validation_summary(_validation(), ObjectiveConfig(), 200, 7)
    assert len(cases) == 4 and info["disp_ratio_ci95"] == [0.4, 0.625]
    for k in ("disp_ratio", "strain_ratio", "objective"):
        assert info["bootstrap"][k]["estimate"] == pytest.approx(0.5)
        lo, hi = info["bootstrap"][k]["ci95"]
        assert 0.4 <= lo <= 0.5 <= hi <= 0.625
    bad = _validation()
    bad["candidate_cases"][0]["case_id"] = 80
    with pytest.raises(ValueError, match="not paired"):
        validation_summary(bad, ObjectiveConfig())
    bad = _validation()
    bad["score"]["objective"] = 0.6
    with pytest.raises(ValueError, match="objective"):
        validation_summary(bad, ObjectiveConfig())


def test_missing_case_errors_give_a_reason_not_an_exception():
    for value in (None, np.inf, np.nan):
        val = _validation()
        val["candidate_cases"][1]["strain_rmse"] = value
        info, _ = validation_summary(val, ObjectiveConfig())
        assert info["bootstrap"] is None and "finite" in info["note"]
    info, _ = validation_summary(_validation([0.5]), ObjectiveConfig())
    assert info["bootstrap"] is None and "two" in info["note"]


# ---- any pipeline, any decision --------------------------------------------------------------


def _quantify(steps, pair=None, **kw):
    pair = pair or pair_from_arrays(*_speckle())
    return quantify(Pipeline(steps).apply(pair), _validation(), ObjectiveConfig(), SMALL, **kw)


def test_originals_are_the_corrected_images():
    """Artefact correction happens before the pipeline, so it is no effect of the filters."""
    raw = pair_from_arrays(*_speckle())
    fixed = replace(raw, ref=raw.ref + 3, metadata={"artefacts": {}})
    out = Pipeline([("gaussian", {"sigma_px": 1.0})]).apply(fixed)
    assert Endpoints.from_processed(out).original[0] is fixed.ref
    uq = quantify(out, _validation(), ObjectiveConfig(), SMALL)
    assert uq.artefacts_removed and "artefact-corrected image" in uq_markdown(uq)
    assert not _quantify([("gaussian", {"sigma_px": 1.0})]).artefacts_removed


def test_registration_by_whole_pixels_is_followed():
    uq = _quantify(["register_translation", ("gaussian", {"sigma_px": 1.0})], accepted=True)
    assert uq.unavailable == "" and uq.shift_xy_px == (6, -4)
    assert 0.9 < uq.support["fraction"] < 1
    change = {m["metric"]: m["change"] for m in uq.metrics}
    assert change["ref_neighbour_rms_gl"] < 0 and change["cur_neighbour_rms_gl"] < 0
    assert {s["cluster_px"] for s in uq.sensitivity} == {8, 16, 32}


@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        ([], "no filter"),
        (["register_translation", "mask_artifacts"], "no filter"),
        ([("gaussian", {"sigma_px": 1.0}), ("rescale", {"factor": 2.0})], "resamples"),
    ],
)
def test_reason_is_recorded_if_images_cannot_be_compared(steps, reason, tmp_path):
    uq = _quantify(steps, accepted=False)
    assert reason in uq.unavailable and not uq.tiles
    assert uq.validation["bootstrap"]["objective"]["estimate"] == pytest.approx(0.5)
    assert "not accepted" in uq_markdown(uq) and reason in uq_markdown(uq)
    names = {p.name for p in save_uq(uq, tmp_path / "uq").iterdir()}
    assert names == {"uq.json", "report.md", "validation_cases.csv"}


def test_subpixel_shift_is_not_compared():
    out = Pipeline([("gaussian", {"sigma_px": 1.0})]).apply(pair_from_arrays(*_speckle()))
    for dx, ok in ((2.0, True), (2.5, False)):
        out.transform = PairTransform(IdentityTransform(), TranslationTransform(dx, 0.0))
        if ok:
            assert Endpoints.from_processed(out).shift_xy_px == (2, 0)
        else:
            with pytest.raises(NotComparable, match="fraction of a pixel"):
                Endpoints.from_processed(out)


def test_which_steps_count_as_filters():
    assert not changes_images(Pipeline(["register_translation", "mask_artifacts"]))
    assert changes_images(Pipeline(["mask_artifacts", ("median", {})]))


def test_files(tmp_path):
    uq = _quantify([("gaussian", {"sigma_px": 1.0})])
    out = save_uq(uq, tmp_path / "uq")
    assert {p.name for p in out.iterdir()} == {
        "uq.json",
        "report.md",
        "validation_cases.csv",
        "metrics.csv",
        "block_sensitivity.csv",
        "tiles.csv",
        "tile_maps.npz",
        "spatial_uq.png",
        "local_uq.png",
    }
    d = json.loads((out / "uq.json").read_text(), parse_constant=pytest.fail)  # no NaN
    assert d["settings"]["tile_px"] == 8 and len(d["metrics"]) == 8 and "tiles" not in d
    assert tile_maps(uq)["support_fraction"].shape == (20, 22)
    assert len((out / "tiles.csv").read_text().splitlines()) == 1 + 20 * 22


# ---- agent and saved runs --------------------------------------------------------------------

QUICK = {
    "estimator": {"name": "tvl1", "params": {}},
    "calibration": {"n_calibration": 1, "n_validation": 2, "crop_px": 112},
    "search": {"operators": ["gaussian"], "max_steps": 1, "top_k": 1},
    "budget": {"max_evaluations": 3, "refine_trials": 0},
    "decision": {"min_rel_gain": -1e9, "require_ci_below_one": False}
    | {"min_fraction_improved": 0.0, "max_case_degradation": 1e9},
    "force_pipeline": [{"name": "gaussian", "params": {"sigma_px": 1.0}}],
    "compute_proxies": False,
    "uq": {"tile_px": 16, "draws": 100},
}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    for name, img in zip(("ref", "cur"), _speckle(288, 320), strict=True):
        tifffile.imwrite(folder / f"{name}.tif", img)
    mask = np.ones((288, 320), np.uint8)
    mask[:30] = 0
    tifffile.imwrite(folder / "mask.tif", mask)
    return folder


def _agent_run(data, **changes):
    cfg = AgentConfig.from_dict({**QUICK, **changes})
    pair = prep.load_pair(data / "ref.tif", data / "cur.tif", mask=data / "mask.tif")
    return PreprocessingAgent(cfg).run(pair)


@pytest.fixture(scope="module")
def result(data):
    return _agent_run(data)


@pytest.fixture
def run(result, tmp_path):
    return result.save(tmp_path / "run", images=False)


def test_agent_result_does_not_depend_on_the_analysis(data, result, run, tmp_path):
    off = _agent_run(data, uq={"enabled": False})
    assert off.uq is None and result.uq is not None and result.uq.unavailable == ""
    assert off.final == result.final and off.decision == result.decision
    np.testing.assert_array_equal(off.processed.ref, result.processed.ref)
    np.testing.assert_array_equal(off.processed.cur, result.processed.cur)
    assert off.to_dict()["uq"] is None and "uq" not in off.provenance["timings_s"]
    assert (run / "uq" / "spatial_uq.png").is_file()
    assert "## 7. Uncertainty of the preprocessing" in (run / "report.md").read_text()
    assert json.loads((run / "result.json").read_text())["uq"]["metrics"]
    assert not (off.save(tmp_path / "off") / "uq").exists()


def _change(run, *keys, value):
    record = json.loads((run / "result.json").read_text())
    d = record
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value
    (run / "result.json").write_text(json.dumps(record))


def test_saved_run_is_rebuilt_without_search(data, result, run, monkeypatch):
    for cls, name in (
        (PreprocessingAgent, "run"),
        (StagedOptimizer, "run"),
        (TVL1Flow, "estimate"),
    ):
        monkeypatch.setattr(cls, name, lambda *a, **k: pytest.fail("search or DIC was started"))
    for folder in (run, run.parent):
        if folder == run.parent:  # layout of run_rfic.py
            run.rename(run.parent / "preprocessing")
        processed, record = load_run(folder, mask=data / "mask.tif")
        np.testing.assert_array_equal(processed.ref, result.processed.ref)
        np.testing.assert_array_equal(processed.cur, result.processed.cur)
        again = quantify(
            processed,
            record["validation"],
            ObjectiveConfig(),
            result.uq.settings,
            record["decision"]["accept"],
        )
        assert again.to_dict() == result.uq.to_dict()


def test_saved_run_must_match_its_record(data, result, run):
    mask = data / "mask.tif"
    with pytest.raises(ValueError, match="SHA-256"):
        load_run(run, data / "cur.tif", data / "ref.tif", mask)
    with pytest.raises(ValueError, match="region of interest"):
        load_run(run)
    with pytest.raises(FileNotFoundError, match="new location"):
        load_run(run, data / "moved.tif")
    with pytest.raises(FileNotFoundError, match=r"result\.json"):
        load_run(data)
    good = (run / "result.json").read_text()
    for keys, value, message in (
        (("processed", "steps", -1, "stats_out", "ref_mean"), 1.0, "ref_mean"),
        (("processed", "transform", "cur"), {"kind": "translation"}, "transform"),
        (("pair", "shape"), [10, 10], "cropped"),
        (("pair", "intensity", "nominal_max"), 1023.0, "intensity range"),
        (("pair", "ref", "path"), None, "arrays"),
        (("kind",), "other", "not a result"),
    ):
        _change(run, *keys, value=value)
        with pytest.raises(ValueError, match=message):
            load_run(run, mask=mask)
        (run / "result.json").write_text(good)
    tifffile.imwrite(run / "processed_cur.tif", result.processed.cur + 1)
    with pytest.raises(ValueError, match="processed_cur"):
        load_run(run, mask=mask)


def test_command_line(data, run, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "prep_uq", REPO_ROOT / "codes" / "scripts" / "prep_uq.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    files = [p for folder in (data, run) for p in folder.rglob("*") if p.is_file()]
    before = {p: sha256_file(p) for p in files}
    out = tmp_path / "analysis"
    args = ["--run", str(run), "--mask", str(data / "mask.tif"), "--tile-px", "16"]
    args += ["--draws", "100", "--out"]
    assert script.main([*args, str(out)]) == 0
    assert (out / "metrics.csv").is_file() and "pair ZNCC" in capsys.readouterr().out
    for bad in (out, data / "new", run / "new"):  # not empty, beside the images, in the run
        with pytest.raises(SystemExit):
            script.main([*args, str(bad)])
    after = [p for folder in (data, run) for p in folder.rglob("*") if p.is_file()]
    assert before == {p: sha256_file(p) for p in after}
