"""Tests for rficlib.prep: optimisation (E), agent (D), configuration and reports (I)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rficlib import prep
from rficlib.prep.agent import CalibratedPipeline, PreprocessingAgent
from rficlib.prep.config import AgentConfig, CalibrationConfig, SearchConfig
from rficlib.prep.data import load_sequence, pair_from_arrays
from rficlib.prep.estimators import SubsetDIC, TVL1Flow
from rficlib.prep.ops import OpSpec
from rficlib.prep.optimize import (
    Budget,
    ObjectiveConfig,
    PipelineEvaluator,
    SearchSpace,
    StagedOptimizer,
    _allowed_orders,
    decide,
    pareto_front,
    score,
    validate_on_holdout,
)
from rficlib.prep.pipeline import Pipeline
from rficlib.prep.report import _check_output_dir
from rficlib.prep.synthetic import make_dot_case


@pytest.fixture(scope="module")
def tiny_cases():
    return [
        make_dot_case(f"c{i}", "calibration", i, shape=(112, 112), noise_sigma=12.0, supersample=1)
        for i in range(2)
    ]


def _metrics(**kw):
    base = {
        "rmse_px": 0.1,
        "strain_rmse": 1e-3,
        "valid_fraction": 1.0,
        "preprocess_s": 0.0,
        "estimate_s": 0.1,
        "megapixels": 0.01,
        "sine_recovery": 0.95,
    }
    return {**base, **kw}


def test_score_identity_and_constraints():
    base = [_metrics(), _metrics()]
    s = score(base, base, ObjectiveConfig())
    assert s["objective"] == pytest.approx(1.0) and s["feasible"]
    lost = score([_metrics(rmse_px=0.05, valid_fraction=0.9)] * 2, base, ObjectiveConfig())
    assert lost["objective"] < 1 and not lost["feasible"]  # better error but fewer valid points
    flat = score([_metrics(rmse_px=0.05, sine_recovery=0.8)] * 2, base, ObjectiveConfig())
    assert not flat["feasible"]  # smoothing that flattens real deformation is rejected
    broken = score([_metrics(rmse_px=np.inf)] * 2, base, ObjectiveConfig())
    assert np.isinf(broken["objective"]) and not broken["feasible"]


def test_allowed_orders():
    g, low, r, u, n = (
        OpSpec.create(x) for x in ("gaussian", "lowpass", "rescale", "unsharp", "nl_means")
    )
    assert len(_allowed_orders([g, low])) == 1  # commuting linear filters
    assert len(_allowed_orders([g, r])) == 2  # denoise before or after rescaling
    assert all(o[-1].name == "unsharp" for o in _allowed_orders([n, u]))  # sharpening last


def test_staged_optimizer_is_deterministic(tiny_cases):
    est = SubsetDIC(subset_px=21, search_px=4)
    space = SearchSpace(
        {"gaussian": [{"sigma_px": 0.6}, {"sigma_px": 2.5}]},
        refine={"gaussian": {"sigma_px": (0.3, 3.0, True)}},
        max_steps=1,
        min_screen_gain=0.0,
    )

    def run(use_optuna):
        ev = PipelineEvaluator(tiny_cases, est, grid_step_px=16, margin_px=20)
        return StagedOptimizer(
            ev,
            space,
            budget=Budget(max_evaluations=6, refine_trials=2),
            use_optuna=use_optuna,
            seed=1,
        ).run()

    for use_optuna in (False, True):
        r1, r2 = run(use_optuna), run(use_optuna)
        assert r1.trials[0].stage == "baseline" and r1.trials[0].pipeline.is_identity
        assert [t.pipeline.key() for t in r1.trials] == [t.pipeline.key() for t in r2.trials]
        assert [t.objective for t in r1.trials] == [t.objective for t in r2.trials]
        assert r1.selected.feasible
        assert set(pareto_front(r1.trials)) <= {t.trial_id for t in r1.trials}
        json.dumps(r1.to_dict())


def test_holdout_validation_and_decision(tiny_cases):
    ev = PipelineEvaluator(tiny_cases, SubsetDIC(21, 4), 16, 20)
    v = validate_on_holdout(ev, Pipeline([OpSpec.create("gaussian", sigma_px=0.8)]))
    assert v["kind"] == "synthetic_ground_truth" and len(v["case_ratios"]) == 2
    assert 0 <= v["sign_test_p"] <= 1
    good = {
        "candidate": {"steps": [1]},
        "baseline": {"steps": []},
        "score": {"objective": 0.9, "feasible": True, "violations": []},
        "case_ratios": [0.9, 0.92, 0.88, 0.91],
        "fraction_improved": 1.0,
        "disp_ratio_ci95": [0.88, 0.92],
    }
    assert decide(good)["accept"]
    mixed = dict(
        good,
        case_ratios=[0.7, 0.75, 1.3, 0.8],
        fraction_improved=0.75,
        disp_ratio_ci95=[0.75, 1.05],
    )
    assert not decide(mixed)["accept"]  # one case 30 % worse, interval reaches 1
    assert not decide(dict(good, candidate={"steps": []}))["accept"]  # identity is never "accepted"


@pytest.fixture(scope="module")
def agent_run():
    case = make_dot_case(
        "demo", "demo", 0, shape=(320, 320), noise_sigma=10.0, supersample=1, drift_px=(9.0, -6.0)
    )
    ref = case.ref.copy()
    ref[100:120, 100:120] = 255.0  # saturated spot (0.4 % of the image)
    pair = pair_from_arrays(ref, case.cur, intensity=case.intensity)
    cfg = AgentConfig(
        calibration=CalibrationConfig(n_calibration=2, n_validation=2, crop_px=96, grid_step_px=16),
        search=SearchConfig(max_steps=1, top_k=1),
        budget=Budget(max_evaluations=5, refine_trials=0),
        proxy_max_side_px=192,
    )
    agent = PreprocessingAgent(cfg)
    return case, pair, agent, agent.run(pair)


class _ShortRangeFlow(TVL1Flow):
    """TV-L1 with a deliberately short capture range (exercises the registration rule)."""

    @property
    def capture_range_px(self) -> float:
        return 8.0


def test_agent_diagnosis_rules(agent_run):
    _, pair, agent, res = agent_run
    codes = {f.code for f in res.diagnosis.findings}
    # subset DIC starts from its own global shift estimate: no registration step is needed
    assert "translation" in codes and not res.diagnosis.prefix
    # TV-L1 starts from zero, but its measured capture range (20 px) covers the 11 px shift
    assert not PreprocessingAgent(agent.config, TVL1Flow()).diagnose(pair, res.quality).prefix
    # a backend that starts from zero with a short capture range gets an integer registration
    short = PreprocessingAgent(agent.config, _ShortRangeFlow()).diagnose(pair, res.quality)
    assert "large_translation" in {f.code for f in short.findings}
    assert short.prefix[0].name == "register_translation"
    assert "saturation" in codes and res.diagnosis.roi_steps[0].name == "mask_artifacts"
    assert "noise" in codes
    assert not {"normalize", "hist_match"} & set(
        res.diagnosis.candidates
    )  # ZNSSD is intensity invariant


def test_agent_keeps_translation_and_labels_evidence(agent_run):
    case, pair, agent, res = agent_run
    field = prep.evaluate(prep.apply(pair, res), estimator=agent.estimator, grid_step_px=32)
    x, y = field.grid.mesh()
    ut, vt = case.truth.image_motion(x, y)
    ok = field.valid
    assert ok.mean() > 0.8
    assert np.sqrt(np.mean((field.u - ut)[ok] ** 2 + (field.v - vt)[ok] ** 2)) < 0.1
    d = res.to_dict()
    json.dumps(d)
    assert d["validation"]["kind"] == "synthetic_ground_truth"
    assert d["real_evaluation"]["kind"] == "experimental_proxy"
    tr, vl = (
        res.suite.info["positions_xy"]["calibration"],
        res.suite.info["positions_xy"]["validation"],
    )
    assert not {tuple(p) for p in tr} & {tuple(p) for p in vl}  # disjoint crops
    realism = res.suite.info["realism"]  # synthetic cases vs real pair, proxies only
    assert realism["kind"] == "experimental_proxy" and realism["suite"]["n_cases"] == 2
    assert np.isfinite(realism["fb_median_ratio"]) and np.isfinite(realism["zncc_gap_ratio"])
    md = res.explain()
    assert "## Outcome" in md and "not an accuracy" in md and "Realism check" in md
    # a failed realism check is stated next to the decision, not only among the warnings
    was = realism["consistent"]
    try:
        realism["consistent"] = True
        assert "the realism check failed" not in res.explain().split("## 1.")[0]
        realism["consistent"] = False
        assert "**Caveat:** the realism check failed" in res.explain().split("## 1.")[0]
    finally:
        realism["consistent"] = was


def test_agent_export_and_reuse(agent_run, tmp_path):
    _, pair, _, res = agent_run
    out = res.save(tmp_path / "run")
    for name in (
        "result.json",
        "report.md",
        "pipeline.yaml",
        "calibrated.json",
        "processed_ref.tif",
        "transform.json",
        "optimization.png",
    ):
        assert (out / name).exists(), name
    with pytest.raises(FileExistsError):
        res.save(out)
    cal = CalibratedPipeline.load(out / "calibrated.json")
    np.testing.assert_array_equal(cal.apply(pair).cur, res.calibrated.apply(pair).cur)
    np.testing.assert_array_equal(
        prep.apply(pair, out / "calibrated.json").cur, res.calibrated.apply(pair).cur
    )


def test_results_are_never_written_next_to_the_originals(tmp_path):
    src = tmp_path / "data"
    src.mkdir()
    fake = SimpleNamespace(
        pair={"ref": {"path": str(src / "ref.tif")}, "cur": {"path": str(src / "cur.tif")}}
    )
    for target in (src, src / "out"):
        with pytest.raises(ValueError):
            _check_output_dir(target, fake)


def test_sequence_reuses_calibration_until_conditions_change(agent_run):
    case, _, agent, _ = agent_run
    rng = np.random.default_rng(5)
    noisy = np.clip(case.cur + 25 * rng.standard_normal(case.cur.shape), 0, 255).round()
    seq = load_sequence([case.ref, case.cur, case.cur.copy(), noisy.astype(np.float32)])
    out = agent.process_sequence(seq, mode="reference", calibrate_index=1)
    assert [f["recalibrated"] for f in out.frames] == [False, False, True]
    assert out.n_recalibrations == 1
    json.dumps(out.to_dict())


def test_config_round_trip(tmp_path):
    cfg = AgentConfig(seed=3)
    cfg.search.operators = ["gaussian"]
    f = tmp_path / "c.yaml"
    cfg.save(f)
    assert AgentConfig.load(f) == cfg
    with pytest.raises(ValueError):
        AgentConfig.from_dict({"nonsense": 1})
    with pytest.raises(ValueError):
        AgentConfig.from_dict({"search": {"bogus": 1}})
