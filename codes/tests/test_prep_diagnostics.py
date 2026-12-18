"""Tests for rficlib.prep: texture-robust noise diagnostics, directional noise, per-image
normalisation, two-pass screening and the synthetic benchmark."""

import math

import numpy as np
import pytest

from rficlib.prep.agent import PreprocessingAgent, impulse_fraction, noise_model_for
from rficlib.prep.benchmark import REFERENCE_STRATEGIES, run_scenario, summary_markdown
from rficlib.prep.config import AgentConfig
from rficlib.prep.data import pair_from_arrays
from rficlib.prep.estimators import SubsetDIC
from rficlib.prep.ops import OpSpec
from rficlib.prep.optimize import Budget, SearchSpace, StagedOptimizer
from rficlib.prep.pipeline import Pipeline
from rficlib.prep.quality import noise_anisotropy, noise_sigma
from rficlib.prep.synthetic import Degradation, make_dot_case


@pytest.fixture(scope="module")
def clean():
    """Noise-free analytic dot image (3.5 px dots), 8-bit quantised."""
    return make_dot_case("c", "test", 0, shape=(256, 256), noise_sigma=0.0, supersample=1).ref


def _noisy(clean, sigma, corr_xy=(0.0, 0.0), seed=0):
    deg = Degradation(noise_sigma=sigma, noise_corr_xy_px=corr_xy, bit_depth=8)
    return deg.apply(clean, np.random.default_rng(seed))


def test_directional_noise_keeps_its_sigma_and_direction():
    zero = np.full((256, 256), 100.0)
    rng = np.random.default_rng(1)
    rows = Degradation(noise_sigma=5.0, noise_corr_xy_px=(1.0, 0.0), bit_depth=0).apply(zero, rng)
    cols = Degradation(noise_sigma=5.0, noise_corr_xy_px=(0.0, 1.0), bit_depth=0).apply(zero, rng)
    assert rows.std() == pytest.approx(5.0, rel=0.02) and cols.std() == pytest.approx(5.0, rel=0.02)
    assert noise_anisotropy(rows) > 1.5 > 1 / 1.5 > noise_anisotropy(cols)


def test_noise_anisotropy_separates_correlated_noise_from_texture(clean):
    for sigma in (2.0, 8.0):  # white noise on isotropic texture: about 1 at any noise level
        assert noise_anisotropy(_noisy(clean, sigma)) == pytest.approx(1.0, abs=0.05)
    scan = _noisy(clean, 10.0, corr_xy=(0.8, 0.0))
    a1, a2 = noise_anisotropy(scan, 1), noise_anisotropy(scan, 2)
    assert a1 > 1.15  # smoother within rows at the pixel scale
    assert abs(math.log(a2)) < 0.5 * abs(math.log(a1))  # ... and high-frequency (noise-like)
    with pytest.raises(ValueError):
        noise_anisotropy(scan, 0)


def test_impulse_fraction_ignores_sharp_dots_but_finds_hot_pixels(clean):
    low = _noisy(clean, 2.0)  # sharp 3.5 px dots, little noise: dot centres are no impulses
    assert impulse_fraction(low, noise_sigma(low)) < 1e-4
    scan = _noisy(clean, 10.0, corr_xy=(0.8, 0.0))  # correlated noise is no impulse noise
    assert impulse_fraction(scan, noise_sigma(scan)) < 1e-4
    hot = low.copy()
    idx = np.random.default_rng(2).choice(hot.size, 60, replace=False)  # 0.09 %
    hot.flat[idx] = 255.0
    assert impulse_fraction(hot, noise_sigma(hot)) > 5e-4


def test_normalize_per_image_removes_gain_and_offset(clean):
    ref = clean.astype(np.float32)
    pair = pair_from_arrays(ref, (1.25 * ref + 15.0).astype(np.float32))
    per = Pipeline([OpSpec.create("normalize", mode="per_image")]).apply(pair)
    shared = Pipeline([OpSpec.create("normalize", mode="shared")]).apply(pair)
    span = float(per.ref.max() - per.ref.min())
    assert np.abs(per.cur - per.ref).max() < 0.02 * span  # brightness change removed
    assert np.abs(shared.cur - shared.ref).mean() > 0.05 * span  # relative intensities kept
    resolved = per.records[0].resolved
    assert resolved["gain_cur"] == pytest.approx(resolved["gain"] / 1.25, rel=0.01)


class _StubEvaluator:
    """Deterministic per-case metrics from an error ratio per pipeline (no images)."""

    def __init__(self, ratio):
        self.ratio, self.n_evaluations, self._cache = ratio, 0, {}

    def is_cached(self, pipeline):
        return pipeline.key() in self._cache

    def evaluate(self, pipeline):
        key = pipeline.key()
        if key not in self._cache:
            self.n_evaluations += 1
            r = self.ratio(pipeline)
            m = {
                "rmse_px": 0.1 * r,
                "strain_rmse": 1e-3 * r,
                "valid_fraction": 1.0,
                "preprocess_s": 0.0,
                "estimate_s": 0.1,
                "megapixels": 0.01,
                "sine_recovery": 0.95,
            }
            self._cache[key] = [dict(m, case_id=f"c{i}") for i in range(2)]
        return self._cache[key]


_RATIOS = {
    ("gaussian", 0.5): 0.99,
    ("gaussian", 0.8): 1.03,
    ("gaussian", 1.2): 1.10,
    ("gaussian", 1.8): 1.25,
    ("bilateral", 1.0): 1.50,
    ("bilateral", 1.5): 1.40,
    ("hist_match", None): 0.50,
}


def _ratio(pipeline):
    if not pipeline.steps:
        return 1.0
    s = pipeline.steps[-1]
    value = next(iter(s.kwargs.values()), None) if s.kwargs else None
    if s.name == "bilateral":
        value = s.kwargs["sigma_spatial_px"]
    return _RATIOS.get((s.name, value), 1.0)


def _space():
    return SearchSpace(
        {
            "gaussian": [{"sigma_px": v} for v in (0.5, 0.8, 1.2, 1.8)],
            "nl_means": [{"h_rel": v} for v in (0.6, 0.9, 1.2)],
            "bilateral": [
                {"sigma_spatial_px": 1.0, "sigma_color_rel": 2.0},
                {"sigma_spatial_px": 1.5, "sigma_color_rel": 3.0},
            ],
            "tv": [{"weight_rel": v} for v in (0.5, 1.0, 2.0)],
            "hist_match": [{}],  # the useful candidate comes last
        },
        refine={},
        max_steps=1,
    )


def test_two_pass_screening_reaches_every_candidate_on_a_small_budget():
    opt = StagedOptimizer(
        _StubEvaluator(_ratio), _space(), budget=Budget(max_evaluations=6, refine_trials=0)
    )
    res = opt.run()
    screened = {t.pipeline.steps[-1].name for t in res.trials if t.stage == "screening"}
    assert screened == {"gaussian", "nl_means", "bilateral", "tv", "hist_match"}
    assert res.selected.pipeline.steps[-1].name == "hist_match"


def test_screening_stops_a_grid_once_harm_grows():
    opt = StagedOptimizer(
        _StubEvaluator(_ratio), _space(), budget=Budget(max_evaluations=50, refine_trials=0)
    )
    res = opt.run()
    tried = {
        (t.pipeline.steps[-1].name, tuple(t.pipeline.steps[-1].kwargs.values()))
        for t in res.trials
        if t.stage == "screening"
    }
    assert ("gaussian", (0.8,)) in tried and ("gaussian", (1.2,)) not in tried
    assert sum(name == "bilateral" for name, _ in tried) == 1  # mildest already 50 % worse
    assert sum(name == "nl_means" for name, _ in tried) == 3  # neutral grids are completed
    assert res.rejected["bilateral"].startswith("no gain")


def test_noise_model_reproduces_the_measured_anisotropy(clean):
    real_like = _noisy(clean, 8.0, corr_xy=(0.8, 0.0), seed=3)
    hints = {"noise_corr_axis": "x", "noise_anisotropy": noise_anisotropy(real_like)}
    model = noise_model_for(clean, noise_sigma(real_like), hints, bit_depth=8, seed=4)
    assert model["anisotropy_achieved"] == pytest.approx(hints["noise_anisotropy"], rel=0.05)
    assert 0.45 <= model["corr_xy_px"][0] <= 1.25 and model["corr_xy_px"][1] == 0.0
    assert model["immerkaer_bias"] < 0.9  # the estimator misses part of correlated noise
    white = noise_model_for(clean, 5.0, {}, bit_depth=8)
    assert white["kind"] == "white" and white["immerkaer_bias"] == 1.0
    case = _noisy(clean, 5.0 * white["sigma_scale"], seed=5)  # leakage of the clean render
    assert noise_sigma(case) == pytest.approx(5.0, rel=0.05)  # is subtracted in quadrature


@pytest.mark.parametrize("corr, flagged", [((0.0, 0.0), False), ((0.8, 0.0), True)])
def test_diagnosis_flags_correlated_noise_only_when_present(corr, flagged):
    case = make_dot_case(
        "d", "demo", 0, shape=(256, 256), noise_sigma=10.0, noise_corr_xy_px=corr, supersample=1
    )
    pair = case.as_pair()
    agent = PreprocessingAgent(AgentConfig(), SubsetDIC(subset_px=21, search_px=6))
    diag = agent.diagnose(pair, agent.inspect(pair))
    codes = {f.code for f in diag.findings}
    assert ("noise_correlated" in codes) is flagged
    assert ("lowpass" in diag.candidates) is flagged
    assert diag.hints.get("noise_corr_axis") == ("x" if flagged else None)
    assert "impulse_noise" not in codes


def test_benchmark_scenario_is_scored_on_held_out_cases():
    cfg = AgentConfig(budget=Budget(max_evaluations=4, refine_trials=0))
    r = run_scenario("high_noise", SubsetDIC(subset_px=21, search_px=4), cfg, (96, 96), 1, 1, 2)
    assert r["kind"] == "synthetic_ground_truth" and r["n_cases"]["test"] == 2
    assert set(r["references"]) == set(REFERENCE_STRATEGIES)
    assert r["references"]["identity"]["objective"] == pytest.approx(1.0)
    md = summary_markdown([r], [{"scenario": "x", "estimator": "y", "error": "boom"}])
    assert "high_noise" in md and "Failed runs" in md


def test_combination_partners_are_diverse():
    from rficlib.prep.optimize import _diverse_top

    survivors = ["lowpass", "gaussian", "tv", "rescale", "nl_means"]  # best first
    assert _diverse_top(survivors, 3) == ["lowpass", "gaussian", "rescale"]
    assert _diverse_top(["gaussian", "tv"], 3) == ["gaussian", "tv"]


@pytest.mark.parametrize("name", ["tvl1", "ilk"])
def test_flow_backends_reach_their_documented_capture_range(name):
    from rficlib.prep.estimators import make_estimator
    from rficlib.prep.evaluation import EvaluationGrid, measure

    est = make_estimator(name)
    shift = 0.7 * est.capture_range_px  # the agent registers beyond this
    case = make_dot_case(
        "c", "test", 0, shape=(320, 320), noise_sigma=4.0, drift_px=(shift, -0.4), supersample=1
    )
    pair = case.as_pair()
    grid = EvaluationGrid.regular(pair.shape, 32, 48)
    m = measure(Pipeline().apply(pair), est, grid)
    x, y = grid.mesh()
    ut, vt = case.truth.image_motion(x, y)
    err = np.hypot(m.u - ut, m.v - vt)
    assert np.mean(err[m.valid] < 0.5) > 0.95 and m.valid.mean() > 0.9


def test_log_ticks_keep_one_and_a_tick_below_one():
    import math

    from rficlib.prep.report import log_ticks

    ticks = log_ticks(0.88, 3.3)
    assert 1.0 in ticks and min(ticks) < 1.0 and all(0.88 <= t <= 3.3 for t in ticks)
    gaps = np.diff(np.log(ticks))
    assert (gaps > 0).all() and len(ticks) <= 9
    assert log_ticks(1.2, 2.5) and 1.0 not in log_ticks(1.2, 2.5)  # 1 only if inside
    assert math.isclose(log_ticks(0.74, 1.05)[0], 0.8)


def test_textureless_rule_masks_blank_regions_but_not_a_uniformly_noisy_image(clean):
    agent = PreprocessingAgent(AgentConfig())
    rng = np.random.default_rng(3)

    def codes_and_roi(ref, cur):
        pair = pair_from_arrays(ref, cur)
        d = agent.diagnose(pair, agent.inspect(pair))
        tl = [f for f in d.findings if f.code == "textureless"]
        roi = [dict(s.params) for s in d.roi_steps]
        return tl, roi

    # a blank square (22 % of the image) in a speckle pattern: separate textureless region
    blank = clean.copy()
    blank[60:180, 60:180] = float(clean.mean())
    noise = lambda: rng.normal(0.0, 3.0, clean.shape)  # noqa: E731
    tl, roi = codes_and_roi(blank + noise(), blank + noise())
    assert tl and tl[0].severity == "action" and tl[0].evidence["masked"]
    assert roi and roi[0]["textureless_rel"] > 0
    assert tl[0].evidence["excluded_fraction_if_masked"] <= 0.25

    # texture everywhere, but as strong as the noise: masking would empty the ROI
    tex = (clean - clean.mean()) / clean.std() * 20.0 + 128.0
    noise = lambda: rng.normal(0.0, 20.0, clean.shape)  # noqa: E731
    tl, roi = codes_and_roi(tex + noise(), tex + noise())
    assert tl and tl[0].severity == "warning" and not tl[0].evidence["masked"]
    assert tl[0].evidence["excluded_fraction_if_masked"] > 0.25
    assert all(r.get("textureless_rel", 0.0) == 0.0 for r in roi)


def test_suite_realism_survives_missing_proxies_and_flags_low_validity():
    from types import SimpleNamespace

    from rficlib.prep.agent import RealEvaluation
    from rficlib.prep.config import CalibrationConfig

    agent = PreprocessingAgent(AgentConfig(calibration=CalibrationConfig(grid_step_px=16)))
    # the estimator found almost no valid point on the real pair: medians are None (NaN)
    proxies = {
        "baseline": {
            "valid_fraction": 0.02,
            "fb_error_median_px": None,
            "fb_error_p95_px": None,
            "zncc_original_median": None,
        }
    }
    real = RealEvaluation({}, {}, proxies, {})
    cases = [
        make_dot_case("r", "calibration", i, shape=(128, 128), noise_sigma=4.0, supersample=1)
        for i in range(2)
    ]
    rl = agent.suite_realism(SimpleNamespace(calibration=cases), real, Pipeline())
    assert rl["available"] and not rl["consistent"]
    assert rl["suite"]["valid_fraction"] > 0.9 and rl["valid_fraction_ratio"] < 0.5
    assert math.isnan(rl["fb_median_ratio"])
    # nothing computable at all: reported as not assessable, not as a failure of the code
    rl = agent.suite_realism(SimpleNamespace(calibration=[]), real, Pipeline())
    assert not rl["available"] and not rl["consistent"]
