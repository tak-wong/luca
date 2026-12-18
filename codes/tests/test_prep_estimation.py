"""Tests for rficlib.prep: estimators (F), synthetic ground truth (G) and evaluation metrics."""

import numpy as np
import pytest

from rficlib.prep.data import pair_from_arrays
from rficlib.prep.estimators import GlobalTranslation, ILKFlow, SubsetDIC, TVL1Flow, make_estimator
from rficlib.prep.evaluation import (
    EvaluationGrid,
    MeasuredField,
    accumulate_increment,
    forward_backward_error,
    grid_strain,
    measure,
    proxy_metrics,
    truth_metrics,
)
from rficlib.prep.pipeline import Pipeline
from rficlib.prep.synthetic import RealPattern, derive_seed, make_dot_case
from rficlib.synthetic import fourier_shift, gaussian_dots


def _shifted_pair(dx, dy, shape=(128, 128), seed=0):
    ref = gaussian_dots(shape, 1.2, density=0.4, seed=seed) * 0.7 + 30
    return pair_from_arrays(ref.astype(np.float32), fourier_shift(ref, dx, dy).astype(np.float32))


def _measure(pair, est, step=16, margin=24):
    grid = EvaluationGrid.regular(pair.shape, step, margin)
    proc = Pipeline().apply(pair)
    return proc, measure(proc, est, grid)


def test_subset_dic_recovers_subpixel_translation():
    _, m = _measure(_shifted_pair(0.37, -0.81), SubsetDIC(subset_px=21, search_px=3))
    assert m.valid.all()
    assert abs(m.u.mean() - 0.37) < 0.01 and abs(m.v.mean() + 0.81) < 0.01
    assert m.u.std() < 0.01 and m.v.std() < 0.01


def test_scaled_windows_and_capture_range():
    est = SubsetDIC(subset_px=31, search_px=6)
    sub, search = est.scaled_windows(2.0)
    assert sub % 2 == 1 and 15 <= sub <= 17 and search == 3
    assert est.capture_range_px == 6.0
    assert np.isinf(GlobalTranslation().capture_range_px)
    with pytest.raises(ValueError):
        SubsetDIC(subset_px=20)


@pytest.mark.parametrize("est", [TVL1Flow(), ILKFlow(), GlobalTranslation()])
def test_other_backends_find_a_small_shift(est):
    _, m = _measure(_shifted_pair(0.5, -0.3), est, margin=32)
    ok = m.valid & np.isfinite(m.u)
    assert ok.mean() > 0.9
    assert abs(np.median(m.u[ok]) - 0.5) < 0.1 and abs(np.median(m.v[ok]) + 0.3) < 0.1


def test_make_estimator_unknown_name():
    with pytest.raises(KeyError):
        make_estimator("nope")


def test_dot_cases_are_deterministic_and_splits_differ():
    a = make_dot_case("a", "calibration", 0, shape=(96, 96), supersample=1)
    b = make_dot_case("a", "calibration", 0, shape=(96, 96), supersample=1)
    c = make_dot_case("a", "validation", 0, shape=(96, 96), supersample=1)
    np.testing.assert_array_equal(a.ref, b.ref)
    np.testing.assert_array_equal(a.cur, b.cur)
    assert not np.array_equal(a.ref, c.ref)
    assert derive_seed(0, "calibration", 0, 0) != derive_seed(0, "validation", 0, 0)


def test_crack_case_excludes_the_discontinuity_from_the_mask():
    c = make_dot_case("c", "test", 0, shape=(128, 128), family="crack", supersample=1)
    assert not c.truth.physical.continuous
    x, y = np.meshgrid(np.arange(128.0), np.arange(128.0))
    near = c.truth.near_discontinuity(x, y, 3.0)
    assert near.any() and not (c.mask & near).any()


def test_real_pattern_offset_selects_the_window():
    img = np.random.default_rng(0).random((40, 50))
    pat = RealPattern(img, presmooth_sigma_px=0.0, offset_xy=(5, 7))
    yy, xx = np.mgrid[0:10, 0:12].astype(float)
    np.testing.assert_allclose(pat.render(xx, yy), img[7:17, 5:17], atol=1e-6)


def test_synthetic_truth_matches_subset_dic_on_a_translation():
    c = make_dot_case(
        "t", "test", 1, shape=(160, 160), noise_sigma=0.0, family="smooth", supersample=2
    )
    grid = EvaluationGrid.regular(c.ref.shape, 16, 32)
    m = measure(Pipeline().apply(c.as_pair()), SubsetDIC(25, 6), grid)
    met = truth_metrics(m, c.truth, c.mask)
    assert met["kind"] == "synthetic_ground_truth"
    assert met["rmse_px"] < 0.03 and met["valid_fraction"] > 0.95


def test_truth_metrics_are_zero_for_the_exact_field():
    c = make_dot_case("e", "test", 0, shape=(128, 128), supersample=1)
    grid = EvaluationGrid.regular(c.ref.shape, 8, 16)
    x, y = grid.mesh()
    ut, vt = c.truth.image_motion(x, y)
    mf = MeasuredField(grid, ut, vt, np.ones(grid.shape, bool), np.ones(grid.shape))
    met = truth_metrics(mf, c.truth, c.mask)
    assert met["rmse_px"] < 1e-12 and met["valid_fraction"] == 1.0
    assert met["strain_rmse"] < 1e-12
    assert abs(met["sine_recovery"] - 1.0) < 1e-3


def test_grid_strain_recovers_affine_strain():
    grid = EvaluationGrid.regular((200, 200), 10, 20)
    x, y = grid.mesh()
    exx, eyy, exy = grid_strain(1e-3 * x + 2e-4 * y, 3e-4 * x - 5e-4 * y, grid.spacing_px, 5)
    np.testing.assert_allclose(np.nanmedian(exx), 1e-3, rtol=1e-6)
    np.testing.assert_allclose(np.nanmedian(eyy), -5e-4, rtol=1e-6)
    np.testing.assert_allclose(np.nanmedian(exy), 2.5e-4, rtol=1e-6)


def test_accumulate_increment_composes_translations():
    grid = EvaluationGrid.regular((200, 200), 10, 20)
    shp = grid.shape
    u, v = accumulate_increment(
        grid, np.full(shp, 1.0), np.zeros(shp), np.full(shp, 0.5), np.full(shp, 2.0)
    )
    np.testing.assert_allclose(u[2:-2, 2:-2], 1.5)
    np.testing.assert_allclose(v[2:-2, 2:-2], 2.0)


def test_proxies_are_labelled_and_consistent():
    pair = _shifted_pair(0.3, 0.2)
    est = SubsetDIC(21, 3)
    proc, m = _measure(pair, est)
    fb = forward_backward_error(proc, est, m)
    pm = proxy_metrics(pair, m, fb_error=fb)
    assert pm["kind"] == "experimental_proxy" and "not a displacement accuracy" in pm["note"]
    assert pm["fb_error_median_px"] < 0.02 and pm["zncc_original_median"] > 0.95


def test_forward_backward_error_skips_invalid_forward_points():
    pair = _shifted_pair(0.3, 0.2)
    est = SubsetDIC(21, 3)
    proc, m = _measure(pair, est)
    m.valid[0, :] = False  # e.g. rejected by the estimator's ZNCC threshold
    fb = forward_backward_error(proc, est, m)
    assert np.isnan(fb[0]).all() and np.isfinite(fb[1:]).all()
