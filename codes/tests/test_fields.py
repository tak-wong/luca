"""Tests for displacement-field analysis."""

import numpy as np
import pytest

from rficlib.fields import fit_affine, local_zncc, strain_small, warp_back
from rficlib.synthetic import fourier_shift, gaussian_dots


def _affine_field(shape, t, g):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    cx, cy = (shape[1] - 1) / 2, (shape[0] - 1) / 2
    u = t[0] + g[0][0] * (xx - cx) + g[0][1] * (yy - cy)
    v = t[1] + g[1][0] * (xx - cx) + g[1][1] * (yy - cy)
    return u, v


def test_fit_affine_recovers_parameters() -> None:
    g = [[0.002, -0.001], [0.003, -0.004]]
    u, v = _affine_field((60, 80), (1.5, -0.7), g)
    fit = fit_affine(u, v)
    assert fit.translation_px == pytest.approx((1.5, -0.7))
    np.testing.assert_allclose(fit.gradient, g, atol=1e-12)
    assert fit.rotation_rad == pytest.approx(0.002)
    assert fit.strain == pytest.approx((0.002, -0.004, 0.001))
    np.testing.assert_allclose(fit.evaluate(u.shape), np.stack([u, v]), atol=1e-12)
    rigid = fit.evaluate(u.shape, rigid_only=True)
    assert fit_affine(*rigid).strain == pytest.approx((0, 0, 0), abs=1e-12)


def test_fit_affine_ignores_masked_and_nan() -> None:
    u, v = _affine_field((40, 40), (0.5, 0.25), [[0.01, 0], [0, 0.02]])
    u[:5] = 100.0
    v[-1, -1] = np.nan
    mask = np.ones(u.shape, dtype=bool)
    mask[:5] = False
    assert fit_affine(u, v, mask).strain == pytest.approx((0.01, 0.02, 0.0))


def test_strain_of_linear_field_is_exact() -> None:
    u, v = _affine_field((50, 70), (0.3, 0.1), [[0.005, 0.002], [0.004, -0.003]])
    exx, eyy, exy = strain_small(u, v, window_px=11)
    interior = (slice(5, -5), slice(5, -5))
    np.testing.assert_allclose(exx[interior], 0.005, atol=1e-12)
    np.testing.assert_allclose(eyy[interior], -0.003, atol=1e-12)
    np.testing.assert_allclose(exy[interior], 0.003, atol=1e-12)
    assert np.isnan(exx[:5]).all() and np.isnan(exx[:, -5:]).all()
    assert not np.isnan(exx[interior]).any()


def test_strain_window_must_be_odd() -> None:
    with pytest.raises(ValueError):
        strain_small(np.zeros((9, 9)), np.zeros((9, 9)), window_px=4)


def test_warp_back_integer_shift_matches_roll() -> None:
    img = gaussian_dots((64, 64), 1.5, density=0.3, seed=2)
    tar = np.roll(img, shift=(2, 3), axis=(0, 1))  # tar(x) = img(x - (3, 2))
    u = np.full(img.shape, 3.0)
    v = np.full(img.shape, 2.0)
    back = warp_back(tar, u, v)
    np.testing.assert_allclose(back[2:-4, 3:-5], img[2:-4, 3:-5], atol=1e-9)
    assert np.isnan(back[-1, -1])


def test_fourier_shift_integer_matches_roll() -> None:
    img = np.random.default_rng(3).normal(size=(32, 48))
    np.testing.assert_allclose(fourier_shift(img, 3, -2), np.roll(img, (-2, 3), (0, 1)), atol=1e-9)


def test_local_zncc_bounds() -> None:
    a = gaussian_dots((40, 40), 1.5, density=0.3, seed=4)
    z_same = local_zncc(a, 2 * a + 5, window_px=7)
    z_inv = local_zncc(a, -a, window_px=7)
    interior = (slice(3, -3), slice(3, -3))
    np.testing.assert_allclose(z_same[interior], 1.0, atol=1e-9)
    np.testing.assert_allclose(z_inv[interior], -1.0, atol=1e-9)
    assert np.isnan(z_same[:3]).all()
