"""Tests for the known-field test pairs used to choose ensemble members."""

import numpy as np
import pytest

from rficlib.fields import warp_back
from rficlib.member_selection import KnownField, deform, field_errors, noise_sigma
from rficlib.synthetic import gaussian_dots


def test_known_field_components() -> None:
    field = KnownField((2.0, -1.0), 0.01, (0.02, -0.03), 0.5, 100.0, center_px=(10.0, 20.0))
    u, v = field(np.array([10.0]), np.array([20.0]))
    assert u[0] == pytest.approx(2.0)
    assert v[0] == pytest.approx(-1.0 + 0.5 * np.sin(2 * np.pi * 10 / 100))
    h = 1e-3  # gradients by finite differences (sine has zero slope at x = 25)
    du_dx = (
        field(np.array([25 + h]), np.array([20.0]))[0]
        - field(np.array([25.0]), np.array([20.0]))[0]
    ) / h
    du_dy = (
        field(np.array([25.0]), np.array([20 + h]))[0]
        - field(np.array([25.0]), np.array([20.0]))[0]
    ) / h
    dv_dy = (
        field(np.array([25.0]), np.array([20 + h]))[1]
        - field(np.array([25.0]), np.array([20.0]))[1]
    ) / h
    assert du_dx[0] == pytest.approx(0.02, abs=1e-6)
    assert du_dy[0] == pytest.approx(-0.01, abs=1e-6)
    assert dv_dy[0] == pytest.approx(-0.03, abs=1e-6)


def test_deform_integer_shift_is_exact() -> None:
    source = gaussian_dots((120, 140), 2.0, density=0.3, seed=0)
    field = KnownField((3.0, -2.0), 0.0, (0.0, 0.0), 0.0)
    ref, tar = deform(source, field, margin_px=10)
    assert ref.shape == tar.shape == (100, 120)
    # tar(x + 3, y - 2) = ref(x, y)
    np.testing.assert_allclose(tar[8:-8, 8:-8], ref[10:-6, 5:-11], atol=1e-9)


def test_deform_matches_warp_back() -> None:
    source = gaussian_dots((200, 220), 2.0, density=0.3, seed=1)
    field = KnownField((1.3, -0.7), 4e-3, (2e-3, -3e-3), 0.4, 60.0, center_px=(80.0, 70.0))
    ref, tar = deform(source, field, margin_px=12)
    yy, xx = np.mgrid[0 : ref.shape[0], 0 : ref.shape[1]].astype(np.float64)
    inner = (slice(10, -10), slice(10, -10))

    def residual(f: KnownField) -> float:
        back = warp_back(tar, *f(xx, yy))  # tar(x + d(x)) should reproduce ref
        return float(np.sqrt(np.nanmean((back[inner] - ref[inner]) ** 2)) / ref.std())

    # Measured: 0.020 for the true field (two bicubic resamplings), 0.20 with the rotation
    # sign flipped, 0.10 without the 0.4 px sine.
    assert residual(field) < 0.04
    flipped = KnownField((1.3, -0.7), -4e-3, (2e-3, -3e-3), 0.4, 60.0, center_px=(80.0, 70.0))
    assert residual(flipped) > 0.1


def test_deform_margin_too_small() -> None:
    source = gaussian_dots((60, 60), 2.0, seed=2)
    with pytest.raises(ValueError, match="margin"):
        deform(source, KnownField((14.0, -12.0), 0.0, (0.0, 0.0), 0.0), margin_px=5)


def test_noise_sigma() -> None:
    rng = np.random.default_rng(0)
    assert noise_sigma(rng.normal(100, 5.0, (300, 300))) == pytest.approx(5.0, rel=0.03)
    yy, xx = np.mgrid[0:100, 0:100]
    assert noise_sigma(3.0 * xx + 2.0 * yy) == pytest.approx(0.0, abs=1e-9)  # linear ramp


def test_field_errors() -> None:
    u_true, v_true = np.zeros((4, 4)), np.ones((4, 4))
    mask = np.ones((4, 4), dtype=bool)
    mask[0] = False
    err = field_errors(u_true + 0.3, v_true - 0.4, u_true, v_true, mask)
    assert err["bias_u_px"] == pytest.approx(0.3) and err["bias_v_px"] == pytest.approx(-0.4)
    assert err["rmse_u_px"] == pytest.approx(0.3) and err["rmse_px"] == pytest.approx(0.5)
