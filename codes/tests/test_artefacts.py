"""Tests for the seam ("artefact") measurement on synthetic speckle with known jumps."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from rficlib.artefacts import (
    StripDisplacement,
    residual_profiles,
    seam_contrast,
    strip_displacement,
    strip_range,
)

PERIOD = 64
PHASE_COL, PHASE_ROW = 59, 0
SHIFT_U, SHIFT_V = 14, -12
SHAPE = (420, 520)


def _pair(gap_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Pair moved by (14, -12) px; every seam skips ``gap_px`` of the scene in both images."""
    rng = np.random.default_rng(0)
    pad = 40
    scene = gaussian_filter(rng.normal(size=(SHAPE[0] + 2 * pad, SHAPE[1] + 2 * pad)), 2.0)
    scene = 110 + 30 * scene / scene.std()
    y, x = np.arange(SHAPE[0], dtype=float), np.arange(SHAPE[1], dtype=float)
    sx = x + gap_px * np.floor((x - PHASE_COL) / PERIOD + 1)
    sy = y + gap_px * np.floor((y - PHASE_ROW) / PERIOD + 1)

    def sample(du: float, dv: float) -> np.ndarray:
        grid = np.meshgrid(sy - dv + pad, sx - du + pad, indexing="ij")
        return map_coordinates(scene, grid, order=3) + rng.normal(0, 1.0, SHAPE)

    return sample(0, 0), sample(SHIFT_U, SHIFT_V)


def _strips(gap_px: float) -> tuple[StripDisplacement, StripDisplacement]:
    ref, cur = _pair(gap_px)
    u, v = np.full(SHAPE, float(SHIFT_U)), np.full(SHAPE, float(SHIFT_V))
    res_u, res_v = residual_profiles(ref, cur, u, v, np.s_[30:390, 30:490])
    return (
        strip_displacement(res_u, np.arange(30, 490), PHASE_COL, SHIFT_U, PERIOD),
        strip_displacement(res_v, np.arange(30, 390), PHASE_ROW, SHIFT_V, PERIOD),
    )


def test_seam_contrast_finds_phase() -> None:
    ref, _ = _pair(0.5)
    cols, rows = seam_contrast(ref, 1, PERIOD), seam_contrast(ref, 0, PERIOD)
    assert (cols.phase, rows.phase) == (PHASE_COL, PHASE_ROW)
    assert min(cols.z, rows.z) > 8
    assert min(cols.excess, rows.excess) > 0.1


def test_seam_contrast_clean_image() -> None:
    ref, _ = _pair(0.0)
    assert max(seam_contrast(ref, 1, PERIOD).z, seam_contrast(ref, 0, PERIOD).z) < 5


def test_strip_range_follows_shift_sign() -> None:
    assert strip_range(123, 14) == (109, 123)
    assert strip_range(0, -12) == (0, 12)


def test_strip_displacement_recovers_gap_with_sign() -> None:
    u, v = _strips(0.5)
    assert u.strip_px == pytest.approx(-0.5, abs=0.08)  # content missing, sample moved right
    assert v.strip_px == pytest.approx(0.5, abs=0.08)  # content missing, sample moved up
    assert u.per_seam_px == pytest.approx(-0.5, abs=0.12)
    assert max(u.rest_rms_px, v.rest_rms_px) < 0.08


def test_strip_displacement_clean_pair() -> None:
    u, v = _strips(0.0)
    assert abs(u.strip_px) < 0.03
    assert abs(v.strip_px) < 0.03


def test_strip_displacement_needs_a_shift() -> None:
    with pytest.raises(ValueError, match="too small"):
        strip_displacement(np.zeros(300), np.arange(300), PHASE_COL, 2.0, PERIOD)
