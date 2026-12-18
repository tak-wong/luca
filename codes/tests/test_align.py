"""Tests for integer pre-alignment."""

import numpy as np
import pytest

from rficlib.align import estimate_shift_px, overlap_crops
from rficlib.synthetic import gaussian_dots


@pytest.mark.parametrize(("dx", "dy"), [(0, 0), (14, -12), (-7, 5)])
def test_estimate_shift_recovers_roll(dx: int, dy: int) -> None:
    ref = gaussian_dots((256, 320), 1.5, density=0.3, seed=0)
    tar = np.roll(ref, (dy, dx), axis=(0, 1))  # tar(x) = ref(x - d)
    est_dx, est_dy, peak = estimate_shift_px(ref, tar)
    assert (est_dx, est_dy) == (dx, dy)
    assert peak > 0.3


@pytest.mark.parametrize(("dx", "dy"), [(14, -12), (-7, 5), (0, 3)])
def test_overlap_crops_align(dx: int, dy: int) -> None:
    ref = np.random.default_rng(1).normal(size=(60, 80))
    tar = np.roll(ref, (dy, dx), axis=(0, 1))
    ref_c, tar_c, (row0, col0) = overlap_crops(ref, tar, dx, dy)
    assert ref_c.shape == tar_c.shape == (60 - abs(dy), 80 - abs(dx))
    np.testing.assert_array_equal(ref_c, tar_c)
    np.testing.assert_array_equal(
        ref_c, ref[row0 : row0 + ref_c.shape[0], col0 : col0 + ref_c.shape[1]]
    )
