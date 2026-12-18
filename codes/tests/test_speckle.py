"""Tests for speckle size estimation."""

import pytest

from rficlib.speckle import FWHM_PER_SIGMA, rescale_factor, speckle_size_px
from rficlib.synthetic import gaussian_dots


@pytest.mark.parametrize("sigma_px", [1.0, 1.5, 3.0, 5.0])
def test_speckle_size_of_gaussian_dots(sigma_px: float) -> None:
    img = gaussian_dots((512, 512), sigma_px, density=0.1, seed=1)
    expected = FWHM_PER_SIGMA * sigma_px
    assert speckle_size_px(img) == pytest.approx(expected, rel=0.2)


def test_rescale_factor() -> None:
    assert rescale_factor(2.0) == 1.0
    assert rescale_factor(9.0, target_px=3.0) == pytest.approx(3.0)
