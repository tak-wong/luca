"""Speckle pattern characterisation.

Learned DIC models are trained on one speckle size; the knowledge base
(``knowledge/notes/learned-dic-methods.md``) finds DICTr v2 accurate for dots of ~2-4 px, so
images with coarser speckle are downsampled first.
"""

import numpy as np

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
"""FWHM of a Gaussian in units of its standard deviation (~2.355)."""


def _half_max_crossing(profile: np.ndarray) -> float:
    """Lag at which a decreasing profile with ``profile[0] == 1`` first drops below 0.5."""
    below = np.flatnonzero(profile < 0.5)
    if below.size == 0:
        raise ValueError("Autocorrelation never drops below half maximum; crop too small?")
    k = int(below[0])
    return k - 1 + (profile[k - 1] - 0.5) / (profile[k - 1] - profile[k])


def speckle_size_px(img: np.ndarray, max_side_px: int = 1024) -> float:
    """Estimate the mean speckle dot diameter from the image autocorrelation.

    For Gaussian dots of standard deviation sigma, the autocorrelation peak is a Gaussian of
    standard deviation sigma * sqrt(2). The returned diameter is the autocorrelation FWHM divided
    by sqrt(2), i.e. the dot FWHM (~2.4 sigma), averaged over the x and y directions.
    Uncorrelated pixel noise raises the zero-lag value and biases the estimate low.

    Parameters
    ----------
    img : np.ndarray
        2-D speckle image; a central crop of at most ``max_side_px`` per side is used.
    max_side_px : int
        Maximum crop side in px.

    Returns
    -------
    float
        Dot diameter (FWHM) in px.
    """
    rows, cols = img.shape
    h, w = min(rows, max_side_px), min(cols, max_side_px)
    r0, c0 = (rows - h) // 2, (cols - w) // 2
    crop = np.asarray(img[r0 : r0 + h, c0 : c0 + w], dtype=np.float64)
    crop = crop - crop.mean()
    power = np.abs(np.fft.rfft2(crop)) ** 2
    ac = np.fft.irfft2(power, s=crop.shape)
    ac /= ac[0, 0]
    fwhm_x = 2 * _half_max_crossing(ac[0, : w // 2])
    fwhm_y = 2 * _half_max_crossing(ac[: h // 2, 0])
    return float(0.5 * (fwhm_x + fwhm_y) / np.sqrt(2.0))


def rescale_factor(dot_px: float, target_px: float = 3.0) -> float:
    """Return the downsampling factor that brings the speckle dots to about ``target_px``.

    Parameters
    ----------
    dot_px : float
        Measured dot diameter in px (:func:`speckle_size_px`).
    target_px : float
        Desired dot diameter in px after downsampling.

    Returns
    -------
    float
        ``max(1, dot_px / target_px)``; images are never upsampled.
    """
    return max(1.0, dot_px / target_px)
