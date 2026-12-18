"""Synthetic images with exactly known displacement, for tests and sanity checks."""

import numpy as np


def gaussian_dots(
    shape: tuple[int, int], sigma_px: float, density: float = 0.02, seed: int = 0
) -> np.ndarray:
    """Render a speckle image as a sum of Gaussian dots at random positions.

    Parameters
    ----------
    shape : tuple of int
        (rows, columns).
    sigma_px : float
        Dot standard deviation in px; the dot diameter (FWHM) is ~2.355 * sigma_px.
    density : float
        Dots per px^2 divided by ``1 / (pi * sigma_px**2)``, i.e. the expected area fraction
        covered by dot cores.
    seed : int
        Seed of the random generator.

    Returns
    -------
    np.ndarray
        Image in 0-255, float64.
    """
    rng = np.random.default_rng(seed)
    rows, cols = shape
    n = rng.poisson(density * rows * cols / (np.pi * sigma_px**2))
    ys = rng.uniform(0, rows, n)
    xs = rng.uniform(0, cols, n)
    img = np.zeros(shape)
    r = int(np.ceil(4 * sigma_px))
    for y, x in zip(ys, xs, strict=True):
        y0, y1 = max(0, int(y) - r), min(rows, int(y) + r + 1)
        x0, x1 = max(0, int(x) - r), min(cols, int(x) + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        img[y0:y1, x0:x1] += np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma_px**2))
    return 255.0 * img / max(img.max(), 1e-12)


def fourier_shift(img: np.ndarray, dx_px: float, dy_px: float) -> np.ndarray:
    """Translate an image by a sub-pixel amount with the Fourier shift theorem.

    The result is ``img(x - dx, y - dy)``, so the displacement from ``img`` to the result is
    ``(u, v) = (dx_px, dy_px)``. The shift is periodic: content wraps around the borders, so
    exclude a border of at least ``ceil(|shift|)`` px from any evaluation.

    Parameters
    ----------
    img : np.ndarray
        2-D image.
    dx_px, dy_px : float
        Shift along columns and rows in px.

    Returns
    -------
    np.ndarray
        Shifted image, float64.
    """
    rows, cols = img.shape
    ky = np.fft.fftfreq(rows)[:, None]
    kx = np.fft.rfftfreq(cols)[None, :]
    phase = np.exp(-2j * np.pi * (kx * dx_px + ky * dy_px))
    return np.fft.irfft2(np.fft.rfft2(np.asarray(img, dtype=np.float64)) * phase, s=img.shape)
