"""Module B: quantitative image-quality characterisation with DIC in mind.

Conventional image-quality scores (sharpness, contrast) do not by themselves predict DIC
accuracy. The metrics here are chosen for their link to displacement measurement:

- **noise** (sigma in GL) and its spatial correlation: the main error source in notebook 004;
- **SSSIG** (sum of squared subset intensity gradients) and the predicted random displacement
  error ``sigma_u ≈ sqrt(2) * sigma_noise / sqrt(SSSIG)`` for translation-only SSD matching
  [Pan2008]_, a lower-bound estimate (it ignores interpolation and shape-function errors);
- **mean intensity gradient** (MIG) [Pan2010]_;
- **speckle size** with the noise contribution removed from the autocorrelation;
- **blur mismatch** between reference and current image from their power spectra;
- **illumination** inhomogeneity and change, **saturation**, **scan artefacts**.

Every report section carries a ``kind``: ``"measured"`` (direct computation on the pixels,
e.g. saturated fraction) or ``"estimated"`` (model-based, e.g. noise sigma or predicted error).
None of these values is a displacement accuracy; only ground-truth evaluation
(:mod:`rficlib.prep.evaluation`) measures accuracy.

References (from memory, to be verified against the publications)
------------------------------------------------------------------
.. [Pan2008] B. Pan, H. Xie, Z. Wang, K. Qian, Z. Wang, "Study on subset size selection in digital
   image correlation for speckle patterns", Optics Express 16 (10), 7037-7048 (2008).
.. [Pan2010] B. Pan, Z. Lu, H. Xie, "Mean intensity gradient: an effective global parameter for
   quality assessment of the speckle patterns used in digital image correlation", Optics and
   Lasers in Engineering 48 (4), 469-477 (2010).
.. [Immerkaer1996] J. Immerkær, "Fast noise variance estimation", Computer Vision and Image
   Understanding 64 (2), 300-302 (1996).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from rficlib.prep.data import ImagePair, IntensityMapping, jsonable

IMMERKAER_KERNEL = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])
"""Difference of two Laplacians; insensitive to image structure up to second order."""

GRADIENT_KERNEL = np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / 12.0
"""Fourth-order central difference as correlation weights for f[x-2], ..., f[x+2]."""


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _central_crop(img: np.ndarray, max_side_px: int) -> np.ndarray:
    h, w = min(img.shape[0], max_side_px), min(img.shape[1], max_side_px)
    r0, c0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[r0 : r0 + h, c0 : c0 + w]


def gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intensity gradients (d/dx, d/dy) in GL/px with a fourth-order central difference."""
    f = np.asarray(img, dtype=np.float64)
    gx = ndi.correlate1d(f, GRADIENT_KERNEL, axis=1, mode="reflect")
    gy = ndi.correlate1d(f, GRADIENT_KERNEL, axis=0, mode="reflect")
    return gx, gy


def _robust_sigma(values: np.ndarray) -> float:
    med = np.median(values)
    return float(1.4826 * np.median(np.abs(values - med)))


# --------------------------------------------------------------------------------------------
# Noise
# --------------------------------------------------------------------------------------------


def noise_sigma(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Robust estimate of white-noise standard deviation in GL.

    The image is filtered with Immerkær's operator (difference of two Laplacians), whose
    response to white noise of standard deviation sigma has standard deviation ``6 sigma``;
    the robust spread (1.4826 x MAD) of the response divided by 6 is returned [Immerkaer1996]_.
    Fine texture (small speckle, sharp edges) leaks into the response and biases the estimate
    upwards, so compare estimates between images of the same pattern only. Spatially correlated
    noise is underestimated.

    Parameters
    ----------
    img : np.ndarray
        2-D image.
    mask : np.ndarray, optional
        Pixels to include (``True``).

    Returns
    -------
    float
        Estimated noise sigma in the units of ``img``.
    """
    r = ndi.correlate(np.asarray(img, dtype=np.float64), IMMERKAER_KERNEL, mode="reflect")
    r = r[1:-1, 1:-1]
    if mask is not None:
        m = ndi.binary_erosion(mask, np.ones((3, 3), bool))[1:-1, 1:-1]
        if m.sum() > 100:
            r = r[m]
    return _robust_sigma(r.ravel()) / 6.0


def noise_sigma_wavelet(img: np.ndarray) -> float:
    """Noise sigma from the finest diagonal wavelet coefficients (scikit-image)."""
    from skimage.restoration import estimate_sigma

    return float(estimate_sigma(np.asarray(img, dtype=np.float64)))


def bin2(img: np.ndarray) -> np.ndarray:
    """2 x 2 block average (odd trailing row/column dropped)."""
    h, w = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
    f = np.asarray(img[:h, :w], dtype=np.float64)
    return 0.25 * (f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2])


def noise_correlation_index(img: np.ndarray) -> float:
    """``2 * sigma(2x2-binned) / sigma(original)``: about 1 for white noise, > 1 if correlated.

    Texture leaking into the estimator raises the index as well (binning makes the texture
    finer relative to the pixel), so treat values only slightly above 1 as inconclusive.
    """
    s0 = noise_sigma(img)
    return float(2.0 * noise_sigma(bin2(img)) / s0) if s0 > 0 else float("nan")


def noise_anisotropy(img: np.ndarray, step_px: int = 1, max_side_px: int = 1024) -> float:
    """Ratio of mean absolute second differences along y (columns) and along x (rows).

    Isotropic texture and white noise give about 1. Noise correlated within rows (the fast-scan
    direction of an SEM, e.g. from the detector bandwidth) makes the image smoother along x at
    the pixel scale, so the ratio exceeds 1; correlation along y gives a ratio below 1. If the
    ratio returns to about 1 at ``step_px = 2 .. 3``, the effect is high-frequency (noise-like)
    rather than a directional speckle texture. Mean absolute values are used because the median
    of second differences of integer images is quantised.

    Parameters
    ----------
    img : np.ndarray
        Image (a central crop of at most ``max_side_px`` is used).
    step_px : int
        Spacing of the second difference ``f(x - s) - 2 f(x) + f(x + s)``.
    """
    f = _central_crop(np.asarray(img, dtype=np.float64), max_side_px)
    s = int(step_px)
    if s < 1 or min(f.shape) <= 2 * s:
        raise ValueError(f"step_px must be >= 1 and smaller than half the image, got {step_px}")
    d_x = f[:, : -2 * s] - 2.0 * f[:, s:-s] + f[:, 2 * s :]
    d_y = f[: -2 * s, :] - 2.0 * f[s:-s, :] + f[2 * s :, :]
    den = float(np.mean(np.abs(d_x)))
    return float(np.mean(np.abs(d_y)) / den) if den > 0 else float("nan")


# --------------------------------------------------------------------------------------------
# Spectrum, sharpness, blur
# --------------------------------------------------------------------------------------------


def radial_psd(
    img: np.ndarray, max_side_px: int = 1024, n_bins: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged power spectral density of a Hann-windowed central crop.

    Returns
    -------
    tuple of np.ndarray
        ``(f, psd)``: bin centres in cycles/px (0..0.5) and mean power per bin.
    """
    crop = _central_crop(np.asarray(img, dtype=np.float64), max_side_px)
    h, w = crop.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.rfft2((crop - crop.mean()) * win)) ** 2 / (win**2).sum()
    freq = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
    edges = np.linspace(0.0, 0.5, n_bins + 1)
    idx = np.digitize(freq.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < n_bins)
    sums = np.bincount(idx[ok], weights=power.ravel()[ok], minlength=n_bins)
    counts = np.bincount(idx[ok], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        psd = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), psd


def band_share(img: np.ndarray, band: tuple[float, float] = (0.25, 0.5)) -> float:
    """Share of the (non-DC) image power in a radial frequency band (cycles/px)."""
    f, psd = radial_psd(img)
    # weight bins by ring area (proportional to f) to approximate total power
    wpsd = np.nan_to_num(psd) * f
    total = wpsd[f > 0].sum()
    sel = (f >= band[0]) & (f < band[1])
    return float(wpsd[sel].sum() / total) if total > 0 else float("nan")


def relative_blur_sigma(
    ref: np.ndarray,
    cur: np.ndarray,
    band: tuple[float, float] = (0.03, 0.35),
    max_sigma: float = 3.0,
) -> float:
    """Gaussian blur that makes the spectra of both images agree best.

    With radially averaged power spectra ``P_r`` and ``P_c``, a Gaussian blur of standard
    deviation ``s`` multiplies a spectrum by ``exp(-4 pi^2 s^2 f^2)``. The signed ``s`` that
    minimises the squared log-spectrum difference in ``band`` (after removing a constant gain)
    is returned: ``s > 0`` means the current image is blurrier (blur the reference by ``s`` to
    match), ``s < 0`` the reference is blurrier. Noise flattens high-frequency power, so the
    band stops below the noise-dominated frequencies.

    Returns
    -------
    float
        Signed relative blur sigma in px, within ``[-max_sigma, max_sigma]``.
    """
    f, pr = radial_psd(ref)
    _, pc = radial_psd(cur)
    sel = (f >= band[0]) & (f <= band[1]) & np.isfinite(pr) & np.isfinite(pc) & (pr > 0) & (pc > 0)
    if sel.sum() < 4:
        return 0.0
    lr, lc, ff = np.log(pr[sel]), np.log(pc[sel]), f[sel]
    best_s, best_cost = 0.0, np.inf
    for s in np.linspace(-max_sigma, max_sigma, int(round(20 * max_sigma)) * 2 + 1):
        att = -4 * np.pi**2 * s**2 * ff**2
        d = (lr + att - lc) if s >= 0 else (lr - (lc + att))
        cost = float(np.sum((d - d.mean()) ** 2))
        if cost < best_cost - 1e-12:
            best_s, best_cost = float(s), cost
    return best_s


def sharpness_metrics(img: np.ndarray, sigma_noise: float, mask: np.ndarray | None = None) -> dict:
    """Gradient-based sharpness measures.

    Returns
    -------
    dict
        ``mig`` (mean intensity gradient magnitude, GL/px [Pan2010]_), ``tenengrad`` (mean
        squared Sobel response), ``tenengrad_noise_corrected`` (minus the white-noise
        contribution ``24 sigma^2``), ``hf_share`` (power share at 0.25-0.5 cycles/px).
    """
    gx, gy = gradients(img)
    mag = np.hypot(gx, gy)
    f = np.asarray(img, dtype=np.float64)
    sx, sy = ndi.sobel(f, axis=1, mode="reflect"), ndi.sobel(f, axis=0, mode="reflect")
    ten = sx**2 + sy**2
    sel = (slice(2, -2), slice(2, -2))
    m = None if mask is None else mask[sel]
    pick = (lambda a: a[sel][m]) if m is not None and m.any() else (lambda a: a[sel])
    t = float(pick(ten).mean())
    return {
        "mig": float(pick(mag).mean()),
        "tenengrad": t,
        "tenengrad_noise_corrected": max(t - 24.0 * sigma_noise**2, 0.0),
        "hf_share": band_share(img, (0.25, 0.5)),
    }


# --------------------------------------------------------------------------------------------
# Speckle and texture
# --------------------------------------------------------------------------------------------


def speckle_size_px(img: np.ndarray, sigma_noise: float = 0.0, max_side_px: int = 1024) -> float:
    """Mean speckle diameter (FWHM) from the autocorrelation, with noise removed.

    Same definition as :func:`rficlib.speckle.speckle_size_px` (autocorrelation FWHM divided by
    sqrt(2), averaged over x and y), but the white-noise variance ``sigma_noise**2`` is removed
    from the zero-lag value first, which otherwise biases the size low.

    Returns
    -------
    float
        Dot diameter in px (``nan`` if the autocorrelation never drops below half maximum).
    """
    crop = _central_crop(np.asarray(img, dtype=np.float64), max_side_px)
    crop = crop - crop.mean()
    h, w = crop.shape
    ac = np.fft.irfft2(np.abs(np.fft.rfft2(crop)) ** 2, s=crop.shape)
    ac[0, 0] -= crop.size * sigma_noise**2
    if ac[0, 0] <= 0:
        return float("nan")
    ac /= ac[0, 0]

    def half_max(profile: np.ndarray) -> float:
        below = np.flatnonzero(profile < 0.5)
        if below.size == 0:
            return float("nan")
        k = int(below[0])
        return k - 1 + (profile[k - 1] - 0.5) / (profile[k - 1] - profile[k])

    fx, fy = 2 * half_max(ac[0, : w // 2]), 2 * half_max(ac[: h // 2, 0])
    return float(0.5 * (fx + fy) / np.sqrt(2.0))


def speckle_morphology(img: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Dot polarity, area fraction, density and mean diameter from an Otsu segmentation.

    The image is smoothed with sigma = 1 px and thresholded with Otsu's method; the minority
    phase is taken as the dots.

    Returns
    -------
    dict
        ``polarity`` (``"dark"`` or ``"bright"`` dots), ``area_fraction``,
        ``dots_per_10kpx`` (dots per 10 000 px^2), ``mean_dot_diameter_px`` (equivalent circle).
    """
    from skimage.filters import threshold_otsu

    f = ndi.gaussian_filter(np.asarray(img, dtype=np.float64), 1.0, mode="reflect")
    roi = np.ones(f.shape, bool) if mask is None else mask
    thr = threshold_otsu(f[roi])
    bright = (f > thr) & roi
    frac_bright = bright.sum() / max(roi.sum(), 1)
    dots = bright if frac_bright <= 0.5 else (~bright & roi)
    labels, n = ndi.label(dots)
    areas = np.bincount(labels.ravel())[1:] if n else np.array([0.0])
    return {
        "polarity": "bright" if frac_bright <= 0.5 else "dark",
        "area_fraction": float(min(frac_bright, 1 - frac_bright)),
        "dots_per_10kpx": float(1e4 * n / max(roi.sum(), 1)),
        "mean_dot_diameter_px": float(2 * np.sqrt(np.mean(areas) / np.pi)) if n else float("nan"),
    }


def sssig_grid(
    img: np.ndarray, subset_px: int = 31, step_px: int | None = None
) -> dict[str, np.ndarray]:
    """Sum of squared subset intensity gradients on a regular grid of subset centres.

    Parameters
    ----------
    img : np.ndarray
        2-D image.
    subset_px : int
        Odd subset side.
    step_px : int, optional
        Grid spacing (default ``subset_px``).

    Returns
    -------
    dict
        ``x``, ``y`` (1-D grid coordinates), ``sssig_x``, ``sssig_y`` (2-D, GL^2).
    """
    if subset_px < 3 or subset_px % 2 == 0:
        raise ValueError(f"subset_px must be odd and >= 3, got {subset_px}.")
    step_px = step_px or subset_px
    gx, gy = gradients(img)
    n = subset_px * subset_px
    sx = ndi.uniform_filter(gx**2, subset_px, mode="reflect") * n
    sy = ndi.uniform_filter(gy**2, subset_px, mode="reflect") * n
    half = subset_px // 2
    ys = np.arange(half, img.shape[0] - half, step_px)
    xs = np.arange(half, img.shape[1] - half, step_px)
    return {"x": xs, "y": ys, "sssig_x": sx[np.ix_(ys, xs)], "sssig_y": sy[np.ix_(ys, xs)]}


def predicted_random_error(sssig: np.ndarray, sigma_noise: float) -> np.ndarray:
    """Predicted standard deviation of a subset displacement, ``sqrt(2) sigma / sqrt(SSSIG)``.

    Lower bound for translation-only SSD matching with noise of ``sigma`` in both images
    [Pan2008]_; real errors are larger (interpolation, shape function, correlated noise).
    """
    return np.sqrt(2.0) * sigma_noise / np.sqrt(np.maximum(sssig, 1e-12))


# --------------------------------------------------------------------------------------------
# Intensity, contrast, illumination, artefacts
# --------------------------------------------------------------------------------------------


def intensity_metrics(
    img: np.ndarray, intensity: IntensityMapping, mask: np.ndarray | None = None
) -> dict:
    """Distribution of gray values: statistics, percentiles, range use, saturation."""
    v = np.asarray(img, dtype=np.float64)
    v = v[mask] if mask is not None and mask.any() else v.ravel()
    p = np.percentile(v, [0.1, 1, 5, 50, 95, 99, 99.9])
    std = float(v.std())
    distinct = np.unique(v).size
    return {
        "mean": float(v.mean()),
        "std": std,
        "skewness": float(np.mean(((v - v.mean()) / std) ** 3)) if std > 0 else 0.0,
        "percentiles": {
            k: float(x)
            for k, x in zip(("p0.1", "p1", "p5", "p50", "p95", "p99", "p99.9"), p, strict=True)
        },
        "dynamic_range_use": float((p[-1] - p[0]) / intensity.span),
        "distinct_values": int(distinct),
        "effective_bits": float(np.log2(max(distinct, 1))),
        "frac_at_nominal_min": float(np.mean(v <= intensity.nominal_min)),
        "frac_at_nominal_max": float(np.mean(v >= intensity.nominal_max)),
    }


def contrast_metrics(
    img: np.ndarray, sigma_noise: float, window_px: int = 31, mask: np.ndarray | None = None
) -> dict:
    """Global and local contrast, and signal-to-noise ratio.

    Returns
    -------
    dict
        ``rms_contrast`` (std / mean), ``michelson`` ((p99 - p1) / (p99 + p1)), ``snr``
        (sqrt(var - sigma^2) / sigma, signal = texture), ``local_std_median`` and
        ``local_std_p10`` (std in sliding windows, GL), ``local_std_cov`` (spatial variation).
    """
    f = np.asarray(img, dtype=np.float64)
    v = f[mask] if mask is not None and mask.any() else f.ravel()
    mean, var = float(v.mean()), float(v.var())
    p1, p99 = np.percentile(v, [1, 99])
    m1 = ndi.uniform_filter(f, window_px, mode="reflect")
    m2 = ndi.uniform_filter(f * f, window_px, mode="reflect")
    local = np.sqrt(np.clip(m2 - m1 * m1, 0, None))
    lv = local[mask] if mask is not None and mask.any() else local.ravel()
    signal = np.sqrt(max(var - sigma_noise**2, 0.0))
    return {
        "rms_contrast": float(np.sqrt(var) / mean) if mean > 0 else float("nan"),
        "michelson": float((p99 - p1) / (p99 + p1)) if p99 + p1 > 0 else float("nan"),
        "snr": float(signal / sigma_noise) if sigma_noise > 0 else float("inf"),
        "local_std_median": float(np.median(lv)),
        "local_std_p10": float(np.percentile(lv, 10)),
        "local_std_cov": float(lv.std() / lv.mean()) if lv.mean() > 0 else float("nan"),
    }


def background_map(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Large-scale background (Gaussian low-pass with reflected borders).

    For large ``sigma_px`` the filter runs on a block-averaged image (block ``k`` px with
    ``sigma_px / k >= 4``) and is interpolated back with cubic splines; the background is smooth
    on the scale of ``sigma_px``, so the approximation error is negligible while the cost drops
    by about ``k**3``.
    """
    f = np.asarray(img, dtype=np.float64)
    k = int(sigma_px // 4)
    if k < 2 or min(f.shape) < 8 * k:
        return ndi.gaussian_filter(f, sigma_px, mode="reflect")
    h, w = f.shape
    hb, wb = h // k, w // k
    small = f[: hb * k, : wb * k].reshape(hb, k, wb, k).mean(axis=(1, 3))
    small = ndi.gaussian_filter(small, sigma_px / k, mode="reflect")
    # block centres lie at (i + 0.5) k - 0.5 in full-resolution coordinates
    yy = (np.arange(h, dtype=np.float64) + 0.5) / k - 0.5
    xx = (np.arange(w, dtype=np.float64) + 0.5) / k - 0.5
    coef = ndi.spline_filter(small, order=3, mode="mirror")
    out = np.empty((h, w))
    for r0 in range(0, h, 512):  # row chunks bound the memory of the coordinate arrays
        ys = yy[r0 : r0 + 512]
        cy, cx = np.meshgrid(ys, xx, indexing="ij")
        out[r0 : r0 + ys.size] = ndi.map_coordinates(
            coef, [cy, cx], order=3, mode="mirror", prefilter=False
        )
    return out


def _quadratic_fit(field: np.ndarray, step: int = 8) -> np.ndarray:
    """Least-squares 2-D quadratic surface through a subsampled field, evaluated everywhere."""
    h, w = field.shape
    yy, xx = np.mgrid[0:h:step, 0:w:step].astype(np.float64)
    xs, ys = xx / w - 0.5, yy / h - 0.5
    a = np.stack([np.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys], -1).reshape(-1, 6)
    coef, *_ = np.linalg.lstsq(a, field[::step, ::step].ravel(), rcond=None)
    yf, xf = np.mgrid[0:h, 0:w].astype(np.float64)
    xf, yf = xf / w - 0.5, yf / h - 0.5
    return (
        coef[0]
        + coef[1] * xf
        + coef[2] * yf
        + coef[3] * xf * xf
        + coef[4] * xf * yf
        + coef[5] * yf * yf
    )


def illumination_metrics(img: np.ndarray, speckle_px: float) -> dict:
    """Illumination inhomogeneity from a smooth background surface.

    The background is the Gaussian low-pass with sigma = max(8 x speckle size, 1/20 of the
    shorter side), approximated by a quadratic surface.

    Returns
    -------
    dict
        ``background_sigma_px``, ``rel_std`` (std / mean of the surface),
        ``rel_peak_to_valley``, ``gradient_x_per_1000px`` and ``gradient_y_per_1000px``
        (relative change of the linear terms).
    """
    s = float(max(8.0 * (speckle_px if np.isfinite(speckle_px) else 3.0), min(img.shape) / 20.0))
    surf = _quadratic_fit(background_map(img, s))
    mean = float(surf.mean())
    gy, gx = np.gradient(surf)
    return {
        "background_sigma_px": s,
        "rel_std": float(surf.std() / mean) if mean else float("nan"),
        "rel_peak_to_valley": float(np.ptp(surf) / mean) if mean else float("nan"),
        "gradient_x_per_1000px": float(1000 * gx.mean() / mean) if mean else float("nan"),
        "gradient_y_per_1000px": float(1000 * gy.mean() / mean) if mean else float("nan"),
    }


def scan_line_metrics(img: np.ndarray) -> dict:
    """Single-image indicators of line-wise (scan) artefacts.

    Returns
    -------
    dict
        ``row_flicker_rel`` / ``col_flicker_rel``: std of the high-passed row (column) mean
        profile relative to the image std (line-to-line brightness jumps, typical for SEM
        scanning; random texture alone gives about ``1 / sqrt(width)``-level values);
        ``row_flicker_expected``: that texture-only level for comparison;
        ``axis_peak_ratio_x`` / ``axis_peak_ratio_y``: maximum ratio of spectral power on the
        frequency axes to the median power at the same radius (periodic stripes give large
        values).
    """
    f = np.asarray(img, dtype=np.float64)
    std = f.std() or 1.0

    def flicker(profile: np.ndarray) -> float:
        hp = profile - ndi.uniform_filter1d(profile, 15, mode="reflect")
        return float(hp.std() / std)

    crop = _central_crop(f, 1024)
    h, w = crop.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2((crop - crop.mean()) * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    radius = np.hypot(fx, fy)
    bins = np.digitize(radius, np.linspace(0, 0.71, 72))
    med = np.zeros(73)
    for b in np.unique(bins):
        med[b] = np.median(power[bins == b])

    def axis_ratio(on_axis: np.ndarray) -> float:
        sel = on_axis & (radius > 0.02)
        ratio = power[sel] / np.maximum(med[bins[sel]], 1e-30)
        return float(ratio.max()) if ratio.size else float("nan")

    cx, cy = w // 2, h // 2
    on_x = np.zeros_like(power, bool)
    on_x[cy, :] = True  # variations along x (column stripes)
    on_y = np.zeros_like(power, bool)
    on_y[:, cx] = True  # variations along y (row stripes)
    return {
        "row_flicker_rel": flicker(f.mean(axis=1)),
        "col_flicker_rel": flicker(f.mean(axis=0)),
        "row_flicker_expected": float(1.0 / np.sqrt(f.shape[1])),
        "axis_peak_ratio_x": axis_ratio(on_x),
        "axis_peak_ratio_y": axis_ratio(on_y),
    }


def row_shift_profile(
    ref: np.ndarray,
    cur: np.ndarray,
    shift: tuple[int, int],
    band_px: int = 32,
    max_width_px: int = 1024,
) -> dict[str, np.ndarray]:
    """Horizontal shift of horizontal bands (rows) between two images.

    Line jitter or scan distortion in SEM images appears as a row-dependent horizontal shift
    that is not explained by a smooth (affine) deformation.

    Returns
    -------
    dict
        ``y`` (band centres), ``u`` (horizontal band shift, px), ``peak`` and
        ``u_residual`` (after removing a linear trend in y).
    """
    from rficlib.prep.motion import phase_correlation

    dx, dy = int(shift[0]), int(shift[1])
    rows, cols = ref.shape
    w = min(cols - abs(dx), max_width_px)
    c0 = max(0, -dx) + (cols - abs(dx) - w) // 2
    out = []
    for y0 in range(max(0, -dy), rows - band_px - max(0, dy) + 1, band_px):
        a = ref[y0 : y0 + band_px, c0 : c0 + w].astype(np.float64)
        b = cur[y0 + dy : y0 + dy + band_px, c0 + dx : c0 + dx + w].astype(np.float64)
        if a.shape != b.shape or a.shape[0] < band_px:
            continue
        bx, _, peak = phase_correlation(a, b)
        out.append((y0 + (band_px - 1) / 2, bx + dx, peak))
    arr = np.asarray(out, dtype=np.float64).reshape(-1, 3)
    res = arr[:, 1].copy()
    if arr.shape[0] >= 3:
        coef = np.polyfit(arr[:, 0], arr[:, 1], 1)
        res = arr[:, 1] - np.polyval(coef, arr[:, 0])
    return {"y": arr[:, 0], "u": arr[:, 1], "peak": arr[:, 2], "u_residual": res}


def local_quality_maps(
    img: np.ndarray, sigma_noise: float, tile_px: int = 128, subset_px: int = 31
) -> dict[str, np.ndarray]:
    """Per-tile quality maps.

    Returns
    -------
    dict
        ``x``, ``y`` (tile centres), and 2-D maps ``mean``, ``std``, ``noise``, ``snr``,
        ``mig`` and ``predicted_error_px`` (median predicted subset random error, using the
        global noise sigma).
    """
    gx, gy = gradients(img)
    n = subset_px * subset_px
    sx = ndi.uniform_filter(gx**2, subset_px, mode="reflect") * n
    sy = ndi.uniform_filter(gy**2, subset_px, mode="reflect") * n
    pred = predicted_random_error(np.minimum(sx, sy), sigma_noise)
    mag = np.hypot(gx, gy)
    ny, nx = max(1, img.shape[0] // tile_px), max(1, img.shape[1] // tile_px)
    maps = {
        k: np.full((ny, nx), np.nan)
        for k in ("mean", "std", "noise", "snr", "mig", "predicted_error_px")
    }
    f = np.asarray(img, dtype=np.float64)
    for i in range(ny):
        for j in range(nx):
            sl = (slice(i * tile_px, (i + 1) * tile_px), slice(j * tile_px, (j + 1) * tile_px))
            t = f[sl]
            s_n = noise_sigma(t)
            maps["mean"][i, j] = t.mean()
            maps["std"][i, j] = t.std()
            maps["noise"][i, j] = s_n
            maps["snr"][i, j] = np.sqrt(max(t.var() - s_n**2, 0)) / s_n if s_n > 0 else np.inf
            maps["mig"][i, j] = mag[sl].mean()
            maps["predicted_error_px"][i, j] = np.median(pred[sl])
    maps["x"] = (np.arange(nx) + 0.5) * tile_px - 0.5
    maps["y"] = (np.arange(ny) + 0.5) * tile_px - 0.5
    return maps


# --------------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------------


@dataclass
class QualityReport:
    """Quality characterisation of an image pair.

    Attributes
    ----------
    ref, cur : dict
        Per-image sections (``intensity``, ``noise``, ``contrast``, ``sharpness``, ``speckle``,
        ``texture``, ``illumination``, ``scan``), each with a ``kind`` entry.
    pair : dict
        Pair sections (``translation``, ``affine``, ``blur``, ``illumination_change``,
        ``intensity_change``, ``scan_jitter``).
    maps : dict
        Arrays for plotting (local quality maps, spectra, block motion); not part of
        :meth:`to_dict`.
    warnings : list of str
        Notable findings in plain words.
    settings : dict
        Parameters used (subset size, tile size).
    """

    ref: dict[str, Any]
    cur: dict[str, Any]
    pair: dict[str, Any]
    maps: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable report without the maps."""
        return jsonable(
            {
                "ref": self.ref,
                "cur": self.cur,
                "pair": self.pair,
                "warnings": self.warnings,
                "settings": self.settings,
            }
        )

    def value(self, path: str) -> Any:
        """Look up a nested value by a dotted path, e.g. ``"ref.noise.sigma"``."""
        node: Any = self
        for part in path.split("."):
            node = (
                getattr(node, part)
                if hasattr(node, part) and not isinstance(node, dict)
                else node[part]
            )
        return node


def characterize_image(
    img: np.ndarray,
    intensity: IntensityMapping,
    mask: np.ndarray | None = None,
    subset_px: int = 31,
    tile_px: int = 128,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Characterise one image.

    Returns
    -------
    tuple of dict
        ``(sections, maps)``: the report sections and arrays for plotting.
    """
    sigma = noise_sigma(img, mask)
    size = speckle_size_px(img, sigma)
    sss = sssig_grid(img, subset_px)
    pred = predicted_random_error(np.minimum(sss["sssig_x"], sss["sssig_y"]), sigma)
    f, psd = radial_psd(img)
    sections = {
        "intensity": {"kind": "measured", **intensity_metrics(img, intensity, mask)},
        "noise": {
            "kind": "estimated",
            "sigma": sigma,
            "sigma_wavelet": noise_sigma_wavelet(img),
            "correlation_index": noise_correlation_index(img),
            "anisotropy": noise_anisotropy(img, 1),
            "anisotropy_step2": noise_anisotropy(img, 2),
            "unit": "GL",
            "method": "Immerkaer operator, 1.4826 MAD / 6; texture biases it upwards. "
            "correlation_index: 2 x sigma(2x2-binned) / sigma (texture-sensitive); anisotropy: "
            "mean |second difference| along y / along x at 1 and 2 px",
        },
        "contrast": {"kind": "estimated", **contrast_metrics(img, sigma, subset_px, mask)},
        "sharpness": {"kind": "measured", **sharpness_metrics(img, sigma, mask)},
        "speckle": {
            "kind": "estimated",
            "size_px": size,
            "size_px_uncorrected": speckle_size_px(img, 0.0),
            **speckle_morphology(img, mask),
        },
        "texture": {
            "kind": "estimated",
            "subset_px": subset_px,
            "sssig_min_median": float(np.median(np.minimum(sss["sssig_x"], sss["sssig_y"]))),
            "predicted_error_median_px": float(np.median(pred)),
            "predicted_error_p90_px": float(np.percentile(pred, 90)),
            "note": "lower bound for translation-only SSD matching (Pan et al. 2008)",
        },
        "illumination": {"kind": "estimated", **illumination_metrics(img, size)},
        "scan": {"kind": "measured", **scan_line_metrics(img)},
    }
    maps = {
        "psd_f": f,
        "psd": psd,
        "sssig": sss,
        "predicted_error_grid": pred,
        "local": local_quality_maps(img, sigma, tile_px, subset_px),
    }
    return sections, maps


def characterize_pair(
    pair: ImagePair, subset_px: int = 31, tile_px: int = 128, block_motion: bool = True
) -> QualityReport:
    """Quality characterisation of a reference/current pair.

    Parameters
    ----------
    pair : ImagePair
        The pair (original images).
    subset_px : int
        Subset side used for SSSIG and local contrast (match the DIC subset).
    tile_px : int
        Tile side of the local quality maps.
    block_motion : bool
        Also fit a robust affine motion to block shifts (slower; needed for crack/outlier
        detection and capture-range checks).

    Returns
    -------
    QualityReport
        Sections, maps and warnings.
    """
    from rficlib.prep.motion import block_shifts, global_shift, robust_affine_fit

    roi = pair.mask
    ref_s, ref_m = characterize_image(pair.ref, pair.intensity, roi, subset_px, tile_px)
    cur_s, cur_m = characterize_image(pair.cur, pair.intensity, None, subset_px, tile_px)
    dx, dy, peak = global_shift(pair.ref, pair.cur)
    pair_s: dict[str, Any] = {
        "translation": {
            "kind": "estimated",
            "dx_px": dx,
            "dy_px": dy,
            "peak": peak,
            "note": "image motion; drift and specimen motion are not separated",
        },
    }
    maps: dict[str, Any] = {"ref": ref_m, "cur": cur_m}
    if block_motion and min(pair.shape) >= 128:
        try:
            motion = block_shifts(pair.ref, pair.cur, shift=(round(dx), round(dy)), mask=roi)
            robust = robust_affine_fit(motion, pair.shape)
            pair_s["affine"] = {"kind": "estimated", **robust.summary()}
            maps["block_motion"] = motion
            maps["robust_affine"] = robust
        except ValueError as err:
            pair_s["affine"] = {"kind": "estimated", "error": str(err)}
    s_rel = relative_blur_sigma(pair.ref, pair.cur)
    edges = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
    f = ref_m["psd_f"]
    ratio = [
        float(
            np.nanmean(cur_m["psd"][(f >= lo) & (f < hi)])
            / np.nanmean(ref_m["psd"][(f >= lo) & (f < hi)])
        )
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]
    pair_s["blur"] = {
        "kind": "estimated",
        "relative_blur_sigma_px": s_rel,
        "note": "> 0: current image blurrier than the reference",
        "psd_ratio_cur_over_ref": {
            f"{lo:.2f}-{hi:.2f}": r for lo, hi, r in zip(edges[:-1], edges[1:], ratio, strict=True)
        },
    }
    sig_bg = ref_s["illumination"]["background_sigma_px"]
    bg_r, bg_c = background_map(pair.ref, sig_bg), background_map(pair.cur, sig_bg)
    rel = bg_c / np.maximum(bg_r, 1e-6 * pair.intensity.span)
    pair_s["illumination_change"] = {
        "kind": "estimated",
        "mean_ratio": float(rel.mean()),
        "rel_std_of_ratio": float(rel.std() / rel.mean()) if rel.mean() else float("nan"),
        "note": "background ratio current/reference without motion compensation",
    }
    pair_s["intensity_change"] = {
        "kind": "measured",
        "mean_ratio": cur_s["intensity"]["mean"] / ref_s["intensity"]["mean"]
        if ref_s["intensity"]["mean"]
        else float("nan"),
        "std_ratio": cur_s["intensity"]["std"] / ref_s["intensity"]["std"]
        if ref_s["intensity"]["std"]
        else float("nan"),
        "noise_ratio": cur_s["noise"]["sigma"] / ref_s["noise"]["sigma"]
        if ref_s["noise"]["sigma"]
        else float("nan"),
    }
    if min(pair.shape) >= 192:
        prof = row_shift_profile(pair.ref, pair.cur, (round(dx), round(dy)))
        maps["row_shift"] = prof
        res = prof["u_residual"]
        pair_s["scan_jitter"] = {
            "kind": "estimated",
            "row_band_px": 32,
            "residual_std_px": float(res.std()) if res.size else float("nan"),
            "residual_max_px": float(np.abs(res).max()) if res.size else float("nan"),
            "note": "horizontal shift of 32-row bands minus a linear trend; includes real "
            "non-affine deformation and matching noise",
        }
    report = QualityReport(
        ref_s, cur_s, pair_s, maps, [], {"subset_px": subset_px, "tile_px": tile_px}
    )
    report.warnings = quality_warnings(report)
    return report


def quality_warnings(report: QualityReport) -> list[str]:
    """Plain-language findings from a report (no thresholds hidden elsewhere)."""
    out = []
    for name in ("ref", "cur"):
        sec = getattr(report, name)
        sat = max(sec["intensity"]["frac_at_nominal_min"], sec["intensity"]["frac_at_nominal_max"])
        if sat > 1e-3:
            out.append(f"{name}: {100 * sat:.2f} % saturated/clipped pixels (no texture there).")
        if sec["contrast"]["snr"] < 5:
            out.append(f"{name}: low texture SNR {sec['contrast']['snr']:.1f}.")
        size = sec["speckle"]["size_px"]
        if np.isfinite(size) and size < 2.5:
            out.append(f"{name}: speckle {size:.1f} px is small (aliasing risk, avoid sharpening).")
        if sec["illumination"]["rel_std"] > 0.05:
            out.append(
                f"{name}: illumination varies by {100 * sec['illumination']['rel_std']:.1f} % "
                "(std/mean)."
            )
    blur = report.pair["blur"]["relative_blur_sigma_px"]
    if abs(blur) >= 0.5:
        which = "current" if blur > 0 else "reference"
        out.append(f"{which} image is blurrier (relative Gaussian sigma {abs(blur):.1f} px).")
    aff = report.pair.get("affine", {})
    if aff.get("n_rejected", 0) > 0.1 * max(aff.get("n_blocks", 1), 1):
        out.append(
            f"{aff['n_rejected']:.0f} of {aff['n_blocks']:.0f} blocks deviate from a global affine "
            "motion (crack, local deformation or failed matches)."
        )
    return out


# --------------------------------------------------------------------------------------------
# Fingerprints for sequences
# --------------------------------------------------------------------------------------------

FINGERPRINT_KEYS = ("mean", "std", "noise_sigma", "hf_share", "speckle_px")


def fingerprint(img: np.ndarray, max_side_px: int = 512) -> dict[str, float]:
    """Fast acquisition-condition fingerprint of one image (central crop).

    Returns
    -------
    dict
        ``mean``, ``std``, ``noise_sigma``, ``hf_share`` and ``speckle_px``.
    """
    crop = _central_crop(np.asarray(img, dtype=np.float64), max_side_px)
    s = noise_sigma(crop)
    return {
        "mean": float(crop.mean()),
        "std": float(crop.std()),
        "noise_sigma": float(s),
        "hf_share": band_share(crop, (0.25, 0.5)),
        "speckle_px": speckle_size_px(crop, s),
    }


DEFAULT_TOLERANCES = {
    "mean": 0.15,
    "std": 0.2,
    "noise_sigma": 0.25,
    "hf_share": 0.25,
    "speckle_px": 0.15,
}
"""Relative changes above which acquisition conditions count as changed."""


def fingerprint_change(
    calibration: dict[str, float],
    current: dict[str, float],
    tolerances: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compare a fingerprint with the calibration fingerprint.

    Returns
    -------
    dict
        ``changed`` (bool), ``reasons`` (list of str) and ``relative_change`` per key.
    """
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    rel, reasons = {}, []
    for k in FINGERPRINT_KEYS:
        a, b = calibration.get(k), current.get(k)
        if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or a == 0:
            continue
        r = float(abs(b - a) / abs(a))
        rel[k] = r
        if r > tol[k]:
            reasons.append(f"{k} changed by {100 * r:.0f} % (tolerance {100 * tol[k]:.0f} %)")
    return {"changed": bool(reasons), "reasons": reasons, "relative_change": rel}
