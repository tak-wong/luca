"""Measure the periodic seams ("artefacts") found in the ``example`` TIFF images.

At a seam the image content jumps by a fraction of a pixel: the scene position of pixel ``x`` is
``x + gap * (number of seams passed)``. Seams are fixed to the sensor while the sample moves, so a
displacement field is wrong by about ``gap`` between the position of a seam in the reference and
the position of the same seam in the deformed image. See ``knowledge/notes/tiff-artefacts.md``.

This module works on plain arrays: it finds seams, measures the jump and gives the pixel positions
that undo it. The decision whether an image pair is corrected is made in
:mod:`rficlib.prep.artefacts`. A *seam phase* is the index, modulo the period, of the first pixel
after the seam.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, median_filter

PERIOD_PX = 128
"""Seam spacing in the ``example`` TIFFs."""

_MAX_LINE_SCORE = 10.0
"""Largest robust score of one line, so that a single strong edge (for example the border of a data
bar) cannot look like a periodic seam or hide one. Single seams in the TIFFs score about 5."""


@dataclass(frozen=True)
class SeamContrast:
    """Strongest periodic seam of one image along one axis.

    Attributes
    ----------
    phase : int
        Index modulo the period of the first pixel after the seam.
    excess : float
        Relative increase of the mean absolute neighbour difference at the seams.
    z : float
        Mean robust z-score at this phase times the square root of the number of seams. Without a
        periodic seam, the strongest of 128 phases reaches about 3.
    """

    phase: int
    excess: float
    z: float


@dataclass(frozen=True)
class Seams:
    """Strongest periodic seams of one image along one axis, over several periods.

    Attributes
    ----------
    period_px, phase : int
        Spacing and phase of the seams.
    excess, z : float
        As in :class:`SeamContrast`.
    visible_fraction : float
        Share of the single seams whose neighbour difference is above its surroundings (about 0.5
        by chance).
    n_seams : int
        Number of seams of this phase in the image.
    """

    period_px: int
    phase: int
    excess: float
    z: float
    visible_fraction: float
    n_seams: int


@dataclass(frozen=True)
class StripDisplacement:
    """Residual displacement along one axis, folded modulo the period.

    Attributes
    ----------
    fold_px : np.ndarray
        Mean residual displacement (px) per phase, reference coordinates.
    strip_px : float
        Mean of ``fold_px`` inside the strip between both seam positions.
    rest_rms_px : float
        Standard deviation of ``fold_px`` outside the strip.
    per_seam_px : np.ndarray
        Mean residual displacement (px) in the strip of each single seam.
    """

    fold_px: np.ndarray
    strip_px: float
    rest_rms_px: float
    per_seam_px: np.ndarray


def seam_contrast(
    img: np.ndarray, axis: int, period_px: int = PERIOD_PX, baseline_px: int = 31
) -> SeamContrast:
    """Find the strongest periodic seam from the absolute differences of neighbouring pixels.

    Parameters
    ----------
    img : np.ndarray
        2-D image without a data bar.
    axis : int
        1 for seams between columns, 0 for seams between rows.
    period_px : int
        Seam spacing in px.
    baseline_px : int
        Window of the running median that removes slow changes (odd).

    Returns
    -------
    SeamContrast
        Phase, relative excess and z-score of the strongest phase.
    """
    f = _fold_contrast(img, axis, period_px, baseline_px)
    best = int(np.argmax(f.z))
    return SeamContrast(best, f.excess(best), float(f.z[best]))


@dataclass(frozen=True)
class _Fold:
    """Neighbour differences of one image folded modulo a period."""

    phase: np.ndarray  # phase of every neighbour pair
    residual: np.ndarray  # mean absolute difference minus its running median
    baseline: np.ndarray
    z: np.ndarray  # per phase

    def excess(self, phase: int) -> float:
        at = self.phase == phase
        base = self.baseline[at]
        return float(np.mean(self.residual[at] / base)) if np.all(base > 0) else 0.0


def _fold_contrast(img: np.ndarray, axis: int, period_px: int, baseline_px: int = 31) -> _Fold:
    profile = np.abs(np.diff(np.asarray(img, dtype=np.float64), axis=axis)).mean(axis=1 - axis)
    baseline = median_filter(profile, baseline_px, mode="nearest")
    residual = profile - baseline
    mad = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    phase = (np.arange(profile.size) + 1) % period_px
    count = np.bincount(phase, minlength=period_px)
    z = np.zeros(period_px)
    if mad > 0:  # 0: image without texture
        score = np.clip(residual / mad, -_MAX_LINE_SCORE, _MAX_LINE_SCORE)
        summed = np.bincount(phase, score, minlength=period_px)
        z = summed / np.sqrt(np.maximum(count, 1))
    return _Fold(phase, residual, baseline, z)


def find_seams(
    img: np.ndarray, axis: int, periods_px: Sequence[int] = (PERIOD_PX,), min_seams: int = 4
) -> Seams | None:
    """Strongest periodic seams over several periods; the caller judges whether ``z`` is enough.

    Parameters
    ----------
    img : np.ndarray
        2-D image without a data bar.
    axis : int
        1 for seams between columns, 0 for seams between rows.
    periods_px : sequence of int
        Seam spacings to try. Seams with a period of 128 px also show up at 64 and 256 px, but
        weaker, so the largest z gives the right one.
    min_seams : int
        Periods with fewer seams in the image are skipped.

    Returns
    -------
    Seams or None
        ``None`` if the image is too small for all periods.
    """
    best: Seams | None = None
    for period in periods_px:
        if np.shape(img)[axis] < min_seams * period:
            continue
        f = _fold_contrast(img, axis, period)
        phase = int(np.argmax(f.z))
        if best is None or f.z[phase] > best.z:
            at = f.residual[f.phase == phase]
            best = Seams(
                period, phase, f.excess(phase), float(f.z[phase]), float(np.mean(at > 0)), at.size
            )
    return best


def seam_z(img: np.ndarray, axis: int, period_px: int, phase: int) -> float:
    """z-score of seams at a known period and phase (about 0 +- 1 if there are none)."""
    return float(_fold_contrast(img, axis, period_px).z[phase])


def seam_positions(n: int, phase: int, period_px: int = PERIOD_PX) -> np.ndarray:
    """Indices of the first pixel after every seam in an image of ``n`` columns or rows."""
    return np.arange(phase or period_px, n, period_px)


def respaced_positions(n: int, phase: int, gap_px: float, period_px: int = PERIOD_PX) -> np.ndarray:
    """Raw pixel positions to sample so that the output is evenly spaced in the scene.

    Parameters
    ----------
    n : int
        Number of columns or rows.
    phase, period_px : int
        Seam phase and spacing.
    gap_px : float
        Scene content missing at every seam in px (negative: repeated), above -1.

    Returns
    -------
    np.ndarray
        ``n`` raw positions, starting at 0. The corrected image has as many pixels as the raw one,
        so with a positive gap the last ``gap_px * n_seams`` px of the scene are cut off; with a
        negative gap the last positions stay at ``n - 1``.
    """
    if gap_px <= -1:
        raise ValueError(f"gap_px must be above -1, got {gap_px}.")
    x = np.arange(n, dtype=np.float64)
    scene = x + gap_px * np.floor((x - phase) / period_px + 1)
    return np.interp(x, scene - scene[0], x)


def strip_range(seam_phase: int, shift_px: float) -> tuple[int, int]:
    """Phases between a seam in the reference and the same seam in the deformed image.

    Parameters
    ----------
    seam_phase : int
        Phase of the seam, equal in both images.
    shift_px : float
        Displacement of the deformed image along this axis in px (u for columns, v for rows).

    Returns
    -------
    tuple of int
        Half-open range ``(start, stop)`` in reference coordinates; ``start`` may be negative.
    """
    other = seam_phase - round(shift_px)
    return min(seam_phase, other), max(seam_phase, other)


def _gradient_products(
    ref: np.ndarray, cur: np.ndarray, u_px: np.ndarray, v_px: np.ndarray, smooth_px: float
) -> list[np.ndarray]:
    """Terms of the 2 x 2 least-squares system for the displacement left after the base field."""
    ref_s = gaussian_filter(np.asarray(ref, dtype=np.float64), smooth_px)
    cur_s = gaussian_filter(np.asarray(cur, dtype=np.float64), smooth_px)
    yy, xx = np.mgrid[0 : ref.shape[0], 0 : ref.shape[1]].astype(np.float64)
    warped = map_coordinates(cur_s, [yy + v_px, xx + u_px], order=3, mode="nearest")
    gy, gx = np.gradient((ref_s + warped) / 2)
    diff = ref_s - warped
    return [gx * gx, gx * gy, gy * gy, gx * diff, gy * diff]


def residual_profiles(
    ref: np.ndarray,
    cur: np.ndarray,
    u_px: np.ndarray,
    v_px: np.ndarray,
    region: tuple[slice, slice],
    smooth_px: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Displacement left over after a smooth base field, by gradient least squares.

    The deformed image is warped back with the base field; one residual (u, v) is then fitted per
    column (for u) and per row (for v), using all pixels of that column or row in ``region``.

    Parameters
    ----------
    ref, cur : np.ndarray
        Reference and deformed image, same shape.
    u_px, v_px : np.ndarray
        Smooth base field in px, finite everywhere; ``ref(x, y)`` matches ``cur(x + u, y + v)``.
    region : tuple of slice
        Rows and columns to use, away from cracks and marks.
    smooth_px : float
        Gaussian smoothing of both images before taking gradients.

    Returns
    -------
    tuple of np.ndarray
        Residual u per column and residual v per row of ``region``, in px.
    """
    products = [p[region] for p in _gradient_products(ref, cur, u_px, v_px, smooth_px)]

    def solve(axis: int) -> tuple[np.ndarray, np.ndarray]:
        sxx, sxy, syy, sxd, syd = (gaussian_filter1d(p.sum(axis=axis), 1.0) for p in products)
        det = sxx * syy - sxy**2
        return (syy * sxd - sxy * syd) / det, (sxx * syd - sxy * sxd) / det

    return solve(0)[0], solve(1)[1]


def strip_displacement(
    residual_px: np.ndarray,
    positions_px: np.ndarray,
    seam_phase: int,
    shift_px: float,
    period_px: int = PERIOD_PX,
    margin_px: int = 3,
) -> StripDisplacement:
    """Fold a residual profile modulo the period and average it inside the seam strips.

    Parameters
    ----------
    residual_px : np.ndarray
        Displacement profile along one axis, for example from :func:`residual_profiles`. Slow
        changes are removed with a running median.
    positions_px : np.ndarray
        Raw sensor coordinate (column or row) of every profile entry in the reference image.
    seam_phase : int
        Phase of the seam (see :func:`seam_contrast`).
    shift_px : float
        Global displacement along this axis in px; the strip is this wide.
    period_px : int
        Seam spacing in px.
    margin_px : int
        Px left out at both strip edges, where the measurement blends inside and outside.

    Returns
    -------
    StripDisplacement
        Fold, strip mean, scatter elsewhere and the value of every single seam.

    Raises
    ------
    ValueError
        If the strip is too narrow for the margin.
    """
    start, stop = strip_range(seam_phase, shift_px)
    width = stop - start
    if width <= 2 * margin_px:
        raise ValueError(f"shift {shift_px} px is too small for a margin of {margin_px} px.")
    residual = residual_px - median_filter(residual_px, period_px // 2 + 1, mode="nearest")
    rel = np.round(positions_px).astype(int) - start  # 0 at the start of a strip
    offset, seam = rel % period_px, rel // period_px
    fold = np.array([residual[offset == k].mean() for k in range(period_px)])
    inside = (offset >= margin_px) & (offset < width - margin_px)
    n_full = width - 2 * margin_px
    seams = [s for s in np.unique(seam) if np.sum(inside & (seam == s)) >= n_full - 1]
    return StripDisplacement(
        fold_px=np.roll(fold, start % period_px),
        strip_px=float(fold[margin_px : width - margin_px].mean()),
        rest_rms_px=float(fold[width + 2 * margin_px : period_px - 2 * margin_px].std()),
        per_seam_px=np.array([residual[inside & (seam == s)].mean() for s in seams]),
    )


def seam_jumps(
    ref: np.ndarray,
    cur: np.ndarray,
    u_px: np.ndarray,
    v_px: np.ndarray,
    seams: dict[int, np.ndarray],
    *,
    mask: np.ndarray | None = None,
    band_px: int = 128,
    smooth_px: float = 1.0,
    margin_px: int = 3,
    side_px: int = 16,
) -> dict[int, np.ndarray]:
    """Jump of the image content at every single seam, measured without a network.

    Between the position of a seam in the reference and in the deformed image, the displacement is
    off by the jump. It is measured there relative to both sides of this strip, separately in bands
    across the seam, so that cracks or marks disturb only some of the values. The strip width
    follows the local displacement.

    Parameters
    ----------
    ref, cur : np.ndarray
        Reference and deformed image, same shape.
    u_px, v_px : np.ndarray
        Smooth base field in px, finite everywhere; ``ref(x, y)`` matches ``cur(x + u, y + v)``.
    seams : dict
        Axis (1: between columns, 0: between rows) -> positions from :func:`seam_positions`.
    mask : np.ndarray, optional
        Pixels of the reference to use.
    band_px : int
        Height (column seams) or width (row seams) of a band.
    smooth_px : float
        Gaussian smoothing of both images before taking gradients.
    margin_px, side_px : int
        Px left out at both strip edges; the sides extend from there to ``side_px``.

    Returns
    -------
    dict
        Axis -> array (bands, seams) in px, positive where scene content is missing. NaN where the
        strip is narrower than ``2 * margin_px + 2`` px, or too little of the band is usable.
    """
    rows, cols = ref.shape
    yy, xx = np.ogrid[0:rows, 0:cols]
    xc, yc = xx + u_px, yy + v_px
    use = (xc >= 2) & (xc <= cols - 3) & (yc >= 2) & (yc <= rows - 3)
    if mask is not None:
        use &= mask
    products = [p * use for p in _gradient_products(ref, cur, u_px, v_px, smooth_px)]
    out: dict[int, np.ndarray] = {}
    for axis, positions in seams.items():
        along = u_px if axis == 1 else v_px.T
        turned = [p if axis == 1 else p.T for p in (*products, use.astype(np.float64))]
        n_bands, n = turned[0].shape[0] // band_px, turned[0].shape[1]
        sums = [p[: n_bands * band_px].reshape(n_bands, band_px, n).sum(axis=1) for p in turned]
        sxx, sxy, syy, sxd, syd = (gaussian_filter1d(p, 1.0, axis=1) for p in sums[:5])
        det = sxx * syy - sxy**2
        num = syy * sxd - sxy * syd if axis == 1 else sxx * syd - sxy * sxd
        good = (sums[5] >= 0.5 * band_px) & (det > 0)
        res = np.where(good, num / np.where(det > 0, det, 1.0), np.nan)
        gaps = np.full((n_bands, len(positions)), np.nan)
        for b in range(n_bands):
            for j, s in enumerate(positions):
                shift = float(along[b * band_px + band_px // 2, s])
                lo, hi = sorted((int(s), round(s - shift)))
                if hi - lo < 2 * margin_px + 2 or lo < side_px or hi + side_px > n:
                    continue
                inside = res[b, lo + margin_px : hi - margin_px].mean()
                left = res[b, lo - side_px : lo - margin_px]
                right = res[b, hi + margin_px : hi + side_px]
                gaps[b, j] = -np.sign(shift) * (inside - np.r_[left, right].mean())
        out[axis] = gaps
    return out


def median_jump(gaps_px: np.ndarray) -> tuple[float, float, int]:
    """Median jump, its standard error (from the MAD) and the number of values used."""
    values = gaps_px[np.isfinite(gaps_px)]
    if values.size == 0:
        return float("nan"), float("nan"), 0
    med = float(np.median(values))
    mad = 1.4826 * float(np.median(np.abs(values - med)))
    return med, 1.2533 * mad / float(np.sqrt(values.size)), int(values.size)
