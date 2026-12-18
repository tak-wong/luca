"""Global and block-wise motion estimation (diagnostics and registration support).

These estimates describe *image* motion. They do not distinguish acquisition drift from physical
specimen motion; that distinction needs extra information (fiducials on the frame, stage
read-outs, or a static reference region) and is never made implicitly here.

Displacements follow :mod:`rficlib.prep.data`: ``ref(x) ≈ cur(x + d)``.
The robust affine fit is the method of notebook 004 (block phase correlation, iterative
median + k·MAD outlier rejection), moved into the library with tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rficlib.align import estimate_shift_px
from rficlib.fields import AffineFit


def _parabolic_vertex(cm: float, c0: float, cp: float) -> float:
    den = cm - 2.0 * c0 + cp
    return 0.0 if den == 0 else 0.5 * (cm - cp) / den


def phase_correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Sub-pixel translation between two equally sized patches by phase correlation.

    A Hann window suppresses border effects; the sub-pixel position comes from a parabola
    through the peak and its neighbours (bias up to a few hundredths of a px; adequate for
    diagnostics and initial guesses, not for final measurements).

    Parameters
    ----------
    a, b : np.ndarray
        2-D patches of equal shape.

    Returns
    -------
    tuple
        ``(dx, dy, peak)`` with ``b(x) ≈ a(x - d)``, i.e. ``a(x) ≈ b(x + d)``, and the
        normalised peak height in (0, 1] (noise-only peaks are ~0.01 or lower).
    """
    if a.shape != b.shape:
        raise ValueError(f"patch shapes differ: {a.shape} vs {b.shape}.")
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    cross = np.conj(fa) * fb
    c = np.fft.ifft2(cross / (np.abs(cross) + 1e-12)).real
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    fy = _parabolic_vertex(c[(iy - 1) % h, ix], c[iy, ix], c[(iy + 1) % h, ix])
    fx = _parabolic_vertex(c[iy, (ix - 1) % w], c[iy, ix], c[iy, (ix + 1) % w])
    dy = iy if iy < h // 2 else iy - h
    dx = ix if ix < w // 2 else ix - w
    return float(dx + fx), float(dy + fy), float(c[iy, ix])


def refine_translation(
    ref: np.ndarray,
    cur: np.ndarray,
    d0: tuple[float, float],
    max_side_px: int = 1024,
    border_px: int = 8,
    max_iter: int = 30,
    tol_px: float = 1e-4,
) -> tuple[float, float, int]:
    """Least-squares sub-pixel refinement of a global translation (inverse-compositional
    Gauss-Newton, zero-mean normalised intensities, cubic B-spline sampling of ``cur``).

    Minimises ``sum_x [g(x + d) - f(x)]^2`` over a central reference window of at most
    ``max_side_px`` per side, where ``f``/``g`` are the reference/current window normalised to
    zero mean and equal energy (insensitive to offset and gain changes). Under deformation the
    result is the least-squares average translation of the window.

    Returns
    -------
    tuple
        ``(dx, dy, iterations)``; the start value if the problem is degenerate (no texture).
    """
    from scipy import ndimage as ndi

    f_all = np.asarray(ref, dtype=np.float64)
    rows, cols = f_all.shape
    side_h, side_w = min(rows, max_side_px), min(cols, max_side_px)
    wy0, wx0 = (rows - side_h) // 2, (cols - side_w) // 2
    f = f_all[wy0 : wy0 + side_h, wx0 : wx0 + side_w]
    gy, gx = np.gradient(f)
    # current-image window large enough for the shifted reference window
    m = int(np.ceil(max(abs(d0[0]), abs(d0[1])))) + 3
    cy0, cx0 = max(0, wy0 - m), max(0, wx0 - m)
    cy1, cx1 = min(rows, wy0 + side_h + m), min(cols, wx0 + side_w + m)
    coef = ndi.spline_filter(
        np.asarray(cur, dtype=np.float64)[cy0:cy1, cx0:cx1], order=3, mode="mirror"
    )
    yy, xx = np.mgrid[wy0 : wy0 + side_h, wx0 : wx0 + side_w].astype(np.float64)
    inner = np.zeros(f.shape, bool)
    inner[border_px:-border_px, border_px:-border_px] = True
    d = np.array([float(d0[0]), float(d0[1])])
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 - iteration count is returned
        xs, ys = xx + d[0], yy + d[1]
        ok = inner & (xs >= cx0 + 1) & (xs <= cx1 - 2) & (ys >= cy0 + 1) & (ys <= cy1 - 2)
        if ok.sum() < 64:
            return float(d0[0]), float(d0[1]), 0
        g = ndi.map_coordinates(
            coef, [ys[ok] - cy0, xs[ok] - cx0], order=3, mode="mirror", prefilter=False
        )
        fo = f[ok]
        fz, gz = fo - fo.mean(), g - g.mean()
        eg = float((gz**2).sum())
        if eg <= 0:
            return float(d0[0]), float(d0[1]), 0
        e = gz * np.sqrt(float((fz**2).sum()) / eg) - fz
        jac = np.stack([gx[ok], gy[ok]], axis=1)
        hess = jac.T @ jac
        if np.linalg.cond(hess) > 1e12:
            return float(d0[0]), float(d0[1]), 0
        step = -np.linalg.solve(hess, jac.T @ e)
        d += step
        if np.abs(step).max() < tol_px:
            break
    return float(d[0]), float(d[1]), it


def global_shift(
    ref: np.ndarray, cur: np.ndarray, max_side_px: int = 1024
) -> tuple[float, float, float]:
    """Global sub-pixel translation of the current image relative to the reference.

    The integer shift comes from :func:`rficlib.align.estimate_shift_px` (phase correlation on
    a central crop); the sub-pixel part from :func:`refine_translation` (Gauss-Newton on a
    central window; about 1e-3 px on noise-free speckle, a few 1e-3 px with noise).

    Returns
    -------
    tuple
        ``(dx, dy, peak)`` with ``ref(x) ≈ cur(x + d)`` and the integer phase-correlation peak.
    """
    dx0, dy0, peak = estimate_shift_px(ref, cur, max_side_px)
    dx, dy, _ = refine_translation(ref, cur, (float(dx0), float(dy0)), max_side_px=max_side_px)
    if (
        abs(dx - dx0) > 1.5 or abs(dy - dy0) > 1.5
    ):  # refinement left the integer basin: keep the integer estimate
        return float(dx0), float(dy0), peak
    return dx, dy, peak


@dataclass
class BlockMotion:
    """Translations of overlapping blocks.

    Attributes
    ----------
    x, y : np.ndarray
        Block centres on the reference grid (px).
    u, v : np.ndarray
        Block displacement (px), ``ref(x) ≈ cur(x + d)``.
    peak : np.ndarray
        Phase-correlation peak height per block (match quality).
    block_px : int
        Block side.
    """

    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    peak: np.ndarray
    block_px: int

    def __len__(self) -> int:
        return int(self.x.size)


def block_shifts(
    ref: np.ndarray,
    cur: np.ndarray,
    block_px: int | None = None,
    step_px: int | None = None,
    shift: tuple[int, int] | None = None,
    mask: np.ndarray | None = None,
    min_mask_fraction: float = 0.9,
) -> BlockMotion:
    """Translations of overlapping blocks after removing a global integer shift.

    Parameters
    ----------
    ref, cur : np.ndarray
        Images of equal shape.
    block_px : int, optional
        Block side; default 256 px for images of at least 1024 px, else 128 px (64 px below
        384 px).
    step_px : int, optional
        Block spacing; default half the block side.
    shift : tuple of int, optional
        Global integer shift (dx, dy); estimated if omitted.
    mask : np.ndarray, optional
        ROI on the reference grid; blocks with less than ``min_mask_fraction`` valid pixels are
        skipped.
    min_mask_fraction : float
        See ``mask``.

    Returns
    -------
    BlockMotion
        One entry per block fully inside both images.
    """
    if ref.shape != cur.shape:
        raise ValueError(f"shapes differ: {ref.shape} vs {cur.shape}.")
    side = min(ref.shape)
    if block_px is None:
        block_px = 256 if side >= 1024 else (128 if side >= 384 else 64)
    step_px = step_px or block_px // 2
    if shift is None:
        dx, dy, _ = estimate_shift_px(ref, cur)
    else:
        dx, dy = int(shift[0]), int(shift[1])
    rows, cols = ref.shape
    out = []
    for y0 in range(0, rows - block_px + 1, step_px):
        for x0 in range(0, cols - block_px + 1, step_px):
            ys, xs = y0 + dy, x0 + dx
            if ys < 0 or xs < 0 or ys + block_px > rows or xs + block_px > cols:
                continue
            if mask is not None:
                frac = mask[y0 : y0 + block_px, x0 : x0 + block_px].mean()
                if frac < min_mask_fraction:
                    continue
            bx, by, peak = phase_correlation(
                ref[y0 : y0 + block_px, x0 : x0 + block_px].astype(np.float64),
                cur[ys : ys + block_px, xs : xs + block_px].astype(np.float64),
            )
            out.append((x0 + (block_px - 1) / 2, y0 + (block_px - 1) / 2, bx + dx, by + dy, peak))
    arr = np.asarray(out, dtype=np.float64).reshape(-1, 5)
    return BlockMotion(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], block_px)


@dataclass
class RobustAffine:
    """Result of :func:`robust_affine_fit`.

    Attributes
    ----------
    fit : AffineFit
        Affine displacement ``t + G (x - c)`` fitted to the kept blocks.
    keep : np.ndarray
        Boolean per block, ``False`` for rejected outliers (non-affine local motion such as a
        crack, or failed matches).
    residual_px : np.ndarray
        Distance between block displacement and fit, per block.
    """

    fit: AffineFit
    keep: np.ndarray
    residual_px: np.ndarray

    @property
    def n_rejected(self) -> int:
        """Number of rejected blocks."""
        return int((~self.keep).sum())

    def summary(self) -> dict[str, float]:
        """Translation, rotation, mean strain and residual statistics."""
        exx, eyy, exy = self.fit.strain
        kept = self.residual_px[self.keep]
        return {
            "translation_x_px": float(self.fit.translation_px[0]),
            "translation_y_px": float(self.fit.translation_px[1]),
            "rotation_mrad": 1e3 * self.fit.rotation_rad,
            "exx": exx,
            "eyy": eyy,
            "exy": exy,
            "n_blocks": float(self.keep.size),
            "n_rejected": float(self.n_rejected),
            "kept_residual_rms_px": float(np.sqrt(np.mean(kept**2))) if kept.size else np.nan,
            "max_rejected_residual_px": float(self.residual_px[~self.keep].max())
            if self.n_rejected
            else 0.0,
        }


def robust_affine_fit(
    motion: BlockMotion,
    shape: tuple[int, int],
    k_mad: float = 3.0,
    n_iter: int = 10,
    min_peak: float = 0.0,
    floor_px: float = 0.05,
) -> RobustAffine:
    """Fit an affine field to block displacements with iterative outlier rejection.

    Blocks whose residual exceeds ``median + k_mad * 1.4826 * MAD`` (at least ``floor_px``) are
    dropped and the fit is repeated until the kept set no longer changes.

    Parameters
    ----------
    motion : BlockMotion
        Block displacements.
    shape : tuple of int
        Image shape; the fit is centred on the image centre.
    k_mad : float
        Rejection threshold in robust standard deviations.
    n_iter : int
        Maximum number of rejection rounds.
    min_peak : float
        Blocks with a lower phase-correlation peak are rejected from the start.
    floor_px : float
        Minimum rejection threshold in px.

    Returns
    -------
    RobustAffine
        The fit, kept-block flags and residuals.

    Raises
    ------
    ValueError
        If fewer than three blocks are available.
    """
    n = len(motion)
    if n < 3:
        raise ValueError(f"need at least 3 blocks for an affine fit, got {n}.")
    center = ((shape[1] - 1) / 2, (shape[0] - 1) / 2)
    a = np.stack([np.ones(n), motion.x - center[0], motion.y - center[1]], axis=1)
    d = np.stack([motion.u, motion.v], axis=1)
    keep = motion.peak >= min_peak
    if keep.sum() < 3:
        keep = np.ones(n, dtype=bool)
    for _ in range(n_iter):
        coef, *_ = np.linalg.lstsq(a[keep], d[keep], rcond=None)
        res = np.hypot(*(d - a @ coef).T)
        med = np.median(res[keep])
        mad = 1.4826 * np.median(np.abs(res[keep] - med))
        new_keep = (res <= max(med + k_mad * mad, floor_px)) & (motion.peak >= min_peak)
        if new_keep.sum() < max(3, min(6, n)) or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    coef, *_ = np.linalg.lstsq(a[keep], d[keep], rcond=None)
    res = np.hypot(*(d - a @ coef).T)
    gradient = np.array([[coef[1, 0], coef[2, 0]], [coef[1, 1], coef[2, 1]]])
    fit = AffineFit((float(coef[0, 0]), float(coef[0, 1])), gradient, center)
    return RobustAffine(fit, keep, res)
