"""Module F (backends): interchangeable displacement estimators.

All estimators implement :class:`DisplacementEstimator`: given a (processed) image pair and
measurement points in that pair's reference coordinates, they return a :class:`FieldEstimate`
with ``ref(x) ≈ cur(x + d)``.

Backends and their limitations
------------------------------
``subset_dic``
    Classical local DIC: integer ZNCC search (batched FFT) followed by inverse-compositional
    Gauss-Newton (IC-GN) refinement with a first-order (affine) or zero-order shape function,
    the ZNSSD criterion and cubic B-spline interpolation. The reference for accuracy in this
    framework. Smooths the field over the subset; cannot represent a displacement jump inside
    a subset (points on a crack fail or are biased).
``tvl1`` / ``ilk``
    Dense optical flow from scikit-image (TV-L1 and iterative Lucas-Kanade). Fast and dense,
    but not designed for 0.01 px accuracy: regularisation biases small-scale deformation and
    errors are generally larger than subset DIC. Use for robustness checks, not as accuracy
    reference.
``global``
    One global translation (phase correlation); a diagnostic, not a field estimator.
``dictr``
    The pretrained DICTr network via :mod:`rficlib.dictr` (zero-shot, 8-bit-scaled input,
    integer pre-shift, tiled). Requires the staged model (ADR 0003); slow on CPU.

None of the backends is assumed equivalent to another; the preprocessing that is best for one
need not be best for another, so calibrate with the estimator that will be used downstream.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from scipy import ndimage as ndi

from rficlib.prep.data import IntensityMapping
from rficlib.prep.quality import gradients


@dataclass
class FieldEstimate:
    """Displacements at measurement points.

    Attributes
    ----------
    points_xy : np.ndarray
        (N, 2) point coordinates (x, y) in the images passed to the estimator.
    u, v : np.ndarray
        (N,) displacement in px of those images.
    quality : np.ndarray
        (N,) match quality (ZNCC for subset DIC, ``nan`` if not available).
    valid : np.ndarray
        (N,) boolean, ``True`` where the estimate is trusted by the backend's own criteria.
    runtime_s : float
        Wall-clock time of the estimation.
    info : dict
        Backend-specific diagnostics (iterations, convergence, dense fields...).
    """

    points_xy: np.ndarray
    u: np.ndarray
    v: np.ndarray
    quality: np.ndarray
    valid: np.ndarray
    runtime_s: float
    info: dict[str, Any] = field(default_factory=dict)


class DisplacementEstimator(ABC):
    """Interface of all displacement backends."""

    name: ClassVar[str]
    limitations: ClassVar[str]
    #: Whether the backend estimates and removes the global integer shift itself when no
    #: initial guess is given; then only the motion *relative* to that shift must lie within
    #: :attr:`capture_range_px`.
    handles_global_shift: ClassVar[bool] = False

    @abstractmethod
    def estimate(
        self,
        ref: np.ndarray,
        cur: np.ndarray,
        points_xy: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        intensity: IntensityMapping | None = None,
        init_uv: np.ndarray | None = None,
        pixel_scale: float = 1.0,
    ) -> FieldEstimate:
        """Estimate displacements at ``points_xy`` (N, 2) with ``ref(x) ≈ cur(x + d)``.

        ``pixel_scale`` is the number of original px per px of the images passed in (> 1 after
        downsampling). Backends with a spatial window (subset, radius) shrink it accordingly, so
        that preprocessing does not silently change their spatial resolution in original px.
        """

    @abstractmethod
    def config(self) -> dict[str, Any]:
        """Parameters of the backend (for provenance)."""

    @property
    def capture_range_px(self) -> float:
        """Largest displacement (px) the backend can find around its starting point.

        The starting point is zero, or the global integer shift for backends with
        :attr:`handles_global_shift`. Used by the agent to decide whether an integer registration
        step is needed. Default: unlimited.
        """
        return math.inf

    def describe(self) -> dict[str, Any]:
        """Name, parameters and limitations."""
        return {"name": self.name, "params": self.config(), "limitations": self.limitations}


# --------------------------------------------------------------------------------------------
# Subset DIC (IC-GN)
# --------------------------------------------------------------------------------------------


def _integral_box_sums(w: np.ndarray, size: int) -> np.ndarray:
    """Sums over all ``size x size`` windows of a batch (N, L, L) -> (N, L-size+1, L-size+1)."""
    ii = np.zeros((w.shape[0], w.shape[1] + 1, w.shape[2] + 1))
    ii[:, 1:, 1:] = w.cumsum(1).cumsum(2)
    return ii[:, size:, size:] - ii[:, :-size, size:] - ii[:, size:, :-size] + ii[:, :-size, :-size]


def zncc_integer_search(
    ref: np.ndarray,
    cur: np.ndarray,
    centers: np.ndarray,
    guess: np.ndarray,
    subset_px: int,
    radius_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integer-pixel ZNCC search around an initial guess for many subsets (batched FFT).

    Parameters
    ----------
    ref, cur : np.ndarray
        Images.
    centers : np.ndarray
        (N, 2) integer subset centres (x, y) in the reference.
    guess : np.ndarray
        (N, 2) integer initial displacements.
    subset_px : int
        Odd subset side.
    radius_px : int
        Search radius around the guess.

    Returns
    -------
    tuple of np.ndarray
        ``(d, peak)``: integer displacement (N, 2) and the ZNCC at the peak (N,).
    """
    h, r = subset_px // 2, radius_px
    size = subset_px + 2 * r
    pad = h + r + int(np.abs(guess).max(initial=0)) + 2
    cur_p = np.pad(cur.astype(np.float64), pad, mode="reflect")
    ref_p = np.pad(ref.astype(np.float64), h + 1, mode="reflect")
    n = centers.shape[0]
    oy, ox = np.mgrid[0:subset_px, 0:subset_px]
    ty = centers[:, 1, None, None] - h + oy + h + 1
    tx = centers[:, 0, None, None] - h + ox + h + 1
    tmpl = ref_p[ty, tx]
    tmpl = tmpl - tmpl.mean(axis=(1, 2), keepdims=True)
    tnorm = np.sqrt((tmpl**2).sum(axis=(1, 2)))
    wy0 = centers[:, 1] + guess[:, 1] - h - r + pad
    wx0 = centers[:, 0] + guess[:, 0] - h - r + pad
    gy, gx = np.mgrid[0:size, 0:size]
    win = cur_p[wy0[:, None, None] + gy, wx0[:, None, None] + gx]
    tpad = np.zeros((n, size, size))
    tpad[:, :subset_px, :subset_px] = tmpl
    corr = np.fft.irfft2(np.conj(np.fft.rfft2(tpad)) * np.fft.rfft2(win), s=(size, size))
    num = corr[:, : 2 * r + 1, : 2 * r + 1]
    s1 = _integral_box_sums(win, subset_px)
    s2 = _integral_box_sums(win * win, subset_px)
    var = np.clip(s2 - s1 * s1 / subset_px**2, 0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        zncc = num / (tnorm[:, None, None] * np.sqrt(var))
    zncc = np.nan_to_num(zncc, nan=-1.0)
    flat = zncc.reshape(n, -1)
    k = flat.argmax(axis=1)
    peak = flat[np.arange(n), k]
    dy, dx = np.unravel_index(k, (2 * r + 1, 2 * r + 1))
    d = np.stack([guess[:, 0] + dx - r, guess[:, 1] + dy - r], axis=1)
    return d.astype(np.int64), peak


class SubsetDIC(DisplacementEstimator):
    """Local subset DIC with IC-GN refinement (vectorised over all points).

    Parameters
    ----------
    subset_px : int
        Odd subset side in px.
    search_px : int
        Radius of the integer ZNCC search around the initial guess (0: no search).
    shape_function : str
        ``"affine"`` (first order, 6 parameters) or ``"translation"`` (zero order).
    max_iter : int
        Maximum IC-GN iterations.
    tol_px : float
        Convergence threshold on the parameter update, with gradient terms weighted by the
        subset half-width (px).
    zncc_min : float
        Minimum final ZNCC for a point to be valid.
    min_mask_fraction : float
        Minimum fraction of a reference subset inside the ROI.
    """

    name = "subset_dic"
    handles_global_shift = True  # starts from the global integer shift (no initial guess)
    limitations = (
        "Field is averaged over the subset; displacement jumps inside a subset are not "
        "represented; accuracy depends on speckle, noise and subset size."
    )

    def __init__(
        self,
        subset_px: int = 31,
        search_px: int = 6,
        shape_function: str = "affine",
        max_iter: int = 40,
        tol_px: float = 1e-3,
        zncc_min: float = 0.6,
        min_mask_fraction: float = 0.9,
    ):
        if subset_px < 7 or subset_px % 2 == 0:
            raise ValueError(f"subset_px must be odd and >= 7, got {subset_px}.")
        if shape_function not in ("affine", "translation"):
            raise ValueError("shape_function must be 'affine' or 'translation'.")
        self.subset_px = subset_px
        self.search_px = int(search_px)
        self.shape_function = shape_function
        self.max_iter = int(max_iter)
        self.tol_px = float(tol_px)
        self.zncc_min = float(zncc_min)
        self.min_mask_fraction = float(min_mask_fraction)

    def config(self) -> dict[str, Any]:
        return {
            "subset_px": self.subset_px,
            "search_px": self.search_px,
            "shape_function": self.shape_function,
            "max_iter": self.max_iter,
            "tol_px": self.tol_px,
            "zncc_min": self.zncc_min,
            "min_mask_fraction": self.min_mask_fraction,
            "interpolation": "cubic B-spline",
            "criterion": "ZNSSD (IC-GN)",
            "gradient": "4th-order central difference",
        }

    def margin_px(self) -> int:
        """Distance from the border needed for a point to be measurable."""
        return self.subset_px // 2 + self.search_px + 3

    @property
    def capture_range_px(self) -> float:
        """Integer search radius around the global shift, or about a quarter subset (no search)."""
        return float(self.search_px) if self.search_px > 0 else self.subset_px / 4.0

    def scaled_windows(self, pixel_scale: float = 1.0) -> tuple[int, int]:
        """Subset side and search radius in processed px for ``pixel_scale`` original px/px.

        Keeps the subset (approximately) the same size in original px, so that downsampling
        does not silently change the spatial resolution of the measurement.
        """
        if pixel_scale <= 0:
            raise ValueError(f"pixel_scale must be positive, got {pixel_scale}.")
        subset = int(round(self.subset_px / pixel_scale))
        subset = max(7, subset + (1 - subset % 2))
        search = max(2, int(round(self.search_px / pixel_scale))) if self.search_px > 0 else 0
        return subset, search

    def estimate(
        self,
        ref: np.ndarray,
        cur: np.ndarray,
        points_xy: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        intensity: IntensityMapping | None = None,
        init_uv: np.ndarray | None = None,
        pixel_scale: float = 1.0,
    ) -> FieldEstimate:
        t0 = time.perf_counter()
        pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        n = pts.shape[0]
        rows, cols = ref.shape
        subset_px, search_px = self.scaled_windows(pixel_scale)
        h = subset_px // 2
        eta, xi = np.mgrid[-h : h + 1, -h : h + 1].astype(np.float64)
        xi, eta = xi.ravel(), eta.ravel()

        ok = (
            (pts[:, 0] >= h + 1)
            & (pts[:, 0] <= cols - h - 2)
            & (pts[:, 1] >= h + 1)
            & (pts[:, 1] <= rows - h - 2)
        )
        if mask is not None:
            frac = ndi.uniform_filter(mask.astype(np.float64), subset_px, mode="constant")
            ix = np.clip(np.round(pts[:, 0]).astype(int), 0, cols - 1)
            iy = np.clip(np.round(pts[:, 1]).astype(int), 0, rows - 1)
            ok &= frac[iy, ix] >= self.min_mask_fraction

        # Initial guess: given, else global integer shift; then integer ZNCC search.
        if init_uv is not None:
            guess = np.asarray(init_uv, dtype=np.float64).reshape(n, 2)
        else:
            from rficlib.align import estimate_shift_px

            dx, dy, _ = estimate_shift_px(ref, cur)
            guess = np.tile([float(dx), float(dy)], (n, 1))
        guess = np.nan_to_num(guess)
        search_peak = np.full(n, np.nan)
        if search_px > 0 and ok.any():
            d_int, peak = zncc_integer_search(
                ref,
                cur,
                np.round(pts[ok]).astype(np.int64),
                np.round(guess[ok]).astype(np.int64),
                subset_px,
                search_px,
            )
            # The search is done for the rounded centre; keep the sub-pixel offset of the point.
            guess[ok] = d_int.astype(np.float64)
            search_peak[ok] = peak

        coef_r = ndi.spline_filter(ref.astype(np.float64), order=3, mode="mirror")
        coef_c = ndi.spline_filter(cur.astype(np.float64), order=3, mode="mirror")
        gx, gy = gradients(ref)
        coef_gx = ndi.spline_filter(gx, order=3, mode="mirror")
        coef_gy = ndi.spline_filter(gy, order=3, mode="mirror")

        def sample(coef: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
            out = ndi.map_coordinates(
                coef, [ys.ravel(), xs.ravel()], order=3, mode="mirror", prefilter=False
            )
            return out.reshape(xs.shape)

        idx = np.flatnonzero(ok)
        p = np.zeros((n, 6))
        p[:, 0], p[:, 3] = guess[:, 0], guess[:, 1]
        zncc = np.full(n, np.nan)
        iters = np.zeros(n, dtype=np.int64)
        converged = np.zeros(n, dtype=bool)
        in_bounds = ok.copy()
        if idx.size:
            X = pts[idx, 0, None] + xi
            Y = pts[idx, 1, None] + eta
            f = sample(coef_r, X, Y)
            fx = sample(coef_gx, X, Y)
            fy = sample(coef_gy, X, Y)
            fm = f.mean(axis=1, keepdims=True)
            df = f - fm
            nf = np.sqrt((df**2).sum(axis=1))
            if self.shape_function == "affine":
                jac = np.stack([fx, fx * xi, fx * eta, fy, fy * xi, fy * eta], axis=-1)
                cols_p = [0, 1, 2, 3, 4, 5]
            else:
                jac = np.stack([fx, fy], axis=-1)
                cols_p = [0, 3]
            hess = np.einsum("nki,nkj->nij", jac, jac)
            cond = np.linalg.cond(hess)
            good = np.isfinite(cond) & (cond < 1e12) & (nf > 1e-9)
            hinv = np.zeros_like(hess)
            hinv[good] = np.linalg.inv(hess[good])
            in_bounds[idx[~good]] = False
            weights = np.array([1.0, h, h, 1.0, h, h])[cols_p]
            active = good.copy()
            for it in range(self.max_iter):
                a = np.flatnonzero(active)
                if a.size == 0:
                    break
                pa = p[idx[a]]
                xs = (
                    pts[idx[a], 0, None]
                    + pa[:, 0, None]
                    + (1 + pa[:, 1, None]) * xi
                    + pa[:, 2, None] * eta
                )
                ys = (
                    pts[idx[a], 1, None]
                    + pa[:, 3, None]
                    + pa[:, 4, None] * xi
                    + (1 + pa[:, 5, None]) * eta
                )
                inside = (
                    (xs.min(1) >= 0)
                    & (xs.max(1) <= cols - 1)
                    & (ys.min(1) >= 0)
                    & (ys.max(1) <= rows - 1)
                )
                if not inside.all():
                    out = a[~inside]
                    in_bounds[idx[out]] = False
                    active[out] = False
                    a, xs, ys, pa = a[inside], xs[inside], ys[inside], pa[inside]
                    if a.size == 0:
                        break
                ga = sample(coef_c, xs, ys)
                gma = ga.mean(axis=1, keepdims=True)
                dga = ga - gma
                nga = np.sqrt((dga**2).sum(axis=1))
                nga = np.where(nga > 1e-9, nga, np.inf)
                e = df[a] - (nf[a] / nga)[:, None] * dga
                b = np.einsum("nki,nk->ni", jac[a], e)
                dp_r = -np.einsum("nij,nj->ni", hinv[a], b)
                dp = np.zeros((a.size, 6))
                dp[:, cols_p] = dp_r
                p[idx[a]] = _compose_inverse(pa, dp)
                iters[idx[a]] = it + 1
                step = np.sqrt(((dp_r * weights) ** 2).sum(axis=1))
                done = step < self.tol_px
                converged[idx[a[done]]] = True
                active[a[done]] = False
            # Final ZNCC with the converged warp.
            sel = np.flatnonzero(in_bounds[idx])
            if sel.size:
                pa = p[idx[sel]]
                xs = (
                    pts[idx[sel], 0, None]
                    + pa[:, 0, None]
                    + (1 + pa[:, 1, None]) * xi
                    + pa[:, 2, None] * eta
                )
                ys = (
                    pts[idx[sel], 1, None]
                    + pa[:, 3, None]
                    + pa[:, 4, None] * xi
                    + (1 + pa[:, 5, None]) * eta
                )
                ga = sample(coef_c, xs, ys)
                dga = ga - ga.mean(axis=1, keepdims=True)
                nga = np.sqrt((dga**2).sum(axis=1))
                with np.errstate(invalid="ignore", divide="ignore"):
                    c = ((df[sel] / nf[sel, None] - dga / nga[:, None]) ** 2).sum(axis=1)
                zncc[idx[sel]] = 1.0 - 0.5 * c
        valid = ok & in_bounds & converged & (np.nan_to_num(zncc, nan=-1.0) >= self.zncc_min)
        u, v = p[:, 0].copy(), p[:, 3].copy()
        u[~(ok & in_bounds)] = np.nan
        v[~(ok & in_bounds)] = np.nan
        return FieldEstimate(
            points_xy=pts,
            u=u,
            v=v,
            quality=zncc,
            valid=valid,
            runtime_s=time.perf_counter() - t0,
            info={
                "iterations_median": float(np.median(iters[ok])) if ok.any() else float("nan"),
                "converged_fraction": float(converged[ok].mean()) if ok.any() else 0.0,
                "search_peak_median": float(np.nanmedian(search_peak))
                if np.isfinite(search_peak).any()
                else float("nan"),
                "subset_px_effective": subset_px,
                "gradients": p[:, [1, 2, 4, 5]],
            },
        )


def _compose_inverse(p: np.ndarray, dp: np.ndarray) -> np.ndarray:
    """Warp parameters of ``W(p) ∘ W(dp)^-1`` for first-order warps (N, 6) each.

    Parameter order (u, du/dx, du/dy, v, dv/dx, dv/dy); warp matrix
    ``[[1 + ux, uy, u], [vx, 1 + vy, v], [0, 0, 1]]``.
    """

    def mat(q: np.ndarray) -> np.ndarray:
        m = np.zeros((q.shape[0], 3, 3))
        m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = 1 + q[:, 1], q[:, 2], q[:, 0]
        m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = q[:, 4], 1 + q[:, 5], q[:, 3]
        m[:, 2, 2] = 1.0
        return m

    m = mat(p) @ np.linalg.inv(mat(dp))
    return np.stack(
        [m[:, 0, 2], m[:, 0, 0] - 1, m[:, 0, 1], m[:, 1, 2], m[:, 1, 0], m[:, 1, 1] - 1], axis=1
    )


# --------------------------------------------------------------------------------------------
# Dense backends
# --------------------------------------------------------------------------------------------


class DenseFlowEstimator(DisplacementEstimator):
    """Base class for backends that compute a dense field, sampled bilinearly at the points."""

    @abstractmethod
    def dense(
        self, ref: np.ndarray, cur: np.ndarray, intensity: IntensityMapping | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dense (u, v) on the reference grid (NaN where not estimated)."""

    def estimate(
        self,
        ref: np.ndarray,
        cur: np.ndarray,
        points_xy: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        intensity: IntensityMapping | None = None,
        init_uv: np.ndarray | None = None,
        pixel_scale: float = 1.0,
    ) -> FieldEstimate:
        t0 = time.perf_counter()
        pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        self._pixel_scale = float(pixel_scale)
        u_d, v_d = self.dense(ref, cur, intensity)
        rows, cols = ref.shape
        inside = (
            (pts[:, 0] >= 0) & (pts[:, 0] <= cols - 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= rows - 1)
        )
        coords = [pts[:, 1], pts[:, 0]]
        u = ndi.map_coordinates(np.nan_to_num(u_d, nan=0.0), coords, order=1, mode="nearest")
        v = ndi.map_coordinates(np.nan_to_num(v_d, nan=0.0), coords, order=1, mode="nearest")
        nan_near = (
            ndi.map_coordinates(
                (~np.isfinite(u_d)).astype(np.float64), coords, order=1, mode="nearest"
            )
            > 0
        )
        valid = inside & ~nan_near
        if mask is not None:
            m = (
                ndi.map_coordinates(mask.astype(np.float64), coords, order=1, mode="nearest")
                > 0.999
            )
            valid &= m
        u[~(inside & ~nan_near)] = np.nan
        v[~(inside & ~nan_near)] = np.nan
        return FieldEstimate(
            pts, u, v, np.full(pts.shape[0], np.nan), valid, time.perf_counter() - t0, {}
        )


def _normalized_pair(ref, cur, intensity):
    """Both images mapped to [0, 1] with one shared mapping (never per image)."""
    if intensity is None:
        lo = float(min(ref.min(), cur.min()))
        hi = float(max(ref.max(), cur.max()))
        intensity = IntensityMapping("float32", None, lo, hi if hi > lo else lo + 1, "data")
    return intensity.normalized(ref), intensity.normalized(cur)


class TVL1Flow(DenseFlowEstimator):
    """Dense TV-L1 optical flow (scikit-image) on the shared normalised intensity range."""

    name = "tvl1"
    limitations = (
        "Total-variation regularisation biases small-scale and sub-pixel deformation; accuracy "
        "is generally below subset DIC; expects intensities in [0, 1] (handled here)."
    )

    def __init__(
        self,
        attachment: float = 15.0,
        tightness: float = 0.3,
        num_warp: int = 5,
        num_iter: int = 10,
    ):
        self.attachment, self.tightness = float(attachment), float(tightness)
        self.num_warp, self.num_iter = int(num_warp), int(num_iter)

    def config(self) -> dict[str, Any]:
        return {
            "attachment": self.attachment,
            "tightness": self.tightness,
            "num_warp": self.num_warp,
            "num_iter": self.num_iter,
        }

    @property
    def capture_range_px(self) -> float:
        """20 px. Measured on 384 px synthetic dot images (3.5 and 5.5 px dots, noise 4 GL): all
        points within 0.5 px up to a 24 px translation (TV-L1 lost a third of them at 32 px,
        ILK none); smaller images have fewer pyramid levels, hence the margin."""
        return 20.0

    def dense(self, ref, cur, intensity):
        from skimage.registration import optical_flow_tvl1

        r, c = _normalized_pair(ref, cur, intensity)
        flow = optical_flow_tvl1(
            r,
            c,
            attachment=self.attachment,
            tightness=self.tightness,
            num_warp=self.num_warp,
            num_iter=self.num_iter,
        )
        return flow[1].astype(np.float64), flow[0].astype(np.float64)


class ILKFlow(DenseFlowEstimator):
    """Dense iterative Lucas-Kanade optical flow (scikit-image)."""

    name = "ilk"
    limitations = (
        "Local least squares over a window without shape function; biased under strain "
        "gradients; no match-quality output."
    )

    def __init__(self, radius_px: int = 7, num_warp: int = 10, gaussian: bool = False):
        self.radius_px, self.num_warp, self.gaussian = int(radius_px), int(num_warp), bool(gaussian)

    def config(self) -> dict[str, Any]:
        return {"radius_px": self.radius_px, "num_warp": self.num_warp, "gaussian": self.gaussian}

    @property
    def capture_range_px(self) -> float:
        """20 px. Measured on 384 px synthetic dot images (3.5 and 5.5 px dots, noise 4 GL): all
        points within 0.5 px up to a 24 px translation (TV-L1 lost a third of them at 32 px,
        ILK none); smaller images have fewer pyramid levels, hence the margin."""
        return 20.0

    def dense(self, ref, cur, intensity):
        from skimage.registration import optical_flow_ilk

        r, c = _normalized_pair(ref, cur, intensity)
        radius = max(2, int(round(self.radius_px / getattr(self, "_pixel_scale", 1.0))))
        flow = optical_flow_ilk(r, c, radius=radius, num_warp=self.num_warp, gaussian=self.gaussian)
        return flow[1].astype(np.float64), flow[0].astype(np.float64)


class GlobalTranslation(DisplacementEstimator):
    """One global translation for all points (phase correlation). Diagnostic only."""

    name = "global"
    handles_global_shift = True
    limitations = "Ignores all deformation; only a global-motion diagnostic."

    def config(self) -> dict[str, Any]:
        return {"method": "integer phase correlation + Gauss-Newton sub-pixel refinement (ZNSSD)"}

    def estimate(
        self, ref, cur, points_xy, *, mask=None, intensity=None, init_uv=None, pixel_scale=1.0
    ) -> FieldEstimate:
        from rficlib.prep.motion import global_shift

        t0 = time.perf_counter()
        pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        dx, dy, peak = global_shift(ref, cur)
        n = pts.shape[0]
        return FieldEstimate(
            pts,
            np.full(n, dx),
            np.full(n, dy),
            np.full(n, peak),
            np.ones(n, bool),
            time.perf_counter() - t0,
            {"peak": peak},
        )


class DICTrEstimator(DenseFlowEstimator):
    """Zero-shot DICTr (pretrained network) through :mod:`rficlib.dictr`.

    The pair is mapped to 0-255 with the *shared* intensity mapping (DICTr's input range),
    the global integer shift is removed as in notebook 002, and the residual field is estimated
    on tiles after downsampling by ``scale`` (default: speckle dots to ``target_dot_px``).

    Parameters
    ----------
    model_key : str
        Key in :data:`rficlib.dictr.CONFIGS`.
    scale : float, optional
        Downsampling factor; chosen from the speckle size if ``None``.
    target_dot_px : float
        Target dot size for the automatic scale.
    device : str, optional
        Torch device (default CUDA if available).
    stride_px, batch_size : int
        Tiling parameters.
    """

    name = "dictr"
    handles_global_shift = True  # global integer shift removed before inference
    limitations = (
        "Learned model, zero-shot: accuracy depends on how close the images are to its training "
        "data; grows with the residual displacement; slow on CPU; needs the staged model."
    )

    def __init__(
        self,
        model_key: str = "v2s",
        scale: float | None = None,
        target_dot_px: float = 3.0,
        device: str | None = None,
        stride_px: int = 192,
        batch_size: int = 16,
    ):
        self.model_key, self.scale, self.target_dot_px = model_key, scale, float(target_dot_px)
        self.device, self.stride_px, self.batch_size = device, int(stride_px), int(batch_size)
        self._model = None
        self.last_scale: float | None = None

    def config(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "scale": self.scale,
            "target_dot_px": self.target_dot_px,
            "device": self.device,
            "stride_px": self.stride_px,
            "batch_size": self.batch_size,
        }

    def model(self):
        """Load the network on first use."""
        if self._model is None:
            from rficlib.dictr import load_dictr

            self._model = load_dictr(self.model_key, device=self.device)
        return self._model

    def dense(self, ref, cur, intensity):
        from rficlib.align import estimate_shift_px, overlap_crops
        from rficlib.dictr import CONFIGS, predict_field
        from rficlib.prep.quality import noise_sigma, speckle_size_px
        from rficlib.speckle import rescale_factor

        im = intensity or IntensityMapping("float32", None, 0.0, 255.0, "data")
        r, c = im.to_8bit_scale(ref), im.to_8bit_scale(cur)
        scale = self.scale
        if scale is None:
            scale = rescale_factor(speckle_size_px(r, noise_sigma(r)), self.target_dot_px)
        self.last_scale = scale
        dx, dy, _ = estimate_shift_px(r, c)
        rc, cc, (row0, col0) = overlap_crops(r, c, dx, dy)
        tile = CONFIGS[self.model_key].tile_px
        flow = predict_field(self.model(), rc, cc, scale, tile, self.stride_px, self.batch_size)
        u = np.full(ref.shape, np.nan)
        v = np.full(ref.shape, np.nan)
        hh, ww = rc.shape
        u[row0 : row0 + hh, col0 : col0 + ww] = flow[0] + dx
        v[row0 : row0 + hh, col0 : col0 + ww] = flow[1] + dy
        return u, v


BACKENDS: dict[str, type[DisplacementEstimator]] = {
    "subset_dic": SubsetDIC,
    "tvl1": TVL1Flow,
    "ilk": ILKFlow,
    "global": GlobalTranslation,
    "dictr": DICTrEstimator,
}
"""Estimator classes by name."""


def make_estimator(name: str, **params: Any) -> DisplacementEstimator:
    """Instantiate a backend by name with keyword parameters."""
    try:
        cls = BACKENDS[name]
    except KeyError:
        raise KeyError(f"unknown estimator {name!r}; available: {sorted(BACKENDS)}") from None
    return cls(**params)
