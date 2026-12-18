"""Module F (metrics): DIC-aware evaluation of preprocessing.

The question answered here is not "does the image look better?" but "does the displacement
and strain measured *after* preprocessing agree better with the truth?".

- :func:`measure` runs a displacement estimator on a processed pair at points defined in
  *original* reference coordinates and maps the result back through the pipeline's coordinate
  transform, so every pipeline is scored on the same points in the same frame.
- :func:`truth_metrics` compares with an exact synthetic ground truth: endpoint error, bias,
  precision, 95th percentile, strain error (same virtual strain gauge applied to estimate and
  truth), valid-point fraction, recovery of a known sinusoidal component (spatial resolution /
  detail preservation) and of a crack's displacement jump. Only for synthetic data.
- :func:`proxy_metrics` gives ground-truth-free indicators for real data: ZNCC on the
  *original* images (lightly smoothed with the same sigma for every candidate, so preprocessing
  cannot inflate it), valid fraction, field roughness and optional forward-backward
  consistency. **Proxies are not accuracy**: a smoother field or a higher correlation can come
  with a larger bias (e.g. flattened deformation).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from rficlib.prep.data import ImagePair, jsonable
from rficlib.prep.estimators import DisplacementEstimator
from rficlib.prep.pipeline import Pipeline, ProcessedPair
from rficlib.prep.synthetic import Crack, GroundTruth, Sine

# --------------------------------------------------------------------------------------------
# Grids and measured fields
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationGrid:
    """Regular grid of measurement points in original reference coordinates.

    Attributes
    ----------
    xs, ys : np.ndarray
        1-D coordinates (px) of the columns and rows of the grid.
    """

    xs: np.ndarray
    ys: np.ndarray

    @classmethod
    def regular(cls, shape: tuple[int, int], step_px: int, margin_px: int) -> EvaluationGrid:
        """Grid with spacing ``step_px`` and at least ``margin_px`` from the borders, centred."""
        h, w = shape

        def axis(n: int) -> np.ndarray:
            span = n - 1 - 2 * margin_px
            if span < 0:
                raise ValueError(f"image side {n} px too small for a {margin_px} px margin.")
            k = int(span // step_px)
            start = margin_px + (span - k * step_px) / 2
            return np.round(start + step_px * np.arange(k + 1)).astype(np.float64)

        return cls(axis(w), axis(h))

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns) of the grid."""
        return (self.ys.size, self.xs.size)

    @property
    def spacing_px(self) -> float:
        """Grid spacing (assumes equal spacing in x and y)."""
        return float(self.xs[1] - self.xs[0]) if self.xs.size > 1 else 1.0

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """2-D coordinate arrays ``(X, Y)``."""
        return np.meshgrid(self.xs, self.ys)

    @property
    def points(self) -> np.ndarray:
        """(N, 2) points (x, y) in row-major order."""
        x, y = self.mesh()
        return np.stack([x.ravel(), y.ravel()], axis=1)

    def to_dict(self) -> dict[str, Any]:
        """Grid parameters."""
        return {
            "x0": float(self.xs[0]),
            "y0": float(self.ys[0]),
            "nx": int(self.xs.size),
            "ny": int(self.ys.size),
            "spacing_px": self.spacing_px,
        }


@dataclass
class MeasuredField:
    """Displacement on the grid, in original coordinates.

    Attributes
    ----------
    grid : EvaluationGrid
        Measurement points.
    u, v : np.ndarray
        (ny, nx) displacement in original px; NaN where the estimate failed.
    valid : np.ndarray
        (ny, nx) estimator validity flags.
    quality : np.ndarray
        (ny, nx) estimator match quality on the *processed* images.
    timing : dict
        ``preprocess_s``, ``estimate_s``.
    info : dict
        Estimator diagnostics.
    """

    grid: EvaluationGrid
    u: np.ndarray
    v: np.ndarray
    valid: np.ndarray
    quality: np.ndarray
    timing: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)

    def masked(self) -> tuple[np.ndarray, np.ndarray]:
        """``(u, v)`` with invalid points set to NaN."""
        return np.where(self.valid, self.u, np.nan), np.where(self.valid, self.v, np.nan)

    def strain(self, window_points: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Small strain (exx, eyy, exy) from valid points (see :func:`grid_strain`)."""
        u, v = self.masked()
        return grid_strain(u, v, self.grid.spacing_px, window_points)


def measure(
    processed: ProcessedPair,
    estimator: DisplacementEstimator,
    grid: EvaluationGrid,
    *,
    roi: np.ndarray | None = None,
    init_uv: np.ndarray | None = None,
) -> MeasuredField:
    """Run an estimator on a processed pair and map the result to original coordinates.

    Parameters
    ----------
    processed : ProcessedPair
        Output of :meth:`Pipeline.apply`.
    estimator : DisplacementEstimator
        Backend.
    grid : EvaluationGrid
        Points in original reference coordinates.
    roi : np.ndarray, optional
        ROI on the *processed* reference grid passed to the estimator (default:
        ``processed.mask``).
    init_uv : np.ndarray, optional
        (N, 2) initial guess in original px (e.g. the previous frame's field).

    Returns
    -------
    MeasuredField
        Field on ``grid`` in original px.
    """
    pts = grid.points
    t = processed.transform
    xp, yp = t.points_to_processed(pts[:, 0], pts[:, 1])
    init_p = None
    if init_uv is not None:
        # displacement guess in processed coordinates of the current image
        xc, yc = t.cur.to_processed(pts[:, 0] + init_uv[:, 0], pts[:, 1] + init_uv[:, 1])
        init_p = np.stack([xc - xp, yc - yp], axis=1)
    est = estimator.estimate(
        processed.ref,
        processed.cur,
        np.stack([xp, yp], axis=1),
        mask=processed.mask if roi is None else roi,
        intensity=processed.source.intensity,
        init_uv=init_p,
        pixel_scale=t.ref.scale_factor,
    )
    u, v = t.displacement_to_original(pts[:, 0], pts[:, 1], est.u, est.v)
    shape = grid.shape
    info = {k: v_ for k, v_ in est.info.items() if not isinstance(v_, np.ndarray)}
    return MeasuredField(
        grid,
        u.reshape(shape),
        v.reshape(shape),
        (est.valid & np.isfinite(u) & np.isfinite(v)).reshape(shape),
        est.quality.reshape(shape),
        {"preprocess_s": processed.runtime_s, "estimate_s": est.runtime_s},
        info,
    )


def run_pipeline(
    pair: ImagePair,
    pipeline: Pipeline,
    estimator: DisplacementEstimator,
    grid: EvaluationGrid,
    roi: np.ndarray | None = None,
) -> tuple[ProcessedPair, MeasuredField]:
    """Apply a pipeline and measure the field (convenience wrapper)."""
    processed = pipeline.apply(pair)
    return processed, measure(processed, estimator, grid, roi=roi)


# --------------------------------------------------------------------------------------------
# Strain and field utilities
# --------------------------------------------------------------------------------------------


def grid_strain(
    u: np.ndarray,
    v: np.ndarray,
    spacing_px: float,
    window_points: int = 5,
    min_fraction: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Small strain from gridded displacements by local least-squares plane fits.

    A plane is fitted to ``u`` and ``v`` in each ``window_points x window_points`` neighbourhood
    using only finite values (normalised convolution); its slopes are the displacement
    gradients (virtual strain gauge of ``(window_points - 1) * spacing_px`` px).

    Parameters
    ----------
    u, v : np.ndarray
        (ny, nx) displacements in px; NaN = missing.
    spacing_px : float
        Grid spacing in px.
    window_points : int
        Odd window size in grid points.
    min_fraction : float
        Minimum fraction of finite points in a window.

    Returns
    -------
    tuple of np.ndarray
        ``(exx, eyy, exy)`` (dimensionless), NaN where not enough points are available.
    """
    if window_points < 3 or window_points % 2 == 0:
        raise ValueError(f"window_points must be odd and >= 3, got {window_points}.")
    r = window_points // 2
    oy, ox = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)

    def corr(a: np.ndarray, k: np.ndarray) -> np.ndarray:
        return ndi.correlate(a, k, mode="constant", cval=0.0)

    def gradient(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.isfinite(f).astype(np.float64)
        fz = np.where(np.isfinite(f), f, 0.0)
        s0, sx, sy = corr(w, np.ones_like(ox)), corr(w, ox), corr(w, oy)
        sxx, sxy, syy = corr(w, ox * ox), corr(w, ox * oy), corr(w, oy * oy)
        su, sux, suy = corr(fz, np.ones_like(ox)), corr(fz, ox), corr(fz, oy)
        a = np.stack(
            [
                np.stack([s0, sx, sy], -1),
                np.stack([sx, sxx, sxy], -1),
                np.stack([sy, sxy, syy], -1),
            ],
            -2,
        )
        b = np.stack([su, sux, suy], -1)
        ok = s0 >= min_fraction * window_points**2
        det = np.linalg.det(a)
        ok &= np.abs(det) > 1e-9
        sol = np.full(b.shape, np.nan)
        if ok.any():
            sol[ok] = np.linalg.solve(a[ok], b[ok][..., None])[..., 0]
        return sol[..., 1] / spacing_px, sol[..., 2] / spacing_px

    du_dx, du_dy = gradient(u)
    dv_dx, dv_dy = gradient(v)
    return du_dx, dv_dy, 0.5 * (du_dy + dv_dx)


def nan_smooth(f: np.ndarray, sigma_points: float) -> np.ndarray:
    """NaN-aware Gaussian smoothing on a grid (normalised convolution)."""
    w = np.isfinite(f).astype(np.float64)
    num = ndi.gaussian_filter(np.where(np.isfinite(f), f, 0.0), sigma_points, mode="constant")
    den = ndi.gaussian_filter(w, sigma_points, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(w > 0, out, np.nan)


def accumulate_increment(
    grid: EvaluationGrid,
    u_prev: np.ndarray,
    v_prev: np.ndarray,
    u_inc: np.ndarray,
    v_inc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose displacements for incremental evaluation: ``d_0n(X) = d_0m(X) + d_mn(X + d_0m(X))``.

    ``u_inc, v_inc`` are given on the same grid but in the coordinates of the intermediate image
    ``m``; they are interpolated (bilinear) at the displaced positions. Increments are composed,
    not added.
    """
    x, y = grid.mesh()
    xd, yd = x + u_prev, y + v_prev
    fi = (xd - grid.xs[0]) / grid.spacing_px
    fj = (yd - grid.ys[0]) / grid.spacing_px

    def interp(f: np.ndarray) -> np.ndarray:
        good = np.isfinite(f)
        vals = ndi.map_coordinates(np.where(good, f, 0.0), [fj, fi], order=1, mode="nearest")
        bad = ndi.map_coordinates((~good).astype(np.float64), [fj, fi], order=1, mode="nearest") > 0
        inside = (fi >= 0) & (fi <= f.shape[1] - 1) & (fj >= 0) & (fj <= f.shape[0] - 1)
        return np.where(inside & ~bad, vals, np.nan)

    return u_prev + interp(u_inc), v_prev + interp(v_inc)


# --------------------------------------------------------------------------------------------
# Ground-truth metrics (synthetic data only)
# --------------------------------------------------------------------------------------------


def _mask_at(mask: np.ndarray | None, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if mask is None:
        return np.ones(x.shape, dtype=bool)
    iy = np.clip(np.round(y).astype(int), 0, mask.shape[0] - 1)
    ix = np.clip(np.round(x).astype(int), 0, mask.shape[1] - 1)
    return mask[iy, ix]


def truth_metrics(
    measured: MeasuredField,
    truth: GroundTruth,
    truth_mask: np.ndarray | None = None,
    strain_window_points: int = 5,
    jump_band_px: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Errors of a measured field against an exact ground truth.

    Parameters
    ----------
    measured : MeasuredField
        Field in original coordinates.
    truth : GroundTruth
        Synthetic ground truth (image motion is the reference).
    truth_mask : np.ndarray, optional
        Image-grid mask where the truth is valid (excludes borders and the crack zone).
    strain_window_points : int
        Virtual strain gauge size in grid points (applied identically to estimate and truth).
    jump_band_px : tuple of float, optional
        Distance band from a crack used to measure the recovered jump (default: from 1.0 to
        2.5 grid spacings).

    Returns
    -------
    dict
        Scalar metrics (``kind = "synthetic_ground_truth"``).
    """
    x, y = measured.grid.mesh()
    ut, vt = truth.image_motion(x, y)
    region = _mask_at(truth_mask, x, y)
    n_region = int(region.sum())
    ok = region & measured.valid
    eu, ev = (measured.u - ut)[ok], (measured.v - vt)[ok]
    epe = np.hypot(eu, ev)
    out: dict[str, Any] = {
        "kind": "synthetic_ground_truth",
        "n_points": n_region,
        "valid_fraction": float(ok.sum() / max(n_region, 1)),
    }
    if ok.sum() == 0:
        out.update(rmse_px=np.inf, epe_mean_px=np.inf, epe_p95_px=np.inf, strain_rmse=np.inf)
        return out
    out.update(
        bias_u_px=float(eu.mean()),
        bias_v_px=float(ev.mean()),
        std_u_px=float(eu.std()),
        std_v_px=float(ev.std()),
        rmse_u_px=float(np.sqrt(np.mean(eu**2))),
        rmse_v_px=float(np.sqrt(np.mean(ev**2))),
        rmse_px=float(np.sqrt(0.5 * (np.mean(eu**2) + np.mean(ev**2)))),
        epe_mean_px=float(epe.mean()),
        epe_p95_px=float(np.percentile(epe, 95)),
        epe_max_px=float(epe.max()),
    )
    # Strain: same plane-fit operator on estimate and truth (both restricted to the region).
    u_m, v_m = measured.masked()
    u_m, v_m = np.where(region, u_m, np.nan), np.where(region, v_m, np.nan)
    se = grid_strain(u_m, v_m, measured.grid.spacing_px, strain_window_points)
    st = grid_strain(
        np.where(region, ut, np.nan),
        np.where(region, vt, np.nan),
        measured.grid.spacing_px,
        strain_window_points,
    )
    errs = [e - t for e, t in zip(se, st, strict=True)]
    both = np.all([np.isfinite(e) for e in errs], axis=0)
    if both.any():
        sq = np.mean([np.mean(e[both] ** 2) for e in errs])
        out["strain_rmse"] = float(np.sqrt(sq))
        out["strain_rmse_microstrain"] = float(1e6 * np.sqrt(sq))
        out["strain_coverage"] = float(both.sum() / max(n_region, 1))
    else:
        out["strain_rmse"] = np.inf
    # Detail preservation: recovery of known sinusoidal components.
    sines = [c for c in truth.components() if isinstance(c, Sine)]
    if sines:
        rec = [_sine_recovery(measured, truth, c, ok) for c in sines]
        out["sine_recovery"] = float(np.mean(rec))
    # Discontinuity: recovered jump across a crack, and errors next to it.
    cracks = [c for c in truth.components() if isinstance(c, Crack)]
    if cracks:
        out.update(_crack_metrics(measured, truth, cracks[0], jump_band_px))
    return out


def _sine_recovery(
    measured: MeasuredField, truth: GroundTruth, sine: Sine, ok: np.ndarray
) -> float:
    """Fitted amplitude of a known sine in the measured field divided by its true amplitude."""
    x, y = measured.grid.mesh()
    ut, vt = truth.image_motion(x, y)
    su, sv = sine.displacement(x, y)
    rest_u, rest_v = ut - su, vt - sv  # everything but the sine (incl. drift/jitter)
    comp = measured.u - rest_u if sine.component == "u" else measured.v - rest_v
    a = np.deg2rad(sine.angle_deg)
    phase = 2 * np.pi * (np.cos(a) * x + np.sin(a) * y) / sine.wavelength_px
    basis = np.stack([np.ones_like(x), x, y, np.sin(phase), np.cos(phase)], -1)
    coef, *_ = np.linalg.lstsq(basis[ok], comp[ok], rcond=None)
    return float(np.hypot(coef[3], coef[4]) / sine.amplitude_px)


def _crack_metrics(
    measured: MeasuredField, truth: GroundTruth, crack: Crack, band: tuple[float, float] | None
) -> dict[str, float]:
    x, y = measured.grid.mesh()
    s, n, t, nvec = crack._frame(x, y)
    sp = measured.grid.spacing_px
    lo, hi = band if band is not None else (1.0 * sp, 2.5 * sp)
    behind = s > 0.5 * crack.ramp_px
    upper = behind & (n >= lo) & (n <= hi) & measured.valid
    lower = behind & (n <= -lo) & (n >= -hi) & measured.valid
    out: dict[str, float] = {}
    near = (np.abs(n) < hi) & (s > -hi)
    ut, vt = truth.image_motion(x, y)
    near_ok = near & measured.valid
    out["near_crack_valid_fraction"] = float(near_ok.sum() / max(near.sum(), 1))
    if near_ok.any():
        out["near_crack_epe_mean_px"] = float(
            np.hypot(measured.u - ut, measured.v - vt)[near_ok].mean()
        )
    if upper.sum() >= 2 and lower.sum() >= 2:

        def proj(mask: np.ndarray, uu: np.ndarray, vv: np.ndarray) -> tuple[float, float]:
            return float((uu[mask] * nvec[0] + vv[mask] * nvec[1]).mean()), float(
                (uu[mask] * t[0] + vv[mask] * t[1]).mean()
            )

        mu_n, mu_t = proj(upper, measured.u, measured.v)
        ml_n, ml_t = proj(lower, measured.u, measured.v)
        tu_n, tu_t = proj(upper, ut, vt)
        tl_n, tl_t = proj(lower, ut, vt)
        out["jump_opening_true_px"] = tu_n - tl_n
        out["jump_opening_measured_px"] = mu_n - ml_n
        out["jump_error_px"] = float(
            np.hypot((mu_n - ml_n) - (tu_n - tl_n), (mu_t - ml_t) - (tu_t - tl_t))
        )
    return out


# --------------------------------------------------------------------------------------------
# Proxy metrics (real data, no ground truth)
# --------------------------------------------------------------------------------------------


def zncc_at(
    ref: np.ndarray,
    cur: np.ndarray,
    grid: EvaluationGrid,
    u: np.ndarray,
    v: np.ndarray,
    subset_px: int = 21,
    smooth_sigma_px: float = 1.0,
) -> np.ndarray:
    """Translation-only ZNCC between reference subsets and the current image at ``X + d``.

    Both images are smoothed with ``smooth_sigma_px`` first (same for every candidate pipeline),
    so pixel noise does not dominate and preprocessing cannot change the metric's input.
    """
    h = subset_px // 2
    a = (
        ndi.gaussian_filter(ref.astype(np.float64), smooth_sigma_px)
        if smooth_sigma_px > 0
        else ref.astype(np.float64)
    )
    b = (
        ndi.gaussian_filter(cur.astype(np.float64), smooth_sigma_px)
        if smooth_sigma_px > 0
        else cur.astype(np.float64)
    )
    cb = ndi.spline_filter(b, order=3, mode="mirror")
    eta, xi = np.mgrid[-h : h + 1, -h : h + 1].astype(np.float64)
    x, y = grid.mesh()
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(u) & np.isfinite(v)
    if not ok.any():
        return out
    px, py = x[ok][:, None], y[ok][:, None]
    f = a[
        np.clip((py + eta.ravel()).astype(int), 0, a.shape[0] - 1),
        np.clip((px + xi.ravel()).astype(int), 0, a.shape[1] - 1),
    ]
    xs = px + u[ok][:, None] + xi.ravel()
    ys = py + v[ok][:, None] + eta.ravel()
    g = ndi.map_coordinates(
        cb, [ys.ravel(), xs.ravel()], order=3, mode="mirror", prefilter=False
    ).reshape(xs.shape)
    f = f - f.mean(1, keepdims=True)
    g = g - g.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[ok] = (f * g).sum(1) / np.sqrt((f * f).sum(1) * (g * g).sum(1))
    return out


def forward_backward_error(
    processed: ProcessedPair, estimator: DisplacementEstimator, measured: MeasuredField
) -> np.ndarray:
    """Forward-backward inconsistency |X + d_f(X) + d_b(X + d_f(X)) - X| in original px.

    The backward field is measured from the processed current to the processed reference image
    at the forward-displaced positions. Sensitive to random errors; insensitive to errors that
    are the same in both directions (e.g. flattening of real deformation by smoothing).
    NaN where the forward or the backward measurement is invalid, like the other proxies, which
    also use only valid points; read it together with the valid fraction.
    """
    pts = measured.grid.points
    u, v = (a.ravel() for a in measured.masked())
    t = processed.transform
    xc, yc = t.cur.to_processed(pts[:, 0] + u, pts[:, 1] + v)
    xr, yr = t.points_to_processed(pts[:, 0], pts[:, 1])
    finite = np.isfinite(xc) & np.isfinite(yc)
    err = np.full(u.shape, np.nan)
    if finite.any():
        back = estimator.estimate(
            processed.cur,
            processed.ref,
            np.stack([xc[finite], yc[finite]], 1),
            intensity=processed.source.intensity,
            init_uv=np.stack([xr[finite] - xc[finite], yr[finite] - yc[finite]], 1),
            pixel_scale=t.cur.scale_factor,
        )
        xo, yo = t.ref.to_original(xc[finite] + back.u, yc[finite] + back.v)
        e = np.hypot(xo - pts[finite, 0], yo - pts[finite, 1])
        e[~back.valid] = np.nan
        err[finite] = e
    return err.reshape(measured.grid.shape)


def proxy_metrics(
    pair: ImagePair,
    measured: MeasuredField,
    subset_px: int = 21,
    smooth_sigma_px: float = 1.0,
    zncc_threshold: float = 0.9,
    fb_error: np.ndarray | None = None,
    exclude: np.ndarray | None = None,
) -> dict[str, Any]:
    """Ground-truth-free indicators for a measured field on a real pair.

    Parameters
    ----------
    pair : ImagePair
        The *original* pair.
    measured : MeasuredField
        Field in original coordinates.
    subset_px, smooth_sigma_px : int, float
        ZNCC subset and the fixed smoothing applied to both original images.
    zncc_threshold : float
        Threshold for the reported fraction.
    fb_error : np.ndarray, optional
        Output of :func:`forward_backward_error`.
    exclude : np.ndarray, optional
        Grid mask of points to leave out (e.g. dark marks or a crack).

    Returns
    -------
    dict
        ``kind = "experimental_proxy"`` metrics; none of them is an accuracy.
    """
    keep = np.ones(measured.grid.shape, bool) if exclude is None else ~exclude
    u, v = measured.masked()
    z = zncc_at(pair.ref, pair.cur, measured.grid, u, v, subset_px, smooth_sigma_px)
    sel = keep & np.isfinite(z)
    rough = []
    for f in (u, v):
        r = f - nan_smooth(f, 2.0)
        rr = r[keep & np.isfinite(r)]
        rough.append(float(rr.std()) if rr.size else float("nan"))
    out = {
        "kind": "experimental_proxy",
        "note": "indicators only; no ground truth; not a displacement accuracy",
        "valid_fraction": float((measured.valid & keep).sum() / max(keep.sum(), 1)),
        "zncc_original_median": float(np.median(z[sel])) if sel.any() else float("nan"),
        "zncc_original_frac_above": float(np.mean(z[sel] > zncc_threshold))
        if sel.any()
        else float("nan"),
        "zncc_threshold": zncc_threshold,
        "zncc_smooth_sigma_px": smooth_sigma_px,
        "roughness_u_px": rough[0],
        "roughness_v_px": rough[1],
        "roughness_note": (
            "std of field minus its 2-grid-point Gaussian smoothing; includes real deformation"
        ),
    }
    if fb_error is not None:
        fe = fb_error[keep & np.isfinite(fb_error)]
        out["fb_error_median_px"] = float(np.median(fe)) if fe.size else float("nan")
        out["fb_error_p95_px"] = float(np.percentile(fe, 95)) if fe.size else float("nan")
    return jsonable(out)


def timed_measure(
    pair: ImagePair, pipeline: Pipeline, estimator: DisplacementEstimator, grid: EvaluationGrid
) -> tuple[ProcessedPair, MeasuredField, float]:
    """:func:`run_pipeline` plus total wall-clock time."""
    t0 = time.perf_counter()
    processed, measured = run_pipeline(pair, pipeline, estimator, grid)
    return processed, measured, time.perf_counter() - t0
