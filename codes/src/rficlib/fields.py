"""Analysis of dense displacement fields: affine fit, strain, warp-back and ZNCC confidence.

Conventions: a field is ``(u, v)`` in px along (columns x, rows y), given on the reference grid,
with ``ref(x, y) ~ tar(x + u, y + v)``. Because y points down, a positive rotation angle is
clockwise on screen.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AffineFit:
    """Least-squares affine displacement ``d(x) = t + G (x - c)`` of a field.

    Attributes
    ----------
    translation_px : tuple of float
        (u, v) at the centre ``c`` of the image.
    gradient : np.ndarray
        Displacement gradient ``[[du/dx, du/dy], [dv/dx, dv/dy]]`` (dimensionless).
    center_px : tuple of float
        Centre (x, y) in px used as origin.
    """

    translation_px: tuple[float, float]
    gradient: np.ndarray
    center_px: tuple[float, float]

    @property
    def rotation_rad(self) -> float:
        """Small rotation ``(dv/dx - du/dy) / 2``; positive is clockwise on screen."""
        return 0.5 * float(self.gradient[1, 0] - self.gradient[0, 1])

    @property
    def strain(self) -> tuple[float, float, float]:
        """Mean small strain (exx, eyy, exy), dimensionless."""
        g = self.gradient
        return float(g[0, 0]), float(g[1, 1]), 0.5 * float(g[0, 1] + g[1, 0])

    def evaluate(self, shape: tuple[int, int], rigid_only: bool = False) -> np.ndarray:
        """Return the fitted field on a grid of ``shape``, shape (2, rows, columns).

        With ``rigid_only`` only translation and rotation are kept (no strain).
        """
        yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
        dx, dy = xx - self.center_px[0], yy - self.center_px[1]
        g = self.gradient
        if rigid_only:
            w = self.rotation_rad
            g = np.array([[0.0, -w], [w, 0.0]])
        u = self.translation_px[0] + g[0, 0] * dx + g[0, 1] * dy
        v = self.translation_px[1] + g[1, 0] * dx + g[1, 1] * dy
        return np.stack([u, v])


def fit_affine(u: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None) -> AffineFit:
    """Fit an affine displacement field by least squares.

    Parameters
    ----------
    u, v : np.ndarray
        Displacement components in px, 2-D, same shape.
    mask : np.ndarray, optional
        Boolean array; only ``True`` pixels (and finite values) enter the fit.

    Returns
    -------
    AffineFit
        Translation at the image centre, displacement gradient and centre.
    """
    rows, cols = u.shape
    center = ((cols - 1) / 2, (rows - 1) / 2)
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    keep = np.isfinite(u) & np.isfinite(v)
    if mask is not None:
        keep &= mask
    a = np.stack([np.ones(keep.sum()), xx[keep] - center[0], yy[keep] - center[1]], axis=1)
    coef, *_ = np.linalg.lstsq(a, np.stack([u[keep], v[keep]], axis=1), rcond=None)
    gradient = np.array([[coef[1, 0], coef[2, 0]], [coef[1, 1], coef[2, 1]]])
    return AffineFit((float(coef[0, 0]), float(coef[0, 1])), gradient, center)


def _correlate_separable(f: torch.Tensor, kx: np.ndarray, ky: np.ndarray) -> torch.Tensor:
    """Valid-mode separable cross-correlation of a (1, 1, H, W) tensor."""
    kx_t = torch.as_tensor(kx, dtype=f.dtype).view(1, 1, 1, -1)
    ky_t = torch.as_tensor(ky, dtype=f.dtype).view(1, 1, -1, 1)
    return F.conv2d(F.conv2d(f, kx_t), ky_t)


def _pad_nan(valid: np.ndarray, half: int) -> np.ndarray:
    out = np.full((valid.shape[0] + 2 * half, valid.shape[1] + 2 * half), np.nan)
    out[half:-half, half:-half] = valid
    return out


def strain_small(u: np.ndarray, v: np.ndarray, window_px: int = 21) -> tuple[np.ndarray, ...]:
    """Small-strain components from local plane fits (virtual strain gauge).

    In each square window of side ``window_px`` a plane is fitted to u and v by least squares;
    its slopes are the displacement gradients. For uniform weights this is a separable
    correlation with a normalised ramp. Pixels closer than ``window_px // 2`` to the border are
    NaN. Strain noise is about ``0.7 * sigma_u / (window_px // 2)`` for displacement noise
    ``sigma_u``, larger for smaller windows.

    Parameters
    ----------
    u, v : np.ndarray
        Displacement components in px, 2-D, same shape.
    window_px : int
        Odd window side in px.

    Returns
    -------
    tuple of np.ndarray
        (exx, eyy, exy), dimensionless, same shape as ``u``.
    """
    if window_px < 3 or window_px % 2 == 0:
        raise ValueError(f"window_px must be odd and >= 3, got {window_px}.")
    half = window_px // 2
    k = np.arange(-half, half + 1, dtype=np.float64)
    ramp = k / (np.sum(k**2) * window_px)
    box = np.ones(window_px)

    def grads(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = torch.from_numpy(np.asarray(f, dtype=np.float64))[None, None]
        d_dx = _correlate_separable(t, ramp, box)[0, 0].numpy()
        d_dy = _correlate_separable(t, box, ramp)[0, 0].numpy()
        return _pad_nan(d_dx, half), _pad_nan(d_dy, half)

    du_dx, du_dy = grads(u)
    dv_dx, dv_dy = grads(v)
    return du_dx, dv_dy, 0.5 * (du_dy + dv_dx)


def warp_back(tar: np.ndarray, u: np.ndarray, v: np.ndarray, mode: str = "bicubic") -> np.ndarray:
    """Sample the deformed image at the displaced positions: ``tar(x + u, y + v)``.

    If the field is correct, the result matches the reference image.

    Parameters
    ----------
    tar : np.ndarray
        Deformed image, 2-D.
    u, v : np.ndarray
        Displacement in px on the reference grid, same shape as ``tar``.
    mode : str
        ``"bicubic"`` or ``"bilinear"`` interpolation.

    Returns
    -------
    np.ndarray
        Warped image, float64; NaN where the sample position lies outside ``tar``.
    """
    rows, cols = tar.shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    x, y = xx + u, yy + v
    grid = np.stack([2 * x / (cols - 1) - 1, 2 * y / (rows - 1) - 1], axis=-1)
    out = F.grid_sample(
        torch.from_numpy(np.asarray(tar, dtype=np.float64))[None, None],
        torch.from_numpy(grid)[None],
        mode=mode,
        padding_mode="border",
        align_corners=True,
    )[0, 0].numpy()
    outside = (x < 0) | (x > cols - 1) | (y < 0) | (y > rows - 1)
    out[outside] = np.nan
    return out


def local_zncc(a: np.ndarray, b: np.ndarray, window_px: int = 21) -> np.ndarray:
    """Zero-normalised cross-correlation of two images in a sliding square window.

    Parameters
    ----------
    a, b : np.ndarray
        2-D images, same shape. NaN pixels make every window containing them NaN.
    window_px : int
        Odd window side in px.

    Returns
    -------
    np.ndarray
        ZNCC in [-1, 1], same shape as ``a``; NaN within ``window_px // 2`` of the border and in
        windows without contrast.
    """
    if window_px < 3 or window_px % 2 == 0:
        raise ValueError(f"window_px must be odd and >= 3, got {window_px}.")
    half = window_px // 2
    box = np.full(window_px, 1.0 / window_px)
    ta = torch.from_numpy(np.asarray(a, dtype=np.float64))[None, None]
    tb = torch.from_numpy(np.asarray(b, dtype=np.float64))[None, None]

    def mean(t: torch.Tensor) -> np.ndarray:
        return _correlate_separable(t, box, box)[0, 0].numpy()

    ma, mb = mean(ta), mean(tb)
    var_a = mean(ta * ta) - ma**2
    var_b = mean(tb * tb) - mb**2
    cov = mean(ta * tb) - ma * mb
    denom = np.sqrt(np.clip(var_a, 0, None) * np.clip(var_b, 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        zncc = np.where(denom > 1e-12, cov / denom, np.nan)
    return _pad_nan(np.clip(zncc, -1.0, 1.0), half)
