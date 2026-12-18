"""Known-field test pairs from real speckle, for choosing ensemble members.

A crop of a real reference image is deformed with an analytic displacement field
(:class:`KnownField`: shift, rotation, strain and a sine, as in the notebook 004 benchmark), and
noise is added to match the measured noise level of the real deformed image. Running candidate
members on such a pair through the production pipeline and comparing with the known field ranks
them on this speckle. This is a selection tool for the inference module (N); the independent
evaluation harness belongs to uncertainty quantification (U, see the team-split note).

Conventions: ``ref(x, y) ~ tar(x + u, y + v)``; u along columns (x), v along rows (y), in px.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import convolve2d


@dataclass(frozen=True)
class KnownField:
    """Analytic displacement field ``d(x, y) = (u, v)``.

    ``u = sx + exx (x - cx) - w (y - cy)`` and
    ``v = sy + w (x - cx) + eyy (y - cy) + a sin(2 pi x / p)``, with the rotation ``w`` positive
    clockwise on screen (as in :mod:`rficlib.fields`).

    Attributes
    ----------
    shift_px : tuple of float
        (sx, sy) at the centre.
    rotation_rad : float
        Small rotation w.
    strain : tuple of float
        (exx, eyy), dimensionless.
    sine_amp_px, sine_period_px : float
        Amplitude a and period p of a sine in v along x.
    center_px : tuple of float
        (cx, cy), origin of rotation and strain.
    """

    shift_px: tuple[float, float] = (14.0, -12.0)
    rotation_rad: float = 5e-3
    strain: tuple[float, float] = (3e-3, -1e-3)
    sine_amp_px: float = 0.5
    sine_period_px: float = 200.0
    center_px: tuple[float, float] = (0.0, 0.0)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Displacement (u, v) in px at positions (x, y) in px."""
        dx, dy = x - self.center_px[0], y - self.center_px[1]
        w = self.rotation_rad
        u = self.shift_px[0] + self.strain[0] * dx - w * dy
        sine = self.sine_amp_px * np.sin(2 * np.pi * x / self.sine_period_px)
        v = self.shift_px[1] + w * dx + self.strain[1] * dy + sine
        return u, v


def sample_bicubic(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample an image at positions (x, y) in px with bicubic interpolation.

    Returns NaN for positions outside the image.
    """
    rows, cols = img.shape
    grid = np.stack([2 * x / (cols - 1) - 1, 2 * y / (rows - 1) - 1], axis=-1)
    out = F.grid_sample(
        torch.from_numpy(np.asarray(img, dtype=np.float64))[None, None],
        torch.from_numpy(np.asarray(grid, dtype=np.float64))[None],
        mode="bicubic",
        padding_mode="border",
        align_corners=True,
    )[0, 0].numpy()
    out[(x < 0) | (x > cols - 1) | (y < 0) | (y > rows - 1)] = np.nan
    return out


def deform(
    source: np.ndarray, field: KnownField, margin_px: int, iterations: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Make a reference and a deformed image with a known displacement field.

    The reference is the central part of ``source`` without ``margin_px`` on each side. The
    deformed image satisfies ``tar(x + d(x)) = ref(x)``: for every output pixel y the position
    X with ``X + d(X) = y`` is found by fixed-point iteration, and ``ref`` is sampled there.
    ``field`` is evaluated in reference coordinates.

    Parameters
    ----------
    source : np.ndarray
        2-D image, larger than the reference by ``margin_px`` on every side.
    field : KnownField
        Displacement on the reference grid.
    margin_px : int
        Must exceed the largest displacement, so every sample lies inside ``source``.
    iterations : int
        Fixed-point iterations (converge quickly for |grad d| << 1).

    Returns
    -------
    tuple of np.ndarray
        ``(ref, tar)``, float64, same shape.

    Raises
    ------
    ValueError
        If a sample falls outside ``source`` (margin too small).
    """
    rows, cols = source.shape[0] - 2 * margin_px, source.shape[1] - 2 * margin_px
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    x, y = xx.copy(), yy.copy()
    for _ in range(iterations):
        u, v = field(x, y)
        x, y = xx - u, yy - v
    tar = sample_bicubic(source, x + margin_px, y + margin_px)
    if not np.isfinite(tar).all():
        raise ValueError(f"margin_px={margin_px} is too small for the displacement field.")
    ref = np.asarray(source[margin_px:-margin_px, margin_px:-margin_px], dtype=np.float64)
    return ref, tar


def noise_sigma(img: np.ndarray) -> float:
    """Estimate the standard deviation of white noise in an image (Immerkaer's method).

    Convolves with a Laplacian-difference kernel that cancels locally linear intensity and
    averages the absolute response: ``sigma = sqrt(pi / 2) / (6 (W - 2) (H - 2)) sum |I * N|``.
    Image texture raises the estimate somewhat.
    """
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    response = convolve2d(np.asarray(img, dtype=np.float64), kernel, mode="valid")
    return float(np.sqrt(np.pi / 2) * np.abs(response).mean() / 6)


def field_errors(
    u: np.ndarray, v: np.ndarray, u_true: np.ndarray, v_true: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    """Bias and RMSE of an estimated field against the truth over ``mask``.

    Returns
    -------
    dict
        ``bias_u_px``, ``bias_v_px``, ``rmse_u_px``, ``rmse_v_px`` and ``rmse_px``, the RMS
        length of the error vector.
    """
    eu = (u - u_true)[mask].astype(np.float64)
    ev = (v - v_true)[mask].astype(np.float64)
    return {
        "bias_u_px": float(eu.mean()),
        "bias_v_px": float(ev.mean()),
        "rmse_u_px": float(np.sqrt(np.mean(eu**2))),
        "rmse_v_px": float(np.sqrt(np.mean(ev**2))),
        "rmse_px": float(np.sqrt(np.mean(eu**2 + ev**2))),
    }
