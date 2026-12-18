"""Module G: synthetic image pairs with exactly known displacement fields.

Generation model
----------------
A speckle *pattern* ``I(X)`` is defined in reference (material) coordinates. The specimen
deformation ``d(X)`` (physical) and an optional acquisition drift ``d_drift(X)`` map material
points to ``Φ(X) = X + d(X) + d_drift(X)``. The ideal current image is ``J(x) = I(Φ⁻¹(x))``;
an optional row-wise scan jitter ``δ(y)`` gives the acquired image
``K(x, y) = J(x + δ(y), y)``. Images are rendered with ``supersample x supersample`` samples
per pixel (pixel-area integration), then degraded (blur, illumination, noise, quantisation).

The ground truth for what an image-based estimator should measure is the *image motion*
``u(X) = Φ_x(X) - δ(Φ_y(X)) - X_x``, ``v(X) = Φ_y(X) - X_y``; the physical deformation is
stored separately, so that drift can be distinguished from specimen motion in evaluations.

Interpolation
-------------
- :class:`GaussianDotPattern` is evaluated analytically at the inverse-mapped coordinates: the
  current image contains **no interpolation error**.
- :class:`RealPattern` (a real speckle image as starting point) is sampled with cubic B-splines;
  its interpolation error is estimated against an exact Fourier shift and recorded in the case
  metadata (``interp_rms_gl``). Pre-smoothing the real pattern reduces both its own frozen
  noise and the interpolation error.

Data splits
-----------
Seeds are derived with :func:`derive_seed` from ``(base_seed, split, index, stream)``, so the
calibration, validation and test splits use disjoint random streams. Use different crops of a
real image for different splits as well (the agent does this), so no pixels are shared.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

import numpy as np
from scipy import ndimage as ndi
from scipy.special import erf

from rficlib.prep.data import ImagePair, IntensityMapping, jsonable, pair_from_arrays
from rficlib.prep.provenance import GENERATOR_VERSION

SPLIT_CODES = {"calibration": 1, "validation": 2, "test": 3, "demo": 4}


def derive_seed(base_seed: int, split: str, index: int, stream: int = 0) -> int:
    """Deterministic, split-separated seed for one random stream of one case."""
    ss = np.random.SeedSequence([int(base_seed), SPLIT_CODES[split], int(index), int(stream)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


# --------------------------------------------------------------------------------------------
# Displacement field models (Lagrangian: displacement of the material point X)
# --------------------------------------------------------------------------------------------


class FieldModel(ABC):
    """A displacement field ``d(X)`` in px with ``X`` in reference coordinates."""

    kind: ClassVar[str]
    continuous: ClassVar[bool] = True

    @abstractmethod
    def displacement(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(u, v)`` at reference positions ``(x, y)``."""

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Parameters (JSON-serialisable)."""

    def to_dict(self) -> dict[str, Any]:
        """``{"kind": ..., **params}``."""
        return {"kind": self.kind, **jsonable(self.params())}

    def near_discontinuity(self, x: np.ndarray, y: np.ndarray, width_px: float) -> np.ndarray:
        """Boolean mask of points within ``width_px`` of a displacement jump."""
        return np.zeros(np.shape(x), dtype=bool)

    def parts(self) -> list[FieldModel]:
        """Component models (itself for simple models)."""
        return [self]


@dataclass
class Translation(FieldModel):
    """Uniform translation."""

    u0: float = 0.0
    v0: float = 0.0
    kind: ClassVar[str] = "translation"

    def displacement(self, x, y):
        return np.full(np.shape(x), float(self.u0)), np.full(np.shape(y), float(self.v0))

    def params(self):
        return {"u0": self.u0, "v0": self.v0}


@dataclass
class Affine(FieldModel):
    """``d(X) = t + G (X - c)``; G = [[du/dx, du/dy], [dv/dx, dv/dy]]."""

    translation: tuple[float, float] = (0.0, 0.0)
    gradient: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
    center: tuple[float, float] = (0.0, 0.0)
    kind: ClassVar[str] = "affine"

    @classmethod
    def from_strain(
        cls,
        exx: float = 0.0,
        eyy: float = 0.0,
        exy: float = 0.0,
        rotation_rad: float = 0.0,
        translation: tuple[float, float] = (0.0, 0.0),
        center: tuple[float, float] = (0.0, 0.0),
    ) -> Affine:
        """Affine field from small strain, small rotation (positive: clockwise on screen)."""
        g = ((exx, exy - rotation_rad), (exy + rotation_rad, eyy))
        return cls(tuple(translation), g, tuple(center))

    def displacement(self, x, y):
        g = self.gradient
        dx, dy = np.asarray(x, float) - self.center[0], np.asarray(y, float) - self.center[1]
        return (
            self.translation[0] + g[0][0] * dx + g[0][1] * dy,
            self.translation[1] + g[1][0] * dx + g[1][1] * dy,
        )

    def params(self):
        return {"translation": self.translation, "gradient": self.gradient, "center": self.center}


@dataclass
class Sine(FieldModel):
    """Sinusoidal displacement component: a spatially varying, smooth deformation.

    ``component += amplitude * sin(2 pi (k . X) / wavelength + phase)`` with the unit wave
    vector ``k = (cos angle, sin angle)``.
    """

    amplitude_px: float = 0.5
    wavelength_px: float = 200.0
    angle_deg: float = 0.0
    component: str = "v"
    phase_rad: float = 0.0
    kind: ClassVar[str] = "sine"

    def displacement(self, x, y):
        a = np.deg2rad(self.angle_deg)
        s = self.amplitude_px * np.sin(
            2
            * np.pi
            * (np.cos(a) * np.asarray(x, float) + np.sin(a) * np.asarray(y, float))
            / self.wavelength_px
            + self.phase_rad
        )
        z = np.zeros(np.shape(x))
        return (s, z) if self.component == "u" else (z, s)

    def params(self):
        return {
            "amplitude_px": self.amplitude_px,
            "wavelength_px": self.wavelength_px,
            "angle_deg": self.angle_deg,
            "component": self.component,
            "phase_rad": self.phase_rad,
        }


@dataclass
class ShearBand(FieldModel):
    """Localised shear: slip parallel to a band, concentrated within ``width_px``.

    Displacement along the band direction ``t``: ``slip/2 * erf(n / (width/2))`` with ``n`` the
    signed distance from the band centre line through ``center`` at ``angle_deg``.
    """

    center: tuple[float, float] = (0.0, 0.0)
    angle_deg: float = 0.0
    width_px: float = 20.0
    slip_px: float = 1.0
    kind: ClassVar[str] = "shear_band"

    def displacement(self, x, y):
        a = np.deg2rad(self.angle_deg)
        t = np.array([np.cos(a), np.sin(a)])
        nvec = np.array([-np.sin(a), np.cos(a)])
        n = (np.asarray(x, float) - self.center[0]) * nvec[0] + (
            np.asarray(y, float) - self.center[1]
        ) * nvec[1]
        s = 0.5 * self.slip_px * erf(n / (0.5 * self.width_px))
        return s * t[0], s * t[1]

    def params(self):
        return {
            "center": self.center,
            "angle_deg": self.angle_deg,
            "width_px": self.width_px,
            "slip_px": self.slip_px,
        }


@dataclass
class Crack(FieldModel):
    """Straight crack from a tip to the image edge with a displacement jump across it.

    The crack runs from ``tip`` in direction ``angle_deg``. Behind the tip (tangential coordinate
    ``s > 0``) the two faces move apart by ``opening_px`` (normal) and slide by ``sliding_px``
    (tangential), growing as ``sqrt(min(s, ramp_px) / ramp_px)`` from zero at the tip (a
    linear-elastic-like profile). Ahead of the tip the field is continuous.
    """

    tip: tuple[float, float] = (0.0, 0.0)
    angle_deg: float = 0.0
    opening_px: float = 1.0
    sliding_px: float = 0.0
    ramp_px: float = 100.0
    kind: ClassVar[str] = "crack"
    continuous: ClassVar[bool] = False

    def _frame(self, x, y):
        a = np.deg2rad(self.angle_deg)
        t = np.array([np.cos(a), np.sin(a)])
        nvec = np.array([-np.sin(a), np.cos(a)])
        dx, dy = np.asarray(x, float) - self.tip[0], np.asarray(y, float) - self.tip[1]
        return dx * t[0] + dy * t[1], dx * nvec[0] + dy * nvec[1], t, nvec

    def displacement(self, x, y):
        s, n, t, nvec = self._frame(x, y)
        amp = np.sqrt(np.clip(s, 0.0, self.ramp_px) / self.ramp_px)
        side = np.where(n >= 0, 1.0, -1.0)
        c_n, c_t = 0.5 * self.opening_px * amp * side, 0.5 * self.sliding_px * amp * side
        return c_n * nvec[0] + c_t * t[0], c_n * nvec[1] + c_t * t[1]

    def near_discontinuity(self, x, y, width_px):
        s, n, _, _ = self._frame(x, y)
        return (np.abs(n) <= width_px) & (s >= -width_px)

    def jump_at(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Jump (opening, sliding) in px at tangential distances ``s`` behind the tip."""
        amp = np.sqrt(np.clip(np.asarray(s, float), 0.0, self.ramp_px) / self.ramp_px)
        return self.opening_px * amp, self.sliding_px * amp

    def params(self):
        return {
            "tip": self.tip,
            "angle_deg": self.angle_deg,
            "opening_px": self.opening_px,
            "sliding_px": self.sliding_px,
            "ramp_px": self.ramp_px,
        }


@dataclass
class Composite(FieldModel):
    """Sum of field models."""

    components: list[FieldModel] = field(default_factory=list)
    kind: ClassVar[str] = "composite"

    @property
    def continuous(self) -> bool:  # type: ignore[override]
        return all(c.continuous for c in self.components)

    def displacement(self, x, y):
        u = np.zeros(np.shape(x))
        v = np.zeros(np.shape(x))
        for c in self.components:
            du, dv = c.displacement(x, y)
            u, v = u + du, v + dv
        return u, v

    def near_discontinuity(self, x, y, width_px):
        m = np.zeros(np.shape(x), dtype=bool)
        for c in self.components:
            m |= c.near_discontinuity(x, y, width_px)
        return m

    def parts(self) -> list[FieldModel]:
        return [p for c in self.components for p in c.parts()]

    def params(self):
        return {"components": [c.to_dict() for c in self.components]}


_FIELD_TYPES: dict[str, type[FieldModel]] = {
    c.kind: c for c in (Translation, Affine, Sine, ShearBand, Crack, Composite)
}


def field_from_dict(d: dict[str, Any]) -> FieldModel:
    """Inverse of ``FieldModel.to_dict``."""
    d = dict(d)
    kind = d.pop("kind")
    if kind == "composite":
        return Composite([field_from_dict(c) for c in d["components"]])
    cls = _FIELD_TYPES[kind]
    conv = {
        k: (
            tuple(tuple(r) for r in v)
            if k == "gradient"
            else tuple(v)
            if isinstance(v, list)
            else v
        )
        for k, v in d.items()
    }
    return cls(**conv)


def inverse_map(
    model: FieldModel, x: np.ndarray, y: np.ndarray, n_iter: int = 60, tol_px: float = 1e-4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Material coordinates ``X`` with ``X + d(X) = x`` by fixed-point iteration.

    Converges for displacement gradients well below 1. Where it does not converge (inside an
    opened crack, where no material is present), ``converged`` is ``False``.

    Returns
    -------
    tuple of np.ndarray
        ``(X, Y, converged)``.
    """
    xs, ys = np.asarray(x, float), np.asarray(y, float)
    bx, by = xs.copy(), ys.copy()
    for _ in range(n_iter):
        u, v = model.displacement(bx, by)
        nx, ny = xs - u, ys - v
        delta = max(
            float(np.max(np.abs(nx - bx), initial=0)), float(np.max(np.abs(ny - by), initial=0))
        )
        bx, by = nx, ny
        if delta < tol_px:
            break
    u, v = model.displacement(bx, by)
    res = np.hypot(bx + u - xs, by + v - ys)
    return bx, by, res < 1e-3


# --------------------------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------------------------


@dataclass
class GroundTruth:
    """Exact displacement information of a synthetic case.

    Attributes
    ----------
    physical : FieldModel
        Specimen deformation (Lagrangian).
    drift : FieldModel or None
        Rigid acquisition drift (not specimen motion).
    row_jitter_px : np.ndarray or None
        Horizontal offset per acquired row of the current image (scan jitter).
    """

    physical: FieldModel
    drift: FieldModel | None = None
    row_jitter_px: np.ndarray | None = None

    def total_model(self) -> FieldModel:
        """Physical deformation plus drift."""
        if self.drift is None:
            return self.physical
        return Composite([self.physical, self.drift])

    def image_motion(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Displacement that an image-based estimator should measure at reference ``(x, y)``."""
        u, v = self.total_model().displacement(x, y)
        if self.row_jitter_px is not None:
            rows = np.arange(self.row_jitter_px.size, dtype=float)
            u = u - np.interp(np.asarray(y, float) + v, rows, self.row_jitter_px)
        return u, v

    def physical_motion(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Specimen displacement only (no drift, no scan jitter)."""
        return self.physical.displacement(x, y)

    def near_discontinuity(self, x: np.ndarray, y: np.ndarray, width_px: float) -> np.ndarray:
        """Points within ``width_px`` of a displacement jump."""
        return self.physical.near_discontinuity(x, y, width_px)

    def components(self) -> list[FieldModel]:
        """Simple component models of the physical field."""
        return self.physical.parts()

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "physical": self.physical.to_dict(),
            "drift": None if self.drift is None else self.drift.to_dict(),
            "row_jitter_std_px": None
            if self.row_jitter_px is None
            else float(np.std(self.row_jitter_px)),
        }


# --------------------------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------------------------


class SpecklePattern(ABC):
    """Intensity pattern in material coordinates."""

    kind: ClassVar[str]

    @abstractmethod
    def render(
        self, xs: np.ndarray, ys: np.ndarray, centers_out: np.ndarray | None = None
    ) -> np.ndarray:
        """Evaluate the pattern at material coordinates ``(xs, ys)`` given on an output grid.

        ``centers_out`` (K, 2) are the output-grid positions of the dot centres (needed by
        analytic patterns to find each dot's support); ``None`` means identity.
        """

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Parameters."""

    def dot_centers(self) -> np.ndarray | None:
        """Material positions of dot centres (analytic patterns) or ``None``."""
        return None


class GaussianDotPattern(SpecklePattern):
    """Random Gaussian dots combined as paint coverage, evaluated analytically.

    Coverage ``c = 1 - prod_k (1 - a_k exp(-|X - P_k|^2 / (2 s_k^2)))`` and intensity
    ``background ± contrast * c`` (``-`` for dark dots). Dot centres are uniformly random in
    ``extent``; sizes and amplitudes jitter by the given relative amounts.

    Parameters
    ----------
    extent : tuple
        ``(x0, x1, y0, y1)`` region (material px) where dots are placed; make it larger than
        the image by the maximum displacement.
    dot_sigma_px : float
        Mean dot standard deviation; the dot diameter (FWHM) is about ``2.355 * dot_sigma_px``.
    area_fraction : float
        Expected fraction of the area covered by dot cores (number of dots =
        ``area_fraction * area / (pi * sigma^2)``).
    sigma_jitter, amplitude_jitter : float
        Relative spread of dot sizes and amplitudes.
    polarity : str
        ``"dark"`` dots on a bright background or ``"bright"`` dots.
    background, contrast : float
        Gray levels.
    seed : int
        Random seed.
    """

    kind = "dots"

    def __init__(
        self,
        extent: tuple[float, float, float, float],
        dot_sigma_px: float = 1.5,
        area_fraction: float = 0.5,
        sigma_jitter: float = 0.2,
        amplitude_jitter: float = 0.2,
        polarity: str = "dark",
        background: float = 200.0,
        contrast: float = 160.0,
        seed: int = 0,
    ):
        if polarity not in ("dark", "bright"):
            raise ValueError("polarity must be 'dark' or 'bright'.")
        if dot_sigma_px <= 0 or area_fraction <= 0:
            raise ValueError("dot_sigma_px and area_fraction must be positive.")
        self.extent = tuple(float(e) for e in extent)
        self.dot_sigma_px, self.area_fraction = float(dot_sigma_px), float(area_fraction)
        self.sigma_jitter, self.amplitude_jitter = float(sigma_jitter), float(amplitude_jitter)
        self.polarity, self.background, self.contrast = polarity, float(background), float(contrast)
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        x0, x1, y0, y1 = self.extent
        area = (x1 - x0) * (y1 - y0)
        n = rng.poisson(self.area_fraction * area / (np.pi * self.dot_sigma_px**2))
        self.px = rng.uniform(x0, x1, n)
        self.py = rng.uniform(y0, y1, n)
        self.sig = self.dot_sigma_px * np.clip(
            1 + self.sigma_jitter * rng.standard_normal(n), 0.6, 1.5
        )
        self.amp = np.clip(1 - self.amplitude_jitter * rng.random(n), 0.05, 0.999)

    def dot_centers(self) -> np.ndarray:
        return np.stack([self.px, self.py], axis=1)

    def render(self, xs, ys, centers_out=None):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        h, w = xs.shape
        cx = self.px if centers_out is None else centers_out[:, 0]
        cy = self.py if centers_out is None else centers_out[:, 1]
        # output-grid spacing per material px (supersampled grids are finer)
        step = float(np.median(np.abs(np.diff(xs[h // 2])))) if w > 1 else 1.0
        scale = 1.0 / max(step, 1e-6)
        radius = int(np.ceil(3.5 * self.sig.max() * scale * 1.05)) + 1
        icx = np.round(cx).astype(np.int64)
        icy = np.round(cy).astype(np.int64)
        near = (icx >= -radius) & (icx < w + radius) & (icy >= -radius) & (icy < h + radius)
        icx, icy = icx[near], icy[near]
        px, py, sig, amp = self.px[near], self.py[near], self.sig[near], self.amp[near]
        inv2s2 = 1.0 / (2.0 * sig**2)
        cut = 3.5**2 / 2.0  # skip contributions beyond 3.5 sigma
        xr, yr = xs.ravel(), ys.ravel()
        log_keep = np.zeros(h * w)
        idx_buf: list[np.ndarray] = []
        val_buf: list[np.ndarray] = []
        buffered = 0

        def flush() -> None:
            nonlocal log_keep, buffered
            if idx_buf:
                log_keep += np.bincount(
                    np.concatenate(idx_buf), np.concatenate(val_buf), minlength=h * w
                )
                idx_buf.clear()
                val_buf.clear()
            buffered = 0

        for dy in range(-radius, radius + 1):
            iy = icy + dy
            ok_y = (iy >= 0) & (iy < h)
            for dx in range(-radius, radius + 1):
                ix = icx + dx
                ok = ok_y & (ix >= 0) & (ix < w)
                if not ok.any():
                    continue
                flat = iy[ok] * w + ix[ok]
                gx = xr[flat] - px[ok]
                gy = yr[flat] - py[ok]
                q = (gx * gx + gy * gy) * inv2s2[ok]
                near_dot = q < cut
                if not near_dot.any():
                    continue
                g = amp[ok][near_dot] * np.exp(-q[near_dot])
                idx_buf.append(flat[near_dot])
                val_buf.append(np.log1p(-np.minimum(g, 0.999999)))
                buffered += g.size
                if buffered > 2_000_000:
                    flush()
        flush()
        coverage = 1.0 - np.exp(log_keep).reshape(h, w)
        sign = -1.0 if self.polarity == "dark" else 1.0
        return self.background + sign * self.contrast * coverage

    def to_dict(self):
        return {
            "kind": self.kind,
            "extent": self.extent,
            "dot_sigma_px": self.dot_sigma_px,
            "area_fraction": self.area_fraction,
            "sigma_jitter": self.sigma_jitter,
            "amplitude_jitter": self.amplitude_jitter,
            "polarity": self.polarity,
            "background": self.background,
            "contrast": self.contrast,
            "seed": self.seed,
            "n_dots": int(self.px.size),
        }


class RealPattern(SpecklePattern):
    """A real speckle image as pattern, sampled with cubic B-splines.

    Parameters
    ----------
    image : np.ndarray
        Real image (gray levels); material coordinates are its pixel coordinates.
    presmooth_sigma_px : float
        Gaussian pre-smoothing that removes most of the image's own (frozen) noise before it is
        used as a noise-free pattern; 0 keeps it unchanged.
    source : str
        Identifier for provenance.
    offset_xy : tuple of float
        Material point ``(x, y)`` is image pixel ``(x + ox, y + oy)``; lets a case window lie
        inside a padded crop so that moved material comes from real image content.
    """

    kind = "real"

    def __init__(
        self,
        image: np.ndarray,
        presmooth_sigma_px: float = 1.0,
        source: str = "array",
        offset_xy: tuple[float, float] = (0.0, 0.0),
    ):
        img = np.asarray(image, dtype=np.float64)
        if presmooth_sigma_px > 0:
            img = ndi.gaussian_filter(img, presmooth_sigma_px, mode="reflect")
        self.image = img
        self.presmooth_sigma_px = float(presmooth_sigma_px)
        self.source = source
        self.offset_xy = (float(offset_xy[0]), float(offset_xy[1]))
        self._coef = ndi.spline_filter(img, order=3, mode="mirror")

    def _sample(self, xs, ys) -> np.ndarray:
        return ndi.map_coordinates(
            self._coef,
            [np.asarray(ys, float), np.asarray(xs, float)],
            order=3,
            mode="mirror",
            prefilter=False,
        )

    def render(self, xs, ys, centers_out=None):
        ox, oy = self.offset_xy
        return self._sample(np.asarray(xs, float) + ox, np.asarray(ys, float) + oy)

    def interpolation_error_gl(
        self, shift: tuple[float, float] = (0.37, 0.61), border_px: int = 16
    ) -> float:
        """RMS difference between spline and exact Fourier sub-pixel shift of the pattern.

        Estimates the interpolation error that B-spline sampling adds to the current image.
        """
        from rficlib.synthetic import fourier_shift

        h, w = self.image.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        spline = self._sample(xx - shift[0], yy - shift[1])
        exact = fourier_shift(self.image, shift[0], shift[1])
        b = border_px
        return float(np.sqrt(np.mean((spline - exact)[b:-b, b:-b] ** 2)))

    def to_dict(self):
        return {
            "kind": self.kind,
            "presmooth_sigma_px": self.presmooth_sigma_px,
            "source": self.source,
            "shape": list(self.image.shape),
            "offset_xy": list(self.offset_xy),
        }


# --------------------------------------------------------------------------------------------
# Degradations
# --------------------------------------------------------------------------------------------


@dataclass
class Degradation:
    """Imaging degradations applied to a rendered image (in this order).

    Attributes
    ----------
    blur_sigma_px : float
        Gaussian blur (defocus approximation).
    illumination_gradient : tuple of float
        Relative multiplicative change across the image width and height.
    vignetting : float
        Relative darkening at the corners (quadratic).
    gain, offset : float
        Contrast factor around the image mean and brightness offset (GL).
    shot_noise_gain : float
        Signal-dependent noise variance per GL (Poisson-like, Gaussian approximation).
    noise_sigma : float
        Additive Gaussian noise standard deviation (GL).
    noise_corr_px : float
        Spatial correlation (Gaussian sigma) of the additive noise; 0 = white.
    noise_corr_xy_px : tuple of float
        Directional correlation of the additive noise: sigmas of 1-D Gaussian filters along x
        (within rows, the fast-scan direction of an SEM) and along y; (0, 0) = none. Applied
        after ``noise_corr_px``; the noise is rescaled to ``noise_sigma`` afterwards.
    line_offset_sigma : float
        Random additive offset per row (SEM line brightness jitter), GL.
    bit_depth : int
        Quantisation and clipping range ``0 .. 2**bit_depth - 1``; 0 disables both.
    """

    blur_sigma_px: float = 0.0
    illumination_gradient: tuple[float, float] = (0.0, 0.0)
    vignetting: float = 0.0
    gain: float = 1.0
    offset: float = 0.0
    shot_noise_gain: float = 0.0
    noise_sigma: float = 0.0
    noise_corr_px: float = 0.0
    noise_corr_xy_px: tuple[float, float] = (0.0, 0.0)
    line_offset_sigma: float = 0.0
    bit_depth: int = 8

    def apply(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Degrade ``img`` (float GL) with random numbers from ``rng``; returns float32."""
        out = np.asarray(img, dtype=np.float64)
        if self.blur_sigma_px > 0:
            out = ndi.gaussian_filter(out, self.blur_sigma_px, mode="reflect")
        h, w = out.shape
        if any(self.illumination_gradient) or self.vignetting:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
            xr, yr = xx / max(w - 1, 1) - 0.5, yy / max(h - 1, 1) - 0.5
            gxr, gyr = self.illumination_gradient
            out = out * (1 + gxr * xr + gyr * yr - self.vignetting * 2 * (xr**2 + yr**2))
        if self.gain != 1.0 or self.offset:
            m = out.mean()
            out = self.gain * (out - m) + m + self.offset
        if self.shot_noise_gain > 0:
            out = out + rng.standard_normal(out.shape) * np.sqrt(
                self.shot_noise_gain * np.clip(out, 0, None)
            )
        if self.noise_sigma > 0:
            n = rng.standard_normal(out.shape)
            if self.noise_corr_px > 0:
                n = ndi.gaussian_filter(n, self.noise_corr_px, mode="wrap")
            for axis, corr in ((1, self.noise_corr_xy_px[0]), (0, self.noise_corr_xy_px[1])):
                if corr > 0:
                    n = ndi.gaussian_filter1d(n, corr, axis=axis, mode="wrap")
            if self.noise_corr_px > 0 or any(c > 0 for c in self.noise_corr_xy_px):
                n /= n.std()
            out = out + self.noise_sigma * n
        if self.line_offset_sigma > 0:
            out = out + self.line_offset_sigma * rng.standard_normal((h, 1))
        if self.bit_depth:
            out = np.clip(np.round(out), 0, 2**self.bit_depth - 1)
        return out.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Parameters."""
        return jsonable(asdict(self))


# --------------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------------


@dataclass
class SyntheticCase:
    """A synthetic pair with ground truth.

    Attributes
    ----------
    case_id : str
        Identifier, e.g. ``"calibration-003"``.
    split : str
        ``"calibration"``, ``"validation"``, ``"test"`` or ``"demo"``.
    ref, cur : np.ndarray
        Degraded images (float32, quantised gray levels).
    mask : np.ndarray
        Region where the ground truth is valid (border margin, crack gap excluded).
    truth : GroundTruth
        Exact displacement information.
    intensity : IntensityMapping
        Nominal range of the images.
    meta : dict
        Pattern, field, degradations, seeds, generator version, interpolation estimate.
    """

    case_id: str
    split: str
    ref: np.ndarray
    cur: np.ndarray
    mask: np.ndarray
    truth: GroundTruth
    intensity: IntensityMapping
    meta: dict[str, Any] = field(default_factory=dict)

    def as_pair(self, with_mask: bool = False) -> ImagePair:
        """The case as an :class:`ImagePair` (identifiers set to the case id).

        The ground-truth validity ``mask`` is meant for *scoring*; by default it is not passed
        on as ROI, so the estimator behaves as on real data without a mask.
        """
        return pair_from_arrays(
            self.ref,
            self.cur,
            mask=self.mask if with_mask else None,
            intensity=self.intensity,
            ref_id=f"{self.case_id}/ref",
            cur_id=f"{self.case_id}/cur",
            metadata={"synthetic": True, "case_id": self.case_id, "split": self.split},
        )


def render_pair(
    pattern: SpecklePattern,
    truth: GroundTruth,
    shape: tuple[int, int],
    supersample: int = 2,
    gap_value: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render the clean reference and current image of a pattern under a known motion.

    Parameters
    ----------
    pattern : SpecklePattern
        Pattern in material coordinates (output pixel ``(x, y)`` of the reference shows
        material point ``(x, y)``).
    truth : GroundTruth
        Motion of the current image.
    shape : tuple of int
        Output (rows, columns).
    supersample : int
        Samples per pixel and axis (pixel-area integration).
    gap_value : float, optional
        Intensity inside an opened crack; default: darkest pattern value.

    Returns
    -------
    tuple of np.ndarray
        ``(ref, cur, material_ok)``: clean images (float64) and a boolean map of current-image
        pixels whose every sample found material (``False`` inside a crack gap).
    """
    s = int(supersample)
    h, w = shape
    fy, fx = np.mgrid[0 : h * s, 0 : w * s].astype(np.float64)
    xo, yo = (fx + 0.5) / s - 0.5, (fy + 0.5) / s - 0.5  # output px coordinates of samples

    def to_fine(cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
        return np.stack([(cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5], axis=1)

    def block_mean(a: np.ndarray) -> np.ndarray:
        return a.reshape(h, s, w, s).mean(axis=(1, 3))

    centers = pattern.dot_centers()
    ref_f = pattern.render(
        xo, yo, None if centers is None else to_fine(centers[:, 0], centers[:, 1])
    )
    total = truth.total_model()
    x_ideal = xo.copy()
    if truth.row_jitter_px is not None:
        x_ideal = xo + np.interp(
            yo, np.arange(truth.row_jitter_px.size, dtype=float), truth.row_jitter_px
        )
    mx, my, conv = inverse_map(total, x_ideal, yo)
    c_out = None
    if centers is not None:
        uu, vv = total.displacement(centers[:, 0], centers[:, 1])
        fcx, fcy = centers[:, 0] + uu, centers[:, 1] + vv
        if truth.row_jitter_px is not None:
            fcx = fcx - np.interp(
                fcy, np.arange(truth.row_jitter_px.size, dtype=float), truth.row_jitter_px
            )
        c_out = to_fine(fcx, fcy)
    cur_f = pattern.render(mx, my, c_out)
    if not conv.all():
        fill = float(ref_f.min()) if gap_value is None else gap_value
        cur_f = np.where(conv, cur_f, fill)
    material_ok = block_mean(conv.astype(np.float64)) > 0.999
    return block_mean(ref_f), block_mean(cur_f), material_ok


def make_case(
    case_id: str,
    split: str,
    pattern: SpecklePattern,
    truth: GroundTruth,
    shape: tuple[int, int],
    degradation_ref: Degradation,
    degradation_cur: Degradation,
    seed: int,
    supersample: int = 2,
    margin_px: int | None = None,
    discontinuity_margin_px: float = 6.0,
    extra_meta: dict[str, Any] | None = None,
) -> SyntheticCase:
    """Render, degrade and package one synthetic case.

    Parameters
    ----------
    case_id, split : str
        Identifier and split name.
    pattern : SpecklePattern
        Pattern in material coordinates.
    truth : GroundTruth
        Known motion.
    shape : tuple of int
        Image (rows, columns).
    degradation_ref, degradation_cur : Degradation
        Degradations of the two images (independent noise).
    seed : int
        Seed of the degradation noise (two independent streams are derived).
    supersample : int
        Samples per pixel and axis.
    margin_px : int, optional
        Border excluded from the valid mask (default: max |image motion| + 4 px).
    discontinuity_margin_px : float
        Distance from a displacement jump excluded from the mask (and from the gap).
    extra_meta : dict, optional
        Additional metadata.
    """
    ref_c, cur_c, material_ok = render_pair(pattern, truth, shape, supersample)
    ss = np.random.SeedSequence(seed)
    r1, r2 = (np.random.default_rng(s) for s in ss.spawn(2))
    ref = degradation_ref.apply(ref_c, r1)
    cur = degradation_cur.apply(cur_c, r2)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u, v = truth.image_motion(xx, yy)
    if margin_px is None:
        margin_px = int(np.ceil(np.nanmax(np.hypot(u, v)))) + 4
    mask = np.zeros(shape, dtype=bool)
    mask[margin_px : h - margin_px, margin_px : w - margin_px] = True
    if not truth.physical.continuous:
        mask &= ~truth.near_discontinuity(xx, yy, discontinuity_margin_px)
    # reference positions whose current-image location lies in the gap
    xc, yc = (
        np.clip(np.round(xx + u), 0, w - 1).astype(int),
        np.clip(np.round(yy + v), 0, h - 1).astype(int),
    )
    mask &= material_ok[yc, xc]
    bits = max(degradation_ref.bit_depth, degradation_cur.bit_depth)
    intensity = (
        IntensityMapping(f"uint{8 if bits <= 8 else 16}", bits, 0.0, float(2**bits - 1), "declared")
        if bits
        else IntensityMapping(
            "float32",
            None,
            float(min(ref.min(), cur.min())),
            float(max(ref.max(), cur.max())),
            "data",
        )
    )
    meta = {
        "generator": GENERATOR_VERSION,
        "pattern": pattern.to_dict(),
        "truth": truth.to_dict(),
        "degradation_ref": degradation_ref.to_dict(),
        "degradation_cur": degradation_cur.to_dict(),
        "seed": int(seed),
        "supersample": int(supersample),
        "margin_px": int(margin_px),
        "interpolation_free": isinstance(pattern, GaussianDotPattern),
        "mask_fraction": float(mask.mean()),
        **(extra_meta or {}),
    }
    if isinstance(pattern, RealPattern):
        meta["interp_rms_gl"] = pattern.interpolation_error_gl()
    return SyntheticCase(case_id, split, ref, cur, mask, truth, intensity, meta)


# --------------------------------------------------------------------------------------------
# Random field families
# --------------------------------------------------------------------------------------------


def random_smooth_field(
    rng: np.random.Generator,
    shape: tuple[int, int],
    max_translation_px: float = 3.0,
    max_rotation_rad: float = 3e-3,
    max_strain: float = 3e-3,
    sine_amplitude_px: tuple[float, float] = (0.15, 0.5),
    sine_wavelength_px: tuple[float, float] = (90.0, 250.0),
) -> Composite:
    """Translation + small rotation and strain + one sinusoidal component (smooth field)."""
    h, w = shape
    center = ((w - 1) / 2, (h - 1) / 2)
    t = tuple(rng.uniform(-max_translation_px, max_translation_px, 2))
    aff = Affine.from_strain(
        exx=rng.uniform(-max_strain, max_strain),
        eyy=rng.uniform(-max_strain, max_strain),
        exy=rng.uniform(-0.5 * max_strain, 0.5 * max_strain),
        rotation_rad=rng.uniform(-max_rotation_rad, max_rotation_rad),
        translation=t,
        center=center,
    )
    sine = Sine(
        amplitude_px=rng.uniform(*sine_amplitude_px),
        wavelength_px=rng.uniform(*sine_wavelength_px),
        angle_deg=rng.choice([0.0, 90.0]) + rng.uniform(-20, 20),
        component=str(rng.choice(["u", "v"])),
        phase_rad=rng.uniform(0, 2 * np.pi),
    )
    return Composite([aff, sine])


def random_localized_field(rng: np.random.Generator, shape: tuple[int, int]) -> Composite:
    """Small affine field + a shear band through the image (localised deformation)."""
    h, w = shape
    center = ((w - 1) / 2, (h - 1) / 2)
    aff = Affine.from_strain(
        exx=rng.uniform(-2e-3, 2e-3),
        eyy=rng.uniform(-2e-3, 2e-3),
        translation=tuple(rng.uniform(-2, 2, 2)),
        center=center,
    )
    band = ShearBand(
        center=(center[0] + rng.uniform(-0.15, 0.15) * w, center[1] + rng.uniform(-0.15, 0.15) * h),
        angle_deg=rng.uniform(20, 70) * rng.choice([-1, 1]),
        width_px=rng.uniform(10, 30),
        slip_px=rng.uniform(0.5, 2.0),
    )
    return Composite([aff, band])


def random_crack_field(rng: np.random.Generator, shape: tuple[int, int]) -> Composite:
    """Small affine field + an edge crack opening by 0.5-3 px (displacement discontinuity)."""
    h, w = shape
    center = ((w - 1) / 2, (h - 1) / 2)
    aff = Affine.from_strain(
        exx=rng.uniform(-2e-3, 2e-3),
        eyy=rng.uniform(1e-3, 3e-3),
        translation=tuple(rng.uniform(-2, 2, 2)),
        center=center,
    )
    crack = Crack(
        tip=(rng.uniform(0.35, 0.6) * w, rng.uniform(0.4, 0.6) * h),
        angle_deg=rng.uniform(-10, 10),
        opening_px=rng.uniform(0.5, 3.0),
        sliding_px=rng.uniform(-0.5, 0.5),
        ramp_px=rng.uniform(0.2, 0.4) * w,
    )
    return Composite([aff, crack])


FIELD_FAMILIES = {
    "smooth": random_smooth_field,
    "localized": random_localized_field,
    "crack": random_crack_field,
}


def dot_pattern_for(
    shape: tuple[int, int],
    rng: np.random.Generator,
    dot_diameter_px: float = 3.5,
    area_fraction: float = 0.5,
    margin_px: float = 40.0,
    background: float = 190.0,
    contrast: float = 150.0,
    polarity: str = "dark",
) -> GaussianDotPattern:
    """Dot pattern covering an image of ``shape`` plus a margin, with a given dot diameter."""
    h, w = shape
    return GaussianDotPattern(
        (-margin_px, w + margin_px, -margin_px, h + margin_px),
        dot_sigma_px=dot_diameter_px / 2.355,
        area_fraction=area_fraction,
        polarity=polarity,
        background=background,
        contrast=contrast,
        seed=int(rng.integers(0, 2**31 - 1)),
    )


def make_dot_case(
    case_id: str,
    split: str,
    index: int,
    shape: tuple[int, int] = (256, 256),
    family: str = "smooth",
    dot_diameter_px: float = 3.5,
    noise_sigma: float = 4.0,
    noise_corr_px: float = 0.0,
    noise_corr_xy_px: tuple[float, float] = (0.0, 0.0),
    blur_cur_px: float = 0.0,
    gain_cur: float = 1.0,
    offset_cur: float = 0.0,
    illumination_gradient: tuple[float, float] = (0.0, 0.0),
    drift_px: tuple[float, float] | None = None,
    row_jitter_sigma_px: float = 0.0,
    base_seed: int = 0,
    supersample: int = 2,
    bit_depth: int = 8,
) -> SyntheticCase:
    """Convenience generator: analytic dot pattern, random field family and degradations.

    All random choices are derived from ``(base_seed, split, index)``.
    """
    rng_pattern = np.random.default_rng(derive_seed(base_seed, split, index, 0))
    rng_field = np.random.default_rng(derive_seed(base_seed, split, index, 1))
    physical = FIELD_FAMILIES[family](rng_field, shape)
    drift = None if drift_px is None else Translation(*drift_px)
    jitter = None
    if row_jitter_sigma_px > 0:
        rng_j = np.random.default_rng(derive_seed(base_seed, split, index, 3))
        jitter = row_jitter_sigma_px * rng_j.standard_normal(shape[0])
    truth = GroundTruth(physical, drift, jitter)
    pattern = dot_pattern_for(shape, rng_pattern, dot_diameter_px)
    deg_ref = Degradation(
        noise_sigma=noise_sigma,
        noise_corr_px=noise_corr_px,
        noise_corr_xy_px=tuple(noise_corr_xy_px),
        bit_depth=bit_depth,
        illumination_gradient=illumination_gradient,
    )
    deg_cur = Degradation(
        noise_sigma=noise_sigma,
        noise_corr_px=noise_corr_px,
        noise_corr_xy_px=tuple(noise_corr_xy_px),
        blur_sigma_px=blur_cur_px,
        gain=gain_cur,
        offset=offset_cur,
        bit_depth=bit_depth,
        illumination_gradient=illumination_gradient,
    )
    return make_case(
        case_id,
        split,
        pattern,
        truth,
        shape,
        deg_ref,
        deg_cur,
        derive_seed(base_seed, split, index, 2),
        supersample,
        extra_meta={"family": family, "index": index, "base_seed": base_seed},
    )
