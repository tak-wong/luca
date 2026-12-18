"""Module C: modular preprocessing operators for image pairs.

Every operator

- works on a *pair* (reference, current) so that both images are treated consistently,
- has declared, validated parameters (:class:`ParamSpec`) with physical units,
- preserves the image shape unless it is a spatial operator (only :class:`Rescale` changes it),
- records the coordinate change it makes (:class:`~rficlib.prep.transforms.PairTransform`;
  identity for all intensity operators) and the *resolved* absolute parameter values it used,
- is deterministic (no randomness is used by any operator).

Operators are candidates, not recommendations. Several of them (for example CLAHE, histogram
matching, sharpening) are included so that the evaluation can show when they *hurt*
displacement accuracy; notebook 004 found that global histogram equalisation and local contrast
normalisation increase the DICTr error.

Noise-relative parameters (``*_rel``) are multiplied by the noise standard deviation estimated on
the reference image (:func:`rficlib.prep.quality.noise_sigma`) unless an absolute
``noise_sigma`` is given; :meth:`Operator.frozen_spec` returns a spec with the absolute values
filled in, for exact re-use on later frames.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from scipy import ndimage as ndi

from rficlib.prep.data import IntensityMapping
from rficlib.prep.transforms import (
    AffineTransform,
    IdentityTransform,
    PairTransform,
    ScaleTransform,
    TranslationTransform,
)

# --------------------------------------------------------------------------------------------
# Parameters and specs
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """Declaration of one operator parameter.

    Attributes
    ----------
    name : str
        Parameter name.
    kind : str
        ``"float"``, ``"int"``, ``"choice"`` or ``"bool"``.
    default : Any
        Default value (``None`` allowed for optional absolute overrides).
    low, high : float, optional
        Bounds for numeric parameters (inclusive); also the optimisation range.
    choices : tuple
        Allowed values for ``"choice"``.
    log : bool
        Search on a logarithmic scale.
    unit : str
        Physical unit, e.g. ``"px"``, ``"GL"`` or ``"x noise sigma"``.
    help : str
        One-line description.
    optional : bool
        ``None`` is an allowed value (used for absolute overrides such as ``noise_sigma``).
    tunable : bool
        Whether the optimiser may vary the parameter.
    """

    name: str
    kind: str
    default: Any
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] = ()
    log: bool = False
    unit: str = ""
    help: str = ""
    optional: bool = False
    tunable: bool = True

    def validate(self, value: Any, op_name: str) -> Any:
        """Return the validated (type-converted) value or raise ``ValueError``."""
        where = f"{op_name}.{self.name}"
        if value is None:
            if self.optional:
                return None
            raise ValueError(f"{where} must not be None.")
        if self.kind == "bool":
            if not isinstance(value, bool | np.bool_):
                raise ValueError(f"{where} must be a bool, got {value!r}.")
            return bool(value)
        if self.kind == "choice":
            if value not in self.choices:
                raise ValueError(f"{where} must be one of {self.choices}, got {value!r}.")
            return value
        if self.kind == "int":
            if isinstance(value, bool) or not float(value).is_integer():
                raise ValueError(f"{where} must be an integer, got {value!r}.")
            value = int(value)
        elif self.kind == "float":
            if isinstance(value, bool) or not np.isfinite(float(value)):
                raise ValueError(f"{where} must be a finite number, got {value!r}.")
            value = float(value)
        else:  # pragma: no cover - programming error
            raise ValueError(f"unknown parameter kind {self.kind!r}.")
        if self.low is not None and value < self.low:
            raise ValueError(f"{where} = {value} is below the minimum {self.low}.")
        if self.high is not None and value > self.high:
            raise ValueError(f"{where} = {value} is above the maximum {self.high}.")
        return value

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable description."""
        return {
            "name": self.name,
            "kind": self.kind,
            "default": self.default,
            "low": self.low,
            "high": self.high,
            "choices": list(self.choices),
            "log": self.log,
            "unit": self.unit,
            "help": self.help,
        }


def _freeze(params: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((str(k), v) for k, v in params.items()))


@dataclass(frozen=True)
class OpSpec:
    """Serializable, hashable reference to an operator with parameters.

    Use :meth:`create` to build one: ``OpSpec.create("gaussian", sigma_px=1.0)``.
    """

    name: str
    params: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def create(cls, name: str, **params: Any) -> OpSpec:
        """Validated spec with defaults filled in."""
        op_cls = get_operator(name)
        return cls(name, _freeze(op_cls.validate_params(params)))

    @property
    def kwargs(self) -> dict[str, Any]:
        """Parameters as a dict."""
        return dict(self.params)

    def build(self) -> Operator:
        """Instantiate the operator."""
        return get_operator(self.name)(**self.kwargs)

    def with_params(self, **updates: Any) -> OpSpec:
        """Copy with some parameters replaced (validated)."""
        return OpSpec.create(self.name, **{**self.kwargs, **updates})

    def to_dict(self) -> dict[str, Any]:
        """``{"name": ..., "params": {...}}``."""
        return {"name": self.name, "params": {k: _plain(v) for k, v in self.params}}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | str) -> OpSpec:
        """Inverse of :meth:`to_dict`; a bare string means default parameters."""
        if isinstance(d, str):
            return cls.create(d)
        return cls.create(d["name"], **dict(d.get("params", {})))

    def label(self, short: bool = True) -> str:
        """Readable label, e.g. ``gaussian(sigma_px=1)``; ``None`` values are omitted."""
        op_cls = get_operator(self.name)
        shown = []
        for k, v in self.params:
            if v is None:
                continue
            spec = op_cls.param(k)
            if short and spec is not None and not spec.tunable:
                continue
            shown.append(f"{k}={_fmt(v)}")
        return f"{self.name}({', '.join(shown)})" if shown else self.name


def _plain(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    return v


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


# --------------------------------------------------------------------------------------------
# Operator base classes
# --------------------------------------------------------------------------------------------


@dataclass
class OpContext:
    """Information shared by the operators of one pipeline run.

    Attributes
    ----------
    intensity : IntensityMapping
        Nominal intensity range of the pair (fixed for the series).
    mask : np.ndarray or None
        ROI on the (current processed) reference grid.
    """

    intensity: IntensityMapping
    mask: np.ndarray | None = None


@dataclass
class OpResult:
    """Output of one operator application.

    Attributes
    ----------
    ref, cur : np.ndarray
        Processed images (float32).
    transform : PairTransform
        Coordinate change made by this step (identity for intensity operators).
    mask : np.ndarray or None
        ROI on the processed reference grid.
    resolved : dict
        Absolute parameter values used (e.g. noise-relative values converted to GL).
    notes : list of str
        Remarks, e.g. registration results or clipping.
    """

    ref: np.ndarray
    cur: np.ndarray
    transform: PairTransform
    mask: np.ndarray | None
    resolved: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Operator(ABC):
    """Base class of all preprocessing operators.

    Subclasses define the class attributes below and implement :meth:`apply`.
    """

    name: ClassVar[str]
    category: ClassVar[str]
    summary: ClassVar[str]
    params_spec: ClassVar[tuple[ParamSpec, ...]] = ()
    spatial: ClassVar[bool] = False
    symmetric: ClassVar[bool] = True
    screening: ClassVar[tuple[dict[str, Any], ...]] = ()
    caveat: ClassVar[str] = ""

    def __init__(self, **params: Any):
        self.params = self.validate_params(params)

    @classmethod
    def param(cls, name: str) -> ParamSpec | None:
        """Spec of parameter ``name`` or ``None``."""
        return next((p for p in cls.params_spec if p.name == name), None)

    @classmethod
    def validate_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        """Fill defaults, convert types and check bounds; unknown names raise ``ValueError``."""
        known = {p.name for p in cls.params_spec}
        unknown = set(params) - known
        if unknown:
            raise ValueError(
                f"{cls.name}: unknown parameters {sorted(unknown)}; known {sorted(known)}."
            )
        return {
            p.name: p.validate(params.get(p.name, p.default), cls.name) for p in cls.params_spec
        }

    def spec(self) -> OpSpec:
        """Spec of this operator instance."""
        return OpSpec(self.name, _freeze(self.params))

    def frozen_spec(self, resolved: dict[str, Any]) -> OpSpec:
        """Spec with noise-relative parameters replaced by the absolute values that were used.

        The default keeps the spec unchanged except that ``noise_sigma`` is fixed if it was
        resolved; operators override this when more parameters are data-dependent.
        """
        if self.param("noise_sigma") is not None and resolved.get("noise_sigma") is not None:
            return self.spec().with_params(noise_sigma=float(resolved["noise_sigma"]))
        return self.spec()

    @abstractmethod
    def apply(self, ref: np.ndarray, cur: np.ndarray, ctx: OpContext) -> OpResult:
        """Process the pair."""

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """Metadata for documentation and reports."""
        return {
            "name": cls.name,
            "category": cls.category,
            "summary": cls.summary,
            "spatial": cls.spatial,
            "symmetric": cls.symmetric,
            "caveat": cls.caveat,
            "params": [p.to_dict() for p in cls.params_spec],
        }


class FilterOp(Operator):
    """An operator that applies the same single-image filter to both images.

    Parameters are resolved once per pair (from the reference image) and then used for both
    images, so that reference and current image are processed identically.
    """

    def resolve(self, ref: np.ndarray, cur: np.ndarray, ctx: OpContext) -> dict[str, Any]:
        """Absolute parameter values for this pair (default: the parameters themselves)."""
        return dict(self.params)

    @abstractmethod
    def filter(self, img: np.ndarray, p: dict[str, Any], ctx: OpContext) -> np.ndarray:
        """Filter one image with resolved parameters ``p``."""

    def apply(self, ref: np.ndarray, cur: np.ndarray, ctx: OpContext) -> OpResult:
        p = self.resolve(ref, cur, ctx)
        out_r = np.asarray(self.filter(ref, p, ctx), dtype=np.float32)
        out_c = np.asarray(self.filter(cur, p, ctx), dtype=np.float32)
        if out_r.shape != ref.shape or out_c.shape != cur.shape:  # pragma: no cover - guard
            raise RuntimeError(f"{self.name} changed the image shape.")
        return OpResult(out_r, out_c, PairTransform.identity(), ctx.mask, p)


NOISE_SIGMA = ParamSpec(
    "noise_sigma",
    "float",
    None,
    low=0.0,
    optional=True,
    tunable=False,
    unit="GL",
    help="Absolute noise sigma; estimated on the reference image if None.",
)


def _noise(ref: np.ndarray, params: dict[str, Any], ctx: OpContext) -> float:
    """Noise sigma for noise-relative parameters (absolute override or estimate on ``ref``)."""
    if params.get("noise_sigma") is not None:
        return float(params["noise_sigma"])
    from rficlib.prep.quality import noise_sigma

    return max(noise_sigma(ref, ctx.mask), 1e-6 * ctx.intensity.span)


# --------------------------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------------------------


class Identity(Operator):
    """No preprocessing (the baseline every pipeline is compared with)."""

    name = "identity"
    category = "identity"
    summary = "No change."
    screening = ({},)

    def apply(self, ref: np.ndarray, cur: np.ndarray, ctx: OpContext) -> OpResult:
        return OpResult(
            ref.astype(np.float32, copy=True),
            cur.astype(np.float32, copy=True),
            PairTransform.identity(),
            ctx.mask,
        )


# --------------------------------------------------------------------------------------------
# Noise reduction
# --------------------------------------------------------------------------------------------


class Gaussian(FilterOp):
    """Isotropic Gaussian low-pass filter."""

    name = "gaussian"
    category = "denoise"
    summary = "Gaussian smoothing (reflect borders, kernel truncated at 4 sigma)."
    params_spec = (
        ParamSpec("sigma_px", "float", 1.0, 0.2, 4.0, unit="px", help="Kernel standard deviation."),
    )
    screening = ({"sigma_px": 0.5}, {"sigma_px": 0.8}, {"sigma_px": 1.2}, {"sigma_px": 1.8})
    caveat = "Reduces noise and interpolation bias but also speckle contrast and gradients."

    def filter(self, img: np.ndarray, p: dict[str, Any], ctx: OpContext) -> np.ndarray:
        return ndi.gaussian_filter(img.astype(np.float32), p["sigma_px"], mode="reflect")


class Median(FilterOp):
    """Square median filter (impulse noise, hot/dead pixels)."""

    name = "median"
    category = "denoise"
    summary = "Median filter with a square window."
    params_spec = (
        ParamSpec("size_px", "choice", 3, choices=(3, 5, 7), unit="px", help="Window side."),
    )
    screening = ({"size_px": 3}, {"size_px": 5})
    caveat = "Non-linear; can shift the centroid of small dots and create flat plateaus."

    def filter(self, img: np.ndarray, p: dict[str, Any], ctx: OpContext) -> np.ndarray:
        return ndi.median_filter(img.astype(np.float32), size=p["size_px"], mode="reflect")


class Bilateral(FilterOp):
    """Edge-preserving bilateral filter (scikit-image)."""

    name = "bilateral"
    category = "denoise"
    summary = "Bilateral filter; range kernel width relative to the noise sigma."
    params_spec = (
        ParamSpec("sigma_spatial_px", "float", 1.5, 0.5, 4.0, unit="px", help="Spatial sigma."),
        ParamSpec(
            "sigma_color_rel", "float", 2.0, 0.5, 6.0, unit="x noise sigma", help="Range sigma."
        ),
        NOISE_SIGMA,
    )
    screening = (
        {"sigma_spatial_px": 1.0, "sigma_color_rel": 2.0},
        {"sigma_spatial_px": 1.5, "sigma_color_rel": 3.0},
    )
    caveat = "Slow (scikit-image implementation); weights depend on intensity differences."

    def resolve(self, ref, cur, ctx):
        s = _noise(ref, self.params, ctx)
        return {**self.params, "noise_sigma": s, "sigma_color": self.params["sigma_color_rel"] * s}

    def filter(self, img, p, ctx):
        from skimage.restoration import denoise_bilateral

        win = 2 * math.ceil(2.5 * p["sigma_spatial_px"]) + 1
        out = denoise_bilateral(
            img.astype(np.float64),
            win_size=win,
            sigma_color=p["sigma_color"],
            sigma_spatial=p["sigma_spatial_px"],
            bins=10000,
            mode="reflect",
        )
        return out.astype(np.float32)


class NonLocalMeans(FilterOp):
    """Non-local means denoising (scikit-image, fast mode, noise-aware weights)."""

    name = "nl_means"
    category = "denoise"
    summary = "Non-local means; cut-off h relative to the noise sigma."
    params_spec = (
        ParamSpec("h_rel", "float", 0.8, 0.2, 2.0, unit="x noise sigma", help="Cut-off distance."),
        ParamSpec("patch_size", "choice", 5, choices=(3, 5, 7), unit="px", help="Patch side."),
        ParamSpec("patch_distance", "int", 5, 2, 11, unit="px", help="Search radius."),
        NOISE_SIGMA,
    )
    screening = ({"h_rel": 0.6}, {"h_rel": 0.9}, {"h_rel": 1.2})
    caveat = "Can copy texture between similar patches; slower than linear filters."

    def resolve(self, ref, cur, ctx):
        s = _noise(ref, self.params, ctx)
        return {**self.params, "noise_sigma": s, "h": self.params["h_rel"] * s}

    def filter(self, img, p, ctx):
        from skimage.restoration import denoise_nl_means

        out = denoise_nl_means(
            img.astype(np.float64),
            patch_size=p["patch_size"],
            patch_distance=p["patch_distance"],
            h=p["h"],
            fast_mode=True,
            sigma=p["noise_sigma"],
            preserve_range=True,
        )
        return out.astype(np.float32)


class Wavelet(FilterOp):
    """Wavelet shrinkage denoising (scikit-image, PyWavelets)."""

    name = "wavelet"
    category = "denoise"
    summary = "Wavelet coefficient shrinkage (BayesShrink or VisuShrink, soft thresholding)."
    params_spec = (
        ParamSpec("wavelet", "choice", "sym4", choices=("db1", "db2", "sym4"), help="Wavelet."),
        ParamSpec("method", "choice", "BayesShrink", choices=("BayesShrink", "VisuShrink")),
        ParamSpec("sigma_scale", "float", 1.0, 0.25, 3.0, unit="x noise sigma", help="Scale."),
        NOISE_SIGMA,
    )
    screening = ({"sigma_scale": 0.7}, {"sigma_scale": 1.0}, {"sigma_scale": 1.5})
    caveat = "db1 (Haar) creates blocky artefacts; thresholds act on all scales."

    def resolve(self, ref, cur, ctx):
        return {**self.params, "noise_sigma": _noise(ref, self.params, ctx)}

    def filter(self, img, p, ctx):
        from skimage.restoration import denoise_wavelet

        out = denoise_wavelet(
            img.astype(np.float64),
            sigma=p["noise_sigma"] * p["sigma_scale"],
            wavelet=p["wavelet"],
            mode="soft",
            method=p["method"],
            rescale_sigma=True,
        )
        return out.astype(np.float32)


class TotalVariation(FilterOp):
    """Total-variation denoising (Chambolle's algorithm, scikit-image)."""

    name = "tv"
    category = "denoise"
    summary = "Total-variation denoising; weight relative to the normalised noise sigma."
    params_spec = (
        ParamSpec(
            "weight_rel", "float", 1.0, 0.1, 4.0, log=True, unit="x noise sigma", help="Weight."
        ),
        NOISE_SIGMA,
    )
    screening = ({"weight_rel": 0.5}, {"weight_rel": 1.0}, {"weight_rel": 2.0})
    caveat = "Favours piecewise-constant images (staircasing); can flatten small dots."

    def resolve(self, ref, cur, ctx):
        s = _noise(ref, self.params, ctx)
        return {
            **self.params,
            "noise_sigma": s,
            "weight": self.params["weight_rel"] * s / ctx.intensity.span,
        }

    def filter(self, img, p, ctx):
        from skimage.restoration import denoise_tv_chambolle

        norm = ctx.intensity.normalized(img).astype(np.float64)
        return ctx.intensity.from_normalized(denoise_tv_chambolle(norm, weight=p["weight"]))


# --------------------------------------------------------------------------------------------
# Intensity and contrast
# --------------------------------------------------------------------------------------------


class Normalize(Operator):
    """Linear intensity normalisation.

    The ``p_low`` / ``p_high`` percentiles (inside the ROI) are mapped to 5 % and 95 % of the
    nominal range. With ``mode = "shared"`` the map is computed on the reference and applied to
    both images, so relative intensities are preserved. With ``mode = "per_image"`` each image
    gets its own map, which removes a global brightness and contrast change between the images
    (useful for estimators that are not intensity invariant). Values are not clipped.
    """

    name = "normalize"
    category = "intensity"
    summary = "Linear normalisation from percentiles: one map for both images, or one per image."
    params_spec = (
        ParamSpec("p_low", "float", 0.5, 0.0, 20.0, unit="%", help="Lower percentile."),
        ParamSpec("p_high", "float", 99.5, 80.0, 100.0, unit="%", help="Upper percentile."),
        ParamSpec(
            "mode",
            "choice",
            "shared",
            choices=("shared", "per_image"),
            help="One map from the reference for both images, or one map per image.",
        ),
    )
    screening = ({"mode": "per_image"}, {"mode": "shared"})
    caveat = (
        "No effect on ZNCC/ZNSSD-based DIC (invariant to affine intensity changes). per_image "
        "also removes genuine global intensity changes (they carry no displacement information)."
    )

    def _map(self, img: np.ndarray, ctx: OpContext, which: str) -> tuple[float, float]:
        values = img[ctx.mask] if ctx.mask is not None and ctx.mask.any() else img
        lo, hi = np.percentile(values, [self.params["p_low"], self.params["p_high"]])
        if hi <= lo:
            raise ValueError(f"normalize: {which} image has no contrast between the percentiles.")
        im = ctx.intensity
        t_lo, t_hi = im.nominal_min + 0.05 * im.span, im.nominal_max - 0.05 * im.span
        gain = (t_hi - t_lo) / (hi - lo)
        return float(gain), float(t_lo - gain * lo)

    def apply(self, ref, cur, ctx):
        gain, offset = self._map(ref, ctx, "reference")
        resolved = {**self.params, "gain": gain, "offset": offset}
        gain_c, offset_c = gain, offset
        if self.params["mode"] == "per_image":
            # the ROI mask lives on the reference grid; for the percentiles of the current image
            # it is a good approximation as long as the motion is small against the mask features
            gain_c, offset_c = self._map(cur, ctx, "current")
            resolved |= {"gain_cur": gain_c, "offset_cur": offset_c}
        return OpResult(
            (gain * ref + offset).astype(np.float32),
            (gain_c * cur + offset_c).astype(np.float32),
            PairTransform.identity(),
            ctx.mask,
            resolved,
        )


class Background(Operator):
    """Illumination (background) correction with a large Gaussian background estimate.

    Each image gets its own background estimate, since illumination can change between frames;
    the result is rescaled to the mean background of the reference so both stay in gray levels.
    """

    name = "background"
    category = "intensity"
    summary = "Divide by (or subtract) a large-scale Gaussian background, per image."
    params_spec = (
        ParamSpec(
            "sigma_px", "float", 48.0, 4.0, 512.0, log=True, unit="px", help="Background scale."
        ),
        ParamSpec("mode", "choice", "divide", choices=("divide", "subtract"), help="Correction."),
    )
    screening = ({"sigma_px": 64.0}, {"sigma_px": 24.0})  # mild (large scale) first
    caveat = "sigma_px must be much larger than the speckle, else texture is removed."

    def apply(self, ref, cur, ctx):
        s = self.params["sigma_px"]
        bg_r = ndi.gaussian_filter(ref.astype(np.float32), s, mode="reflect")
        bg_c = ndi.gaussian_filter(cur.astype(np.float32), s, mode="reflect")
        level = float(bg_r.mean())
        eps = 1e-3 * ctx.intensity.span
        if self.params["mode"] == "divide":
            out_r = ref / np.maximum(bg_r, eps) * level
            out_c = cur / np.maximum(bg_c, eps) * level
        else:
            out_r = ref - bg_r + level
            out_c = cur - bg_c + level
        resolved = {**self.params, "level": level}
        return OpResult(
            out_r.astype(np.float32),
            out_c.astype(np.float32),
            PairTransform.identity(),
            ctx.mask,
            resolved,
        )


class Bandpass(Operator):
    """Difference-of-Gaussians band-pass: removes pixel noise and slow illumination together."""

    name = "bandpass"
    category = "frequency"
    summary = "G(sigma_low) * I - G(sigma_high) * I + mean(reference), per image."
    params_spec = (
        ParamSpec(
            "sigma_low_px",
            "float",
            0.8,
            0.0,
            3.0,
            unit="px",
            help="Noise low-pass sigma (0: none).",
        ),
        ParamSpec(
            "sigma_high_px",
            "float",
            32.0,
            4.0,
            256.0,
            log=True,
            unit="px",
            help="Background sigma.",
        ),
    )
    screening = (
        {"sigma_low_px": 0.0, "sigma_high_px": 32.0},
        {"sigma_low_px": 0.8, "sigma_high_px": 32.0},
        {"sigma_low_px": 1.2, "sigma_high_px": 16.0},
    )
    caveat = "sigma_high_px close to the speckle size removes texture."

    def apply(self, ref, cur, ctx):
        lo, hi = self.params["sigma_low_px"], self.params["sigma_high_px"]
        if hi <= lo:
            raise ValueError("bandpass: sigma_high_px must exceed sigma_low_px.")
        level = float(ref.mean())

        def band(img: np.ndarray) -> np.ndarray:
            f = img.astype(np.float32)
            low = ndi.gaussian_filter(f, lo, mode="reflect") if lo > 0 else f
            return low - ndi.gaussian_filter(f, hi, mode="reflect") + level

        return OpResult(
            band(ref),
            band(cur),
            PairTransform.identity(),
            ctx.mask,
            {**self.params, "level": level},
        )


class CLAHE(Operator):
    """Contrast Limited Adaptive Histogram Equalisation (scikit-image), per image.

    The images are first mapped to [0, 1] with the *shared* nominal range; CLAHE itself is a
    non-linear, locally adaptive mapping per image and amplifies noise in flat regions.
    """

    name = "clahe"
    category = "intensity"
    summary = "CLAHE on the shared normalised range, mapped back to gray levels."
    params_spec = (
        ParamSpec("clip_limit", "float", 0.01, 0.002, 0.05, log=True, help="Contrast clip limit."),
        ParamSpec("kernel_px", "int", 128, 16, 512, log=True, unit="px", help="Tile size."),
    )
    screening = ({"clip_limit": 0.01, "kernel_px": 128},)
    caveat = "Non-linear and different for each image; known to amplify noise (notebook 004)."

    def apply(self, ref, cur, ctx):
        from skimage.exposure import equalize_adapthist

        im = ctx.intensity

        def eq(img: np.ndarray) -> np.ndarray:
            norm = np.clip(im.normalized(img), 0.0, 1.0).astype(np.float64)
            out = equalize_adapthist(
                norm, kernel_size=self.params["kernel_px"], clip_limit=self.params["clip_limit"]
            )
            return im.from_normalized(out)

        return OpResult(eq(ref), eq(cur), PairTransform.identity(), ctx.mask, dict(self.params))


class HistogramMatch(Operator):
    """Map the gray values of the current image onto the reference histogram."""

    name = "hist_match"
    category = "intensity"
    summary = "Histogram matching of the current image to the reference (asymmetric)."
    symmetric = False
    screening = ({},)
    caveat = "Non-linear; did not help DICTr in notebook 004."

    def apply(self, ref, cur, ctx):
        from skimage.exposure import match_histograms

        out_c = match_histograms(cur.astype(np.float64), ref.astype(np.float64))
        return OpResult(
            ref.astype(np.float32, copy=True),
            out_c.astype(np.float32),
            PairTransform.identity(),
            ctx.mask,
            {},
        )


# --------------------------------------------------------------------------------------------
# Frequency domain and sharpening
# --------------------------------------------------------------------------------------------


class Lowpass(FilterOp):
    """Butterworth low-pass filter in the Fourier domain (reflect-padded)."""

    name = "lowpass"
    category = "frequency"
    summary = "Butterworth low-pass, |H(f)|^2 = 1 / (1 + (f / f_c)^(2n)), cut-off in cycles/px."
    params_spec = (
        ParamSpec("cutoff_cyc_px", "float", 0.25, 0.05, 0.5, unit="cycles/px", help="Cut-off."),
        ParamSpec("order", "choice", 4, choices=(2, 4, 8), help="Filter order n."),
    )
    screening = ({"cutoff_cyc_px": 0.35}, {"cutoff_cyc_px": 0.25}, {"cutoff_cyc_px": 0.18})
    caveat = "Sharp cut-offs ring around high-contrast dots."

    def filter(self, img, p, ctx):
        pad = 32
        f = np.pad(img.astype(np.float64), pad, mode="reflect")
        fy = np.fft.fftfreq(f.shape[0])[:, None]
        fx = np.fft.rfftfreq(f.shape[1])[None, :]
        h = 1.0 / (1.0 + (np.hypot(fx, fy) / p["cutoff_cyc_px"]) ** (2 * p["order"]))
        out = np.fft.irfft2(np.fft.rfft2(f) * h, s=f.shape)
        return out[pad:-pad, pad:-pad].astype(np.float32)


class Unsharp(FilterOp):
    """Conservative unsharp masking (amount limited to 1)."""

    name = "unsharp"
    category = "sharpen"
    summary = "Unsharp mask: I + amount * (I - G(radius) * I)."
    params_spec = (
        ParamSpec("radius_px", "float", 1.0, 0.5, 3.0, unit="px", help="Gaussian radius."),
        ParamSpec("amount", "float", 0.3, 0.05, 1.0, help="Sharpening strength."),
    )
    screening = ({"radius_px": 1.0, "amount": 0.3}, {"radius_px": 1.5, "amount": 0.6})
    caveat = "Amplifies noise; artificial edges can bias sub-pixel matching."

    def filter(self, img, p, ctx):
        f = img.astype(np.float32)
        blurred = ndi.gaussian_filter(f, p["radius_px"], mode="reflect")
        return f + p["amount"] * (f - blurred)


class MatchBlur(Operator):
    """Smooth the sharper image of the pair so that both have the same spectral content.

    The relative blur is estimated from radially averaged power spectra
    (:func:`rficlib.prep.quality.relative_blur_sigma`).
    """

    name = "match_blur"
    category = "denoise"
    summary = "Gaussian smoothing of the sharper image only, sigma from spectral matching."
    symmetric = False
    params_spec = (
        ParamSpec(
            "sigma_px",
            "float",
            None,
            0.0,
            3.0,
            optional=True,
            tunable=False,
            unit="px",
            help="Fixed sigma; estimated if None.",
        ),
    )
    screening = ({},)
    caveat = "Asymmetric; did not help DICTr in notebook 004."

    def apply(self, ref, cur, ctx):
        from rficlib.prep.quality import relative_blur_sigma

        if self.params["sigma_px"] is None:
            sigma = relative_blur_sigma(ref, cur)  # > 0: current image blurrier
        else:
            sigma = float(self.params["sigma_px"])
        out_r, out_c = ref.astype(np.float32), cur.astype(np.float32)
        if sigma > 0:
            out_r = ndi.gaussian_filter(out_r, sigma, mode="reflect")
        elif sigma < 0:
            out_c = ndi.gaussian_filter(out_c, -sigma, mode="reflect")
        return OpResult(
            out_r, out_c, PairTransform.identity(), ctx.mask, {"sigma_px": float(sigma)}
        )

    def frozen_spec(self, resolved: dict[str, Any]) -> OpSpec:
        return self.spec().with_params(sigma_px=float(abs(resolved["sigma_px"])))


# --------------------------------------------------------------------------------------------
# Artifact detection and masking
# --------------------------------------------------------------------------------------------


class MaskArtifacts(Operator):
    """Exclude saturated, clipped or textureless regions from the ROI (images unchanged).

    Detection on the reference image (the measurement grid):

    - *saturation*: pixels at the nominal minimum or maximum of the shared intensity range;
    - *textureless*: local standard deviation (box ``window_px``) below ``textureless_rel``
      times the noise sigma (0 disables the test).

    Both are dilated by ``dilate_px``. Saturation in the current image is reported in the notes
    but cannot be mapped to the reference grid before the displacement is known.
    """

    name = "mask_artifacts"
    category = "mask"
    summary = "Remove saturated/clipped and textureless regions from the ROI; images unchanged."
    params_spec = (
        ParamSpec("saturation", "bool", True, help="Exclude pixels at the nominal min/max."),
        ParamSpec(
            "textureless_rel",
            "float",
            0.0,
            0.0,
            5.0,
            tunable=False,
            unit="x noise sigma",
            help="Exclude areas whose local std is below this multiple of the noise (0 = off).",
        ),
        ParamSpec(
            "window_px", "int", 15, 5, 101, tunable=False, unit="px", help="Local-std window."
        ),
        ParamSpec(
            "dilate_px",
            "int",
            2,
            0,
            50,
            tunable=False,
            unit="px",
            help="Dilation of excluded areas.",
        ),
        NOISE_SIGMA,
    )
    screening = ({},)
    caveat = "Changes only the ROI (coverage); never selected for accuracy, set by diagnosis rules."

    def apply(self, ref, cur, ctx):
        p = self.params
        excl = np.zeros(ref.shape, dtype=bool)
        notes = []
        resolved: dict[str, Any] = dict(p)
        if p["saturation"]:
            lo, hi = ctx.intensity.nominal_min, ctx.intensity.nominal_max
            sat = (ref <= lo) | (ref >= hi)
            sat_cur = float(np.mean((cur <= lo) | (cur >= hi)))
            excl |= sat
            resolved["saturated_fraction_ref"] = float(sat.mean())
            resolved["saturated_fraction_cur"] = sat_cur
            if sat_cur > 0:
                notes.append(
                    f"current image: {100 * sat_cur:.2f} % saturated pixels (not mapped to the "
                    "reference grid)"
                )
        if p["textureless_rel"] > 0:
            sigma_n = _noise(ref, p, ctx)
            f = ref.astype(np.float64)
            w = p["window_px"]
            mean = ndi.uniform_filter(f, w, mode="reflect")
            var = np.maximum(ndi.uniform_filter(f * f, w, mode="reflect") - mean**2, 0.0)
            flat = np.sqrt(var) < p["textureless_rel"] * sigma_n
            excl |= flat
            resolved["noise_sigma"] = sigma_n
            resolved["textureless_fraction"] = float(flat.mean())
        if p["dilate_px"] > 0 and excl.any():
            excl = ndi.binary_dilation(excl, iterations=p["dilate_px"])
        mask = ~excl if ctx.mask is None else (ctx.mask & ~excl)
        resolved["excluded_fraction"] = float(1.0 - mask.mean())
        notes.append(
            f"{100 * resolved['excluded_fraction']:.2f} % of the reference grid excluded from the "
            "ROI"
        )
        return OpResult(
            ref.astype(np.float32, copy=True),
            cur.astype(np.float32, copy=True),
            PairTransform.identity(),
            mask,
            resolved,
            notes,
        )


# --------------------------------------------------------------------------------------------
# Spatial operators
# --------------------------------------------------------------------------------------------


def _sample(img: np.ndarray, x: np.ndarray, y: np.ndarray, order: int = 3) -> np.ndarray:
    """B-spline sampling at (x, y) with mirrored borders."""
    return ndi.map_coordinates(img.astype(np.float64), [y, x], order=order, mode="mirror").astype(
        np.float32
    )


class Rescale(Operator):
    """Downsampling of both images by ``factor`` (Gaussian anti-aliasing, cubic B-spline).

    Output pixel ``x'`` samples the input at ``(x' + 0.5) * factor - 0.5``, recorded as a
    :class:`~rficlib.prep.transforms.ScaleTransform` for both images, so displacements measured
    on the downsampled pair are converted back to original px exactly. This is the only
    operator that changes the image shape.
    """

    name = "rescale"
    category = "spatial"
    summary = "Anti-aliased downsampling of both images (changes shape, transform recorded)."
    spatial = True
    params_spec = (
        ParamSpec("factor", "float", 1.5, 1.0, 4.0, unit="x", help="Downsampling factor (> 1)."),
    )
    screening = ({"factor": 1.4}, {"factor": 2.0})
    caveat = "Lowers spatial resolution of the measured field by the same factor."

    def apply(self, ref, cur, ctx):
        f = self.params["factor"]
        if f == 1.0:
            return Identity().apply(ref, cur, ctx)
        rows, cols = ref.shape
        out_shape = (max(8, round(rows / f)), max(8, round(cols / f)))
        yy, xx = np.mgrid[0 : out_shape[0], 0 : out_shape[1]].astype(np.float64)
        t = ScaleTransform(f)
        x_in, y_in = t.to_original(xx, yy)
        sigma_aa = max(0.0, (f - 1.0) / 2.0)

        def down(img: np.ndarray) -> np.ndarray:
            sm = (
                ndi.gaussian_filter(img.astype(np.float32), sigma_aa, mode="reflect")
                if sigma_aa
                else img
            )
            return _sample(sm, x_in, y_in)

        mask = None
        if ctx.mask is not None:
            m = ndi.map_coordinates(
                ctx.mask.astype(np.float32), [y_in, x_in], order=1, mode="nearest"
            )
            mask = m > 0.999
        return OpResult(
            down(ref),
            down(cur),
            PairTransform(t, t),
            mask,
            {**self.params, "out_shape": list(out_shape), "sigma_aa_px": sigma_aa},
        )


class RegisterTranslation(Operator):
    """Global translation registration of the current image onto the reference.

    The current image is resampled as ``cur_p(x) = cur(x + d)`` with the estimated global shift
    ``d`` (integer by default: exact, no interpolation). The shift is recorded as a transform and
    added back by :meth:`~rficlib.prep.transforms.PairTransform.displacement_to_original`, so
    physical specimen motion stays in the final field. Pixels without data are excluded from the
    ROI.
    """

    name = "register_translation"
    category = "spatial"
    summary = "Remove the global shift from the current image (transform recorded)."
    spatial = True
    symmetric = False
    params_spec = (
        ParamSpec(
            "subpixel", "bool", False, help="Sub-pixel shift (cubic B-spline) instead of integer."
        ),
    )
    screening = ({},)
    caveat = "Only for estimator capture range; sub-pixel shifts add interpolation error."

    def apply(self, ref, cur, ctx):
        from rficlib.prep.motion import global_shift

        dx, dy, peak = global_shift(ref, cur)
        if not self.params["subpixel"]:
            dx, dy = float(round(dx)), float(round(dy))
        rows, cols = ref.shape
        yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
        xs, ys = xx + dx, yy + dy
        valid = (xs >= 0) & (xs <= cols - 1) & (ys >= 0) & (ys <= rows - 1)
        if self.params["subpixel"]:
            out_c = _sample(cur, xs, ys)
        else:
            out_c = np.full(cur.shape, np.float32(np.median(cur)), dtype=np.float32)
            idx_y = np.clip(ys.astype(np.int64), 0, rows - 1)
            idx_x = np.clip(xs.astype(np.int64), 0, cols - 1)
            out_c[valid] = cur[idx_y[valid], idx_x[valid]]
        out_c = np.where(valid, out_c, np.float32(np.median(cur))).astype(np.float32)
        mask = valid if ctx.mask is None else (ctx.mask & valid)
        t = PairTransform(IdentityTransform(), TranslationTransform(dx, dy))
        return OpResult(
            ref.astype(np.float32, copy=True),
            out_c,
            t,
            mask,
            {**self.params, "dx_px": dx, "dy_px": dy, "peak": peak},
            [f"global shift ({dx:+.3f}, {dy:+.3f}) px removed from the current image"],
        )

    def frozen_spec(self, resolved: dict[str, Any]) -> OpSpec:
        return self.spec()  # the shift is re-estimated for every pair by design


class RegisterAffine(Operator):
    """Robust affine pre-registration of the current image onto the reference.

    An affine displacement ``a(x)`` is fitted to block translations with outlier rejection
    (:func:`rficlib.prep.motion.robust_affine_fit`); the current image is resampled as
    ``cur_p(x) = cur(x + a(x))`` with cubic B-splines. The affine map is recorded and composed
    back exactly, so the global deformation (including physical strain) remains in the final
    field. Use it to bring residual motion into an estimator's capture range, not as a generic
    "cleaning" step: it adds one interpolation of the current image.
    """

    name = "register_affine"
    category = "spatial"
    summary = "Remove a robust global affine motion from the current image (transform recorded)."
    spatial = True
    symmetric = False
    params_spec = (
        ParamSpec(
            "block_px",
            "int",
            None,
            32,
            512,
            optional=True,
            tunable=False,
            unit="px",
            help="Block side.",
        ),
        ParamSpec("k_mad", "float", 3.0, 1.5, 10.0, tunable=False, help="Outlier threshold."),
    )
    screening = ({},)
    caveat = "Adds an interpolation of the current image; notebook 004 saw a v-error penalty."

    def apply(self, ref, cur, ctx):
        from rficlib.prep.motion import block_shifts, robust_affine_fit

        motion = block_shifts(ref, cur, self.params["block_px"], mask=ctx.mask)
        robust = robust_affine_fit(motion, ref.shape, k_mad=self.params["k_mad"])
        fit = robust.fit
        t_cur = AffineTransform.from_displacement(fit.translation_px, fit.gradient, fit.center_px)
        rows, cols = ref.shape
        yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
        xs, ys = t_cur.to_original(xx, yy)
        valid = (xs >= 0) & (xs <= cols - 1) & (ys >= 0) & (ys <= rows - 1)
        out_c = np.where(valid, _sample(cur, xs, ys), np.float32(np.median(cur))).astype(np.float32)
        mask = valid if ctx.mask is None else (ctx.mask & valid)
        summary = robust.summary()
        return OpResult(
            ref.astype(np.float32, copy=True),
            out_c,
            PairTransform(IdentityTransform(), t_cur),
            mask,
            {**self.params, **summary},
            [
                f"affine pre-warp: {summary['n_rejected']:.0f} of {summary['n_blocks']:.0f} blocks "
                "rejected"
            ],
        )

    def frozen_spec(self, resolved: dict[str, Any]) -> OpSpec:
        return self.spec()  # re-estimated for every pair by design


# --------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------

REGISTRY: dict[str, type[Operator]] = {
    cls.name: cls
    for cls in (
        Identity,
        Gaussian,
        Median,
        Bilateral,
        NonLocalMeans,
        Wavelet,
        TotalVariation,
        Normalize,
        Background,
        Bandpass,
        CLAHE,
        HistogramMatch,
        Lowpass,
        Unsharp,
        MatchBlur,
        MaskArtifacts,
        Rescale,
        RegisterTranslation,
        RegisterAffine,
    )
}
"""All operators by name."""

CATEGORY_ORDER = ("spatial", "mask", "intensity", "frequency", "denoise", "sharpen", "identity")


def get_operator(name: str) -> type[Operator]:
    """Operator class by name.

    Raises
    ------
    KeyError
        If no operator of that name exists.
    """
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown operator {name!r}; available: {sorted(REGISTRY)}") from None


def available_operators(category: str | None = None) -> list[str]:
    """Names of all operators, optionally of one category."""
    return [n for n, c in REGISTRY.items() if category is None or c.category == category]


def describe_operators() -> list[dict[str, Any]]:
    """Metadata of all operators (for documentation and reports)."""
    return [cls.describe() for cls in REGISTRY.values()]
