"""How reliable are the AI predictions? Consistency and spread of the predicted displacements.

The models run twice on the same preprocessed images: reference to current (forward, ``F``) and
current to reference (backward, ``B``). If both are right, going there and back ends at the start:

    error(x) = | F(x) + B(x + F(x)) |            round-trip error in px
    confidence(x) = 2 ** -(error / tau) ** 2     1 = consistent, 0.5 at ``tau_px``

Pixels with an error above ``tau_px`` are flagged for review. With several models, the spread (RMS
distance of their forward fields from the common mean) shows where they disagree.

Coordinates: both fields are residuals on the grid of the processed images, **before** the global
registration offset is added back. ``x`` is the column (u), ``y`` the row (v), in processed px.

Limits: the confidence is a consistency score, not a calibrated probability and not an accuracy.
Both directions and all models can share an error, which then stays invisible. The analysis never
changes the predicted fields.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from rficlib.ensemble import FieldSet

KIND = "rfic_ai_prediction_uq"
VERSION = 1

NOTES = (
    "Forward and backward predictions come from the same models, so they can share an error. A "
    "small round-trip error is necessary for a correct displacement, not sufficient.",
    "Models can agree and still be wrong together; disagreement between model families also "
    "contains their different resolution and training data.",
    "At cracks and wherever the other image has no counterpart, the way back cannot lead to the "
    "start. A large error is expected there.",
    "On speckle with known smooth displacements the round-trip error was smaller than the true "
    "error and only weakly related to it. Do not use it as an error bar.",
    "tau_px is a chosen tolerance, not a calibrated one.",
)


@dataclass(frozen=True)
class AIUQConfig:
    """Settings of the analysis.

    Attributes
    ----------
    enabled : bool
        Run the models a second time with swapped images. This doubles the inference time.
    tau_px : float
        Round-trip error in processed px that gives confidence 0.5; larger errors are flagged.
    """

    enabled: bool = True
    tau_px: float = 0.5

    def __post_init__(self) -> None:
        if not np.isfinite(self.tau_px) or self.tau_px <= 0:
            raise ValueError("tau_px must be positive and finite.")


@dataclass
class AIUQ:
    """Result of the analysis, on the grid of the processed images.

    Attributes
    ----------
    settings : AIUQConfig
        Settings used.
    prediction : str
        What the main maps describe, for example ``"mean of 6 models"``.
    offset_xy_px : tuple of int
        Global registration offset (x, y) that is **not** contained in the fields.
    metrics : dict
        Summary numbers of the main prediction.
    members : list of dict
        Round-trip numbers of every single model; empty for saved fields.
    maps : dict of np.ndarray
        ``u_px``, ``v_px`` (forward residual), ``fb_px``, ``confidence``, ``review``, ``valid``,
        ``roi``; with several models ``spread_px`` and ``member_fb_px`` (models, rows, columns).
        Float maps are NaN where no value exists.
    notes : list of str
        Limits and warnings.
    """

    settings: AIUQConfig
    prediction: str
    offset_xy_px: tuple[int, int]
    metrics: dict[str, Any]
    members: list[dict[str, Any]]
    maps: dict[str, np.ndarray]
    notes: list[str] = field(default_factory=lambda: list(NOTES))

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns) of the maps."""
        return self.maps["fb_px"].shape

    def summary(self) -> dict[str, Any]:
        """Short form for ``run.json``."""
        return {"prediction": self.prediction, "tau_px": self.settings.tau_px, **self.metrics}

    def to_dict(self) -> dict[str, Any]:
        """Everything except the maps (JSON-compatible)."""
        return {
            "kind": KIND,
            "version": VERSION,
            "settings": asdict(self.settings),
            "prediction": self.prediction,
            "shape": list(self.shape),
            "units": "px of the processed images; u along columns, v along rows",
            "registration_offset_xy_px": list(self.offset_xy_px),
            "offset_contained_in_fields": False,
            "confidence": "2 ** -(fb_px / tau_px) ** 2; consistency only, not a probability",
            "spread": "RMS distance of the forward fields from their equal-weight mean",
            "metrics": self.metrics,
            "members": self.members,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------------------------


def as_flow(value: Any, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Dense displacement field as float32 array (2, rows, columns).

    Parameters
    ----------
    value : array, tensor or path of a ``.npy`` file
        (rows, columns, 2) or (2, rows, columns), optionally with a leading 1; first component
        along columns (right), second along rows (down), in px of the processed images.
    shape : tuple of int, optional
        Required (rows, columns).
    """
    if isinstance(value, (str, Path)):
        value = np.load(value, allow_pickle=False)
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    z = np.asarray(value, dtype=np.float32)
    if z.ndim == 4 and z.shape[0] == 1:
        z = z[0]
    if z.ndim == 3 and z.shape[-1] == 2:
        z = np.moveaxis(z, -1, 0)
    if z.ndim != 3 or z.shape[0] != 2 or (shape is not None and z.shape[1:] != tuple(shape)):
        raise ValueError(
            f"expected a dense displacement field of shape rows x columns x 2 or 2 x rows x "
            f"columns{'' if shape is None else f' on the grid {tuple(shape)}'}, got {z.shape}."
        )
    return z


def round_trip_error(forward: np.ndarray, backward: np.ndarray) -> np.ndarray:
    """Length of ``F(x) + B(x + F(x))`` in px, with ``B`` interpolated linearly.

    Parameters
    ----------
    forward, backward : np.ndarray
        Fields of shape (2, rows, columns) on the same grid, see :func:`as_flow`.

    Returns
    -------
    np.ndarray
        Error (rows, columns), float32. NaN where ``F`` is missing, leaves the image or reaches a
        pixel without a backward value.
    """
    f, b = as_flow(forward), as_flow(backward)
    h, w = f.shape[1:]
    if b.shape != f.shape:
        raise ValueError(f"forward {f.shape} and backward {b.shape} differ in shape.")
    x = f[0] + np.arange(w, dtype=float)[None, :]
    y = f[1] + np.arange(h, dtype=float)[:, None]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)  # False for NaN
    at = (np.where(valid, y, 0.0), np.where(valid, x, 0.0))
    missing = ~np.isfinite(b).all(axis=0)
    if missing.any():
        valid &= map_coordinates(missing.astype(np.float32), at, order=1, prefilter=False) == 0
        b = np.where(missing, np.float32(0), b)
    back = [map_coordinates(c, at, order=1, prefilter=False) for c in b]
    error = np.hypot(f[0] + back[0], f[1] + back[1])
    return np.where(valid, error, np.nan).astype(np.float32)


def consistency(error_px: np.ndarray, tau_px: float) -> np.ndarray:
    """Score ``2 ** -(error / tau) ** 2``: 1 for no error, 0.5 at ``tau_px``; NaN stays NaN."""
    return np.exp2(-np.square(error_px / tau_px)).astype(np.float32)


def vector_spread(flows: Sequence[np.ndarray]) -> np.ndarray:
    """RMS distance in px of several fields (2, rows, columns) from their equal-weight mean.

    A pixel that is missing in one field is missing in the result.
    """
    if len(flows) < 2:
        raise ValueError("at least two predictions are needed for a spread.")
    mean, ss = as_flow(flows[0]).astype(np.float64), 0.0
    for n, z in enumerate(flows[1:], start=2):
        d = as_flow(z, mean.shape[1:]) - mean
        mean += d / n
        ss = ss + np.sum(d * (z - mean), axis=0)
    return np.sqrt(np.maximum(ss / len(flows), 0.0)).astype(np.float32)


def _quantiles(a: np.ndarray) -> tuple[float | None, float | None]:
    a = a[np.isfinite(a)]
    return tuple(float(q) for q in np.percentile(a, (50, 95))) if a.size else (None, None)


def _numbers(error_px: np.ndarray, roi: np.ndarray, tau_px: float) -> dict[str, Any]:
    valid = np.isfinite(error_px)
    n, n_roi = int(valid.sum()), int(roi.sum())
    med, p95 = _quantiles(error_px)
    return {
        "valid_pct_roi": 100 * n / n_roi if n_roi else 0.0,
        "fb_median_px": med,
        "fb_p95_px": p95,
        "review_pct_valid": 100 * int((error_px > tau_px).sum()) / n if n else None,
    }


def _check_roi(roi: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    roi = np.ones(shape, bool) if roi is None else np.asarray(roi)
    if roi.shape != tuple(shape) or not np.isin(roi, (0, 1, 255)).all():
        raise ValueError(f"the ROI must be a binary mask of shape {tuple(shape)}.")
    return roi.astype(bool)


def quantify(
    forward: Any,
    backward: Any,
    roi: np.ndarray | None = None,
    cfg: AIUQConfig | None = None,
    *,
    extra_forward: Sequence[Any] = (),
    offset_xy_px: tuple[int, int] = (0, 0),
    prediction: str = "saved fields",
) -> AIUQ:
    """Consistency of one prediction, and its spread if further forward fields are given.

    Parameters
    ----------
    forward, backward : array, tensor or ``.npy`` path
        Residual fields on the processed grid, see :func:`as_flow`. ``backward`` must come from a
        second prediction with swapped images, never from negating ``forward``.
    roi : np.ndarray, optional
        Usable pixels of the reference; default all.
    cfg : AIUQConfig, optional
        Settings.
    extra_forward : sequence, optional
        Forward fields of other models on the same images. The spread includes ``forward``.
    offset_xy_px : tuple of int
        Registration offset left out of the fields, only recorded.
    prediction : str
        Description of the prediction.
    """
    cfg = cfg or AIUQConfig()
    f = as_flow(forward)
    shape = f.shape[1:]
    b, roi = as_flow(backward, shape), _check_roi(roi, shape)
    error = round_trip_error(f, b)
    error[~roi] = np.nan
    valid = np.isfinite(error)
    metrics: dict[str, Any] = {
        "roi_pixels": int(roi.sum()),
        "valid_pixels": int(valid.sum()),
        **_numbers(error, roi, cfg.tau_px),
    }
    maps = {
        "u_px": f[0],
        "v_px": f[1],
        "fb_px": error,
        "confidence": consistency(error, cfg.tau_px),
        "review": error > cfg.tau_px,
        "valid": valid,
        "roi": roi,
    }
    notes = list(NOTES)
    if not valid.any():
        notes.insert(0, "WARNING: no valid round trip. Check ROI, units, grid and image order.")
    if len(extra_forward):
        maps["spread_px"] = vector_spread([f, *(as_flow(z, shape) for z in extra_forward)])
        maps["spread_px"][~roi] = np.nan
        metrics["n_models"] = 1 + len(extra_forward)
        metrics["spread_median_px"], metrics["spread_p95_px"] = _quantiles(maps["spread_px"])
    dx, dy = (int(v) for v in offset_xy_px)
    return AIUQ(cfg, prediction, (dx, dy), metrics, [], maps, notes)


def _residuals(fields: FieldSet) -> np.ndarray:
    """Fields without the global shift, on the overlap: (models, 2, rows, columns)."""
    (row, col), (h, w) = fields.prealign.origin_px, fields.prealign.overlap_shape
    window = np.s_[:, row : row + h, col : col + w]
    dx, dy = fields.prealign.shift_px
    return np.stack([fields.u_px[window] - dx, fields.v_px[window] - dy], axis=1)


def quantify_ensemble(
    forward: FieldSet,
    backward: FieldSet,
    roi: np.ndarray | None = None,
    cfg: AIUQConfig | None = None,
    offset_xy_px: tuple[int, int] = (0, 0),
) -> AIUQ:
    """Consistency and spread of an ensemble.

    The main maps describe the **equal-weight mean of all models**: its round trip and the spread
    of the models around it. Every model also gets its own round trip.

    Parameters
    ----------
    forward, backward : FieldSet
        Fields of :class:`rficlib.ensemble.Ensemble` and of its method ``reverse``, as returned,
        i.e. not yet converted to source px.
    roi : np.ndarray, optional
        Usable pixels on the grid of ``forward``.
    cfg : AIUQConfig, optional
        Settings.
    offset_xy_px : tuple of int
        Offset already removed from the images before the ensemble; the global shift removed by
        the ensemble is added for the record.

    Returns
    -------
    AIUQ
        Maps on the grid of ``forward``; NaN outside the overlap of the two images.
    """
    cfg = cfg or AIUQConfig()
    pre, back = forward.prealign, backward.prealign
    if forward.names != backward.names:
        raise ValueError("forward and backward must come from the same models.")
    if (
        tuple(back.shift_px) != tuple(-s for s in pre.shift_px)
        or back.overlap_shape != pre.overlap_shape
    ):
        raise ValueError("backward was not computed with swapped images and the opposite shift.")
    (row, col), (h, w) = pre.origin_px, pre.overlap_shape
    window = np.s_[row : row + h, col : col + w]
    roi = _check_roi(roi, forward.shape)
    inner = _check_roi(roi[window], (h, w))
    f, b = _residuals(forward), _residuals(backward)
    n = len(f)

    single = [round_trip_error(f[i], b[i]) for i in range(n)]
    for error in single:
        error[~inner] = np.nan
    offset = tuple(int(o + s) for o, s in zip(offset_xy_px, pre.shift_px, strict=True))
    uq = quantify(
        f.mean(axis=0),
        b.mean(axis=0),
        inner,
        cfg,
        offset_xy_px=offset,
        prediction=f"mean of {n} models" if n > 1 else forward.names[0],
    )
    uq.members = [
        {"name": name, **_numbers(error, inner, cfg.tau_px)}
        for name, error in zip(forward.names, single, strict=True)
    ]
    if n > 1:
        uq.maps["spread_px"] = vector_spread(list(f))
        uq.maps["spread_px"][~inner] = np.nan
        uq.maps["member_fb_px"] = np.stack(single)
        uq.metrics["n_models"] = n
        uq.metrics["spread_median_px"], uq.metrics["spread_p95_px"] = _quantiles(
            uq.maps["spread_px"]
        )
    for key, a in uq.maps.items():  # back to the grid of the images
        full = np.full((*a.shape[:-2], *forward.shape), False if a.dtype == bool else np.nan)
        full = full.astype(a.dtype)
        full[(..., *window)] = a
        uq.maps[key] = full
    uq.maps["roi"] = roi
    return uq


def rank_members(
    member_fb_px: np.ndarray, names: Sequence[str], tau_px: float
) -> list[dict[str, Any]]:
    """Order the models by the consistency of their round trip, best first.

    Parameters
    ----------
    member_fb_px : np.ndarray
        Round-trip error of every model, shape (models, rows, columns), NaN where there is none
        (``member_fb_px`` in the maps of :func:`quantify_ensemble`).
    names : sequence of str
        Models along the first axis.
    tau_px : float
        Tolerance of :func:`consistency`.

    Returns
    -------
    list of dict
        ``name``, ``consistency_mean`` (the criterion), ``fb_median_px`` and ``fb_p95_px``. All
        numbers use the same pixels, those where every model has a round trip, so that no model
        gains by missing the difficult places. Empty if there are none.
    """
    if len(member_fb_px) != len(names):
        raise ValueError("one round-trip map per model is needed.")
    common = np.isfinite(member_fb_px).all(axis=0)
    if not common.any():
        return []
    rows = []
    for name, error in zip(names, member_fb_px, strict=True):
        e = error[common]
        median, p95 = _quantiles(e)
        score = float(consistency(e, tau_px).mean(dtype=np.float64))
        rows.append(
            {"name": name, "consistency_mean": score, "fb_median_px": median, "fb_p95_px": p95}
        )
    return sorted(rows, key=lambda r: -r["consistency_mean"])


# --------------------------------------------------------------------------------------------
# Saved preprocessing runs
# --------------------------------------------------------------------------------------------


@dataclass
class ProcessedRun:
    """Images of a saved run of ``prep_agent.py``, on the processed grid.

    Attributes
    ----------
    ref, cur : np.ndarray
        Processed images as saved.
    roi : np.ndarray
        Usable pixels of the reference.
    offset_xy_px : tuple of int
        Registration offset already removed from ``cur``.
    nominal_range : tuple of float
        Gray value range of the original images.
    images : list
        Paths of the original images; ``None`` if unknown.
    """

    ref: np.ndarray
    cur: np.ndarray
    roi: np.ndarray
    offset_xy_px: tuple[int, int]
    nominal_range: tuple[float, float]
    images: list[str | None]

    def model_images(self) -> tuple[np.ndarray, np.ndarray]:
        """Both images on the scale 0-255 the models expect, clipped."""
        lo, hi = self.nominal_range
        return tuple(np.clip(255 * (a - lo) / (hi - lo), 0, 255) for a in (self.ref, self.cur))

    def without_border(self, backward: Any) -> np.ndarray:
        """Backward field with NaN where the registration had to fill the current image."""
        b = as_flow(backward, self.roi.shape).copy()
        dx, dy = self.offset_xy_px
        h, w = self.roi.shape
        rows, cols = np.arange(h) + dy, np.arange(w) + dx
        b[:, (rows < 0) | (rows >= h)] = np.nan
        b[:, :, (cols < 0) | (cols >= w)] = np.nan
        return b


def load_processed_run(run: str | Path) -> ProcessedRun:
    """Read the processed images, ROI and registration offset of a ``prep_agent.py`` run."""
    import tifffile

    run = Path(run)
    for name in ("processed_ref.tif", "processed_cur.tif", "transform.json", "result.json"):
        if not (run / name).is_file():
            raise FileNotFoundError(
                f"{run / name} not found; a run of prep_agent.py with images is needed."
            )
    transform = json.loads((run / "transform.json").read_text(encoding="utf-8"))
    cur = transform["cur"]
    if transform["ref"]["kind"] != "identity" or cur["kind"] not in ("identity", "translation"):
        raise ValueError("only runs with integer registration or none are supported.")
    dx, dy = float(cur.get("dx", 0)), float(cur.get("dy", 0))
    if not (dx.is_integer() and dy.is_integer()):
        raise ValueError(f"the registration offset ({dx}, {dy}) px is not an integer.")
    a, b = (tifffile.imread(run / f"processed_{role}.tif") for role in ("ref", "cur"))
    if a.ndim != 2 or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("the processed images must be finite, 2-D and equal in shape.")
    mask = run / "roi_mask.tif"
    roi = _check_roi(tifffile.imread(mask) if mask.is_file() else None, a.shape)
    pair = json.loads((run / "result.json").read_text(encoding="utf-8"))["pair"]
    limits = (float(pair["intensity"]["nominal_min"]), float(pair["intensity"]["nominal_max"]))
    images = [pair[role].get("path") for role in ("ref", "cur")]
    return ProcessedRun(a, b, roi, (int(dx), int(dy)), limits, images)
