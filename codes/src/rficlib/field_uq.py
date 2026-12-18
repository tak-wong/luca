"""How does uncertainty propagate into the measurements? Displacement and strain uncertainty.

The input is a set of complete displacement fields of the same image pair ("realizations"), for
example one per model, or one per model and noise draw. :func:`propagate` computes the strain of
every realization and then mean, standard deviation and quantiles of displacement and strain. Since
each field is differentiated as a whole, the spatial correlation of its errors is kept: a constant
offset between two models gives no strain uncertainty, pixel-wise noise gives a large one.

:func:`collect_nested` produces the realizations by repeating the workflow with drawn inputs, in
three levels: raw images (R) -> preprocessing (P) -> AI (M). :mod:`rficlib.field_uq_run` supplies
the three draws for a saved run.

Array layout of the realizations: (R, P, M, rows, columns, 2), last axis u (columns, right) and v
(rows, down), in px of one common reference grid.

Limits: the result describes the spread of the drawn scenarios. Errors that all realizations share
are invisible, and the quantiles are not confidence intervals. The results of the other uncertainty
stages (round-trip error, image quality) are not realizations and must not be added.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rficlib.ensemble import FieldSet
from rficlib.fields import strain_small

KIND = "rfic_field_uq"
VERSION = 1
LEVELS = ("raw", "preprocessing", "ai")
DISPLACEMENT = ("u", "v")
STRAIN = ("exx", "eyy", "exy")

NOTES = (
    "The standard deviation describes the spread of the realizations. An error that all of them "
    "share is not contained.",
    "Differences between models are mostly systematic (resolution, training data), not random. The "
    "quantiles are scenario quantiles, not confidence intervals.",
    "Strain refers to the stated window. A smaller window gives a larger uncertainty.",
    "A strain window that crosses a crack has no physical meaning. Cracks are not masked "
    "automatically.",
)
NOTES_DRAWS = (
    "The recorded images contain noise already and every draw adds noise of the same strength. The "
    "noise part is therefore an estimate around a slightly noisier image.",
    "Not varied: drift, charging, scan distortion, focus and out-of-plane motion.",
    "Variance parts: raw is the variance of the model mean over the draws, AI is the rest, "
    "including the different reaction of the models to the same noise. The order matters.",
)


@dataclass(frozen=True)
class FieldUQConfig:
    """Settings of the propagation.

    Attributes
    ----------
    enabled : bool
        Run the stage in :func:`rficlib.workflow.run_pair` (models only, no extra inference).
    strain_window_px : int
        Odd side of the plane-fit window of :func:`rficlib.fields.strain_small`.
    quantiles : tuple of float
        Lower and upper quantile.
    tile_rows : int
        Rows per block; changes memory and speed, not the result.
    """

    enabled: bool = True
    strain_window_px: int = 31
    quantiles: tuple[float, float] = (0.025, 0.975)
    tile_rows: int = 64

    def __post_init__(self) -> None:
        if self.strain_window_px < 3 or self.strain_window_px % 2 == 0:
            raise ValueError("strain_window_px must be odd and at least 3.")
        if not 0 <= self.quantiles[0] < self.quantiles[1] <= 1:
            raise ValueError("quantiles must be two increasing numbers in [0, 1].")
        if self.tile_rows < 1:
            raise ValueError("tile_rows must be positive.")


@dataclass
class FieldUQ:
    """Displacement and strain with their uncertainty, on the grid of the realizations.

    Attributes
    ----------
    settings : FieldUQConfig
        Settings used.
    counts : tuple of int
        Number of draws per level (raw, preprocessing, AI).
    members : list of str
        Names along the AI level; empty if unknown.
    metrics : dict
        Summary over the valid area.
    maps : dict of np.ndarray
        ``displacement_<name>`` (2, rows, columns) in px and ``strain_<name>`` (3, rows, columns),
        with ``mean``, ``std``, ``q_low``, ``q_high``, ``cov``, with several raw draws also
        ``std_noise``, ``var_raw``, ``var_preprocessing`` and ``var_ai``; ``displacement_valid``
        and ``strain_valid`` (rows, columns). NaN where no value exists. See :func:`propagate`.
    info : dict
        Origin of the realizations (run, noise, seed, crop).
    notes : list of str
        Limits.
    """

    settings: FieldUQConfig
    counts: tuple[int, int, int]
    members: list[str]
    metrics: dict[str, Any]
    maps: dict[str, np.ndarray]
    info: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=lambda: list(NOTES))

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns) of the maps."""
        return self.maps["displacement_valid"].shape

    @property
    def not_explored(self) -> list[str]:
        """Levels with a single draw: their uncertainty is unknown, not zero."""
        return [name for name, n in zip(LEVELS, self.counts, strict=True) if n == 1]

    def summary(self) -> dict[str, Any]:
        """Short form for ``run.json``."""
        return {
            "counts_raw_prep_ai": list(self.counts),
            "strain_window_px": self.settings.strain_window_px,
            "not_explored": self.not_explored,
            **self.metrics,
        }

    def to_dict(self) -> dict[str, Any]:
        """Everything except the maps (JSON-compatible)."""
        return {
            "kind": KIND,
            "version": VERSION,
            "settings": asdict(self.settings),
            "counts_raw_prep_ai": list(self.counts),
            "not_explored": self.not_explored,
            "members": self.members,
            "shape": list(self.shape),
            "units": "displacement in px of the reference grid (u right, v down); strain without "
            "unit, exy is the tensor component (half of the engineering shear)",
            "std": "sample standard deviation over all realizations (N - 1)",
            "std_noise": "standard deviation of one model over the raw draws, RMS over the models",
            "var": "parts of the population variance (N); they add up to it exactly",
            "metrics": self.metrics,
            "info": self.info,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------------------------
# Realizations
# --------------------------------------------------------------------------------------------


def samples_from_fields(fields: FieldSet) -> np.ndarray:
    """Fields of an ensemble as realizations of the AI level, shape (1, 1, M, rows, columns, 2)."""
    return np.stack([fields.u_px, fields.v_px], axis=-1)[None, None]


def collect_nested(
    raw_draw: Callable[[int, np.random.Generator], Any],
    preprocess_draw: Callable[[Any, int, np.random.Generator], Any],
    predict_draw: Callable[[Any, int, np.random.Generator], np.ndarray],
    *,
    counts: tuple[int, int, int],
    output_file: str | Path,
    seed: int = 0,
    scenario_description: str,
) -> Path:
    """Run the workflow for every combination of draws and store all displacement fields.

    Parameters
    ----------
    raw_draw : callable
        ``(r, rng) -> raw pair``.
    preprocess_draw : callable
        ``(raw pair, p, rng) -> preprocessed pair``.
    predict_draw : callable
        ``(preprocessed pair, m, rng) -> field`` of shape (rows, columns, 2), already on the common
        reference grid; NaN where there is no prediction.
    counts : tuple of int
        Number of draws (R, P, M). Use 1 for a step that is not varied.
    output_file : str or Path
        ``.npy`` file for the result (R, P, M, rows, columns, 2), float32. The description is
        written next to it as ``.json``.
    seed : int
        Every draw gets its own random stream derived from it.
    scenario_description : str
        What was varied and how; stored with the result.

    Returns
    -------
    Path
        ``output_file``. Read it with ``np.load(path, mmap_mode="r")``.
    """
    if len(counts) != 3 or any(not isinstance(n, int) or n < 1 for n in counts):
        raise ValueError("counts must be three positive integers (raw, preprocessing, AI).")
    if np.prod(counts) < 2:
        raise ValueError("at least two realizations are needed.")
    if not scenario_description.strip():
        raise ValueError("describe what is varied in scenario_description.")
    path = Path(output_file)
    if path.suffix != ".npy":
        raise ValueError("output_file must end in .npy.")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npy")

    def rng(*key: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))

    n_raw, n_prep, n_ai = counts
    stack = None
    try:
        for r in range(n_raw):
            raw = raw_draw(r, rng(0, r))
            for p in range(n_prep):
                processed = preprocess_draw(raw, p, rng(1, r, p))
                for m in range(n_ai):
                    d = np.asarray(predict_draw(processed, m, rng(2, r, p, m)))
                    if d.ndim != 3 or d.shape[-1] != 2:
                        raise ValueError(f"a prediction must be rows x columns x 2, got {d.shape}.")
                    if stack is None:
                        stack = np.lib.format.open_memmap(
                            partial, mode="w+", dtype=np.float32, shape=(*counts, *d.shape)
                        )
                    if stack.shape[3:] != d.shape:
                        raise ValueError("all predictions must lie on one common grid.")
                    stack[r, p, m] = d
        stack.flush()
        del stack
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    record = {
        "counts_raw_prep_ai": list(counts),
        "seed": seed,
        "scenario": scenario_description,
        "layout": "raw, preprocessing, AI, rows, columns, (u, v); px of the reference grid",
    }
    path.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------------
# Propagation
# --------------------------------------------------------------------------------------------


def _statistics(
    a: np.ndarray, counts: tuple[int, int, int], quantiles: tuple[float, float]
) -> dict[str, np.ndarray]:
    """Statistics over the realizations; ``a`` is (N, components, pixels) without NaN."""
    n, c = a.shape[:2]
    mean = a.mean(axis=0)
    d = a - mean
    out = {"mean": mean, "std": np.sqrt((d**2).sum(axis=0) / (n - 1))}
    out["q_low"], out["q_high"] = np.quantile(a, quantiles, axis=0)
    pairs = [(i, j) for i in range(c) for j in range(i + 1, c)]
    out["cov"] = np.stack([(d[:, i] * d[:, j]).sum(axis=0) / (n - 1) for i, j in pairs])
    if counts[0] > 1:
        b = a.reshape(*counts, *a.shape[1:])
        over_ai = b.mean(axis=2)
        out["std_noise"] = np.sqrt(b.var(axis=0, ddof=1).mean(axis=(0, 1)))
        out["var_raw"] = over_ai.mean(axis=1).var(axis=0)
        out["var_preprocessing"] = over_ai.var(axis=1).mean(axis=0)
        out["var_ai"] = b.var(axis=2).mean(axis=(0, 1))
    return out


def _summary(maps: dict[str, np.ndarray], roi: np.ndarray) -> dict[str, Any]:
    """Medians and 95 % values over the valid area."""
    metrics: dict[str, Any] = {}
    n_roi = int(roi.sum())
    for kind, names in (("displacement", DISPLACEMENT), ("strain", STRAIN)):
        valid = maps[f"{kind}_valid"]
        area = 100 * int(valid.sum()) / n_roi if n_roi else 0.0
        metrics[f"{kind}_valid_pct_roi"] = area
        unit = "_px" if kind == "displacement" else ""
        for i, name in enumerate(names):
            entry: dict[str, Any] = {}
            for key in ("std", "std_noise"):
                if f"{kind}_{key}" not in maps:
                    continue
                values = maps[f"{kind}_{key}"][i][valid]
                q = np.percentile(values, (50, 95)) if values.size else (None, None)
                entry[f"{key}_median{unit}"], entry[f"{key}_p95{unit}"] = (
                    None if x is None else float(x) for x in q
                )
            if f"{kind}_var_raw" in maps:
                parts = [
                    float(maps[f"{kind}_var_{k}"][i][valid].mean(dtype=np.float64))
                    if valid.any()
                    else 0.0
                    for k in LEVELS
                ]
                total = sum(parts)
                entry["variance_share_pct"] = {
                    k: 100 * v / total if total > 0 else None
                    for k, v in zip(LEVELS, parts, strict=True)
                }
            metrics[name] = entry
    return metrics


def _noise_of_members(
    samples: np.ndarray, valid: np.ndarray, members: Sequence[str]
) -> dict[str, list[float] | None]:
    """Median standard deviation (u, v) of every single model over the raw draws."""
    out: dict[str, list[float] | None] = {}
    for m, name in enumerate(members):
        a = np.asarray(samples[:, :, m], dtype=np.float32)[:, :, valid]
        std = np.sqrt(a.var(axis=0, ddof=1).mean(axis=0))
        out[name] = [float(x) for x in np.median(std, axis=0)] if valid.any() else None
    return out


def propagate(
    samples: np.ndarray,
    mask: np.ndarray | None = None,
    cfg: FieldUQConfig | None = None,
    *,
    members: Sequence[str] = (),
    info: dict[str, Any] | None = None,
) -> FieldUQ:
    """Uncertainty of displacement and strain from a set of realizations.

    Parameters
    ----------
    samples : np.ndarray
        Realizations (R, P, M, rows, columns, 2) in px; may be memory-mapped. Not modified.
    mask : np.ndarray, optional
        Usable pixels (bool, ``True`` = use), for example without a crack; default all.
    cfg : FieldUQConfig, optional
        Settings.
    members : sequence of str, optional
        Names along the AI level.
    info : dict, optional
        Origin of the realizations, stored with the result.

    Returns
    -------
    FieldUQ
        Maps and summary. A pixel is valid only if every realization has a value there; a strain
        value needs a complete window of valid pixels.

    Notes
    -----
    ``std`` contains all levels together. ``std_noise`` is the scatter of one model over the raw
    draws (RMS over models). ``var_raw``, ``var_preprocessing`` and ``var_ai`` split the population
    variance by conditional means in this order and add up to it.
    """
    cfg = cfg or FieldUQConfig()
    samples = np.asanyarray(samples)
    if samples.ndim != 6 or samples.shape[-1] != 2:
        raise ValueError(
            f"expected realizations (R, P, M, rows, columns, 2), got shape {samples.shape}."
        )
    counts = tuple(int(n) for n in samples.shape[:3])
    h, w = samples.shape[3:5]
    flat = samples.reshape(-1, h, w, 2)
    win, half = cfg.strain_window_px, cfg.strain_window_px // 2
    if len(flat) < 2:
        raise ValueError("at least two realizations are needed, for example two models.")
    if min(h, w) < win:
        raise ValueError(f"the strain window of {win} px does not fit into {h} x {w} px.")
    roi = np.ones((h, w), bool) if mask is None else np.asarray(mask)
    if roi.dtype != bool or roi.shape != (h, w):
        raise ValueError(f"the mask must be boolean with shape {(h, w)}.")

    valid = roi.copy()
    for y in range(0, h, cfg.tile_rows):
        block = np.s_[y : y + cfg.tile_rows]
        valid[block] &= np.isfinite(flat[:, block]).all(axis=(0, 3))
    maps: dict[str, np.ndarray] = {
        "displacement_valid": valid,
        "strain_valid": np.zeros((h, w), bool),
    }

    def store(kind: str, values: np.ndarray, ok: np.ndarray, rows: slice) -> None:
        """``values``: (N, components, rows, columns) of one block."""
        if not ok.any():
            return
        for key, stat in _statistics(values[:, :, ok], counts, cfg.quantiles).items():
            name = f"{kind}_{key}"
            if name not in maps:
                maps[name] = np.full((len(stat), h, w), np.nan, np.float32)
            maps[name][:, rows][:, ok] = stat

    for y in range(0, h, cfg.tile_rows):
        z = min(h, y + cfg.tile_rows)
        # rows needed for the strain windows of this block; never fewer than one window
        top = max(0, min(y - half, h - win))
        bottom = min(h, max(z + half, top + win))
        d = np.moveaxis(np.array(flat[:, top:bottom], dtype=np.float64), -1, 1)  # a copy
        d[:, :, ~valid[top:bottom]] = np.nan
        inner = slice(y - top, z - top)
        store("displacement", d[:, :, inner], valid[y:z], slice(y, z))
        strain = np.stack([np.stack(strain_small(u, v, win))[:, inner] for u, v in d])
        ok = np.isfinite(strain).all(axis=(0, 1))
        maps["strain_valid"][y:z] = ok
        store("strain", strain, ok, slice(y, z))

    empty = {"displacement": 2, "strain": 3}
    for kind, c in empty.items():  # nothing valid at all
        for key in ("mean", "std", "q_low", "q_high"):
            maps.setdefault(f"{kind}_{key}", np.full((c, h, w), np.nan, np.float32))
    metrics = _summary(maps, roi)
    if counts[0] > 1 and members:
        metrics["members_noise_median_px"] = _noise_of_members(samples, valid, members)
    notes = [*NOTES, *(NOTES_DRAWS if counts[0] > 1 else ())]
    if not maps["strain_valid"].any():
        notes.insert(0, "WARNING: no valid strain value. Check mask, overlap and strain window.")
    return FieldUQ(cfg, counts, list(members), metrics, maps, dict(info or {}), notes)


def propagate_fields(
    fields: FieldSet,
    mask: np.ndarray | None = None,
    cfg: FieldUQConfig | None = None,
    info: dict[str, Any] | None = None,
) -> FieldUQ:
    """Models only: every model of an ensemble is one realization, no further inference."""
    return propagate(samples_from_fields(fields), mask, cfg, members=fields.names, info=info)
