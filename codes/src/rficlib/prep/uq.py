"""Uncertainty of the preprocessing: how much it changed the images, and how stable that is.

Three descriptive analyses of one preprocessing result (:func:`quantify`):

1. *within a tile*: change of brightness gap and ZNCC per tile, with intervals from resampling
   sub-blocks of the tile;
2. *across the field*: mean change of image statistics, with intervals from resampling groups of
   tiles (spatial block bootstrap);
3. *across synthetic cases*: the agent's held-out displacement, strain and objective ratios, with
   intervals from resampling whole cases.

Changes are "processed minus original" on identical pixels. *Original* is
``ProcessedPair.source``: the raw pair without data bar or, if artefacts were removed, the
corrected pair, so that only the filters count. Pixels are compared without interpolation;
pipelines that resample the images (rescaling, affine or sub-pixel registration) get no image
analysis, and the reason is recorded.

Nothing here changes images, masks or decisions. The intervals describe sampling within one image
pair and one set of synthetic cases. They are not a displacement uncertainty and not a confidence
map for DIC (that is :mod:`rficlib.uncertainty`).

Based on the stand-alone UQ add-on by OpenAI Codex (``knowledge/notes/preprocessing-uq.md``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from rficlib.prep.artefacts import is_corrected
from rficlib.prep.data import jsonable, load_pair, read_image
from rficlib.prep.ops import get_operator
from rficlib.prep.pipeline import REGISTRATION_OPS, Pipeline, ProcessedPair
from rficlib.prep.transforms import TranslationTransform

if TYPE_CHECKING:  # pragma: no cover
    from rficlib.prep.optimize import ObjectiveConfig

Pair = tuple[np.ndarray, np.ndarray]
Record = dict[str, Any]


class NotComparable(ValueError):
    """Original and processed images cannot be compared pixel by pixel."""


@dataclass
class UQConfig:
    """Settings of the preprocessing uncertainty analysis.

    Attributes
    ----------
    enabled : bool
        ``False`` skips the analysis. Images and decisions are the same either way.
    tile_px : int
        Side of the square tiles in px.
    group : int
        Side of the resampled blocks in tiles (across the field).
    draws : int
        Bootstrap replicates.
    seed : int
        Random seed of the bootstrap.
    """

    enabled: bool = True
    tile_px: int = 128
    group: int = 2
    draws: int = 2000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.tile_px < 2 or self.draws < 100 or self.group < 1 or self.seed < 0:
            raise ValueError("uq needs tile_px >= 2, draws >= 100, group >= 1 and seed >= 0.")


def changes_images(pipeline: Pipeline) -> bool:
    """``True`` if a step changes gray values (masking and registration do not count)."""
    return any(
        s.name not in REGISTRATION_OPS and get_operator(s.name).category not in ("mask", "identity")
        for s in pipeline.steps
    )


@dataclass(frozen=True)
class Endpoints:
    """Original and processed images on one grid.

    Attributes
    ----------
    original, final : tuple of np.ndarray
        Reference and current image before and after the pipeline.
    roi : np.ndarray
        Usable pixels on the reference grid.
    shift_xy_px : tuple of int
        ``final[1][y, x]`` belongs to ``original[1][y + dy, x + dx]``.
    """

    original: Pair
    final: Pair
    roi: np.ndarray
    shift_xy_px: tuple[int, int]

    @classmethod
    def from_processed(cls, processed: ProcessedPair) -> Endpoints:
        """Views of a processed pair and its source; raises :class:`NotComparable`."""
        ref, cur = processed.transform.ref, processed.transform.cur
        dx = dy = 0.0
        if isinstance(cur, TranslationTransform):
            dx, dy = float(cur.dx), float(cur.dy)
        elif not cur.is_identity:
            raise NotComparable(
                "the pipeline resamples the images, so original and processed pixels differ in "
                "position"
            )
        if not ref.is_identity:
            raise NotComparable(
                "the pipeline resamples the reference image, so original and processed pixels "
                "differ in position"
            )
        if not (dx.is_integer() and dy.is_integer()):
            raise NotComparable(
                f"the current image was shifted by a fraction of a pixel ({dx:g}, {dy:g}) px"
            )
        src = processed.source
        if processed.shape != src.shape:
            raise NotComparable("the pipeline changed the image size")
        roi = np.ones(src.shape, bool) if processed.mask is None else processed.mask.astype(bool)
        return cls((src.ref, src.cur), (processed.ref, processed.cur), roi, (int(dx), int(dy)))


# --------------------------------------------------------------------------------------------
# Image changes
# --------------------------------------------------------------------------------------------


def _neighbour_rms(a: np.ndarray, valid: np.ndarray) -> float:
    """RMS difference of horizontal and vertical neighbours that are both valid."""
    d1 = np.diff(a, axis=0)[valid[1:] & valid[:-1]]
    d2 = np.diff(a, axis=1)[valid[:, 1:] & valid[:, :-1]]
    n = d1.size + d2.size
    return float(np.sqrt((np.sum(d1 * d1) + np.sum(d2 * d2)) / n)) if n else np.nan


def _image_stats(pair: Pair, valid: np.ndarray) -> dict[str, float]:
    a, b = pair
    x, y = a[valid], b[valid]
    r, s = x - x.mean(), y - y.mean()
    denom = np.sqrt(np.sum(r * r) * np.sum(s * s))
    return {
        "ref_mean_gl": float(x.mean()),
        "cur_mean_gl": float(y.mean()),
        "ref_contrast_gl": float(x.std()),
        "cur_contrast_gl": float(y.std()),
        "ref_neighbour_rms_gl": _neighbour_rms(a, valid),
        "cur_neighbour_rms_gl": _neighbour_rms(b, valid),
        "abs_mean_gap_gl": float(abs(x.mean() - y.mean())),
        "pair_zncc": float(np.sum(r * s) / denom) if denom > 0 else np.nan,
    }


def _local_intervals(
    raw: Pair,
    final: Pair,
    use: np.ndarray,
    offset: tuple[int, int],
    side: int,
    draws: int,
    rng: np.random.Generator,
) -> Record:
    """Bootstrap the change of brightness gap and ZNCC within one tile."""
    yy, xx = np.nonzero(use)
    labels = ((yy + offset[0]) // side) * 4 + (xx + offset[1]) // side
    counts = np.bincount(labels)
    active = counts > 0
    n = int(active.sum())
    out: Record = {"local_blocks": n}
    for key in ("gap_gl", "zncc"):
        for name in ("lo", "hi", "width", "fraction"):
            out[f"local_{key}_{name}"] = np.nan
    if n < 8:
        return out
    # Resample sums per sub-block, not pixels; all four images get the same draws, and partly
    # filled sub-blocks count by their number of pixels.
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype(float)
    denom = weights @ counts[active]

    def measures(pair: Pair) -> tuple[np.ndarray, np.ndarray]:
        a, b = pair[0][use], pair[1][use]
        # centre first, to avoid cancellation in the covariance of bright tiles
        ma, mb = a.mean(), b.mean()
        a, b = a - ma, b - mb
        parts = np.column_stack(
            [np.bincount(labels, v)[active] for v in (a, b, a * a, b * b, a * b)]
        )
        x, y, xx_, yy_, xy = ((weights @ parts) / denom[:, None]).T
        var = np.sqrt(np.maximum(xx_ - x * x, 0) * np.maximum(yy_ - y * y, 0))
        corr = np.divide(xy - x * y, var, out=np.full(draws, np.nan), where=var > 0)
        return np.abs((ma - mb) + x - y), np.clip(corr, -1.0, 1.0)

    before, after = measures(raw), measures(final)
    for key, a, b, direction in zip(("gap_gl", "zncc"), before, after, (-1, 1), strict=True):
        diff = b - a
        if not np.all(np.isfinite(diff)):
            continue
        low, high = np.percentile(diff, [2.5, 97.5])
        out[f"local_{key}_lo"] = float(low)
        out[f"local_{key}_hi"] = float(high)
        out[f"local_{key}_width"] = float(high - low)
        # share of draws with a smaller gap or a higher ZNCC; ties do not count
        out[f"local_{key}_fraction"] = float(np.mean(direction * diff > 1e-12))
    return out


def tile_measurements(
    data: Endpoints, tile_px: int = 128, *, draws: int = 2000, seed: int = 0
) -> list[Record]:
    """Compare original and processed images tile by tile, on identical pixels.

    Parameters
    ----------
    data : Endpoints
        Images, region of interest and offset of the current image.
    tile_px : int
        Side of the tiles in px; tiles at the border may be smaller.
    draws, seed : int
        Bootstrap replicates and seed. Every tile has its own random stream.

    Returns
    -------
    list of dict
        One row per tile, also for tiles without usable pixels (``n_valid`` 0). ``gl`` stands for
        stored gray levels.

    Raises
    ------
    NotComparable
        If no pixel is usable in all four images.
    """
    if tile_px < 2 or draws < 100 or seed < 0:
        raise ValueError("use tile_px >= 2, draws >= 100 and seed >= 0.")
    h, w = data.roi.shape
    dx, dy = data.shift_xy_px
    rows = []
    for top in range(0, h, tile_px):
        for left in range(0, w, tile_px):
            bottom, right = min(top + tile_px, h), min(left + tile_px, w)
            y0, y1 = max(top, -dy), min(bottom, h - dy)
            x0, x1 = max(left, -dx), min(right, w - dx)
            rec: Record = {
                "y_px": top,
                "x_px": left,
                "area_px": (bottom - top) * (right - left),
                "n_valid": 0,
            }
            rows.append(rec)
            if y1 <= y0 or x1 <= x0:
                continue
            sl = np.s_[y0:y1, x0:x1]
            raw_cur = data.original[1][y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            raw = (data.original[0][sl].astype(float), raw_cur.astype(float))
            final = (data.final[0][sl].astype(float), data.final[1][sl].astype(float))
            use = data.roi[sl] & np.logical_and.reduce([np.isfinite(x) for x in (*raw, *final)])
            rec["n_valid"] = int(use.sum())
            if not use.any():
                continue
            before, after = _image_stats(raw, use), _image_stats(final, use)
            rec.update(
                _local_intervals(
                    raw,
                    final,
                    use,
                    (y0 - top, x0 - left),
                    (tile_px + 3) // 4,
                    draws,
                    np.random.default_rng([seed, top, left]),
                )
            )
            for name, val in before.items():
                rec["original_" + name] = val
                rec["final_" + name] = after[name]
                rec["change_" + name] = after[name] - val
            for role, a, b in zip(("ref", "cur"), raw, final, strict=True):
                rec[f"{role}_rms_change_gl"] = float(np.sqrt(np.mean((b[use] - a[use]) ** 2)))
    if not any(r["n_valid"] for r in rows):
        raise NotComparable("no pixel is usable in all four images")
    return rows


def spatial_summary(
    rows: list[Record], tile_px: int, *, draws: int = 2000, seed: int = 0, group: int = 2
) -> list[Record]:
    """Mean changes over the field with spatial block-bootstrap intervals.

    Parameters
    ----------
    rows : list of dict
        Result of :func:`tile_measurements`.
    tile_px : int
        Tile side in px.
    group : int
        Side of the resampled blocks in tiles.
    draws, seed : int
        Bootstrap replicates and seed.

    Returns
    -------
    list of dict
        Per metric: means weighted by usable pixels, the percentile interval ``ci95_low`` to
        ``ci95_high`` of the mean change (``None`` with fewer than four blocks), and the spread
        of the single tiles (``spatial_p05``, ``spatial_p95``).
    """
    if tile_px < 2 or draws < 100 or group < 1 or seed < 0:
        raise ValueError("use tile_px >= 2, draws >= 100, group >= 1 and seed >= 0.")
    size = tile_px * group
    names = sorted({k.removeprefix("change_") for r in rows for k in r if k.startswith("change_")})
    out = []
    for name in names:
        good = [r for r in rows if r["n_valid"] and np.isfinite(r["change_" + name])]
        d: Record = {
            "metric": name,
            "n_tiles": len(good),
            "n_clusters": 0,
            "n_pixels": 0,
            "original": None,
            "final": None,
            "change": None,
            "ci95_low": None,
            "ci95_high": None,
            "spatial_p05": None,
            "spatial_p95": None,
        }
        out.append(d)
        if not good:
            continue
        coords = [(r["y_px"] // size, r["x_px"] // size) for r in good]
        clusters = {v: i for i, v in enumerate(sorted(set(coords)))}
        index = np.array([clusters[c] for c in coords])
        n = len(clusters)
        weights = np.array([r["n_valid"] for r in good], dtype=float)
        change = np.array([r["change_" + name] for r in good])
        d.update(
            n_clusters=n,
            n_pixels=int(weights.sum()),
            spatial_p05=float(np.percentile(change, 5)),
            spatial_p95=float(np.percentile(change, 95)),
        )
        for key in ("original", "final", "change"):
            d[key] = float(np.average([r[key + "_" + name] for r in good], weights=weights))
        if n < 4:
            continue
        total = np.bincount(index, weights * change)
        area = np.bincount(index, weights)
        rng = np.random.default_rng(seed)
        boot = np.empty(draws)
        batch = max(1, min(128, 500000 // n))
        for start in range(0, draws, batch):
            ids = rng.integers(0, n, (min(batch, draws - start), n))
            boot[start : start + batch] = total[ids].sum(axis=1) / area[ids].sum(axis=1)
        d["ci95_low"], d["ci95_high"] = map(float, np.percentile(boot, [2.5, 97.5]))
    return out


def _local_counts(rows: list[Record]) -> Record:
    """Number of tiles with intervals, and of tiles whose interval excludes zero."""

    def count(key: str, test: Any) -> int:
        return sum(bool(test(r.get(key, np.nan))) for r in rows)

    return {
        "n_tiles": sum(r["n_valid"] > 0 for r in rows),
        "gap_decreased": count("change_abs_mean_gap_gl", lambda v: v < 0),
        "n_gap_intervals": count("local_gap_gl_lo", np.isfinite),
        "gap_below_zero": count("local_gap_gl_hi", lambda v: v < 0),
        "gap_above_zero": count("local_gap_gl_lo", lambda v: v > 0),
        "n_zncc_intervals": count("local_zncc_lo", np.isfinite),
        "zncc_below_zero": count("local_zncc_hi", lambda v: v < 0),
        "zncc_above_zero": count("local_zncc_lo", lambda v: v > 0),
    }


# --------------------------------------------------------------------------------------------
# Synthetic validation cases
# --------------------------------------------------------------------------------------------


def _ratio(value: float | None, base: float | None) -> float | None:
    """Error ratio as in the agent's score; ``None`` if it is not finite."""
    if value is None or base is None or not (np.isfinite(value) and np.isfinite(base)):
        return None
    return max(1e-12, value) / base if base > 0 else None


def validation_summary(
    validation: Record, objective: ObjectiveConfig, draws: int = 2000, seed: int = 0
) -> tuple[Record, list[Record]]:
    """Intervals for the held-out ratios from resampling whole synthetic cases.

    Parameters
    ----------
    validation : dict
        Result of :func:`rficlib.prep.optimize.validate_on_holdout`.
    objective : ObjectiveConfig
        Weights of the objective.
    draws, seed : int
        Bootstrap replicates and seed. Displacement, strain and objective use the same draws.

    Returns
    -------
    dict, list of dict
        Summary with ``bootstrap`` (``None``, with the reason in ``note``, if a case has no finite
        ratio), and one row per case. The agent's own interval is kept as ``disp_ratio_ci95``.
    """
    val, score = validation, validation["score"]
    keys = ("kind", "split", "n_cases", "fraction_improved", "sign_test_p", "disp_ratio_ci95")
    info: Record = {k: val.get(k) for k in keys}
    info.update(
        baseline=val["baseline"]["label"],
        candidate=val["candidate"]["label"],
        objective=score["objective"],
        bootstrap=None,
        note="",
    )
    rows = []
    for b, a in zip(val["baseline_cases"], val["candidate_cases"], strict=True):
        if b["case_id"] != a["case_id"]:
            raise ValueError("held-out cases of baseline and candidate are not paired.")
        rec = {"case_id": b["case_id"]}
        for k in ("rmse_px", "strain_rmse", "valid_fraction", "sine_recovery"):
            rec["baseline_" + k], rec["candidate_" + k] = b.get(k), a.get(k)
        rec["disp_ratio"] = _ratio(a.get("rmse_px"), b.get("rmse_px"))
        rec["strain_ratio"] = _ratio(a.get("strain_rmse"), b.get("strain_rmse"))
        rows.append(rec)
    if len(rows) < 2:
        info["note"] = "fewer than two held-out cases"
    elif any(r["disp_ratio"] is None or r["strain_ratio"] is None for r in rows):
        info["note"] = "at least one held-out case has no finite error ratio"
    if info["note"]:
        return info, rows
    logs = np.log([[r["disp_ratio"], r["strain_ratio"]] for r in rows])
    mat = np.column_stack([logs, logs @ np.array([objective.w_disp, objective.w_strain])])
    ids = np.random.default_rng(seed).integers(0, len(rows), (draws, len(rows)))
    replicates = np.exp(mat[ids].mean(axis=1))
    info["bootstrap"] = {}
    for i, k in enumerate(("disp_ratio", "strain_ratio", "objective")):
        point = float(np.exp(mat[:, i].mean()))
        if not np.isclose(point, score[k], rtol=1e-6, atol=1e-10):
            raise ValueError(f"the recorded {k} does not match the held-out cases.")
        info["bootstrap"][k] = {
            "estimate": point,
            "ci95": np.percentile(replicates[:, i], [2.5, 97.5]).tolist(),
        }
    return info, rows


# --------------------------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------------------------


@dataclass
class PreprocessingUQ:
    """Uncertainty analysis of one preprocessing result.

    Attributes
    ----------
    settings : UQConfig
        Settings used.
    pipeline : str
        Label of the applied pipeline.
    accepted : bool or None
        Decision of the agent about the candidate; ``None`` if unknown.
    artefacts_removed : bool
        ``True`` if the originals are the artefact-corrected images.
    validation, cases
        See :func:`validation_summary`.
    unavailable : str
        Why there is no image analysis; empty if there is one. Without it, the attributes below
        stay empty.
    shape, shift_xy_px, support, local
        Image size, integer offset of the current image, usable pixels, counts of tiles.
    metrics : list of dict
        See :func:`spatial_summary`.
    sensitivity : list of dict
        ``metrics`` for several block sizes (``cluster_px``).
    tiles : list of dict
        See :func:`tile_measurements`; not part of :meth:`to_dict`.
    """

    settings: UQConfig
    pipeline: str
    accepted: bool | None
    artefacts_removed: bool
    validation: Record
    cases: list[Record]
    unavailable: str = ""
    shape: tuple[int, int] | None = None
    shift_xy_px: tuple[int, int] | None = None
    support: Record = field(default_factory=dict)
    local: Record = field(default_factory=dict)
    metrics: list[Record] = field(default_factory=list)
    sensitivity: list[Record] = field(default_factory=list)
    tiles: list[Record] = field(default_factory=list)

    def summary(self) -> Record:
        """The numbers worth repeating in other records (JSON-compatible)."""
        return jsonable(
            {
                "holdout_ratios": self.validation["bootstrap"],
                "holdout_note": self.validation["note"],
                "image_changes_unavailable": self.unavailable,
                "usable_pixels_fraction": self.support.get("fraction"),
                "image_changes": {
                    m["metric"]: {"change": m["change"], "ci95": [m["ci95_low"], m["ci95_high"]]}
                    for m in self.metrics
                },
            }
        )

    def to_dict(self) -> Record:
        """JSON-serialisable form without the table of tiles."""
        s = self.settings
        out = {k: v for k, v in self.__dict__.items() if k not in ("settings", "tiles")}
        out["settings"] = {
            "tile_px": s.tile_px,
            "group": s.group,
            "draws": s.draws,
            "seed": s.seed,
            "subblock_px": (s.tile_px + 3) // 4,
        }
        out["scope"] = (
            "sampling within this image pair and these synthetic cases; not a displacement "
            "uncertainty"
        )
        return jsonable(out)


def quantify(
    processed: ProcessedPair,
    validation: Record,
    objective: ObjectiveConfig,
    cfg: UQConfig | None = None,
    accepted: bool | None = None,
) -> PreprocessingUQ:
    """Analyse one preprocessing result (nothing is modified).

    Parameters
    ----------
    processed : ProcessedPair
        Images after the pipeline, with their source.
    validation : dict
        Held-out validation of the candidate pipeline.
    objective : ObjectiveConfig
        Objective the candidate was scored with.
    cfg : UQConfig, optional
        Settings (``enabled`` is not evaluated here).
    accepted : bool, optional
        Decision of the agent, for the report.

    Returns
    -------
    PreprocessingUQ
        Image changes (or the reason why there are none) and intervals of the held-out ratios.
    """
    cfg = cfg or UQConfig()
    info, cases = validation_summary(validation, objective, cfg.draws, cfg.seed)
    out = PreprocessingUQ(
        cfg, processed.pipeline.label(), accepted, is_corrected(processed.source), info, cases
    )
    try:
        if not changes_images(processed.pipeline):
            raise NotComparable("no filter was applied, so the gray values did not change")
        data = Endpoints.from_processed(processed)
        rows = tile_measurements(data, cfg.tile_px, draws=cfg.draws, seed=cfg.seed)
    except NotComparable as err:
        out.unavailable = str(err)
        return out
    n = sum(r["n_valid"] for r in rows)
    out.tiles = rows
    out.shape = processed.shape
    out.shift_xy_px = data.shift_xy_px
    out.support = {
        "n_roi": int(data.roi.sum()),
        "n_valid": n,
        "n_total": int(data.roi.size),
        "fraction": n / data.roi.size,
    }
    out.local = _local_counts(rows)
    # the tile measurements stay the same; only the size of the resampled blocks differs
    for side in sorted({1, cfg.group, 2 * cfg.group}):
        stats = spatial_summary(rows, cfg.tile_px, draws=cfg.draws, group=side, seed=cfg.seed)
        out.sensitivity.extend({"cluster_px": side * cfg.tile_px, **s} for s in stats)
        if side == cfg.group:
            out.metrics = stats
    return out


# --------------------------------------------------------------------------------------------
# Saved runs
# --------------------------------------------------------------------------------------------


def find_run(run: str | Path) -> Path:
    """Folder with the agent's ``result.json``: ``run`` or its subfolder ``preprocessing``."""
    for folder in (Path(run), Path(run) / "preprocessing"):
        if (folder / "result.json").is_file():
            return folder
    raise FileNotFoundError(f"no result.json of the preprocessing agent in {run}.")


def _same(a: float | None, b: float | None, rtol: float = 0.0, atol: float = 0.0) -> bool:
    if a is None or b is None:
        return a is b
    return bool(np.isclose(a, b, rtol=rtol, atol=atol))


def load_run(
    run: str | Path,
    ref: str | Path | None = None,
    cur: str | Path | None = None,
    mask: str | Path | None = None,
) -> tuple[ProcessedPair, Record]:
    """Rebuild the images of a saved agent run and check them against its record.

    There is no search and no displacement estimation: the recorded filters are applied again with
    their recorded parameters, so runs saved without images work too.

    Parameters
    ----------
    run : str or Path
        Folder written by ``prep_agent.py`` (pair) or ``run_rfic.py``.
    ref, cur : str or Path, optional
        Original images, if they are no longer at the recorded place. The content must be equal.
    mask : str or Path, optional
        Region of interest, if the run used one.

    Returns
    -------
    tuple
        The processed pair and the content of ``result.json``.

    Raises
    ------
    FileNotFoundError
        If the record or an image is missing.
    ValueError
        If images, grid, mask, transform or intensity statistics differ from the record.
    """
    from rficlib.prep.agent import CalibratedPipeline

    run = find_run(run)
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    if result.get("kind") != "rfic_preprocessing_agent_result":
        raise ValueError(f"{run / 'result.json'} is not a result of the preprocessing agent.")
    recorded, done = result["pair"], result["processed"]

    paths = {}
    for role, given in (("ref", ref), ("cur", cur)):
        path = given or recorded[role].get("path")
        if path is None:
            raise ValueError("the run was made from arrays, not from files; it cannot be rebuilt.")
        if not Path(path).is_file():
            raise FileNotFoundError(f"original image {path} not found; pass its new location.")
        paths[role] = Path(path)
    intensity = recorded["intensity"]
    pair = load_pair(
        paths["ref"],
        paths["cur"],
        mask=mask,
        bit_depth=intensity["bit_depth"] if intensity["source"] == "declared" else None,
        ref_page=recorded["ref"].get("page"),
        cur_page=recorded["cur"].get("page"),
        exclude_rows_from=recorded["ref"]["metadata"].get("rows_excluded_from"),
    )
    for role, rec in (("ref", pair.ref_record), ("cur", pair.cur_record)):
        if recorded[role]["sha256"] != rec.sha256:
            raise ValueError(f"{paths[role]} is not the {role} image of this run (SHA-256).")
    if list(pair.shape) != list(recorded["shape"]):
        raise ValueError(
            f"the run used {recorded['shape']} px, the files give {list(pair.shape)} px; a "
            "cropped pair cannot be rebuilt."
        )
    for key in ("nominal_min", "nominal_max"):
        if getattr(pair.intensity, key) != intensity[key]:
            raise ValueError("the intensity range of the images differs from the record.")

    processed = CalibratedPipeline.from_dict(result["calibrated"]).apply(pair)
    source = processed.source
    fraction = None if source.mask is None else float(source.mask.mean())
    if not _same(fraction, recorded["mask_fraction"], atol=0.5 / source.ref.size):
        raise ValueError("the region of interest differs from the record; pass the mask file.")
    if jsonable(processed.transform.to_dict()) != done["transform"]:
        raise ValueError("the coordinate transform differs from the record.")
    if done["steps"]:
        now = processed.records[-1].stats_out
        for key, value in done["steps"][-1]["stats_out"].items():
            if not _same(now[key], value, rtol=2e-5, atol=1e-3):
                raise ValueError(f"the rebuilt images differ from the record ({key}).")
    for name, img in (("ref", processed.ref), ("cur", processed.cur)):
        path = run / f"processed_{name}.tif"
        if path.is_file():
            saved = read_image(path)[0]
            if saved.shape != img.shape or not np.allclose(saved, img, rtol=1e-5, atol=1e-2):
                raise ValueError(f"the rebuilt image differs from {path}.")
    return processed, result
