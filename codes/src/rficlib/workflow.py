"""From one image pair to a set of displacement fields: preprocessing plus DIC ensemble.

:func:`run_pair` runs

0. loading (:func:`rficlib.prep.load_pair`, data bar removed),
1. assessment of the raw images (:mod:`rficlib.prep.raw_uq`): quality and observability; it has no
   influence on the other steps,
2. preprocessing (:mod:`rficlib.prep`): artefact check and removal, then the agent that selects
   filters for one fixed displacement estimator, independent of the ensemble members,
3. the ensemble (:mod:`rficlib.ensemble`) on the same preprocessed images for every member,
4. reliability of the predictions (:mod:`rficlib.ai_uq`): the same models with swapped images,
   compared on the grid of the preprocessed images; it does not change the fields,
5. conversion of the fields to the grid of the preprocessing input,
6. uncertainty of displacement and strain (:mod:`rficlib.field_uq`) from the spread of the models;
   :mod:`rficlib.field_uq_run` adds the image noise by repeating steps 2, 3 and 5,
7. choice of the most reliable model (:mod:`rficlib.uncertainty`): its field is the final result;
   the outputs of the models are not combined.

Command line: ``codes/scripts/run_rfic.py``.

Coordinates: fields are in px of the pair that enters the filters. That is the raw pair without its
data bar or, if artefacts were removed, the corrected pair (:mod:`rficlib.prep.artefacts`); with
``crop``, row and column 0 are the crop origin.
"""

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.ndimage import map_coordinates

from rficlib import prep
from rficlib.ai_uq import AIUQ, AIUQConfig, consistency, quantify_ensemble, rank_members
from rficlib.ai_uq_report import save_ai_uq
from rficlib.ensemble import Ensemble, FieldSet, MemberSpec
from rficlib.field_uq import FieldUQ, FieldUQConfig, propagate_fields
from rficlib.field_uq_report import save_field_uq
from rficlib.final_report import save_final
from rficlib.paths import REPO_ROOT
from rficlib.prep.agent import AgentResult, PreprocessingAgent
from rficlib.prep.artefacts import ArtefactScreening, is_corrected
from rficlib.prep.config import AgentConfig, EstimatorConfig
from rficlib.prep.data import ImagePair, jsonable
from rficlib.prep.pipeline import REGISTRATION_OPS, Pipeline, ProcessedPair
from rficlib.prep.raw_uq import RawUQ
from rficlib.prep.raw_uq_report import save_raw_uq
from rficlib.prep.transforms import PairTransform
from rficlib.uncertainty import FinalField, choose_model, select_field

PrepMode = Literal["agent", "artefacts", "none"]
Crop = tuple[int, int, int, int]

DEFAULT_CONFIG = REPO_ROOT / "codes" / "configs" / "prep_default.yaml"
DEFAULT_ESTIMATOR = "tvl1"
"""Estimator the filters are selected for: deterministic, and none of the ensemble members."""


@dataclass
class RunResult:
    """Everything :func:`run_pair` produced for one image pair.

    Attributes
    ----------
    fields : FieldSet
        One displacement field per ensemble member.
    ref, cur : np.ndarray
        The images the members saw (float32, 0-255), before the ensemble's own rescaling.
    mask : np.ndarray or None
        Usable pixels on the grid of ``fields``; not applied to the fields.
    pipeline : Pipeline
        Filters applied to both images, with fixed parameters.
    screening : ArtefactScreening or None
        Artefact decision; ``None`` if not checked.
    agent : AgentResult or None
        Full result of the preprocessing agent (mode ``"agent"``).
    final : FinalField or None
        Field of the chosen model with strain and uncertainty; ``None`` if no model could be chosen
        (predictions not checked and none named).
    info : dict
        Inputs, options, steps and runtimes (JSON-compatible).
    raw_uq : RawUQ or None
        Quality and observability of the raw images; ``None`` if switched off.
    ai_uq : AIUQ or None
        Consistency and spread of the predictions, on the grid of ``ref`` (the preprocessed
        images); ``None`` if switched off.
    backward : FieldSet or None
        Predictions with swapped images, on the grid of ``cur``.
    field_uq : FieldUQ or None
        Displacement and strain with the spread of the models, on the grid of ``fields``; ``None``
        if switched off or not possible (one model, image smaller than the strain window).
    """

    fields: FieldSet
    ref: np.ndarray
    cur: np.ndarray
    mask: np.ndarray | None
    pipeline: Pipeline
    screening: ArtefactScreening | None
    agent: AgentResult | None
    final: FinalField | None
    info: dict[str, Any]
    raw_uq: RawUQ | None = None
    ai_uq: AIUQ | None = None
    backward: FieldSet | None = None
    field_uq: FieldUQ | None = None

    def summary(self) -> list[dict[str, Any]]:
        """Median displacement of every member in px."""
        return [
            {
                "member": name,
                "u_median_px": float(np.nanmedian(self.fields.u_px[i])),
                "v_median_px": float(np.nanmedian(self.fields.v_px[i])),
            }
            for i, name in enumerate(self.fields.names)
        ]

    def save(self, directory: str | Path) -> Path:
        """Write all results to a new or empty directory (see ``codes/README.md``)."""
        import tifffile

        directory = check_output_dir(directory, self.info["inputs"])
        directory.mkdir(parents=True, exist_ok=True)
        self.fields.save(directory / "fields.npz")
        tifffile.imwrite(directory / "ref.tif", self.ref)
        tifffile.imwrite(directory / "cur.tif", self.cur)
        if self.mask is not None:
            tifffile.imwrite(directory / "roi_mask.tif", self.mask.astype(np.uint8))
        if self.raw_uq is not None:
            save_raw_uq(self.raw_uq, directory / "raw_uq")
        if self.agent is not None:
            self.agent.save(directory / "preprocessing", images=False)
        if self.ai_uq is not None:
            save_ai_uq(self.ai_uq, directory / "ai_uq")
        if self.backward is not None:
            self.backward.save(directory / "ai_uq" / "backward.npz")
        if self.field_uq is not None:
            save_field_uq(self.field_uq, directory / "field_uq")
        if self.final is not None:
            save_final(self.final, directory / "final")
        plot_fields(self.fields).savefig(directory / "fields.png", dpi=150)
        (directory / "run.json").write_text(json.dumps(self.info, indent=1))
        return directory


def check_output_dir(directory: str | Path, inputs: dict[str, Any]) -> Path:
    """Refuse directories that hold files, or that lie in the folder of an input image."""
    directory = Path(directory).resolve()
    for path in (inputs.get("ref"), inputs.get("cur")):
        if path:
            folder = Path(path).resolve().parent
            if folder == directory or folder in directory.parents:
                raise ValueError(f"refusing to write results into the image folder {folder}.")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"{directory} exists and is not empty; choose a new folder.")
    return directory


def load_config(
    config: AgentConfig | str | Path | None = None, estimator: str | None = DEFAULT_ESTIMATOR
) -> AgentConfig:
    """Agent settings with the estimator replaced (default parameters); ``None`` keeps it."""
    if isinstance(config, AgentConfig):
        cfg = AgentConfig.from_dict(config.to_dict())
    else:
        cfg = AgentConfig.load(config or DEFAULT_CONFIG)
    if estimator is not None and estimator != cfg.estimator.name:
        cfg.estimator = EstimatorConfig(estimator, {})
    return cfg


# --------------------------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------------------------


def _window(transform: PairTransform, shape: tuple[int, int], crop: Crop) -> tuple[slice, slice]:
    """Pixels of the processed images that cover ``crop`` of the source images."""
    r0, c0, h, w = crop
    x, y = transform.ref.to_processed(np.array([c0, c0 + w - 1.0]), np.array([r0, r0 + h - 1.0]))
    return tuple(
        slice(max(0, math.floor(a[0])), min(n, math.ceil(a[1]) + 1))
        for a, n in ((y, shape[0]), (x, shape[1]))
    )


def model_images(
    processed: ProcessedPair, crop: Crop
) -> tuple[list[np.ndarray], list[float], tuple[int, int]]:
    """What the ensemble gets: both images on the scale 0-255, limited to ``crop`` of the source.

    Returns
    -------
    tuple
        Images (reference, current), clipped fraction of each, and (row, column) of the window in
        the processed images, as needed by :func:`fields_to_source`.
    """
    win = _window(processed.transform, processed.shape, crop)
    images, outside = [], []
    for img in (processed.ref, processed.cur):
        gray = processed.source.intensity.to_8bit_scale(img[win])
        outside.append(float(np.mean((gray < 0) | (gray > 255))))
        images.append(np.clip(gray, 0, 255))
    return images, outside, (win[0].start, win[1].start)


def source_mask(processed: ProcessedPair, crop: Crop) -> np.ndarray | None:
    """Usable pixels on the ``crop`` window of the source grid; ``None`` without a mask."""
    if processed.mask is None:
        return None
    r0, c0, h, w = crop
    yy, xx = np.mgrid[r0 : r0 + h, c0 : c0 + w]
    xp, yp = processed.transform.points_to_processed(xx, yy)
    rows, cols = processed.mask.shape
    return processed.mask[
        np.clip(np.round(yp).astype(int), 0, rows - 1),
        np.clip(np.round(xp).astype(int), 0, cols - 1),
    ]


def fields_to_source(
    fields: FieldSet,
    transform: PairTransform,
    crop: Crop,
    origin_px: tuple[int, int] = (0, 0),
) -> FieldSet:
    """Convert fields measured on processed images to the source grid.

    Parameters
    ----------
    fields : FieldSet
        Fields on (a window of) the processed reference.
    transform : PairTransform
        Source to processed coordinates.
    crop : tuple of int
        Output window (row, column, rows, columns) on the source reference.
    origin_px : tuple of int
        (row, column) of the window in the processed reference that ``fields`` covers.

    Returns
    -------
    FieldSet
        Fields in source px on the output window. Unchanged if the transform is the identity.
        ``prealign`` keeps describing the processed images.
    """
    r0, c0, h, w = crop
    if transform.is_identity:
        return fields
    yy, xx = np.mgrid[r0 : r0 + h, c0 : c0 + w].astype(np.float64)
    xp, yp = transform.points_to_processed(xx, yy)
    at = [yp - origin_px[0], xp - origin_px[1]]
    # the outermost source pixels lie up to half a processed pixel outside
    limits = [n - 1 for n in fields.shape]
    inside = np.logical_and.reduce(
        [(a >= -0.5) & (a <= n + 0.5) for a, n in zip(at, limits, strict=True)]
    )
    at = [np.clip(a, 0, n) for a, n in zip(at, limits, strict=True)]

    def sample(a: np.ndarray) -> np.ndarray:
        return np.where(inside, map_coordinates(a.astype(np.float64), at, order=1), np.nan)

    out = {k: np.empty((len(fields.members), h, w), np.float32) for k in ("u", "v", "s", "c")}
    for i in range(len(fields.members)):
        out["u"][i], out["v"][i] = transform.displacement_to_original(
            xx, yy, sample(fields.u_px[i]), sample(fields.v_px[i])
        )
        out["s"][i] = sample(fields.sigma_px[i]) * transform.ref.scale_factor
        out["c"][i] = sample(fields.confidence[i])
    return replace(fields, u_px=out["u"], v_px=out["v"], sigma_px=out["s"], confidence=out["c"])


def confidence_to_source(
    fields: FieldSet,
    name: str,
    error_px: np.ndarray,
    tau_px: float,
    transform: PairTransform,
    crop: Crop,
    origin_px: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Consistency score of one model on the source grid.

    Parameters
    ----------
    fields : FieldSet
        Fields as predicted, on the processed images.
    name : str
        Model.
    error_px : np.ndarray
        Its round-trip error on the same grid.
    tau_px : float
        Tolerance of :func:`rficlib.ai_uq.consistency`.
    transform, crop, origin_px
        As in :func:`fields_to_source`.
    """
    i = fields.names.index(name)
    one = replace(
        fields,
        members=[fields.members[i]],
        u_px=fields.u_px[i : i + 1],
        v_px=fields.v_px[i : i + 1],
        sigma_px=fields.sigma_px[i : i + 1],
        confidence=consistency(error_px, tau_px)[None],
    )
    return fields_to_source(one, transform, crop, origin_px).confidence[0]


# --------------------------------------------------------------------------------------------
# Workflow
# --------------------------------------------------------------------------------------------


def _preprocess(
    pair: ImagePair, mode: PrepMode, cfg: AgentConfig
) -> tuple[ImagePair, Pipeline, ArtefactScreening | None, AgentResult | None]:
    """Source pair, filters with fixed parameters, screening and agent result."""
    if mode == "none":
        return pair, Pipeline.identity(), None, None
    if mode == "artefacts":
        screening = prep.screen_artefacts(pair, cfg.artefacts)
        return prep.remove_artefacts(pair, screening), Pipeline.identity(), screening, None
    result = PreprocessingAgent(cfg).run(pair)
    # The agent registers the images for its own estimator. The ensemble removes the same shift
    # itself and marks the border without data, so this step must not run twice.
    steps = [s for s in result.calibrated.frozen.steps if s.name not in REGISTRATION_OPS]
    return result.processed.source, Pipeline(steps), result.artefacts, result


def run_pair(
    ref: str | Path | np.ndarray,
    cur: str | Path | np.ndarray,
    *,
    prep_mode: PrepMode = "agent",
    config: AgentConfig | str | Path | None = None,
    estimator: str | None = DEFAULT_ESTIMATOR,
    members: Sequence[str | MemberSpec] | None = None,
    device: str | None = None,
    crop: Crop | None = None,
    ensemble: Ensemble | None = None,
    ai_uq: AIUQConfig | None = None,
    field_uq: FieldUQConfig | None = None,
    select: str | None = None,
    verbose: bool = True,
) -> RunResult:
    """Preprocess one image pair and run the DIC ensemble on it.

    Parameters
    ----------
    ref, cur : path or np.ndarray
        Reference and deformed image.
    prep_mode : {"agent", "artefacts", "none"}
        ``"agent"``: artefact check, then filters selected by the agent. ``"artefacts"``: artefact
        check only. ``"none"``: raw images.
    config : AgentConfig or path, optional
        Agent settings, default ``codes/configs/prep_default.yaml``.
    estimator : str, optional
        Estimator the agent selects the filters for; ``None`` keeps the one in ``config``.
    members, device
        As in :class:`rficlib.ensemble.Ensemble`.
    crop : tuple of int, optional
        Window (row, column, rows, columns) for the ensemble. The preprocessing always uses the
        full image, because the artefact check needs it.
    ensemble : Ensemble, optional
        Loaded ensemble to reuse for many pairs; replaces ``members`` and ``device``.
    ai_uq : AIUQConfig, optional
        Settings of the reliability analysis, on by default. It runs every model a second time.
    field_uq : FieldUQConfig, optional
        Settings of the displacement and strain uncertainty, on by default. It uses the fields that
        exist already and needs no inference.
    select : str, optional
        Take this model for the final field instead of the one with the best round trip.
    verbose : bool
        Print progress.

    Returns
    -------
    RunResult
        Fields of all members, the images they saw and the description of the run.
    """
    if prep_mode not in ("agent", "artefacts", "none"):
        raise ValueError(f"prep_mode must be 'agent', 'artefacts' or 'none', got {prep_mode!r}.")

    def say(text: str) -> None:
        if verbose:
            print(text, flush=True)

    started, t0 = datetime.now(UTC).isoformat(timespec="seconds"), time.perf_counter()
    cfg = load_config(config, estimator)
    ai_cfg = ai_uq or AIUQConfig()
    pair = prep.load_pair(ref, cur, exclude_rows_from="auto")
    rows, cols = pair.shape
    window: Crop = tuple(int(x) for x in crop) if crop is not None else (0, 0, rows, cols)
    r0, c0, h, w = window
    if min(r0, c0) < 0 or min(h, w) < 1 or r0 + h > rows or c0 + w > cols:
        raise ValueError(f"crop {window} does not fit into the image of {rows} x {cols} px.")
    say(f"[1/4] loaded {rows} x {cols} px; loading models")
    if ensemble is None:  # before the preprocessing, so that missing weights are reported first
        ensemble = Ensemble(members, device=device, verbose=verbose)
    if select is not None:
        choose_model(ensemble.names, None, select)  # an unknown name fails before the long part
    if ensemble.device.type == "cpu" and h * w > 2e6:
        say("      note: no GPU used; an image this large can take half an hour or more")
    t1 = time.perf_counter()

    raw = prep.assess_raw(pair, cfg.raw_uq) if cfg.raw_uq.enabled else None
    if raw is not None:
        s = raw.summary()
        say(
            "      raw images, reference / current: low texture in "
            f"{s['ref']['low_texture_area_pct']:.1f} / {s['cur']['low_texture_area_pct']:.1f} % of "
            f"the area, noise about {s['ref']['noise_haar_gl']:.1f} / "
            f"{s['cur']['noise_haar_gl']:.1f} GL"
        )
    t_raw = time.perf_counter()

    say(f"[2/4] preprocessing: {prep_mode}")
    source, pipeline, screening, agent = _preprocess(pair, prep_mode, cfg)
    processed = pipeline.apply(source)
    if screening is not None:
        done = "removed" if is_corrected(source) else "nothing changed"
        say(f"      artefacts: {done}. {screening.explain()}")
    say(f"      filters: {pipeline.label()}")
    if agent is not None:
        for c in agent.caveats():
            say(f"      caveat: {c}")
    images, outside, origin = model_images(processed, window)
    t2 = time.perf_counter()

    say(f"[3/4] ensemble: {', '.join(ensemble.names)} on {ensemble.device}")
    fields = ensemble(*images)
    t_ensemble = time.perf_counter()
    reliability, backward = None, None
    if ai_cfg.enabled:
        say("      same models with swapped images, to check the predictions")
        backward = ensemble.reverse(*images, fields)
        (r, c), (n_rows, n_cols) = origin, images[0].shape
        roi = None if processed.mask is None else processed.mask[r : r + n_rows, c : c + n_cols]
        reliability = quantify_ensemble(fields, backward, roi, ai_cfg)
        m = reliability.metrics
        if m["valid_pixels"]:
            say(
                f"      {reliability.prediction}: median round-trip error "
                f"{m['fb_median_px']:.2f} px, {m['review_pct_valid']:.1f} % of the area above "
                f"{ai_cfg.tau_px:g} px (consistency, not accuracy)"
            )
        else:
            say("      warning: no valid round trip; the predictions cannot be checked")
    t_ai_uq = time.perf_counter()
    predicted = fields
    fields = fields_to_source(fields, processed.transform, window, origin)
    mask = source_mask(processed, window)
    field_cfg = field_uq or FieldUQConfig()
    spread = None
    if field_cfg.enabled:
        if len(fields.members) < 2 or min(h, w) < field_cfg.strain_window_px:
            say("      displacement and strain uncertainty skipped: needs two models and an area")
            say(f"      of at least {field_cfg.strain_window_px} px")
        else:
            spread = propagate_fields(fields, mask, field_cfg, {"origin": "run_pair, models only"})
            m = spread.metrics
            if spread.maps["strain_valid"].any():
                say(
                    "      spread of the models (median standard deviation): "
                    f"u {m['u']['std_median_px']:.3f} px, v {m['v']['std_median_px']:.3f} px, "
                    f"exx {100 * m['exx']['std_median']:.3f} %, "
                    f"eyy {100 * m['eyy']['std_median']:.3f} %"
                )
    t_field_uq = time.perf_counter()

    ranking, confidence, final = [], None, None
    if reliability is not None:
        errors = reliability.maps.get("member_fb_px", reliability.maps["fb_px"][None])
        ranking = rank_members(errors, fields.names, ai_cfg.tau_px)
    if ranking or select is not None:
        chosen = choose_model(fields.names, ranking, select)
        if reliability is not None:
            error = errors[fields.names.index(chosen)]
            confidence = confidence_to_source(
                predicted, chosen, error, ai_cfg.tau_px, processed.transform, window, origin
            )
        final = select_field(
            fields,
            mask,
            ranking=ranking,
            confidence=confidence,
            select=select,
            strain_window_px=field_cfg.strain_window_px,
        )
        if spread is not None:
            final.set_uncertainty(
                spread.maps, spread.counts, spread.settings.strain_window_px, "field_uq"
            )
        why = "set by the user" if select is not None else "best round trip"
        say(f"[4/4] chosen model: {chosen} ({why}; consistency, not accuracy)")
        if select is not None and ranking and ranking[0]["name"] != chosen:
            say(f"      the best round trip has {ranking[0]['name']}")
    else:
        say("[4/4] no model chosen: no check of the predictions, or no valid round trip")
    t_final = time.perf_counter()

    info = jsonable(
        {
            "created_utc": started,
            "inputs": {
                "ref": None if isinstance(ref, np.ndarray) else str(Path(ref).resolve()),
                "cur": None if isinstance(cur, np.ndarray) else str(Path(cur).resolve()),
                "ref_sha256": pair.ref_record.sha256,
                "cur_sha256": pair.cur_record.sha256,
                "shape_without_data_bar": [rows, cols],
            },
            "options": {
                "prep_mode": prep_mode,
                "estimator": cfg.estimator.name if prep_mode == "agent" else None,
                "seed": cfg.seed,
                "members": ensemble.names,
                "device": str(ensemble.device),
                "crop_row_col_rows_cols": None if crop is None else list(window),
            },
            "raw_images": None if raw is None else raw.summary(),
            "preprocessing": {
                "artefacts": None if screening is None else screening.to_dict(),
                "artefacts_removed": is_corrected(source),
                "filters": pipeline.to_dict(),
                "agent_accepted": None if agent is None else agent.decision["accept"],
                "caveats": [] if agent is None else agent.caveats(),
                "uq": None if agent is None or agent.uq is None else agent.uq.summary(),
                "pixels_clipped_fraction": {"ref": outside[0], "cur": outside[1]},
            },
            "coordinates": ("artefact-corrected image" if is_corrected(source) else "raw image")
            + " without data bar"
            + ("" if crop is None else "; row and column 0 are the crop origin"),
            "ai_uq": None if reliability is None else reliability.summary(),
            "field_uq": None if spread is None else spread.summary(),
            "final": None if final is None else final.summary(),
        }
    )
    fields.metadata["inputs"].update(info["inputs"])
    fields.metadata["workflow"] = {k: info[k] for k in ("options", "preprocessing", "coordinates")}

    info["runtime_s"] = {
        "load": round(t1 - t0, 2),
        "raw_uq": round(t_raw - t1, 2),
        "preprocess": round(t2 - t_raw, 2),
        "ensemble": round(t_ensemble - t2, 2),
        "ai_uq": round(t_ai_uq - t_ensemble, 2),
        "field_uq": round(t_field_uq - t_ai_uq, 2),
        "final": round(t_final - t_field_uq, 2),
        "total": round(time.perf_counter() - t0, 2),
    }
    info["members"] = [asdict(m) for m in fields.members]
    return RunResult(
        fields,
        *images,
        mask,
        pipeline,
        screening,
        agent,
        final,
        info,
        raw_uq=raw,
        ai_uq=reliability,
        backward=backward,
        field_uq=spread,
    )


# --------------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------------


def plot_fields(fields: FieldSet, max_side_px: int = 600):
    """Overview of all members: u (top) and v (bottom), one column per member.

    Every panel shows the deviation from the median over all members, with one colour range per
    row, so that offsets between members stay visible.
    """
    from matplotlib.figure import Figure

    from rficlib.prep.report import INK, INK2, SURFACE, colormaps

    n = len(fields.members)
    rows, cols = fields.shape
    step = max(1, math.ceil(max(rows, cols) / max_side_px))
    width = 2.6 if n > 1 else 4.5
    fig = Figure(
        figsize=(width * n + 1.2, 2 * width * rows / cols + 1.2),
        layout="constrained",
        facecolor=SURFACE,
    )
    axes = fig.subplots(2, n, squeeze=False, sharex=True, sharey=True)
    for row, (name, values) in enumerate((("u", fields.u_px), ("v", fields.v_px))):
        small = values[:, ::step, ::step]
        finite = np.isfinite(small).any()
        med = float(np.nanmedian(small)) if finite else 0.0
        lim = max(float(np.nanpercentile(np.abs(small - med), 99)), 1e-3) if finite else 1.0
        for ax, member, data in zip(axes[row], fields.names, small, strict=True):
            im = ax.imshow(
                data - med,
                cmap=colormaps()[1],
                vmin=-lim,
                vmax=lim,
                extent=(-0.5, cols - 0.5, rows - 0.5, -0.5),
                interpolation="nearest",
            )
            if row == 0:
                ax.set_title(member, fontsize=9, color=INK, loc="left")
            ax.tick_params(colors=INK2, labelsize=7, width=0.6, length=3)
            ax.locator_params(nbins=4)
            for side in ax.spines.values():
                side.set_visible(False)
        axes[row, 0].set_ylabel("row (px)", fontsize=8, color=INK2)
        bar = fig.colorbar(im, ax=axes[row].tolist(), shrink=0.9, pad=0.01)
        bar.set_label(f"{name} − ({med:+.2f}) px", fontsize=9, color=INK)
        bar.ax.tick_params(colors=INK2, labelsize=7)
        bar.outline.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("column (px)", fontsize=8, color=INK2)
    fig.suptitle(
        "Displacement per ensemble member, deviation from the common median. White: no value.",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    return fig
