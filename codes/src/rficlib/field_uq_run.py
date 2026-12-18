"""Displacement and strain uncertainty over the whole workflow, from a saved run.

Every draw repeats the workflow: new noise on both raw images, removal of the recorded artefacts,
the recorded filters, every model, conversion to the source grid. The preprocessing agent does not
search again, and nothing is taken from the numbers of the other uncertainty stages.

One further pass without added noise comes first. It fixes the global shift and the speckle size
for all draws: added noise makes the speckle look smaller, which would change the scale of some
models, while a repeated recording has the original noise. Its fields also show whether the added
noise moves the result to one side.

Accepted runs: folders of ``run_rfic.py`` (any ``--prep`` mode) and of ``prep_agent.py``. The
original images must still be available.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from rficlib import prep
from rficlib.ensemble import Ensemble, FieldSet
from rficlib.field_uq import FieldUQ, FieldUQConfig, collect_nested, propagate
from rficlib.prep.agent import noise_direction, noise_model_for
from rficlib.prep.artefacts import ArtefactScreening, is_corrected, remove_artefacts
from rficlib.prep.config import CalibrationConfig
from rficlib.prep.data import ImagePair
from rficlib.prep.pipeline import REGISTRATION_OPS, Pipeline
from rficlib.prep.quality import noise_anisotropy, noise_sigma
from rficlib.prep.synthetic import Degradation
from rficlib.prep.uq import load_run
from rficlib.workflow import Crop, fields_to_source, model_images, source_mask

NOISE_FIT_PX = 1024
"""Side of the central crop on which the noise model is fitted."""


@dataclass
class SavedWorkflow:
    """What is needed to repeat the workflow of a saved run without a new search.

    Attributes
    ----------
    pair : ImagePair
        Raw images without data bar.
    screening : ArtefactScreening or None
        Recorded artefact decision.
    pipeline : Pipeline
        Recorded filters with fixed parameters, without registration (the ensemble does it).
    crop : tuple of int or None
        Recorded window of the ensemble.
    members : list of str or None
        Recorded models; ``None`` for runs without an ensemble.
    """

    pair: ImagePair
    screening: ArtefactScreening | None
    pipeline: Pipeline
    crop: Crop | None = None
    members: list[str] | None = None


def load_workflow(run: str | Path) -> SavedWorkflow:
    """Read a folder of ``run_rfic.py`` or ``prep_agent.py`` and load its original images."""
    run = Path(run)
    if not (run / "run.json").is_file():
        processed, result = load_run(run)  # also checks the rebuilt images against the record
        source = processed.source
        pair = prep.load_pair(
            source.ref_record.path,
            source.cur_record.path,
            bit_depth=source.intensity.bit_depth if source.intensity.source == "declared" else None,
            ref_page=source.ref_record.page,
            cur_page=source.cur_record.page,
            exclude_rows_from=source.ref_record.metadata.get("rows_excluded_from"),
        )
        calibrated = result["calibrated"]
        screening, steps = calibrated.get("artefacts"), calibrated["frozen"]
        crop = members = None
    else:
        info = json.loads((run / "run.json").read_text(encoding="utf-8"))
        inputs, options = info["inputs"], info["options"]
        if not (inputs["ref"] and inputs["cur"]):
            raise ValueError("the run was made from arrays, not from files; it cannot be repeated.")
        pair = prep.load_pair(inputs["ref"], inputs["cur"], exclude_rows_from="auto")
        for role, record in (("ref", pair.ref_record), ("cur", pair.cur_record)):
            if record.sha256 != inputs[f"{role}_sha256"]:
                raise ValueError(f"{inputs[role]} is not the {role} image of this run (SHA-256).")
        screening, steps = info["preprocessing"]["artefacts"], info["preprocessing"]["filters"]
        crop, members = options["crop_row_col_rows_cols"], options["members"]
    return SavedWorkflow(
        pair,
        None if screening is None else ArtefactScreening.from_dict(screening),
        Pipeline([s for s in Pipeline.from_dict(steps).steps if s.name not in REGISTRATION_OPS]),
        None if crop is None else tuple(crop),
        members,
    )


def noise_of(img: np.ndarray, bit_depth: int | None, seed: int = 0) -> tuple[Degradation, dict]:
    """Detector noise of one raw image as a model that can be drawn from.

    Strength: Immerkaer estimate, minus the part that comes from fine texture. Correlation along
    one axis: as in the calibration suite of the preprocessing agent
    (:func:`rficlib.prep.agent.noise_model_for`).

    Returns
    -------
    tuple
        The noise as :class:`~rficlib.prep.synthetic.Degradation`, and its description.
    """
    sigma = noise_sigma(img)
    rows, cols = (
        slice(max(0, (n - NOISE_FIT_PX) // 2), (n + NOISE_FIT_PX) // 2) for n in img.shape
    )
    smooth = gaussian_filter(
        img[rows, cols].astype(np.float64), CalibrationConfig().presmooth_sigma_px, mode="reflect"
    )
    hints = {}
    if sigma > 0:
        hints = noise_direction(noise_anisotropy(img, 1), noise_anisotropy(img, 2))
    model = noise_model_for(smooth, sigma, hints, bit_depth or 0, seed)
    noise = Degradation(
        noise_sigma=sigma * model["sigma_scale"],
        noise_corr_xy_px=tuple(float(c) for c in model["corr_xy_px"]),
        bit_depth=bit_depth or 0,
    )
    return noise, {
        "measured_immerkaer_gl": sigma,
        "drawn_sigma_gl": noise.noise_sigma,
        "corr_xy_px": list(noise.noise_corr_xy_px),
        "kind": model["kind"],
    }


def _shift_of_the_mean(path: Path, nominal: FieldSet) -> dict[str, float]:
    """Median |mean of all draws - mean without added noise| for u and v, over common pixels."""
    samples = np.load(path, mmap_mode="r")
    total = np.zeros((*nominal.shape, 2))
    for draw in samples[:, 0]:
        total += draw.sum(axis=0, dtype=np.float64)
    mean = total / (samples.shape[0] * samples.shape[2])
    return {
        name: float(np.nanmedian(np.abs(mean[..., i] - field.mean(axis=0))))
        for i, (name, field) in enumerate((("u", nominal.u_px), ("v", nominal.v_px)))
    }


def sample_workflow(
    workflow: SavedWorkflow,
    ensemble: Ensemble,
    draws: int,
    output_file: str | Path,
    *,
    crop: Crop | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[Path, np.ndarray | None, dict[str, Any]]:
    """Displacement fields for ``draws`` noisy versions of the raw pair and every model.

    Parameters
    ----------
    workflow : SavedWorkflow
        Raw images and recorded preprocessing.
    ensemble : Ensemble
        Loaded models; each one is a draw of the AI level.
    draws : int
        Noise draws R; the counts are (R, 1, number of models). One more pass runs without added
        noise.
    output_file : str or Path
        ``.npy`` file, see :func:`rficlib.field_uq.collect_nested`.
    crop : tuple of int, optional
        Window (row, column, rows, columns) of the source image; default full image.
    seed : int
        Seed of all noise draws.
    verbose : bool
        Print one line per draw.

    Returns
    -------
    tuple
        Path of the fields, usable pixels on the same grid (from the images without added noise)
        and a description of the scenario.
    """
    pair, screening, pipeline = workflow.pair, workflow.screening, workflow.pipeline
    rows, cols = pair.shape
    window: Crop = (0, 0, rows, cols) if crop is None else tuple(int(x) for x in crop)
    r0, c0, h, w = window
    if min(r0, c0) < 0 or min(h, w) < 1 or r0 + h > rows or c0 + w > cols:
        raise ValueError(f"crop {window} does not fit into the image of {rows} x {cols} px.")
    single = [ensemble.subset([name]) for name in ensemble.names]
    for one in single:
        one.verbose = False

    def preprocess(raw: ImagePair):
        if screening is not None and screening.needed:
            raw = remove_artefacts(raw, screening)
            if not is_corrected(raw):
                raise RuntimeError("the recorded artefacts were not found in the noisy images.")
        return pipeline.apply(raw)

    noise, record = zip(
        *(noise_of(img, pair.intensity.bit_depth, seed) for img in (pair.ref, pair.cur)),
        strict=True,
    )
    nominal = preprocess(pair)
    images, _, origin = model_images(nominal, window)
    first = ensemble(*images, warmup=False)
    fixed = {
        "shift_px": first.prealign.shift_px,
        "dot_size_px": first.prealign.dot_size_px,
    }
    first = fields_to_source(first, nominal.transform, window, origin)
    drawn_sigma: list[tuple[float, float]] = []
    started = time.perf_counter()

    def raw_draw(r: int, rng: np.random.Generator) -> ImagePair:
        if verbose:
            print(f"draw {r + 1} of {draws}, {time.perf_counter() - started:.0f} s", flush=True)
        ref, cur = noise[0].apply(pair.ref, rng), noise[1].apply(pair.cur, rng)
        drawn_sigma.append((noise_sigma(ref), noise_sigma(cur)))
        return replace(pair, ref=ref, cur=cur)

    def preprocess_draw(raw: ImagePair, p: int, rng: np.random.Generator):
        processed = preprocess(raw)
        images, _, origin = model_images(processed, window)
        return images, processed.transform, origin

    def predict_draw(processed, m: int, rng: np.random.Generator) -> np.ndarray:
        images, transform, origin = processed
        fields = single[m](*images, warmup=False, **fixed)
        fields = fields_to_source(fields, transform, window, origin)
        return np.stack([fields.u_px[0], fields.v_px[0]], axis=-1)

    text = (
        "raw: additive Gaussian detector noise with the measured strength and direction, "
        "independent in both images; preprocessing: recorded artefact removal and filters, not "
        f"varied ({pipeline.label()}); AI: models {', '.join(ensemble.names)}"
    )
    path = collect_nested(
        raw_draw,
        preprocess_draw,
        predict_draw,
        counts=(draws, 1, len(single)),
        output_file=output_file,
        seed=seed,
        scenario_description=text,
    )
    info = {
        "scenario": text,
        "seed": seed,
        "crop_row_col_rows_cols": list(window),
        "noise": {"ref": record[0], "cur": record[1]},
        "kept_from_the_images_without_added_noise": {
            **fixed,
            "scales": {m.name: m.scale for m in first.members},
        },
        "shift_of_the_mean_px": _shift_of_the_mean(path, first),
        "immerkaer_of_drawn_images_gl": dict(
            zip(("ref", "cur"), np.mean(drawn_sigma, axis=0).tolist(), strict=True)
        ),
        "device": str(ensemble.device),
        "runtime_s": round(time.perf_counter() - started, 1),
    }
    return path, source_mask(nominal, window), info


def propagate_run(
    run: str | Path,
    draws: int,
    output_dir: str | Path,
    *,
    members: Sequence[str] | None = None,
    device: str | None = None,
    crop: Crop | None = None,
    mask: np.ndarray | None = None,
    cfg: FieldUQConfig | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> FieldUQ:
    """Uncertainty from image noise and models for a saved run.

    Parameters
    ----------
    run : str or Path
        Folder of ``run_rfic.py`` or ``prep_agent.py``.
    draws : int
        Noise draws; each one runs every model once.
    output_dir : str or Path
        Receives ``joint_samples.npy`` with all fields (8 bytes per pixel, draw and model).
    members, crop : optional
        Models and window; default as recorded, otherwise all default models and the full image.
    device : str, optional
        As in :class:`rficlib.ensemble.Ensemble`.
    mask : np.ndarray, optional
        Further restriction of the usable pixels (bool), full image or the size of the window.
    cfg : FieldUQConfig, optional
        Settings of the propagation.
    seed, verbose
        See :func:`sample_workflow`.
    """
    workflow = load_workflow(run)
    ensemble = Ensemble(members or workflow.members, device=device, verbose=verbose)
    path, roi, info = sample_workflow(
        workflow,
        ensemble,
        draws,
        Path(output_dir) / "joint_samples.npy",
        crop=crop or workflow.crop,
        seed=seed,
        verbose=verbose,
    )
    info["run"] = str(Path(run).resolve())
    if mask is not None:
        r0, c0, h, w = info["crop_row_col_rows_cols"]
        mask = mask[r0 : r0 + h, c0 : c0 + w] if mask.shape == workflow.pair.shape else mask
        if mask.shape != (h, w):
            raise ValueError(f"the mask must have the size of the image or of the window {h, w}.")
        roi = mask if roi is None else roi & mask
    samples = np.load(path, mmap_mode="r")
    return propagate(samples, roi, cfg, members=ensemble.names, info=info)
