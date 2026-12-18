"""RFIC preprocessing agent (work package P): DIC-aware, adaptive image preprocessing.

High-level API (the modules below hold the implementation)::

    from rficlib import prep

    pair = prep.load_pair("ref.tif", "cur.tif", exclude_rows_from="auto")  # validated pair
    raw = prep.assess_raw(pair)                       # raw images: quality and observability
    print(prep.screen_artefacts(pair).explain())      # periodic seams? (changes nothing)
    report = prep.analyze(pair)                       # quality characterisation (Module B)
    result = prep.optimize(pair)                      # agent: diagnose, calibrate, search, decide
    print(result.explain())                           # human-readable decision report
    processed = prep.apply(pair, result.calibrated)   # processed pair + coordinate transform
    field = prep.evaluate(processed)                  # displacement in ORIGINAL coordinates
    prep.export(result, "runs/example")               # JSON, Markdown, pipeline, images

``optimize`` removes artefacts (periodic seams) first if, and only if, the pair needs it.
"Original" coordinates are then those of the corrected images; :func:`to_raw_points` leads back
to the raw ones. Without the agent, call ``pair = prep.remove_artefacts(pair)`` before ``apply``.

Modules: :mod:`.data` (loading, Module A), :mod:`.quality` (B), :mod:`.ops` (C),
:mod:`.agent` (D), :mod:`.optimize` (E), :mod:`.estimators` and :mod:`.evaluation` (F),
:mod:`.synthetic` (G), :mod:`.report` (I), :mod:`.transforms`, :mod:`.pipeline`,
:mod:`.config`, :mod:`.provenance`, :mod:`.artefacts`, :mod:`.raw_uq` and
:mod:`.raw_uq_report` (raw images, before the agent), :mod:`.uq` and :mod:`.uq_report`
(uncertainty of the preprocessing; part of every agent run unless switched off).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rficlib.prep.agent import AgentResult, CalibratedPipeline, PreprocessingAgent, diagnose
from rficlib.prep.artefacts import (
    ArtefactConfig,
    ArtefactScreening,
    remove_artefacts,
    screen_artefacts,
    to_raw_points,
)
from rficlib.prep.config import AgentConfig
from rficlib.prep.data import ImagePair, ImageSequence, load_sequence, pair_from_arrays
from rficlib.prep.data import load_pair as _load_pair
from rficlib.prep.estimators import DisplacementEstimator, make_estimator
from rficlib.prep.evaluation import EvaluationGrid, MeasuredField, measure
from rficlib.prep.ops import OpSpec, available_operators, describe_operators
from rficlib.prep.pipeline import Pipeline, ProcessedPair
from rficlib.prep.quality import QualityReport, characterize_pair
from rficlib.prep.raw_uq import RawUQ, RawUQConfig
from rficlib.prep.raw_uq import assess as assess_raw
from rficlib.prep.uq import PreprocessingUQ, UQConfig, quantify

__all__ = [
    "AgentConfig",
    "AgentResult",
    "ArtefactConfig",
    "ArtefactScreening",
    "CalibratedPipeline",
    "DisplacementEstimator",
    "EvaluationGrid",
    "ImagePair",
    "ImageSequence",
    "MeasuredField",
    "OpSpec",
    "Pipeline",
    "PreprocessingUQ",
    "PreprocessingAgent",
    "ProcessedPair",
    "QualityReport",
    "RawUQ",
    "RawUQConfig",
    "UQConfig",
    "analyze",
    "apply",
    "assess_raw",
    "available_operators",
    "describe_operators",
    "diagnose",
    "evaluate",
    "export",
    "load_pair",
    "load_sequence",
    "make_estimator",
    "optimize",
    "pair_from_arrays",
    "quantify",
    "remove_artefacts",
    "screen_artefacts",
    "to_raw_points",
]


def load_pair(
    ref: Any, cur: Any, *, exclude_rows_from: int | str | None = None, **kwargs: Any
) -> ImagePair:
    """Load and validate an image pair (see :func:`rficlib.prep.data.load_pair`).

    ``exclude_rows_from="auto"`` removes a burned-in data bar at the bottom of SEM images
    (detected with :func:`rficlib.io.find_bottom_band` on both images; the smaller row index is
    used). Nothing is removed if no bar is found.
    """
    if exclude_rows_from == "auto":
        exclude_rows_from = _auto_bottom_band(ref, cur)
    return _load_pair(ref, cur, exclude_rows_from=exclude_rows_from, **kwargs)


def _auto_bottom_band(ref: Any, cur: Any) -> int | None:
    import numpy as np

    from rficlib.io import find_bottom_band
    from rficlib.prep.data import read_image

    rows = []
    for src in (ref, cur):
        arr = src if isinstance(src, np.ndarray) else read_image(src)[0]
        if arr.ndim != 2:
            return None
        r = find_bottom_band(arr)
        if r is not None:
            rows.append(int(r))
    return min(rows) if rows else None


def analyze(pair: ImagePair, **kwargs: Any) -> QualityReport:
    """Quality characterisation of a pair (see :func:`rficlib.prep.quality.characterize_pair`)."""
    return characterize_pair(pair, **kwargs)


def optimize(
    pair: ImagePair,
    config: AgentConfig | str | Path | None = None,
    estimator: DisplacementEstimator | None = None,
) -> AgentResult:
    """Run the preprocessing agent on a pair (config object or YAML/JSON path)."""
    if isinstance(config, (str, Path)):
        config = AgentConfig.load(config)
    return PreprocessingAgent(config, estimator).run(pair)


def apply(
    pair: ImagePair, pipeline: Pipeline | CalibratedPipeline | AgentResult | list | str | Path
) -> ProcessedPair:
    """Apply a pipeline to a pair; the originals are not modified.

    ``pipeline`` may be a :class:`Pipeline`, a :class:`CalibratedPipeline` (frozen parameters),
    an :class:`AgentResult` (its calibrated pipeline), a list of steps, or a path to a saved
    pipeline (``.yaml``/``.json``) or calibrated pipeline (``calibrated.json``).
    """
    if isinstance(pipeline, AgentResult):
        return pipeline.calibrated.apply(pair)
    if isinstance(pipeline, CalibratedPipeline):
        return pipeline.apply(pair)
    if isinstance(pipeline, (str, Path)):
        path = Path(pipeline)
        if path.suffix.lower() == ".json":
            import json

            data = json.loads(path.read_text())
            if "frozen" in data:
                return CalibratedPipeline.from_dict(data).apply(pair)
            return Pipeline.from_dict(data).apply(pair)
        return Pipeline.load(path).apply(pair)
    if isinstance(pipeline, list):
        pipeline = Pipeline(pipeline)
    return pipeline.apply(pair)


def evaluate(
    processed: ProcessedPair,
    estimator: str | DisplacementEstimator = "subset_dic",
    grid_step_px: int = 16,
    margin_px: int | None = None,
    **estimator_params: Any,
) -> MeasuredField:
    """Measure the displacement field of a processed pair, returned in *original* coordinates.

    Registration and rescaling transforms recorded by the pipeline are composed back, so the
    field refers to the original reference image (global translation and strain included). If
    artefacts were removed, that is the corrected reference (:mod:`rficlib.prep.artefacts`).
    """
    est = make_estimator(estimator, **estimator_params) if isinstance(estimator, str) else estimator
    if margin_px is None:
        margin_px = est.margin_px() if hasattr(est, "margin_px") else 16
    grid = EvaluationGrid.regular(processed.source.shape, grid_step_px, margin_px)
    return measure(processed, est, grid)


def export(result: AgentResult, directory: str | Path, images: bool = True) -> Path:
    """Write an agent result to a new directory (never next to the original images)."""
    return result.save(directory, images=images)
