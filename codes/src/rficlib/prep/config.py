"""Configuration of the preprocessing agent (dataclasses, YAML/JSON round trip).

All settings have conservative defaults; a YAML file only needs the values that differ, e.g.::

    estimator: {name: subset_dic, params: {subset_px: 31, search_px: 6}}
    calibration: {n_calibration: 4, n_validation: 4, crop_px: 256}
    search: {operators: [gaussian, nl_means, rescale], max_steps: 2}
    budget: {max_evaluations: 40}
    seed: 0

See ``codes/configs/prep_*.yaml`` for complete examples.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from rficlib.prep.artefacts import ArtefactConfig
from rficlib.prep.data import jsonable
from rficlib.prep.estimators import DisplacementEstimator, make_estimator
from rficlib.prep.optimize import Budget, DecisionConfig, ObjectiveConfig
from rficlib.prep.raw_uq import RawUQConfig
from rficlib.prep.uq import UQConfig


@dataclass
class EstimatorConfig:
    """Displacement backend used downstream (preprocessing is optimised *for* it).

    Attributes
    ----------
    name : str
        Key of :data:`rficlib.prep.estimators.BACKENDS` (``subset_dic``, ``tvl1``, ``ilk``,
        ``dictr``, ``global``).
    params : dict
        Keyword parameters of the backend.
    """

    name: str = "subset_dic"
    params: dict[str, Any] = field(default_factory=lambda: {"subset_px": 31, "search_px": 6})

    def build(self) -> DisplacementEstimator:
        """Instantiate the backend."""
        return make_estimator(self.name, **self.params)


@dataclass
class CalibrationConfig:
    """Synthetic calibration suite built from the pair under study.

    Attributes
    ----------
    n_calibration, n_validation, n_test : int
        Cases per split. Calibration cases drive the search, validation cases the accept
        decision; test cases (optional) are scored once at the end and touched by nothing else.
    crop_px : int
        Side of a case (px); reduced automatically for small images.
    pattern : str
        ``"real"`` (crops of the reference image), ``"dots"`` (analytic dot pattern with the
        measured speckle size) or ``"auto"`` (real if enough disjoint crops exist).
    presmooth_sigma_px : float
        Pre-smoothing of real crops (suppresses their own frozen noise and interpolation error).
    sine_amplitude_px : float
        Amplitude of the sinusoidal detail component (detail-preservation check).
    sine_wavelength_px : tuple of float
        Range of its wavelength (px).
    subpixel_jitter : bool
        Randomise the sub-pixel part of the measured translation per case.
    emulate_scan_jitter : bool
        Add the measured row-band jitter as image motion. Off by default: the measurement is
        contaminated by real non-affine deformation, and per-row motion is unresolvable by any
        windowed estimator, so it adds the same irreducible error to every pipeline.
    discontinuity_margin_px : float or None
        Distance from a crack excluded from RMSE scoring (default: half the estimator window
        + 2 px; the crack-jump metric scores the discontinuity separately).
    grid_step_px : int
        Measurement grid spacing (px).
    margin_px : int or None
        Grid distance from the border (default: from the estimator window).
    strain_window_points : int
        Virtual strain gauge (grid points).
    supersample : int or None
        Rendering supersampling (default: 1 for real crops, which are pixel-integrated already;
        2 for dots).
    base_seed : int
        Root seed of all random choices of the suite.
    """

    n_calibration: int = 4
    n_validation: int = 4
    n_test: int = 0
    crop_px: int = 256
    pattern: str = "auto"
    presmooth_sigma_px: float = 0.7
    sine_amplitude_px: float = 0.3
    sine_wavelength_px: tuple[float, float] = (150.0, 300.0)
    subpixel_jitter: bool = True
    emulate_scan_jitter: bool = False
    discontinuity_margin_px: float | None = None
    grid_step_px: int = 16
    margin_px: int | None = None
    strain_window_points: int = 5
    supersample: int | None = None
    base_seed: int = 0


@dataclass
class SearchConfig:
    """Candidate operators and search structure.

    Attributes
    ----------
    operators : list of str or None
        Operators to consider; ``None`` lets the diagnosis choose (recommended).
    exclude : list of str
        Operators never to use.
    max_steps : int
        Maximum pipeline length (excluding rule-based prefix steps).
    top_k : int
        Screening survivors combined in stage 3.
    min_screen_gain : float
        Relative gain an operator needs in screening.
    use_optuna : bool
        Optuna TPE refinement (else deterministic coordinate search).
    screening : dict
        Operator -> list of parameter dicts, replacing the diagnosis-derived grid.
    """

    operators: list[str] | None = None
    exclude: list[str] = field(default_factory=list)
    max_steps: int = 2
    top_k: int = 3
    min_screen_gain: float = 0.01
    use_optuna: bool = True
    screening: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class AgentConfig:
    """Complete agent configuration.

    Attributes
    ----------
    estimator, calibration, search, objective, budget, decision
        Sub-configurations.
    artefacts : ArtefactConfig
        Check for periodic seams before everything else; they are removed only if the check
        confirms that it is needed (:mod:`rficlib.prep.artefacts`).
    raw_uq : RawUQConfig
        Quality and observability of the raw images (:mod:`rficlib.prep.raw_uq`). A stage of its
        own before the agent, run by ``run_rfic.py`` and ``prep_agent.py``; the agent itself
        ignores it.
    uq : UQConfig
        Uncertainty analysis of the result (:mod:`rficlib.prep.uq`); it does not influence the
        result.
    seed : int
        Seed of the optimiser (the suite uses ``calibration.base_seed``).
    force_pipeline : list or None
        Manual override: skip the search and evaluate/apply this pipeline (list of steps as in
        :meth:`Pipeline.from_dict`). The held-out validation is still run and reported.
    allow_registration : bool
        Add integer translation registration (transform recorded and composed back) when the
        global shift exceeds the estimator's capture range.
    mask_artifacts : bool
        Exclude saturated/clipped regions from the ROI when the diagnosis finds them.
    compute_proxies : bool
        Compute ground-truth-free indicators on the real pair for the baseline and the result.
    proxy_grid_step_px : int
        Grid spacing for the proxies on the real pair.
    proxy_max_side_px : int
        Proxies are computed on a central crop of at most this side (runtime).
    sequence_tolerances : dict
        Relative fingerprint changes that trigger recalibration in a sequence.
    recalibrate : bool
        Recalibrate when the fingerprint changes (else only warn).
    """

    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    budget: Budget = field(default_factory=Budget)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    artefacts: ArtefactConfig = field(default_factory=ArtefactConfig)
    raw_uq: RawUQConfig = field(default_factory=RawUQConfig)
    uq: UQConfig = field(default_factory=UQConfig)
    seed: int = 0
    force_pipeline: list[Any] | None = None
    allow_registration: bool = True
    mask_artifacts: bool = True
    compute_proxies: bool = True
    proxy_grid_step_px: int = 32
    proxy_max_side_px: int = 1024
    sequence_tolerances: dict[str, float] = field(default_factory=dict)
    recalibrate: bool = True

    # ---- serialisation ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict."""
        return jsonable(asdict(self))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AgentConfig:
        """Build from a (partial) nested dict; unknown keys raise ``ValueError``."""
        sub = {
            "estimator": EstimatorConfig,
            "calibration": CalibrationConfig,
            "search": SearchConfig,
            "objective": ObjectiveConfig,
            "budget": Budget,
            "decision": DecisionConfig,
            "artefacts": ArtefactConfig,
            "raw_uq": RawUQConfig,
            "uq": UQConfig,
        }
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(
                f"unknown configuration keys {sorted(unknown)}; known {sorted(known)}."
            )
        kwargs: dict[str, Any] = {}
        for k, v in d.items():
            if k in sub:
                kwargs[k] = _sub(sub[k], v or {}, k)
            else:
                kwargs[k] = v
        return cls(**kwargs)

    def save(self, path: str | Path) -> None:
        """Write YAML (``.yaml``/``.yml``) or JSON."""
        path = Path(path)
        if path.suffix.lower() in {".yaml", ".yml"}:
            import yaml

            path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        else:
            path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> AgentConfig:
        """Read a file written by :meth:`save` (or a hand-written partial file)."""
        path = Path(path)
        text = path.read_text()
        if path.suffix.lower() in {".yaml", ".yml"}:
            import yaml

            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        return cls.from_dict(data)


def _sub(cls: type, values: dict[str, Any], section: str) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown keys in '{section}': {sorted(unknown)}; known {sorted(known)}.")
    vals = dict(values)
    if cls is CalibrationConfig and "sine_wavelength_px" in vals:
        vals["sine_wavelength_px"] = tuple(vals["sine_wavelength_px"])
    return cls(**vals)
