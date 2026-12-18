"""Module D: the adaptive, DIC-aware preprocessing agent (rule-based, deterministic, no LLM).

Workflow of :meth:`PreprocessingAgent.run` for one image pair:

0. **Artefacts**: :mod:`rficlib.prep.artefacts` checks the pair for periodic seams and removes them
   only if the check confirms that this is needed. All later steps use the result.
1. **Inspect**: :func:`rficlib.prep.quality.characterize_pair` (noise, contrast, speckle,
   spectrum, illumination, motion, scan artefacts).
2. **Diagnose**: :func:`diagnose` turns measured values into :class:`Finding` objects with
   explicit thresholds (:data:`RULES`). Findings name candidate operators, exclusions and
   rule-based steps (integer registration when the shift exceeds the estimator's capture
   range; ROI masking of saturated regions). Identity is always a candidate.
3. **Calibration suite**: :func:`build_calibration_suite` creates synthetic pairs with exact
   ground truth *from the pair under study*: crops of the real reference image (or a dot pattern
   of the measured speckle size), the measured global affine motion plus a known sinusoidal
   detail component, and degradations matched to the measured noise, blur and intensity
   changes. Calibration, validation and (optional) test cases use disjoint crops and seeds.
4. **Optimise**: :class:`rficlib.prep.optimize.StagedOptimizer` on the calibration cases for
   the configured estimator (identity baseline first).
5. **Validate and decide** on held-out cases (:func:`validate_on_holdout`, :func:`decide`):
   a pipeline is accepted only for a consistent, sufficiently large improvement; otherwise the
   result is "no preprocessing" (a valid outcome).
6. **Apply** to the real pair (originals untouched; transforms recorded) and, optionally,
   compute ground-truth-free *proxies* on the real pair for baseline and result.
7. **Report**: :class:`AgentResult` (machine-readable dict, Markdown explanation).

For sequences, :meth:`PreprocessingAgent.process_sequence` checks for artefacts and calibrates
once and reuses the frozen pipeline; it recalibrates only when the acquisition fingerprint of a
frame changes beyond tolerance.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from rficlib.prep.artefacts import (
    ArtefactScreening,
    is_corrected,
    remove_artefacts,
    screen_artefacts,
)
from rficlib.prep.config import AgentConfig, CalibrationConfig, SearchConfig
from rficlib.prep.data import ImagePair, ImageSequence, jsonable
from rficlib.prep.estimators import DisplacementEstimator, SubsetDIC
from rficlib.prep.evaluation import (
    EvaluationGrid,
    MeasuredField,
    accumulate_increment,
    forward_backward_error,
    measure,
    proxy_metrics,
)
from rficlib.prep.ops import OpSpec, get_operator
from rficlib.prep.optimize import (
    OptimizationResult,
    PipelineEvaluator,
    SearchSpace,
    StagedOptimizer,
    decide,
    validate_on_holdout,
)
from rficlib.prep.pipeline import REGISTRATION_OPS, Pipeline, ProcessedPair
from rficlib.prep.provenance import GENERATOR_VERSION, Timings, software_versions, utc_timestamp
from rficlib.prep.quality import (
    QualityReport,
    characterize_pair,
    contrast_metrics,
    fingerprint,
    fingerprint_change,
    noise_anisotropy,
    noise_sigma,
)
from rficlib.prep.synthetic import (
    Affine,
    Composite,
    Crack,
    Degradation,
    GroundTruth,
    RealPattern,
    Sine,
    SyntheticCase,
    Translation,
    derive_seed,
    dot_pattern_for,
    make_case,
    render_pair,
)
from rficlib.prep.uq import PreprocessingUQ, quantify

log = logging.getLogger(__name__)

#: Decision thresholds of the diagnosis (all in one place, reported with every finding).
RULES: dict[str, float] = {
    "cnr_action": 12.0,  # local contrast-to-noise ratio (median local std / noise sigma)
    "predicted_error_px": 0.01,  # predicted random error (31 px subset) above which noise matters
    "noise_anisotropy": 1.15,  # |log| of the 1 px second-difference ratio y/x above log(1.15)
    "noise_anisotropy_hf": 0.5,  # ... and its excess at 2 px below this share of the 1 px excess
    "impulse_fraction": 1e-4,  # fraction of impulse pixels (> 5 sigma beyond all 8 neighbours)
    "impulse_shoulder_ratio": 0.25,  # neighbours of an impulse are not raised (unlike a dot)
    "blur_mismatch_px": 0.4,  # |relative Gaussian blur| between the images
    "intensity_change": 0.05,  # |mean ratio - 1| or |std ratio - 1| between the images
    "illumination_change_rel_std": 0.03,  # spatial variation of the background ratio
    "illumination_rel_std": 0.05,  # background variation within the reference
    "low_contrast_rms": 0.08,  # RMS contrast (std / mean)
    "saturation_fraction": 1e-3,  # pixels at the nominal min/max
    "small_speckle_px": 2.5,  # aliasing risk below
    "large_speckle_px": 4.5,  # rescaling screened above (keeps >= min_dot_px_after_rescale)
    "min_dot_px_after_rescale": 3.0,
    "capture_fraction": 0.7,  # registration when |shift| > fraction * capture range
    "nonaffine_rejected_fraction": 0.1,  # blocks rejected by the robust affine fit
    "nonaffine_residual_px": 0.5,  # RMS residual of kept blocks
    "scan_jitter_px": 0.3,  # residual row-band shift std
    "textureless_rel": 2.0,  # local-std p10 below this multiple of the noise
    "textureless_max_excluded": 0.25,  # mask only if it leaves >= 75 % of the reference grid
    "real_valid_fraction": 0.5,  # warn when the estimator is valid at fewer real-pair points
}

#: Estimators whose matching criterion is invariant to offset and gain changes per subset.
INTENSITY_INVARIANT = frozenset({"subset_dic", "global"})

#: Screening order of the candidates: findings by severity, then corrections of differences
#: between the images, then noise, then texture changes (only relevant when the evaluation budget
#: is smaller than the number of candidates; every candidate is screened at least once otherwise).
SEVERITY_RANK = {"action": 0, "warning": 1, "info": 2}
CANDIDATE_PRIORITY = {
    "intensity_change": 0,
    "blur_mismatch": 0,
    "illumination": 1,
    "noise": 2,
    "impulse_noise": 2,
    "noise_correlated": 3,
    "large_speckle": 4,
    "low_contrast": 5,
}


# --------------------------------------------------------------------------------------------
# Diagnosis
# --------------------------------------------------------------------------------------------


@dataclass
class Finding:
    """One diagnostic statement with its evidence and consequences.

    Attributes
    ----------
    code : str
        Machine-readable identifier, e.g. ``"noise"``.
    severity : str
        ``"info"``, ``"warning"`` or ``"action"`` (changes the candidates or adds a step).
    message : str
        Plain-language explanation including values and thresholds.
    evidence : dict
        Measured/estimated values that triggered the finding.
    candidates : list of str
        Operators this finding adds to the search.
    exclude : list of str
        Operators this finding removes from the search.
    """

    code: str
    severity: str
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)
    candidates: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return jsonable(self.__dict__)


@dataclass
class Diagnosis:
    """Outcome of :func:`diagnose`.

    Attributes
    ----------
    findings : list of Finding
        All findings (including informational ones).
    candidates : list of str
        Operators to screen (identity is the implicit baseline).
    excluded : list of str
        Operators removed by findings or configuration.
    prefix : list of OpSpec
        Rule-based steps used for synthetic search *and* the real pair (registration).
    roi_steps : list of OpSpec
        Rule-based steps applied to the real pair only (ROI masking).
    screening : dict
        Operator -> parameter grid for screening.
    refine : dict
        Operator -> parameter -> (low, high, log) for refinement.
    hints : dict
        Settings for the calibration suite (blur, intensity change, jitter, cracks).
    """

    findings: list[Finding]
    candidates: list[str]
    excluded: list[str]
    prefix: list[OpSpec]
    roi_steps: list[OpSpec]
    screening: dict[str, list[dict[str, Any]]]
    refine: dict[str, dict[str, tuple[float, float, bool]]]
    hints: dict[str, Any]

    def search_space(self, search: SearchConfig) -> SearchSpace:
        """Search space for the optimiser."""
        return SearchSpace(
            screening={k: self.screening[k] for k in self.candidates if k in self.screening},
            refine={k: v for k, v in self.refine.items() if k in self.candidates},
            max_steps=search.max_steps,
            top_k=search.top_k,
            prefix=list(self.prefix),
            min_screen_gain=search.min_screen_gain,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return jsonable(
            {
                "findings": [f.to_dict() for f in self.findings],
                "candidates": self.candidates,
                "excluded": self.excluded,
                "prefix": [s.to_dict() for s in self.prefix],
                "roi_steps": [s.to_dict() for s in self.roi_steps],
                "screening": self.screening,
                "refine": {k: {p: list(r) for p, r in v.items()} for k, v in self.refine.items()},
                "hints": self.hints,
                "rules": RULES,
            }
        )


def impulse_fraction(
    img: np.ndarray,
    sigma_noise: float,
    k: float = 5.0,
    shoulder_ratio: float = RULES["impulse_shoulder_ratio"],
    max_side_px: int = 1024,
) -> float:
    """Fraction of impulse pixels (hot/dead pixels, salt-and-pepper noise).

    A pixel counts if it is brighter than all 8 neighbours, or darker than all of them, by more
    than ``k`` noise sigmas *and* its neighbours are not raised (lowered) relative to the next ring
    (5 x 5 minus 3 x 3) by more than ``shoulder_ratio`` times its own jump. The second test keeps
    the centres of small, sharp speckle dots, whose neighbours form a shoulder, from counting.
    The noise sigma used is the larger of ``sigma_noise`` and a robust sigma of the difference
    to the neighbour mean, because the Immerkaer estimate misses part of correlated noise.
    """
    f = np.asarray(img, dtype=np.float32)
    h, w = f.shape
    r0, c0 = max(0, (h - max_side_px) // 2), max(0, (w - max_side_px) // 2)
    f = f[r0 : r0 + max_side_px, c0 : c0 + max_side_px]
    if sigma_noise <= 0:
        return 0.0
    ring = np.ones((3, 3), bool)
    ring[1, 1] = False
    s3 = ndi.uniform_filter(f, 3, mode="reflect") * 9.0
    s5 = ndi.uniform_filter(f, 5, mode="reflect") * 25.0
    n_mean = (s3 - f) / 8.0  # mean of the 8 neighbours
    shoulder = np.abs(n_mean - (s5 - s3) / 16.0)  # neighbours relative to the outer ring
    resid = (f - n_mean)[1:-1, 1:-1]
    mad = float(np.median(np.abs(resid - np.median(resid))))
    sigma = max(float(sigma_noise), 1.4826 * mad / math.sqrt(9.0 / 8.0))
    hi = (f - ndi.maximum_filter(f, footprint=ring, mode="reflect") > k * sigma) & (
        shoulder < shoulder_ratio * (f - n_mean)
    )
    lo = (ndi.minimum_filter(f, footprint=ring, mode="reflect") - f > k * sigma) & (
        shoulder < shoulder_ratio * (n_mean - f)
    )
    return float(np.mean(hi | lo))


def _unique(seq: list[str]) -> list[str]:
    out: list[str] = []
    for s in seq:
        if s not in out:
            out.append(s)
    return out


def diagnose(
    pair: ImagePair,
    report: QualityReport,
    estimator: DisplacementEstimator,
    config: AgentConfig | None = None,
) -> Diagnosis:
    """Rule-based diagnosis of a characterised pair for a given estimator.

    Parameters
    ----------
    pair : ImagePair
        The pair (used for an impulse-noise test).
    report : QualityReport
        Output of :func:`characterize_pair`.
    estimator : DisplacementEstimator
        Downstream backend (its capture range and intensity invariance matter).
    config : AgentConfig, optional
        Overrides (allowed/excluded operators, registration, masking).

    Returns
    -------
    Diagnosis
        Findings, candidates and rule-based steps.
    """
    cfg = config or AgentConfig()
    R = RULES
    ref, pr = report.ref, report.pair
    F: list[Finding] = []
    sigma = float(ref["noise"]["sigma"])
    local_std = float(ref["contrast"]["local_std_median"])
    cnr = local_std / sigma if sigma > 0 else math.inf  # local contrast-to-noise ratio
    pred = float(ref["texture"]["predicted_error_median_px"])
    speckle = float(ref["speckle"]["size_px"])
    invariant = estimator.name in INTENSITY_INVARIANT
    hints: dict[str, Any] = {
        "crack_cases": False,
        "jitter_sigma_px": 0.0,
        "blur_ref_px": 0.0,
        "blur_cur_px": 0.0,
        "gain_cur": 1.0,
        "offset_cur": 0.0,
        "illumination_gradient_cur": (0.0, 0.0),
    }
    prefix: list[OpSpec] = []
    roi_steps: list[OpSpec] = []
    noisy = cnr < R["cnr_action"] or pred > R["predicted_error_px"]

    # 1 noise
    ev = {
        "noise_sigma_gl": sigma,
        "local_std_median_gl": local_std,
        "local_cnr": cnr,
        "predicted_error_px": pred,
        "thresholds": {"cnr": R["cnr_action"], "predicted_error_px": R["predicted_error_px"]},
    }
    if noisy:
        F.append(
            Finding(
                "noise",
                "action",
                f"Noise is significant: local contrast-to-noise ratio {cnr:.1f} (median local std "
                f"{local_std:.1f} GL / noise "
                f"sigma {sigma:.2f} GL, threshold {R['cnr_action']:.0f}); predicted random error "
                f"{pred:.3f} px for a 31 px "
                f"subset (threshold {R['predicted_error_px']} px). Noise-reduction operators are "
                "screened.",
                ev,
                ["gaussian", "nl_means", "wavelet", "bilateral", "tv"],
            )
        )
    else:
        F.append(
            Finding(
                "noise",
                "info",
                f"Noise is low (local contrast-to-noise ratio {cnr:.1f}, predicted random error "
                f"{pred:.3f} px); only mild "
                "Gaussian smoothing is screened (it can reduce interpolation bias).",
                ev,
                ["gaussian"],
            )
        )
    # 2 directionally correlated noise (e.g. SEM fast-scan direction)
    an1 = float(ref["noise"].get("anisotropy", 1.0))
    an2 = float(ref["noise"].get("anisotropy_step2", 1.0))
    ex1 = abs(math.log(an1))
    if ex1 > math.log(R["noise_anisotropy"]):
        evn = {
            "anisotropy_1px": an1,
            "anisotropy_2px": an2,
            "binning_correlation_index": float(ref["noise"]["correlation_index"]),
            "thresholds": {
                "anisotropy": R["noise_anisotropy"],
                "hf_share": R["noise_anisotropy_hf"],
            },
        }
        axis = "x" if an1 > 1 else "y"
        along = "within rows (x)" if axis == "x" else "along columns (y)"
        correlated = noise_direction(an1, an2)
        if correlated:
            hints |= correlated
            F.append(
                Finding(
                    "noise_correlated",
                    "warning",
                    f"The image is smoother {along} than across at the pixel scale: mean |second "
                    f"difference| ratio y/x = {an1:.2f} at 1 px but {an2:.2f} at 2 px, so the "
                    "effect is high-frequency. This is the signature of noise correlated "
                    f"{along} (in an SEM, e.g. the detector bandwidth along the fast-scan "
                    "direction); the same bandwidth may also smooth the signal slightly. The "
                    "calibration suite emulates noise with the same anisotropy. Non-local means "
                    "and wavelet shrinkage assume white noise; a low-pass filter is screened.",
                    evn,
                    ["lowpass"] if noisy else [],
                )
            )
        else:
            F.append(
                Finding(
                    "texture_anisotropy",
                    "info",
                    f"Second differences differ between y and x (ratio {an1:.2f} at 1 px, "
                    f"{an2:.2f} at 2 px): the speckle texture itself is directional at several "
                    "scales. The real crops of the calibration suite carry it.",
                    evn,
                )
            )
    # 3 impulse noise
    imp = impulse_fraction(pair.ref, sigma)
    if imp > R["impulse_fraction"]:
        F.append(
            Finding(
                "impulse_noise",
                "action",
                f"{100 * imp:.3f} % of pixels are brighter or darker than all 8 neighbours by more "
                "than 5 noise sigmas "
                "(hot/dead pixels or impulse noise); the median filter is screened.",
                {"impulse_fraction": imp},
                ["median"],
            )
        )
    # 4 blur mismatch
    rb = float(pr["blur"]["relative_blur_sigma_px"])
    if abs(rb) >= R["blur_mismatch_px"]:
        which = "current" if rb > 0 else "reference"
        F.append(
            Finding(
                "blur_mismatch",
                "action",
                f"The {which} image is blurrier (relative Gaussian sigma {abs(rb):.2f} px >= "
                f"{R['blur_mismatch_px']} px); "
                "spectral blur matching is screened and the mismatch is emulated in the "
                "calibration suite.",
                {"relative_blur_sigma_px": rb},
                ["match_blur"],
            )
        )
        hints["blur_cur_px" if rb > 0 else "blur_ref_px"] = abs(rb)
    # 5 intensity change between the images
    ic = pr["intensity_change"]
    mr, sr = float(ic["mean_ratio"]), float(ic["std_ratio"])
    il = float(pr["illumination_change"]["rel_std_of_ratio"])
    if (
        abs(mr - 1) > R["intensity_change"]
        or abs(sr - 1) > R["intensity_change"]
        or il > R["illumination_change_rel_std"]
    ):
        msg = (
            f"Intensity differs between the images (mean ratio {mr:.3f}, std ratio {sr:.3f}, "
            "spatial variation of "
            f"the background ratio {il:.3f}). "
        )
        evi = {"mean_ratio": mr, "std_ratio": sr, "illumination_change_rel_std": il}
        hints["gain_cur"] = sr
        hints["offset_cur"] = float(report.ref["intensity"]["mean"]) * (mr - 1)
        if il > R["illumination_change_rel_std"]:
            gx = (
                report.cur["illumination"]["gradient_x_per_1000px"]
                - ref["illumination"]["gradient_x_per_1000px"]
            )
            gy = (
                report.cur["illumination"]["gradient_y_per_1000px"]
                - ref["illumination"]["gradient_y_per_1000px"]
            )
            hints["illumination_gradient_cur_per_1000px"] = (float(gx), float(gy))
        if invariant:
            F.append(
                Finding(
                    "intensity_change",
                    "info",
                    msg
                    + (
                        f"The matching criterion of '{estimator.name}' (ZNSSD) is invariant to "
                        "offset and gain per subset, so "
                        "no intensity correction is screened; the change is emulated in the "
                        "calibration suite."
                    ),
                    evi,
                )
            )
        else:
            F.append(
                Finding(
                    "intensity_change",
                    "action",
                    msg
                    + (
                        f"'{estimator.name}' is not intensity invariant: normalisation, histogram "
                        "matching and background "
                        "correction are screened."
                    ),
                    evi,
                    ["normalize", "hist_match", "background"],
                )
            )
    # 6 illumination within the reference
    ill = float(ref["illumination"]["rel_std"])
    if ill > R["illumination_rel_std"]:
        F.append(
            Finding(
                "illumination",
                "info" if invariant else "action",
                f"Background varies by {100 * ill:.1f} % (std/mean, > "
                f"{100 * R['illumination_rel_std']:.0f} %)."
                + ("" if invariant else " Background correction is screened."),
                {"illumination_rel_std": ill},
                [] if invariant else ["background"],
            )
        )
    # 7 low contrast
    rms = float(ref["contrast"]["rms_contrast"])
    if rms < R["low_contrast_rms"]:
        F.append(
            Finding(
                "low_contrast",
                "warning",
                f"Low RMS contrast {rms:.3f} (< {R['low_contrast_rms']}). CLAHE is screened; it "
                "changes the noise statistics "
                "locally and often hurts DIC (notebook 004), so it must win on the calibration "
                "suite to be used.",
                {"rms_contrast": rms},
                ["clahe"],
            )
        )
    # 8 saturation / clipping
    sat = max(
        report.ref["intensity"]["frac_at_nominal_min"],
        report.ref["intensity"]["frac_at_nominal_max"],
        report.cur["intensity"]["frac_at_nominal_min"],
        report.cur["intensity"]["frac_at_nominal_max"],
    )
    if sat > R["saturation_fraction"]:
        if cfg.mask_artifacts:
            roi_steps.append(OpSpec.create("mask_artifacts", saturation=True, dilate_px=2))
        F.append(
            Finding(
                "saturation",
                "action" if cfg.mask_artifacts else "warning",
                f"{100 * sat:.2f} % of pixels at the nominal minimum/maximum (> "
                f"{100 * R['saturation_fraction']:.1f} %): no "
                "texture there. "
                + (
                    "These regions (dilated by 2 px) are excluded from the ROI of the real pair; "
                    "the images "
                    "are not changed."
                    if cfg.mask_artifacts
                    else "Masking is disabled by configuration."
                ),
                {"saturated_fraction": sat},
            )
        )
    # 9 speckle size
    exclude: list[str] = []
    if np.isfinite(speckle) and speckle < R["small_speckle_px"]:
        exclude += ["unsharp", "rescale"]
        F.append(
            Finding(
                "small_speckle",
                "warning",
                f"Speckle size {speckle:.1f} px (< {R['small_speckle_px']} px): aliasing risk; "
                "sharpening and downsampling are "
                "excluded.",
                {"speckle_px": speckle},
                [],
                ["unsharp", "rescale"],
            )
        )
    elif np.isfinite(speckle) and speckle >= R["large_speckle_px"]:
        fmax = speckle / R["min_dot_px_after_rescale"]
        F.append(
            Finding(
                "large_speckle",
                "info",
                f"Speckle size {speckle:.1f} px: downsampling by up to {fmax:.2f} keeps speckles "
                ">= "
                f"{R['min_dot_px_after_rescale']:.0f} px and lowers the estimation cost; rescaling "
                "is screened (estimator "
                "windows are kept constant in original px).",
                {"speckle_px": speckle, "max_rescale": fmax},
                ["rescale"],
            )
        )
    # 10 global translation versus capture range
    dx, dy = float(pr["translation"]["dx_px"]), float(pr["translation"]["dy_px"])
    mag, cap = math.hypot(dx, dy), float(estimator.capture_range_px)
    # motion relative to the global shift: affine part at the image corners plus the residual
    aff = pr.get("affine", {})
    grad = max(abs(float(aff.get(k, 0.0) or 0.0)) for k in ("exx", "eyy", "exy"))
    rot = abs(float(aff.get("rotation_mrad", 0.0) or 0.0)) * 1e-3
    half_diag = 0.5 * math.hypot(*pair.shape)
    local = (grad + rot) * half_diag + float(aff.get("kept_residual_rms_px", 0.0) or 0.0)
    evt = {
        "dx_px": dx,
        "dy_px": dy,
        "magnitude_px": mag,
        "capture_range_px": cap,
        "estimator_handles_global_shift": bool(estimator.handles_global_shift),
        "local_motion_px": local,
    }
    if estimator.handles_global_shift:
        msg = (
            f"Global shift ({dx:+.1f}, {dy:+.1f}) px. '{estimator.name}' starts from its own "
            "global integer shift estimate, so only the motion relative to it (about "
            f"{local:.1f} px from the measured affine motion and residual) has to lie within its "
            f"capture range ({cap:.1f} px)"
        )
        if local > R["capture_fraction"] * cap:
            F.append(
                Finding(
                    "local_motion_range",
                    "warning",
                    msg + f": it may not. Increase the search range of '{estimator.name}'.",
                    evt,
                )
            )
        else:
            F.append(Finding("translation", "info", msg + "; no registration is needed.", evt))
    elif mag + local > R["capture_fraction"] * cap:
        if cfg.allow_registration:
            prefix.append(OpSpec.create("register_translation", subpixel=False))
            F.append(
                Finding(
                    "large_translation",
                    "action",
                    f"Global image shift ({dx:+.1f}, {dy:+.1f}) px exceeds "
                    f"{R['capture_fraction']:.0%} of the capture range "
                    f"({cap:.1f} px) of '{estimator.name}', which starts from zero. An integer "
                    "translation registration is prepended: exact (no interpolation), recorded, "
                    "and added back to every measured displacement, so the translation remains "
                    "in the result.",
                    evt,
                )
            )
        else:
            F.append(
                Finding(
                    "large_translation",
                    "warning",
                    f"Global shift {mag:.1f} px exceeds the capture range ({cap:.1f} px) and "
                    "registration is disabled; many points may fail.",
                    evt,
                )
            )
    else:
        F.append(
            Finding(
                "translation",
                "info",
                f"Global shift ({dx:+.1f}, {dy:+.1f}) px is within the capture range ({cap:.1f} "
                "px).",
                evt,
            )
        )
    # 11 non-affine motion
    aff = pr.get("affine", {})
    nb = max(float(aff.get("n_blocks", 0) or 0), 1.0)
    rej = float(aff.get("n_rejected", 0) or 0) / nb
    res = float(aff.get("kept_residual_rms_px", 0) or 0)
    if rej > R["nonaffine_rejected_fraction"] or res > R["nonaffine_residual_px"]:
        hints["crack_cases"] = True
        exclude.append("register_affine")
        F.append(
            Finding(
                "nonaffine_motion",
                "warning",
                f"{100 * rej:.0f} % of blocks deviate from a global affine motion (kept residual "
                f"RMS {res:.2f} px): local "
                "deformation, crack or failed matches. Affine pre-registration is excluded; half "
                "of the calibration cases "
                "contain a crack and the crack-jump constraint applies.",
                {"rejected_fraction": rej, "kept_residual_rms_px": res},
                [],
                ["register_affine"],
            )
        )
    # 12 scan jitter
    sj = float(pr.get("scan_jitter", {}).get("residual_std_px", float("nan")))
    if sj > R["scan_jitter_px"]:  # not measured (NaN) for images below 192 px
        emulate = cfg.calibration.emulate_scan_jitter
        if emulate:
            hints["jitter_sigma_px"] = sj
        cause = (
            "inconclusive, because non-affine motion was found as well"
            if hints["crack_cases"]
            else "possible SEM line jitter, or real non-affine deformation"
        )
        F.append(
            Finding(
                "scan_jitter",
                "warning",
                f"Row-band shifts scatter by {sj:.2f} px (> {R['scan_jitter_px']} px) after "
                f"removing a linear trend ({cause}). "
                "No operator in the library corrects line jitter. "
                + (
                    "It is emulated in the calibration suite."
                    if emulate
                    else "It is not emulated in the calibration suite "
                    "(calibration.emulate_scan_jitter = false)."
                ),
                {"residual_std_px": sj},
            )
        )
    # 13 textureless regions: masked only when they are separate regions. When most of the image
    # has a low contrast-to-noise ratio, the texture is there but noisy: masking would empty the
    # ROI, and denoising (screened for the noise finding) is the remedy.
    p10 = float(ref["contrast"]["local_std_p10"])
    if p10 < R["textureless_rel"] * sigma:
        spec = OpSpec.create("mask_artifacts", saturation=True, textureless_rel=1.5, dilate_px=4)
        probe = Pipeline([spec]).apply(pair)
        excluded = float(probe.records[0].resolved["excluded_fraction"])
        localized = excluded <= R["textureless_max_excluded"]
        mask_it = cfg.mask_artifacts and localized
        if mask_it:
            roi_steps.append(spec)
            tail = (
                f": such areas ({100 * excluded:.1f} % of the reference grid) are excluded "
                "from the ROI."
            )
        elif not localized:
            tail = (
                f". Masking them would exclude {100 * excluded:.0f} % of the reference grid "
                f"(> {100 * R['textureless_max_excluded']:.0f} %): the contrast is low relative "
                "to the noise across the image rather than in separate blank regions, so the ROI "
                "is kept; denoising is screened for the noise finding."
            )
        else:
            tail = "."
        F.append(
            Finding(
                "textureless",
                "action" if mask_it else "warning",
                f"At least 10 % of the image has local contrast below {R['textureless_rel']:.0f} "
                f"noise sigmas (p10 local std {p10:.1f} GL, noise {sigma:.2f} GL)" + tail,
                {
                    "local_std_p10_gl": p10,
                    "noise_sigma_gl": sigma,
                    "excluded_fraction_if_masked": excluded,
                    "masked": mask_it,
                },
            )
        )
    if len(roi_steps) > 1:  # one masking step with the union of the tests
        roi_steps = [roi_steps[-1]]

    # Candidates, exclusions and parameter grids
    if cfg.search.operators is not None:
        candidates = [c for c in cfg.search.operators if c != "identity"]
    else:
        ranked = sorted(
            range(len(F)),
            key=lambda i: (
                SEVERITY_RANK.get(F[i].severity, 3),
                CANDIDATE_PRIORITY.get(F[i].code, 9),
                i,
            ),
        )
        candidates = _unique([c for i in ranked for c in F[i].candidates])
    excluded = _unique(exclude + list(cfg.search.exclude))
    candidates = [
        c
        for c in candidates
        if c not in excluded and c not in REGISTRATION_OPS and c != "mask_artifacts"
    ]
    screening, refine = _grids(candidates, speckle, noisy)
    screening.update({k: v for k, v in cfg.search.screening.items() if k in candidates})
    for c in candidates:
        get_operator(c)  # raises for unknown names
    return Diagnosis(F, candidates, excluded, prefix, roi_steps, screening, refine, hints)


def _grids(candidates: list[str], speckle: float, noisy: bool):
    """Diagnosis-dependent screening grids and refinement ranges."""
    base = SearchSpace.default(candidates)
    screening, refine = dict(base.screening), dict(base.refine)
    sp = speckle if np.isfinite(speckle) else 4.0
    if "gaussian" in screening:
        sig_max = max(0.5, sp / 2.5)
        grid = [0.5, 0.8, 1.2, 1.8] if noisy else [0.5, 0.8]
        screening["gaussian"] = [{"sigma_px": s} for s in grid if s <= sig_max] or [
            {"sigma_px": 0.5}
        ]
        refine["gaussian"] = {"sigma_px": (0.2, float(min(4.0, max(0.6, sp / 2.0))), True)}
    if "rescale" in screening:
        fmax = sp / RULES["min_dot_px_after_rescale"]
        grid = [f for f in (1.4, 2.0, 2.5, 3.0) if f <= fmax]
        if grid:
            screening["rescale"] = [{"factor": f} for f in grid]
            refine["rescale"] = {"factor": (1.1, float(min(4.0, fmax)), False)}
        else:
            screening.pop("rescale")
            refine.pop("rescale", None)
    return screening, refine


# --------------------------------------------------------------------------------------------
# Calibration suite
# --------------------------------------------------------------------------------------------


@dataclass
class CalibrationSuite:
    """Synthetic cases resembling the pair under study (three disjoint splits).

    Attributes
    ----------
    calibration, validation, test : list of SyntheticCase
        Cases per split.
    info : dict
        Pattern source, crop positions, field model, degradations and notes.
    """

    calibration: list[SyntheticCase]
    validation: list[SyntheticCase]
    test: list[SyntheticCase]
    info: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable description (no pixel data)."""
        return jsonable(
            {
                "info": self.info,
                "cases": {
                    split: [
                        {
                            "case_id": c.case_id,
                            **{
                                k: c.meta[k]
                                for k in ("seed", "mask_fraction", "interp_rms_gl")
                                if k in c.meta
                            },
                            "truth": c.meta.get("truth"),
                        }
                        for c in cases
                    ]
                    for split, cases in (
                        ("calibration", self.calibration),
                        ("validation", self.validation),
                        ("test", self.test),
                    )
                },
            }
        )


def noise_direction(anisotropy: float, anisotropy_step2: float) -> dict[str, Any]:
    """Hints for :func:`noise_model_for` if the noise is correlated along one axis, else empty.

    Parameters
    ----------
    anisotropy, anisotropy_step2 : float
        :func:`rficlib.prep.quality.noise_anisotropy` at 1 and 2 px.
    """
    ex1, ex2 = abs(math.log(anisotropy)), abs(math.log(anisotropy_step2))
    if ex1 <= math.log(RULES["noise_anisotropy"]) or ex2 >= RULES["noise_anisotropy_hf"] * ex1:
        return {}
    return {"noise_corr_axis": "x" if anisotropy > 1 else "y", "noise_anisotropy": anisotropy}


def noise_model_for(
    clean: np.ndarray,
    sigma_target: float,
    hints: dict[str, Any],
    bit_depth: int = 0,
    seed: int = 0,
    grid_px: tuple[float, ...] = tuple(np.round(np.geomspace(0.25, 2.5, 21), 3)),
) -> dict[str, Any]:
    """Additive noise model of the calibration suite.

    The noise is scaled so that the Immerkaer estimate of ``clean + noise`` equals
    ``sigma_target`` (the estimate measured on the real image, rescaled to the case contrast):
    the part the clean render contributes itself (texture leakage, frozen residual noise of a
    pre-smoothed real crop) is subtracted in quadrature. White noise is used unless the
    diagnosis found directionally correlated noise (``hints["noise_corr_axis"]``); then the 1-D
    Gaussian correlation length along that axis is chosen from ``grid_px`` so that
    ``clean + noise`` reproduces the measured second-difference anisotropy. The Immerkaer
    operator sees only part of correlated noise (``immerkaer_bias`` < 1), which the scaling
    accounts for.

    Returns
    -------
    dict
        ``kind``, ``corr_xy_px`` (for :class:`Degradation`), ``sigma_scale`` (noise sigma of a
        case = target sigma x scale), ``immerkaer_bias``, ``clean_sigma_gl`` and, for correlated
        noise, the target and achieved anisotropy.
    """
    sigma_clean = noise_sigma(clean)
    # never let the clean render's own contribution remove more than half of the noise
    sigma_white = math.sqrt(max(sigma_target**2 - sigma_clean**2, (0.5 * sigma_target) ** 2))
    model: dict[str, Any] = {
        "kind": "white",
        "corr_xy_px": (0.0, 0.0),
        "immerkaer_bias": 1.0,
        "clean_sigma_gl": sigma_clean,
        "sigma_scale": sigma_white / sigma_target if sigma_target > 0 else 1.0,
    }
    axis = hints.get("noise_corr_axis")
    if axis is None or sigma_target <= 0:
        return model
    target = float(hints["noise_anisotropy"])
    base = np.random.default_rng(seed).standard_normal(clean.shape)
    best: tuple[float, ...] | None = None
    for corr in grid_px:
        n = ndi.gaussian_filter1d(base, corr, axis=1 if axis == "x" else 0, mode="wrap")
        n /= n.std()
        bias = noise_sigma(n)
        img = clean + (sigma_white / bias) * n
        if bit_depth:
            img = np.clip(np.round(img), 0, 2**bit_depth - 1)
        achieved = noise_anisotropy(img)
        err = abs(math.log(achieved / target))
        if best is None or err < best[0]:
            best = (err, corr, bias, achieved)
    assert best is not None
    _, corr, bias, achieved = best
    return model | {
        "kind": f"correlated along {axis} (1-D Gaussian)",
        "corr_xy_px": (corr, 0.0) if axis == "x" else (0.0, corr),
        "immerkaer_bias": bias,
        "sigma_scale": sigma_white / bias / sigma_target,
        "anisotropy_target": target,
        "anisotropy_achieved": achieved,
        "grid_px": list(grid_px),
    }


def _tile_positions(pair: ImagePair, crop: int, pad: int) -> list[tuple[int, int]]:
    """Top-left corners of disjoint ``crop`` windows whose padded surroundings are inside the image,
    inside the ROI, not saturated and textured."""
    h, w = pair.shape
    roi = pair.roi()
    ref = pair.ref
    lo, hi = pair.intensity.nominal_min, pair.intensity.nominal_max
    out, stds = [], []
    for y0 in range(pad, h - crop - pad + 1, crop):
        for x0 in range(pad, w - crop - pad + 1, crop):
            win = (slice(y0, y0 + crop), slice(x0, x0 + crop))
            if roi[win].mean() < 0.98:
                continue
            tile = ref[win]
            if np.mean((tile <= lo) | (tile >= hi)) > 0.02:
                continue
            out.append((x0, y0))
            stds.append(float(tile.std()))
    if not out:
        return []
    med = float(np.median(stds))
    return [p for p, s in zip(out, stds, strict=True) if s >= 0.5 * med]


def _local_std(img: np.ndarray) -> float:
    return float(contrast_metrics(img, 0.0)["local_std_median"])


def build_calibration_suite(
    pair: ImagePair,
    report: QualityReport,
    diagnosis: Diagnosis,
    cfg: CalibrationConfig | None = None,
    discontinuity_margin_px: float = 6.0,
) -> CalibrationSuite:
    """Synthetic calibration/validation/test cases resembling ``pair``.

    The field model is the measured global affine image motion (with the sub-pixel part of the
    translation randomised per case) plus a sinusoidal component of known amplitude; with a
    non-affine diagnosis, every second case also contains a crack. Noise is scaled so that the
    texture SNR of the cases equals the measured one; blur, intensity and illumination changes
    and scan jitter are emulated when the diagnosis found them.

    Parameters
    ----------
    pair : ImagePair
        Pair under study (its reference image provides the real pattern).
    report : QualityReport
        Its characterisation.
    diagnosis : Diagnosis
        Hints (blur, intensity change, cracks, jitter).
    cfg : CalibrationConfig, optional
        Sizes, splits and seeds.
    discontinuity_margin_px : float
        Distance from a crack excluded from the scoring mask (``cfg.discontinuity_margin_px``
        takes precedence when set).

    Returns
    -------
    CalibrationSuite
        Cases and a description of how they were made.
    """
    cfg = cfg or CalibrationConfig()
    if cfg.discontinuity_margin_px is not None:
        discontinuity_margin_px = float(cfg.discontinuity_margin_px)
    hints = diagnosis.hints
    ref_q, pr = report.ref, report.pair
    aff = pr["affine"]
    tx, ty = float(aff["translation_x_px"]), float(aff["translation_y_px"])
    exx, eyy, exy = float(aff["exx"]), float(aff["eyy"]), float(aff["exy"])
    rot = float(aff["rotation_mrad"]) * 1e-3
    sigma_real = float(ref_q["noise"]["sigma"])
    lstd_real = float(ref_q["contrast"]["local_std_median"])
    speckle = float(ref_q["speckle"]["size_px"])
    n_total = cfg.n_calibration + cfg.n_validation + cfg.n_test
    notes: list[str] = []
    h, w = pair.shape

    def pad_for(c: int) -> int:
        strain = max(abs(exx), abs(eyy), abs(exy), abs(rot))
        return int(math.ceil(math.hypot(tx, ty) + 2 * cfg.sine_amplitude_px + strain * c + 3 + 8))

    crop = min(cfg.crop_px, h, w)
    positions: list[tuple[int, int]] = []
    kind = cfg.pattern
    if kind in ("real", "auto"):
        c = crop
        while c >= 96:
            positions = _tile_positions(pair, c, pad_for(c))
            if len(positions) >= n_total:
                break
            c = int(c * 0.75)
        if len(positions) >= n_total:
            if c != crop:
                notes.append(
                    f"crop reduced from {crop} to {c} px to fit {n_total} disjoint real crops"
                )
            crop = c
            kind = "real"
        else:
            if cfg.pattern == "real":
                raise ValueError(
                    f"only {len(positions)} disjoint real crops available, {n_total} needed."
                )
            notes.append(
                f"only {len(positions)} disjoint real crops available ({n_total} needed): analytic "
                "dot pattern "
                f"with the measured speckle size {speckle:.1f} px is used instead"
            )
            kind = "dots"
            crop = cfg.crop_px
    if kind not in ("real", "dots"):
        raise ValueError(f"pattern must be 'real', 'dots' or 'auto', got {cfg.pattern!r}.")
    pad = pad_for(crop)
    rng_order = np.random.default_rng(derive_seed(cfg.base_seed, "calibration", 0, 7))
    if kind == "real":
        order = rng_order.permutation(len(positions))
        positions = [positions[i] for i in order[:n_total]]
    supersample = cfg.supersample or (1 if kind == "real" else 2)
    bits = pair.intensity.bit_depth or 0
    shape = (crop, crop)
    center = ((crop - 1) / 2.0, (crop - 1) / 2.0)
    gxy = hints.get("illumination_gradient_cur_per_1000px", (0.0, 0.0))
    illum_cur = (gxy[0] * crop / 1000.0, gxy[1] * crop / 1000.0)
    splits = (
        ("calibration", cfg.n_calibration),
        ("validation", cfg.n_validation),
        ("test", cfg.n_test),
    )
    cases: dict[str, list[SyntheticCase]] = {s: [] for s, _ in splits}
    used: dict[str, list[list[int]]] = {s: [] for s, _ in splits}
    noise_model: dict[str, Any] | None = None
    k = 0
    for split, n in splits:
        for i in range(n):
            rng_f = np.random.default_rng(derive_seed(cfg.base_seed, split, i, 1))
            if kind == "real":
                x0, y0 = positions[k]
                k += 1
                win = pair.ref[y0 - pad : y0 + crop + pad, x0 - pad : x0 + crop + pad]
                pattern = RealPattern(
                    win,
                    cfg.presmooth_sigma_px,
                    source=f"{pair.ref_record.identifier}@x{x0}y{y0}",
                    offset_xy=(pad, pad),
                )
                used[split].append([x0, y0])
            else:
                rng_p = np.random.default_rng(derive_seed(cfg.base_seed, split, i, 0))
                pattern = dot_pattern_for(
                    shape,
                    rng_p,
                    dot_diameter_px=speckle if np.isfinite(speckle) else 3.5,
                    margin_px=float(pad),
                    polarity=str(ref_q["speckle"].get("polarity", "dark")),
                )
            jit = rng_f.uniform(-0.5, 0.5, 2) if cfg.subpixel_jitter else np.zeros(2)
            comps = [
                Affine.from_strain(exx, eyy, exy, rot, (tx + jit[0], ty + jit[1]), center),
                Sine(
                    amplitude_px=cfg.sine_amplitude_px,
                    wavelength_px=float(rng_f.uniform(*cfg.sine_wavelength_px)),
                    angle_deg=float(rng_f.uniform(0, 180)),
                    component=str(rng_f.choice(["u", "v"])),
                    phase_rad=float(rng_f.uniform(0, 2 * np.pi)),
                ),
            ]
            if hints.get("crack_cases") and i % 2 == 1:
                comps.append(
                    Crack(
                        tip=(
                            float(rng_f.uniform(0.35, 0.6) * crop),
                            float(rng_f.uniform(0.4, 0.6) * crop),
                        ),
                        angle_deg=float(rng_f.uniform(-10, 10)),
                        opening_px=float(rng_f.uniform(0.5, 2.0)),
                        sliding_px=float(rng_f.uniform(-0.3, 0.3)),
                        ramp_px=float(rng_f.uniform(0.2, 0.4) * crop),
                    )
                )
            jitter = None
            if hints.get("jitter_sigma_px", 0) > 0:
                rng_j = np.random.default_rng(derive_seed(cfg.base_seed, split, i, 3))
                jitter = hints["jitter_sigma_px"] * rng_j.standard_normal(crop)
            truth = GroundTruth(Composite(comps), None, jitter)
            # texture SNR matching: noise sigma scaled by the local contrast of the clean case
            clean, _, _ = render_pair(
                pattern, GroundTruth(Translation(0.0, 0.0)), shape, supersample
            )
            ratio = _local_std(clean) / lstd_real if lstd_real > 0 else 1.0
            if noise_model is None:  # fitted once, on the first case, and used for all
                noise_model = noise_model_for(
                    clean,
                    sigma_real * ratio,
                    hints,
                    bits,
                    derive_seed(cfg.base_seed, "calibration", 0, 8),
                )
            sigma_case = sigma_real * ratio * noise_model["sigma_scale"]
            corr_xy = tuple(noise_model["corr_xy_px"])
            deg_ref = Degradation(
                blur_sigma_px=hints.get("blur_ref_px", 0.0),
                noise_sigma=sigma_case,
                noise_corr_xy_px=corr_xy,
                bit_depth=bits,
            )
            deg_cur = Degradation(
                blur_sigma_px=hints.get("blur_cur_px", 0.0),
                noise_sigma=sigma_case,
                noise_corr_xy_px=corr_xy,
                bit_depth=bits,
                gain=float(hints.get("gain_cur", 1.0)),
                offset=float(hints.get("offset_cur", 0.0)) * ratio,
                illumination_gradient=illum_cur,
            )
            case = make_case(
                f"{split}-{i:03d}",
                split,
                pattern,
                truth,
                shape,
                deg_ref,
                deg_cur,
                derive_seed(cfg.base_seed, split, i, 2),
                supersample,
                discontinuity_margin_px=discontinuity_margin_px,
                extra_meta={
                    "suite_pattern": kind,
                    "noise_sigma_case_gl": sigma_case,
                    "contrast_ratio_to_real": ratio,
                },
            )
            cases[split].append(case)
    info = {
        "pattern": kind,
        "crop_px": crop,
        "pad_px": pad,
        "supersample": supersample,
        "positions_xy": used,
        "field_model": {
            "kind": "measured global affine image motion + sinusoidal detail"
            + (" + crack (every 2nd case)" if hints.get("crack_cases") else ""),
            "translation_px": [tx, ty],
            "exx": exx,
            "eyy": eyy,
            "exy": exy,
            "rotation_rad": rot,
            "subpixel_jitter": cfg.subpixel_jitter,
            "sine_amplitude_px": cfg.sine_amplitude_px,
            "sine_wavelength_px": list(cfg.sine_wavelength_px),
        },
        "degradation": {
            "noise_sigma_real_gl": sigma_real,
            "texture_snr_matched": True,
            "noise_model": noise_model,
            "blur_ref_px": hints.get("blur_ref_px", 0.0),
            "blur_cur_px": hints.get("blur_cur_px", 0.0),
            "gain_cur": hints.get("gain_cur", 1.0),
            "offset_cur_gl": hints.get("offset_cur", 0.0),
            "illumination_gradient_cur": list(illum_cur),
            "jitter_sigma_px": hints.get("jitter_sigma_px", 0.0),
            "bit_depth": bits,
        },
        "presmooth_sigma_px": cfg.presmooth_sigma_px if kind == "real" else None,
        "discontinuity_margin_px": discontinuity_margin_px,
        "base_seed": cfg.base_seed,
        "notes": notes
        + [
            "real crops are pre-smoothed; their residual frozen noise acts as texture shared by "
            "both images",
            "splits use disjoint crops and independent seeds (no leakage between calibration and "
            "validation)",
        ],
    }
    return CalibrationSuite(cases["calibration"], cases["validation"], cases["test"], info)


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


@dataclass
class CalibratedPipeline:
    """A selected pipeline with everything needed to re-use it on later frames.

    Attributes
    ----------
    pipeline : Pipeline
        As selected (noise-relative parameters re-resolved per pair).
    frozen : Pipeline
        Absolute parameters resolved on the calibration pair (exact re-use).
    estimator : dict
        Backend description the pipeline was optimised for.
    intensity : dict
        Intensity mapping of the calibration pair.
    fingerprint_ref, fingerprint_cur : dict
        Acquisition fingerprints of the calibration pair.
    decision : dict
        Accept/reject decision and reasons.
    created, version : str
        Timestamp (UTC) and generator version.
    source : dict
        Identifiers of the calibration images.
    artefacts : dict or None
        Artefact check of the calibration pair (``None``: not checked). A correction is repeated
        on other pairs only if they show the same seams.
    """

    pipeline: Pipeline
    frozen: Pipeline
    estimator: dict[str, Any]
    intensity: dict[str, Any]
    fingerprint_ref: dict[str, float]
    fingerprint_cur: dict[str, float]
    decision: dict[str, Any]
    created: str = field(default_factory=utc_timestamp)
    version: str = GENERATOR_VERSION
    source: dict[str, Any] = field(default_factory=dict)
    artefacts: dict[str, Any] | None = None

    def apply(self, pair: ImagePair, use_frozen: bool = True) -> ProcessedPair:
        """Apply to a new pair (frozen parameters by default, for consistency across frames)."""
        if pair.intensity.to_dict() != self.intensity:
            log.warning(
                "intensity mapping differs from the calibration pair: %s vs %s",
                pair.intensity.to_dict(),
                self.intensity,
            )
        if self.artefacts is not None:
            pair = remove_artefacts(pair, ArtefactScreening.from_dict(self.artefacts))
        return (self.frozen if use_frozen else self.pipeline).apply(pair)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return jsonable(
            {
                "pipeline": self.pipeline.to_dict(),
                "frozen": self.frozen.to_dict(),
                "estimator": self.estimator,
                "intensity": self.intensity,
                "fingerprint_ref": self.fingerprint_ref,
                "fingerprint_cur": self.fingerprint_cur,
                "decision": self.decision,
                "created": self.created,
                "version": self.version,
                "source": self.source,
                "artefacts": self.artefacts,
            }
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CalibratedPipeline:
        """Inverse of :meth:`to_dict`."""
        return cls(
            Pipeline.from_dict(d["pipeline"]),
            Pipeline.from_dict(d["frozen"]),
            d["estimator"],
            d["intensity"],
            d["fingerprint_ref"],
            d["fingerprint_cur"],
            d["decision"],
            d.get("created", ""),
            d.get("version", ""),
            d.get("source", {}),
            d.get("artefacts"),
        )

    def save(self, path: str | Path) -> None:
        """Write JSON."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> CalibratedPipeline:
        """Read JSON written by :meth:`save`."""
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass
class RealEvaluation:
    """Measured fields and proxies on the real pair (no ground truth)."""

    pipelines: dict[str, Pipeline]
    fields: dict[str, MeasuredField]
    proxies: dict[str, dict[str, Any]]
    crop: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary (fields as statistics only)."""
        out: dict[str, Any] = {"kind": "experimental_proxy", "crop": self.crop, "pipelines": {}}
        for k, p in self.pipelines.items():
            out["pipelines"][k] = {"pipeline": p.to_dict(), "proxies": self.proxies[k]}
        if {"baseline", "selected"} <= set(self.fields):
            a, b = self.fields["baseline"], self.fields["selected"]
            both = a.valid & b.valid
            if both.any():
                out["field_difference_rms_px"] = float(
                    np.sqrt(np.mean((a.u - b.u)[both] ** 2 + (a.v - b.v)[both] ** 2))
                )
                out["field_difference_note"] = (
                    "difference between the two measurements, not an error"
                )
        return jsonable(out)


@dataclass
class AgentResult:
    """Everything the agent decided, measured and produced for one pair."""

    pair: dict[str, Any]
    quality: QualityReport
    diagnosis: Diagnosis
    suite: CalibrationSuite
    optimization: OptimizationResult | None
    validation: dict[str, Any]
    decision: dict[str, Any]
    test: dict[str, Any] | None
    final: Pipeline
    calibrated: CalibratedPipeline
    processed: ProcessedPair
    real: RealEvaluation | None
    provenance: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    artefacts: ArtefactScreening | None = None  # None: check switched off
    uq: PreprocessingUQ | None = None  # None: analysis switched off

    @property
    def artefacts_removed(self) -> bool:
        """``True`` if the pair was corrected before the pipeline."""
        return is_corrected(self.processed.source)

    @property
    def is_identity(self) -> bool:
        """``True`` if no image-changing preprocessing was selected."""
        return all(
            get_operator(s.name).category in ("mask",) or s.name in REGISTRATION_OPS
            for s in self.final.steps
        )

    def caveats(self) -> list[str]:
        """Conditions that limit what the decision says about this pair.

        Both come from ground-truth-free proxies: a failed (or impossible) realism check of the
        calibration suite, and an estimator that is valid at few real-pair points.
        """
        out: list[str] = []
        rl = self.suite.info.get("realism")
        if rl and not rl.get("available", True):
            out.append(
                "the realism check could not be computed on the real pair, so it is unknown "
                "whether the synthetic cases behind the decision resemble it."
            )
        elif rl and not rl.get("consistent", True):
            out.append(
                "the realism check failed (valid fraction "
                f"{rl['real'].get('valid_fraction', float('nan')):.2f} on the real pair vs "
                f"{rl['suite'].get('valid_fraction', float('nan')):.2f} on the calibration cases; "
                f"forward-backward error ratio {rl['fb_median_ratio']:.2f}, 1 - ZNCC ratio "
                f"{rl['zncc_gap_ratio']:.2f}). The decision rests on synthetic cases that do not "
                "resemble this pair, so it may not transfer to it."
            )
        if self.real is not None:
            vf = self.real.proxies.get("baseline", {}).get("valid_fraction")
            if vf is not None and vf < RULES["real_valid_fraction"]:
                out.append(
                    f"the estimator is valid at only {100 * vf:.0f} % of the real-pair grid "
                    "points with the baseline pipeline (ground-truth-free proxy); its field on "
                    "this pair is mostly missing."
                )
        return out

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable report (no pixel data)."""
        return jsonable(
            {
                "kind": "rfic_preprocessing_agent_result",
                "version": GENERATOR_VERSION,
                "pair": self.pair,
                "artefacts": None if self.artefacts is None else self.artefacts.to_dict(),
                "artefacts_removed": self.artefacts_removed,
                "quality": self.quality.to_dict(),
                "diagnosis": self.diagnosis.to_dict(),
                "suite": self.suite.to_dict(),
                "optimization": None if self.optimization is None else self.optimization.to_dict(),
                "validation": self.validation,
                "decision": self.decision,
                "test": self.test,
                "final_pipeline": self.final.to_dict(),
                "calibrated": self.calibrated.to_dict(),
                "processed": self.processed.to_dict(),
                "real_evaluation": None if self.real is None else self.real.to_dict(),
                "uq": None if self.uq is None else self.uq.to_dict(),
                "provenance": self.provenance,
                "warnings": self.warnings,
            }
        )

    def explain(self) -> str:
        """Human-readable explanation (Markdown)."""
        from rficlib.prep.report import explain_markdown

        return explain_markdown(self)

    def save(self, directory: str | Path, images: bool = True) -> Path:
        """Write ``result.json``, ``report.md``, ``pipeline.yaml``, ``calibrated.json`` and,
        optionally, the processed images (float32 TIFF) to a new or empty directory."""
        from rficlib.prep.report import save_result

        return save_result(self, directory, images=images)


# --------------------------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------------------------


def _artefact_finding(screening: ArtefactScreening, corrected: bool) -> Finding:
    if corrected:
        severity, text = (
            "action",
            "Artefacts were removed from both images before all other steps. ",
        )
    elif screening.warnings() or screening.needed:
        severity, text = "warning", "Artefacts were found but not removed. "
    else:
        severity, text = "info", "No artefact removal needed; the images were not changed. "
    return Finding("artefacts", severity, text + screening.explain(), screening.to_dict())


class PreprocessingAgent:
    """Adaptive, DIC-aware preprocessing for a chosen displacement estimator.

    Parameters
    ----------
    config : AgentConfig, optional
        Settings (defaults: subset DIC, 4 + 4 synthetic cases, 60 evaluations).
    estimator : DisplacementEstimator, optional
        Backend instance; overrides ``config.estimator``.
    progress : callable, optional
        Called with each optimisation trial.
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        estimator: DisplacementEstimator | None = None,
        progress=None,
    ):
        self.config = config or AgentConfig()
        self.estimator = estimator or self.config.estimator.build()
        self.progress = progress

    # ---- steps ---------------------------------------------------------------------------

    def screen_artefacts(self, pair: ImagePair) -> ArtefactScreening | None:
        """Check a raw pair for artefacts (``None`` if switched off or already corrected)."""
        if not self.config.artefacts.enabled or is_corrected(pair):
            return None
        return screen_artefacts(pair, self.config.artefacts)

    def inspect(self, pair: ImagePair) -> QualityReport:
        """Quality characterisation of a pair."""
        return characterize_pair(pair)

    def diagnose(self, pair: ImagePair, report: QualityReport) -> Diagnosis:
        """Rule-based diagnosis (see :func:`diagnose`)."""
        return diagnose(pair, report, self.estimator, self.config)

    def window_px(self) -> float:
        """Spatial window of the estimator in original px (subset or flow window)."""
        if isinstance(self.estimator, SubsetDIC):
            return float(self.estimator.subset_px)
        radius = getattr(self.estimator, "radius_px", None)
        return float(2 * radius + 1) if radius else 16.0

    def calibration_suite(
        self, pair: ImagePair, report: QualityReport, diagnosis: Diagnosis
    ) -> CalibrationSuite:
        """Synthetic cases resembling the pair (see :func:`build_calibration_suite`)."""
        return build_calibration_suite(
            pair,
            report,
            diagnosis,
            self.config.calibration,
            discontinuity_margin_px=self.window_px() / 2 + 2,
        )

    def evaluator(self, cases: list[SyntheticCase]) -> PipelineEvaluator:
        """Ground-truth evaluator for synthetic cases with this agent's estimator and grid."""
        c = self.config.calibration
        margin = c.margin_px
        if margin is None:
            margin = self.estimator.margin_px() if isinstance(self.estimator, SubsetDIC) else 16
        return PipelineEvaluator(
            cases, self.estimator, c.grid_step_px, margin, c.strain_window_points
        )

    # ---- one pair -----------------------------------------------------------------------

    def run(self, pair: ImagePair, artefacts: ArtefactScreening | None = None) -> AgentResult:
        """Inspect, diagnose, calibrate, optimise, validate, decide and apply (see module doc).

        ``artefacts`` is an earlier artefact check of the same image series; the pair is checked
        here if it is omitted.
        """
        cfg = self.config
        timings = Timings()
        warnings_: list[str] = list(pair.warnings)
        with timings.measure("artefacts"):
            if is_corrected(pair):
                artefacts = ArtefactScreening.from_dict(pair.metadata["artefacts"])
            elif artefacts is None:
                artefacts = self.screen_artefacts(pair)
            if artefacts is not None:
                pair = remove_artefacts(pair, artefacts)
                warnings_ += artefacts.warnings()
                if artefacts.needed and not is_corrected(pair):
                    warnings_.append(
                        "artefacts of the image series are not visible in this pair; it was not "
                        "corrected, so its coordinates differ from those of corrected frames"
                    )
        with timings.measure("inspect"):
            report = self.inspect(pair)
        warnings_ += report.warnings
        with timings.measure("diagnose"):
            diag = self.diagnose(pair, report)
            if artefacts is not None:
                diag.findings.insert(0, _artefact_finding(artefacts, is_corrected(pair)))
        with timings.measure("calibration_suite"):
            suite = self.calibration_suite(pair, report, diag)
        baseline = Pipeline(diag.prefix)
        opt: OptimizationResult | None = None
        with timings.measure("optimize"):
            if cfg.force_pipeline is not None:
                forced = Pipeline(cfg.force_pipeline)
                candidate = Pipeline(
                    [*diag.prefix, *[s for s in forced.steps if s.name not in REGISTRATION_OPS]]
                )
                warnings_.append(
                    f"manual override: pipeline {forced.label()} forced; no search was run"
                )
            else:
                space = diag.search_space(cfg.search)
                optimizer = StagedOptimizer(
                    self.evaluator(suite.calibration),
                    space,
                    cfg.objective,
                    cfg.budget,
                    seed=cfg.seed,
                    use_optuna=cfg.search.use_optuna,
                    progress=self.progress,
                )
                opt = optimizer.run()
                candidate = opt.selected.pipeline
                if opt.budget_note:
                    warnings_.append(f"optimisation {opt.budget_note}")
        with timings.measure("validate"):
            validation = validate_on_holdout(
                self.evaluator(suite.validation),
                candidate,
                cfg.objective,
                baseline,
                seed=cfg.seed,
                n_bootstrap=cfg.decision.n_bootstrap,
            )
            decision = decide(validation, cfg.decision)
        chosen = candidate if decision["accept"] else baseline
        test = None
        if suite.test:
            with timings.measure("test"):
                test = validate_on_holdout(
                    self.evaluator(suite.test),
                    chosen,
                    cfg.objective,
                    baseline,
                    seed=cfg.seed,
                    n_bootstrap=cfg.decision.n_bootstrap,
                )
        reg = [s for s in chosen.steps if s.name in REGISTRATION_OPS]
        rest = [s for s in chosen.steps if s.name not in REGISTRATION_OPS]
        final = Pipeline([*reg, *diag.roi_steps, *rest])
        with timings.measure("apply"):
            processed = final.apply(pair)
        uq = None
        if cfg.uq.enabled:
            with timings.measure("uq"):
                uq = quantify(processed, validation, cfg.objective, cfg.uq, decision["accept"])
        calibrated = CalibratedPipeline(
            pipeline=final,
            frozen=processed.frozen,
            estimator=self.estimator.describe(),
            intensity=pair.intensity.to_dict(),
            fingerprint_ref=fingerprint(pair.ref),
            fingerprint_cur=fingerprint(pair.cur),
            decision=decision,
            source={
                "ref": pair.ref_record.identifier,
                "cur": pair.cur_record.identifier,
                "ref_sha256": pair.ref_record.sha256,
                "cur_sha256": pair.cur_record.sha256,
            },
            artefacts=None if artefacts is None else artefacts.to_dict(),
        )
        real = None
        if cfg.compute_proxies:
            with timings.measure("real_proxies"):
                base_real = Pipeline([*diag.prefix, *diag.roi_steps])
                pipes = {"baseline": base_real, "selected": final}
                if opt is not None and not decision["accept"] and opt.best.pipeline != baseline:
                    best = opt.best.pipeline
                    breg = [s for s in best.steps if s.name in REGISTRATION_OPS]
                    brest = [s for s in best.steps if s.name not in REGISTRATION_OPS]
                    pipes["best_rejected"] = Pipeline([*breg, *diag.roi_steps, *brest])
                real = self.evaluate_real(pair, pipes)
            with timings.measure("suite_realism"):
                realism = self.suite_realism(suite, real, baseline)
                suite.info["realism"] = realism
                if not realism["available"]:
                    warnings_.append(
                        "realism check of the calibration cases not assessable: no ground-truth-"
                        "free proxy could be computed on the real pair, so it is unknown whether "
                        "the synthetic cases resemble the real images"
                    )
                elif not realism["consistent"]:
                    warnings_.append(
                        "calibration cases and real pair differ in ground-truth-free proxies "
                        f"(forward-backward error ratio {realism['fb_median_ratio']:.2f}, "
                        f"1 - ZNCC ratio {realism['zncc_gap_ratio']:.2f}, synthetic / real; "
                        f"valid fraction {realism['real']['valid_fraction']:.2f} real vs "
                        f"{realism['suite']['valid_fraction']:.2f} synthetic; nan = no valid "
                        "point): the synthetic cases may be noisier or cleaner than the real "
                        "images, so the optimisation result may not transfer"
                    )
            vf_base = float(real.proxies["baseline"]["valid_fraction"])
            if vf_base < RULES["real_valid_fraction"]:
                vf_sel = float(real.proxies["selected"]["valid_fraction"])
                warnings_.append(
                    f"the estimator returns valid points at only {100 * vf_base:.0f} % of the "
                    f"real-pair grid with the baseline pipeline ({100 * vf_sel:.0f} % with the "
                    "selected pipeline; ground-truth-free proxy): its field on this pair is "
                    "mostly missing; check the estimator settings (subset size, ZNCC threshold, "
                    "iterations) and the image quality before using the result"
                )
        provenance = {
            "created": utc_timestamp(),
            "generator": GENERATOR_VERSION,
            "software": software_versions(),
            "config": cfg.to_dict(),
            "estimator": self.estimator.describe(),
            "seeds": {"optimizer": cfg.seed, "suite_base_seed": cfg.calibration.base_seed},
            "timings_s": timings.to_dict(),
        }
        return AgentResult(
            pair.describe(),
            report,
            diag,
            suite,
            opt,
            validation,
            decision,
            test,
            final,
            calibrated,
            processed,
            real,
            provenance,
            _unique(warnings_),
            artefacts,
            uq,
        )

    def apply(self, pair: ImagePair, pipeline: Pipeline | CalibratedPipeline) -> ProcessedPair:
        """Apply a pipeline (or a calibrated pipeline with frozen parameters) to a pair."""
        if isinstance(pipeline, CalibratedPipeline):
            return pipeline.apply(pair)
        return pipeline.apply(pair)

    def suite_realism(
        self,
        suite: CalibrationSuite,
        real: RealEvaluation,
        baseline: Pipeline,
        n_cases: int = 4,
        tolerance: float = 2.0,
    ) -> dict[str, Any]:
        """Compare ground-truth-free proxies of the real pair and of calibration cases.

        Both are measured with the baseline pipeline (rule-based steps only): the median
        forward-backward error (random error) and the median ZNCC of the matched subsets
        (``1 - ZNCC`` grows with the noise power). Ratios within ``1 / tolerance .. tolerance``
        count as consistent. This checks the realism of the synthetic cases; it is not an
        accuracy of anything.

        The valid fraction is compared as well (``valid_fraction_ratio`` = real / synthetic,
        consistent if at least ``1 / tolerance``): when the estimator fails on most real points,
        the median-based proxies have no or few points, and only this ratio shows the mismatch.
        ``consistent`` requires all three indicators to be finite and inside their bands;
        ``available`` is ``False`` only when none of them could be computed.
        """

        def num(x: Any) -> float:
            # proxies pass through jsonable(), which stores NaN as None
            return float("nan") if x is None else float(x)

        def mean(xs: list[float]) -> float:
            finite = [x for x in xs if np.isfinite(x)]
            return float(np.mean(finite)) if finite else float("nan")

        fb, fb95, zn, vf = [], [], [], []
        for case in suite.calibration[:n_cases]:
            ev = self.evaluate_real(
                case.as_pair(),
                {"baseline": baseline},
                grid_step_px=self.config.calibration.grid_step_px,
            )
            pm = ev.proxies["baseline"]
            fb.append(num(pm.get("fb_error_median_px")))
            fb95.append(num(pm.get("fb_error_p95_px")))
            zn.append(num(pm.get("zncc_original_median")))
            vf.append(num(pm.get("valid_fraction")))
        rp = real.proxies["baseline"]
        suite_p = {
            "fb_error_median_px": mean(fb),
            "fb_error_p95_px": mean(fb95),
            "zncc_median": mean(zn),
            "valid_fraction": mean(vf),
            "n_cases": len(fb),
        }
        real_p = {
            "fb_error_median_px": num(rp.get("fb_error_median_px")),
            "fb_error_p95_px": num(rp.get("fb_error_p95_px")),
            "zncc_median": num(rp.get("zncc_original_median")),
            "valid_fraction": num(rp.get("valid_fraction")),
        }
        with np.errstate(divide="ignore", invalid="ignore"):
            fb_ratio = suite_p["fb_error_median_px"] / real_p["fb_error_median_px"]
            zn_ratio = (1.0 - suite_p["zncc_median"]) / (1.0 - real_p["zncc_median"])
            vf_ratio = real_p["valid_fraction"] / suite_p["valid_fraction"]
        checks = (
            (fb_ratio, 1 / tolerance <= fb_ratio <= tolerance),
            (zn_ratio, 1 / tolerance <= zn_ratio <= tolerance),
            (vf_ratio, vf_ratio >= 1 / tolerance),
        )
        available = any(np.isfinite(x) for x, _ in checks)
        ok = all(np.isfinite(x) and passed for x, passed in checks)
        return {
            "kind": "experimental_proxy",
            "pipeline": baseline.label(),
            "real": real_p,
            "suite": suite_p,
            "fb_median_ratio": float(fb_ratio),
            "zncc_gap_ratio": float(zn_ratio),
            "valid_fraction_ratio": float(vf_ratio),
            "tolerance": tolerance,
            "available": bool(available),
            "consistent": bool(ok),
            "note": "proxies of the synthetic cases versus the real pair (same estimator and "
            "baseline pipeline); a realism check of the calibration suite, not an accuracy",
        }

    def evaluate_real(
        self,
        pair: ImagePair,
        pipelines: dict[str, Pipeline],
        grid_step_px: int | None = None,
        max_side_px: int | None = None,
    ) -> RealEvaluation:
        """Measure fields on the real pair and compute ground-truth-free proxies.

        Runs on a central crop of at most ``max_side_px`` (default ``config.proxy_max_side_px``)
        to keep the runtime bounded. None of the proxies is an accuracy.
        """
        side = max_side_px or self.config.proxy_max_side_px
        sub = pair.center_crop(side) if max(pair.shape) > side else pair
        step = grid_step_px or self.config.proxy_grid_step_px
        margin = self.estimator.margin_px() if isinstance(self.estimator, SubsetDIC) else 16
        grid = EvaluationGrid.regular(sub.shape, step, margin)
        fields, proxies = {}, {}
        for name, p in pipelines.items():
            processed = p.apply(sub)
            m = measure(processed, self.estimator, grid)
            fb = forward_backward_error(processed, self.estimator, m)
            pm = proxy_metrics(sub, m, fb_error=fb)
            pm["preprocess_s"] = processed.runtime_s
            pm["estimate_s"] = m.timing["estimate_s"]
            fields[name], proxies[name] = m, pm
        crop = {
            "shape": list(sub.shape),
            "origin_xy": sub.metadata.get("crop_origin_xy", [0, 0]),
            "grid_step_px": step,
            "grid_margin_px": margin,
        }
        return RealEvaluation(dict(pipelines), fields, proxies, crop)

    # ---- sequences ----------------------------------------------------------------------

    def process_sequence(
        self,
        seq: ImageSequence,
        mode: str = "reference",
        calibrate_index: int = 1,
        measure_fields: bool = False,
        grid_step_px: int = 32,
    ) -> SequenceResult:
        """Calibrate once, re-use the frozen pipeline, recalibrate only on changed conditions.

        Parameters
        ----------
        seq : ImageSequence
            Frames (frame 0 is the reference in ``"reference"`` mode).
        mode : str
            ``"reference"`` (frame 0 vs frame i) or ``"incremental"`` (frame i-1 vs i; the
            fields are composed to totals with :func:`accumulate_increment`).
        calibrate_index : int
            Frame whose pair is used for the first calibration.
        measure_fields : bool
            Also measure the displacement field of every pair with the configured estimator.
        grid_step_px : int
            Grid spacing for ``measure_fields``.

        Returns
        -------
        SequenceResult
            Per-frame records, calibrations and (optionally) fields.
        """
        n = len(seq)
        if n < 2:
            raise ValueError("a sequence needs at least two frames.")
        # one artefact decision for all frames, so that they share one coordinate system
        artefacts: ArtefactScreening | None = None
        for i in range(1, n):
            found = self.screen_artefacts(seq.pair(i, mode))
            if found is None:
                break
            if artefacts is None or _n_corrected(found) > _n_corrected(artefacts):
                artefacts = found
            if found.conclusive:
                artefacts = found
                break
        first = self.run(seq.pair(calibrate_index, mode), artefacts)
        calibrations = [first]
        cal = first.calibrated
        cal_index = calibrate_index
        tol = self.config.sequence_tolerances or None
        frames: list[dict[str, Any]] = []
        fields: dict[int, MeasuredField] = {}
        total_u = total_v = None
        grid = None
        for i in range(1, n):
            pair = seq.pair(i, mode)
            t0 = time.perf_counter()
            if artefacts is not None:
                pair = remove_artefacts(pair, artefacts)
            fp = fingerprint(pair.cur)
            change = fingerprint_change(cal.fingerprint_cur, fp, tol)
            recal = False
            if change["changed"] and i != cal_index:
                if self.config.recalibrate:
                    res = self.run(pair, artefacts)
                    calibrations.append(res)
                    cal, cal_index, recal = res.calibrated, i, True
            processed = cal.apply(pair)
            rec = {
                "index": i,
                "mode": mode,
                "pipeline": cal.frozen.label(),
                "artefacts_removed": is_corrected(pair),
                "recalibrated": recal,
                "calibration_frame": cal_index,
                "fingerprint_change": change,
                "preprocess_s": processed.runtime_s,
            }
            if measure_fields:
                if grid is None:
                    margin = (
                        self.estimator.margin_px() if isinstance(self.estimator, SubsetDIC) else 16
                    )
                    grid = EvaluationGrid.regular(pair.shape, grid_step_px, margin)
                m = measure(processed, self.estimator, grid)
                rec["estimate_s"] = m.timing["estimate_s"]
                rec["valid_fraction"] = float(m.valid.mean())
                if mode == "incremental":
                    u, v = m.masked()
                    if total_u is None:
                        total_u, total_v = u, v
                    else:
                        total_u, total_v = accumulate_increment(grid, total_u, total_v, u, v)
                    m = MeasuredField(
                        grid,
                        total_u,
                        total_v,
                        np.isfinite(total_u) & np.isfinite(total_v),
                        m.quality,
                        m.timing,
                        {**m.info, "accumulated": True},
                    )
                fields[i] = m
            rec["frame_s"] = time.perf_counter() - t0
            frames.append(rec)
        return SequenceResult(frames, calibrations, fields, mode)


def _n_corrected(screening: ArtefactScreening) -> int:
    return sum(a.status == "correct" for a in screening.axes.values())


@dataclass
class SequenceResult:
    """Outcome of :meth:`PreprocessingAgent.process_sequence`."""

    frames: list[dict[str, Any]]
    calibrations: list[AgentResult]
    fields: dict[int, MeasuredField]
    mode: str

    @property
    def n_recalibrations(self) -> int:
        """Calibrations after the first one."""
        return len(self.calibrations) - 1

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return jsonable(
            {
                "mode": self.mode,
                "frames": self.frames,
                "n_recalibrations": self.n_recalibrations,
                "calibrations": [
                    {
                        "final_pipeline": c.final.to_dict(),
                        "decision": c.decision,
                        "timings_s": c.provenance["timings_s"],
                    }
                    for c in self.calibrations
                ],
            }
        )


__all__ = [
    "RULES",
    "AgentResult",
    "CalibratedPipeline",
    "CalibrationSuite",
    "Diagnosis",
    "Finding",
    "PreprocessingAgent",
    "RealEvaluation",
    "SequenceResult",
    "build_calibration_suite",
    "diagnose",
]
