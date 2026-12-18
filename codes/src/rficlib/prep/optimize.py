"""Module E: constrained, staged optimisation of preprocessing pipelines.

Objective
---------
For a set of synthetic cases with ground truth and a fixed displacement estimator, a pipeline
``P`` is scored relative to the unprocessed baseline ``I`` (identity, or a mandatory prefix):

    J(P) = exp( w_d * mean_c log(r_c) + w_s * mean_c log(s_c) ),
    r_c = RMSE_disp(P, c) / RMSE_disp(I, c),   s_c = RMSE_strain(P, c) / RMSE_strain(I, c).

``J < 1`` means better than no preprocessing. Constraints make a pipeline infeasible when it
improves the error while degrading physically important information: loss of valid points
(coverage), flattening of a known sinusoidal deformation (detail), larger crack-jump errors,
or exceeding a per-frame runtime budget.

Stages (hierarchical strategy)
------------------------------
1. Baseline: no preprocessing.
2. Screening: each candidate operator over a small parameter grid; operators that never beat
   the baseline by ``min_screen_gain`` (or are infeasible) are rejected with the reason.
3. Combination: short pipelines (``max_steps``) of the best settings of the top surviving
   operators, in every order allowed by the ordering rules.
4. Refinement: continuous parameters of the best structures, with Optuna's TPE sampler
   (seeded, single-threaded, deterministic) or a built-in coordinate search.
5. Runtime- and complexity-aware selection: among feasible pipelines within
   ``runtime_epsilon`` of the best objective the simplest is chosen (no preprocessing wins
   when the gain is marginal), unless another one is clearly faster in total time
   (preprocessing + estimation), so the most expensive configuration is not chosen by default.
6. Validation and decision on *held-out* cases: :func:`validate_on_holdout` and
   :func:`decide` (the optimiser never sees those cases).

Runtimes are measured and therefore not bit-reproducible; they enter the choice only through
the coarse ``speedup_margin`` and an optional per-frame budget. Everything else is
deterministic for fixed cases, seeds and software versions.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rficlib.prep.data import jsonable
from rficlib.prep.estimators import DisplacementEstimator
from rficlib.prep.evaluation import EvaluationGrid, measure, truth_metrics
from rficlib.prep.ops import CATEGORY_ORDER, OpSpec, get_operator
from rficlib.prep.pipeline import Pipeline
from rficlib.prep.synthetic import SyntheticCase

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------


@dataclass
class ObjectiveConfig:
    """Weights and constraints of the pipeline objective.

    Attributes
    ----------
    w_disp, w_strain : float
        Weights of the log displacement- and strain-error ratios.
    coverage_tolerance : float
        Maximum allowed drop of the valid-point fraction against the baseline.
    detail_tolerance : float
        Maximum allowed increase of ``|sine_recovery - 1|`` against the baseline.
    jump_tolerance_px : float
        Maximum allowed increase of the crack-jump error (px).
    max_preprocess_s_per_mpx : float or None
        Per-frame preprocessing time budget per megapixel (``None``: no limit).
    speed_tradeoff : float
        Relative objective loss against the baseline that a clearly faster pipeline may have
        and still be selected (0: speed only breaks ties among pipelines at least as good as
        the baseline). To *accept* such a pipeline, also relax :class:`DecisionConfig`
        (negative ``min_rel_gain`` as non-inferiority margin, ``require_ci_below_one=False``).
    """

    w_disp: float = 0.7
    w_strain: float = 0.3
    coverage_tolerance: float = 0.02
    detail_tolerance: float = 0.05
    jump_tolerance_px: float = 0.1
    max_preprocess_s_per_mpx: float | None = None
    speed_tradeoff: float = 0.0


@dataclass
class Budget:
    """Computational budget of one optimisation.

    Attributes
    ----------
    max_evaluations : int
        Maximum number of distinct pipelines evaluated (each on all calibration cases).
    max_seconds : float
        Wall-clock limit; checked between evaluations.
    refine_trials : int
        Trials per refined structure in stage 4.
    """

    max_evaluations: int = 60
    max_seconds: float = 1800.0
    refine_trials: int = 12


@dataclass
class SearchSpace:
    """Candidate operators, parameter grids and refinement ranges.

    Attributes
    ----------
    screening : dict
        Operator name -> list of parameter dicts screened in stage 2.
    refine : dict
        Operator name -> parameter name -> ``(low, high, log)`` for stage 4. Parameters not
        listed stay fixed.
    max_steps : int
        Maximum number of steps of a pipeline (excluding the prefix).
    top_k : int
        Number of surviving operators combined in stage 3.
    prefix : list of OpSpec
        Mandatory leading steps (e.g. registration needed for an estimator's capture range);
        part of the baseline.
    min_screen_gain : float
        An operator survives screening only if its best ``J <= 1 - min_screen_gain``.
    """

    screening: dict[str, list[dict[str, Any]]]
    refine: dict[str, dict[str, tuple[float, float, bool]]] = field(default_factory=dict)
    max_steps: int = 2
    top_k: int = 3
    prefix: list[OpSpec] = field(default_factory=list)
    min_screen_gain: float = 0.01

    @classmethod
    def default(cls, ops: Sequence[str] | None = None, **kwargs: Any) -> SearchSpace:
        """Space from each operator's own screening grid and parameter bounds."""
        names = (
            list(ops)
            if ops is not None
            else [
                "gaussian",
                "median",
                "nl_means",
                "wavelet",
                "bilateral",
                "tv",
                "bandpass",
                "background",
                "lowpass",
                "clahe",
                "unsharp",
                "rescale",
            ]
        )
        screening, refine = {}, {}
        for n in names:
            cls_ = get_operator(n)
            screening[n] = [dict(p) for p in cls_.screening] or [{}]
            ranges = {
                p.name: (float(p.low), float(p.high), p.log)
                for p in cls_.params_spec
                if p.tunable
                and p.kind in ("float", "int")
                and p.low is not None
                and p.high is not None
            }
            if ranges:
                refine[n] = ranges
        return cls(screening, refine, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable description."""
        return jsonable(
            {
                "screening": self.screening,
                "refine": {k: {p: list(r) for p, r in v.items()} for k, v in self.refine.items()},
                "max_steps": self.max_steps,
                "top_k": self.top_k,
                "prefix": [s.to_dict() for s in self.prefix],
                "min_screen_gain": self.min_screen_gain,
            }
        )


# --------------------------------------------------------------------------------------------
# Evaluation of pipelines on calibration cases
# --------------------------------------------------------------------------------------------


class PipelineEvaluator:
    """Scores pipelines on a fixed set of synthetic cases with one estimator (cached).

    Parameters
    ----------
    cases : list of SyntheticCase
        Cases with ground truth (one split only).
    estimator : DisplacementEstimator
        Backend used downstream.
    grid_step_px : int
        Spacing of the measurement grid (original px).
    margin_px : int
        Distance of the grid from the image border.
    strain_window_points : int
        Virtual strain gauge in grid points.
    """

    def __init__(
        self,
        cases: Sequence[SyntheticCase],
        estimator: DisplacementEstimator,
        grid_step_px: int = 16,
        margin_px: int = 32,
        strain_window_points: int = 5,
    ):
        if not cases:
            raise ValueError("at least one case is needed.")
        self.cases = list(cases)
        self.estimator = estimator
        self.grid_step_px = grid_step_px
        self.margin_px = margin_px
        self.strain_window_points = strain_window_points
        self.pairs = [c.as_pair() for c in self.cases]
        self.grids = [
            EvaluationGrid.regular(c.ref.shape, grid_step_px, margin_px) for c in self.cases
        ]
        self._cache: dict[str, list[dict[str, Any]]] = {}

    @property
    def n_evaluations(self) -> int:
        """Number of distinct pipelines evaluated so far."""
        return len(self._cache)

    def is_cached(self, pipeline: Pipeline) -> bool:
        """Whether a pipeline has been evaluated already."""
        return pipeline.key() in self._cache

    def evaluate(self, pipeline: Pipeline) -> list[dict[str, Any]]:
        """Per-case ground-truth metrics plus timing for a pipeline."""
        key = pipeline.key()
        if key in self._cache:
            return self._cache[key]
        out = []
        for case, pair, grid in zip(self.cases, self.pairs, self.grids, strict=True):
            processed = pipeline.apply(pair)
            measured = measure(processed, self.estimator, grid)
            m = truth_metrics(measured, case.truth, case.mask, self.strain_window_points)
            m["case_id"] = case.case_id
            m["preprocess_s"] = processed.runtime_s
            m["estimate_s"] = measured.timing["estimate_s"]
            m["megapixels"] = pair.ref.size / 1e6
            out.append(m)
        self._cache[key] = out
        return out


def _case_ratios(values: Sequence[float], base: Sequence[float]) -> np.ndarray:
    """Per-case ratios; NaN where the baseline itself is not finite (case not scored)."""
    v = np.asarray(values, dtype=float)
    b = np.asarray(base, dtype=float)
    use = np.isfinite(b) & (b > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.isfinite(v), np.maximum(v, 1e-12), np.inf) / np.where(use, b, np.nan)
    return np.where(use, r, np.nan)


def _geomean(r: np.ndarray) -> float:
    r = r[np.isfinite(r) | np.isinf(r)]  # drop unscored (NaN) cases, keep inf
    if r.size == 0:
        return float("inf")
    if np.isinf(r).any():
        return float("inf")
    return float(math.exp(np.mean(np.log(r))))


def score(
    per_case: list[dict[str, Any]], baseline: list[dict[str, Any]], cfg: ObjectiveConfig
) -> dict[str, Any]:
    """Aggregate per-case metrics into the objective and constraint checks.

    Cases where the *baseline* error is not finite are not scored (reported in
    ``n_cases_scored``); a candidate with a non-finite error where the baseline is finite gets
    an infinite objective and is infeasible.

    Returns
    -------
    dict
        ``objective``, ``disp_ratio``, ``strain_ratio``, per-case displacement ratios,
        ``coverage_drop``, ``detail_loss``, ``jump_error_increase_px``,
        ``preprocess_s_per_mpx``, ``total_s_per_mpx``, ``feasible`` and ``violations``.
    """
    rm = [m["rmse_px"] for m in per_case]
    rb = [m["rmse_px"] for m in baseline]
    sm = [m.get("strain_rmse", np.inf) for m in per_case]
    sb = [m.get("strain_rmse", np.inf) for m in baseline]
    rd = _case_ratios(rm, rb)
    rs = _case_ratios(sm, sb)
    d, s = _geomean(rd), _geomean(rs)
    finite = np.isfinite(d) and np.isfinite(s)
    out: dict[str, Any] = {
        "disp_ratio": d,
        "strain_ratio": s,
        "objective": float(math.exp(cfg.w_disp * math.log(d) + cfg.w_strain * math.log(s)))
        if finite
        else np.inf,
        "case_ratios": rd.tolist(),
        "n_cases_scored": int(np.sum(~np.isnan(rd))),
    }
    violations = []
    cov = float(
        np.mean([m["valid_fraction"] for m in baseline])
        - np.mean([m["valid_fraction"] for m in per_case])
    )
    out["coverage_drop"] = cov
    if cov > cfg.coverage_tolerance:
        violations.append(f"valid-point fraction drops by {100 * cov:.1f} %")
    if all("sine_recovery" in m for m in per_case + baseline):
        loss = float(
            np.mean([abs(m["sine_recovery"] - 1) for m in per_case])
            - np.mean([abs(m["sine_recovery"] - 1) for m in baseline])
        )
        out["detail_loss"] = loss
        if loss > cfg.detail_tolerance:
            violations.append(
                f"known sinusoidal deformation recovered {100 * loss:.1f} % worse (flattening)"
            )
    if all("jump_error_px" in m for m in per_case + baseline):
        inc = float(
            np.mean([m["jump_error_px"] for m in per_case])
            - np.mean([m["jump_error_px"] for m in baseline])
        )
        out["jump_error_increase_px"] = inc
        if inc > cfg.jump_tolerance_px:
            violations.append(f"crack jump error grows by {inc:.2f} px")
    per_mpx = float(np.mean([m["preprocess_s"] / max(m["megapixels"], 1e-9) for m in per_case]))
    out["preprocess_s_per_mpx"] = per_mpx
    out["total_s_per_mpx"] = float(
        np.mean(
            [(m["preprocess_s"] + m["estimate_s"]) / max(m["megapixels"], 1e-9) for m in per_case]
        )
    )
    out["estimate_s_mean"] = float(np.mean([m["estimate_s"] for m in per_case]))
    if cfg.max_preprocess_s_per_mpx is not None and per_mpx > cfg.max_preprocess_s_per_mpx:
        violations.append(f"preprocessing {per_mpx:.2f} s/Mpx exceeds the budget")
    if not finite:
        violations.append("non-finite errors")
    out["rmse_mean_px"] = float(np.mean(rm))
    out["strain_rmse_mean"] = float(np.mean(sm))
    out["valid_fraction_mean"] = float(np.mean([m["valid_fraction"] for m in per_case]))
    out["feasible"] = not violations
    out["violations"] = violations
    return out


# --------------------------------------------------------------------------------------------
# Trials and results
# --------------------------------------------------------------------------------------------


@dataclass
class Trial:
    """One evaluated pipeline."""

    trial_id: int
    stage: str
    pipeline: Pipeline
    score: dict[str, Any]
    per_case: list[dict[str, Any]]
    seconds: float

    @property
    def objective(self) -> float:
        """Objective (inf if not finite)."""
        return float(self.score["objective"])

    @property
    def feasible(self) -> bool:
        """No constraint violated."""
        return bool(self.score["feasible"])

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return jsonable(
            {
                "trial_id": self.trial_id,
                "stage": self.stage,
                "pipeline": self.pipeline.to_dict(),
                "score": self.score,
                "per_case": self.per_case,
                "seconds": self.seconds,
            }
        )


@dataclass
class OptimizationResult:
    """Outcome of :meth:`StagedOptimizer.run`.

    Attributes
    ----------
    trials : list of Trial
        All evaluated pipelines in order (the optimisation history).
    baseline : Trial
        The baseline (no preprocessing, or the mandatory prefix).
    best : Trial
        Feasible trial with the lowest objective (the baseline if nothing is better).
    selected : Trial
        Runtime-aware choice among near-best feasible trials.
    rejected : dict
        Operator name -> reason for rejection in screening.
    survivors : list of str
        Operators that passed screening.
    pareto : list of int
        Trial ids on the objective/runtime Pareto front (feasible trials).
    budget_note : str
        Empty, or which stage was cut short by the budget.
    seconds : float
        Total optimisation time.
    """

    trials: list[Trial]
    baseline: Trial
    best: Trial
    selected: Trial
    rejected: dict[str, str]
    survivors: list[str]
    pareto: list[int]
    budget_note: str
    seconds: float
    space: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return jsonable(
            {
                "baseline": self.baseline.to_dict(),
                "best": self.best.to_dict(),
                "selected": self.selected.to_dict(),
                "rejected": self.rejected,
                "survivors": self.survivors,
                "pareto": self.pareto,
                "budget_note": self.budget_note,
                "seconds": self.seconds,
                "n_trials": len(self.trials),
                "trials": [t.to_dict() for t in self.trials],
                "space": self.space,
            }
        )

    def table(self) -> list[dict[str, Any]]:
        """Compact rows (trial, stage, label, objective, ratios, feasibility) for display."""
        return [
            {
                "trial": t.trial_id,
                "stage": t.stage,
                "pipeline": t.pipeline.label(),
                "objective": t.objective,
                "disp_ratio": t.score.get("disp_ratio"),
                "strain_ratio": t.score.get("strain_ratio"),
                "feasible": t.feasible,
                "preprocess_s_per_mpx": t.score.get("preprocess_s_per_mpx"),
                "violations": "; ".join(t.score.get("violations", [])),
            }
            for t in self.trials
        ]


def pareto_front(trials: Sequence[Trial]) -> list[int]:
    """Ids of feasible trials not dominated in (objective, total time per Mpx).

    Total time = preprocessing + displacement estimation, so that operators which make the
    estimator cheaper (rescaling) are credited.
    """
    pts = [
        (t.trial_id, t.objective, t.score["total_s_per_mpx"])
        for t in trials
        if t.feasible and np.isfinite(t.objective)
    ]
    front = []
    for tid, j, rt in pts:
        dominated = any((j2 <= j and r2 <= rt) and (j2 < j or r2 < rt) for _, j2, r2 in pts)
        if not dominated:
            front.append(tid)
    return front


#: Linear shift-invariant filters commute (up to border effects): one order suffices.
LINEAR_SHIFT_INVARIANT = frozenset({"gaussian", "lowpass", "bandpass", "background", "unsharp"})


def _category_rank(name: str) -> int:
    return CATEGORY_ORDER.index(get_operator(name).category)


def _allowed_orders(specs: Sequence[OpSpec]) -> list[tuple[OpSpec, ...]]:
    """Orders of a combination worth evaluating.

    Rules: registration first; sharpening last (sharpening before denoising is pointless);
    commuting linear shift-invariant filters only in the canonical category order; every other
    order (e.g. denoise before or after rescale, CLAHE before or after denoising) is tried,
    because the processing order is part of the search.
    """
    from rficlib.prep.pipeline import REGISTRATION_OPS

    canonical = tuple(sorted(specs, key=lambda s: (_category_rank(s.name), s.name)))
    orders: list[tuple[OpSpec, ...]] = []
    for perm in itertools.permutations(specs):
        names = [s.name for s in perm]
        if any(n in REGISTRATION_OPS for n in names[1:]):
            continue
        if any(get_operator(n).category == "sharpen" for n in names[:-1]):
            continue
        if all(n in LINEAR_SHIFT_INVARIANT for n in names) and perm != canonical:
            continue
        if perm not in orders:
            orders.append(perm)
    return orders


#: Roles of operator categories for choosing complementary combination partners.
ROLES = {"denoise": "smoothing", "frequency": "smoothing"}


def _diverse_top(survivors: Sequence[str], k: int) -> list[str]:
    """Up to ``k`` survivors (sorted best first): the best of each role, then the next best."""
    chosen: list[str] = []
    roles: set[str] = set()
    for name in survivors:
        cat = get_operator(name).category
        role = ROLES.get(cat, cat)
        if role not in roles:
            chosen.append(name)
            roles.add(role)
    chosen += [n for n in survivors if n not in chosen]
    top = chosen[:k]
    return sorted(top, key=list(survivors).index)


# --------------------------------------------------------------------------------------------
# Optimiser
# --------------------------------------------------------------------------------------------


class BudgetExhausted(Exception):
    """Raised internally when the evaluation or time budget is used up."""


class StagedOptimizer:
    """Hierarchical, budgeted search over preprocessing pipelines.

    Parameters
    ----------
    evaluator : PipelineEvaluator
        Scores pipelines on calibration cases.
    space : SearchSpace
        Candidates and ranges.
    objective : ObjectiveConfig
        Objective weights and constraints.
    budget : Budget
        Evaluation and time limits.
    seed : int
        Seed of the refinement sampler.
    use_optuna : bool
        Use Optuna's TPE sampler for stage 4 (else a deterministic coordinate search).
    runtime_epsilon : float
        Relative objective tolerance of the runtime-aware selection.
    speedup_margin : float
        Relative total-time reduction needed to prefer a faster near-best trial.
    harm_step : float
        Screening stops an operator's grid when a stronger setting is worse than no
        preprocessing and worse than the operator's best setting by more than this.
    progress : callable, optional
        Called with each new :class:`Trial`.
    """

    def __init__(
        self,
        evaluator: PipelineEvaluator,
        space: SearchSpace,
        objective: ObjectiveConfig | None = None,
        budget: Budget | None = None,
        seed: int = 0,
        use_optuna: bool = True,
        runtime_epsilon: float = 0.02,
        speedup_margin: float = 0.3,
        harm_step: float = 0.01,
        progress: Callable[[Trial], None] | None = None,
    ):
        self.evaluator = evaluator
        self.space = space
        self.cfg = objective or ObjectiveConfig()
        self.budget = budget or Budget()
        self.seed = seed
        self.use_optuna = use_optuna
        self.runtime_epsilon = runtime_epsilon
        self.speedup_margin = speedup_margin
        self.harm_step = harm_step
        self.progress = progress
        self.trials: list[Trial] = []
        self._by_key: dict[str, Trial] = {}
        self._t0 = 0.0
        self._baseline_cases: list[dict[str, Any]] | None = None

    # ---- bookkeeping ---------------------------------------------------------------------

    def _check_budget(self, pipeline: Pipeline) -> None:
        if self.evaluator.is_cached(pipeline):
            return
        if self.evaluator.n_evaluations >= self.budget.max_evaluations:
            raise BudgetExhausted("evaluation budget")
        if time.perf_counter() - self._t0 > self.budget.max_seconds:
            raise BudgetExhausted("time budget")

    def evaluate(self, pipeline: Pipeline, stage: str, force: bool = False) -> Trial:
        """Evaluate (or fetch) a pipeline and record it as a trial.

        ``force`` bypasses the budget (used for the baseline, which is always evaluated).
        Pipelines that violate the ordering rules or fail numerically become infeasible trials
        with the reason recorded, instead of aborting the search.
        """
        full = Pipeline([*self.space.prefix, *pipeline.steps])
        key = full.key()
        if key in self._by_key:
            return self._by_key[key]
        if not force:
            self._check_budget(full)
        t0 = time.perf_counter()
        problems = full.validate(max_steps=len(self.space.prefix) + self.space.max_steps)
        try:
            if problems:
                raise ValueError("; ".join(problems))
            per_case = self.evaluator.evaluate(full)
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as err:
            if stage == "baseline":
                raise
            sc = {
                "objective": np.inf,
                "feasible": False,
                "violations": [f"failed: {err}"],
                "preprocess_s_per_mpx": np.inf,
                "total_s_per_mpx": np.inf,
            }
            trial = Trial(len(self.trials), stage, full, sc, [], time.perf_counter() - t0)
            self.trials.append(trial)
            self._by_key[key] = trial
            log.info("trial %d [%s] %s failed: %s", trial.trial_id, stage, full.label(), err)
            return trial
        base = self._baseline_cases if self._baseline_cases is not None else per_case
        trial = Trial(
            len(self.trials),
            stage,
            full,
            score(per_case, base, self.cfg),
            per_case,
            time.perf_counter() - t0,
        )
        self.trials.append(trial)
        self._by_key[key] = trial
        log.info(
            "trial %d [%s] %s: J=%.4f %s",
            trial.trial_id,
            stage,
            full.label(),
            trial.objective,
            "" if trial.feasible else trial.score["violations"],
        )
        if self.progress is not None:
            self.progress(trial)
        return trial

    # ---- stages --------------------------------------------------------------------------

    def run(self) -> OptimizationResult:
        """Run stages 1-4 and the runtime-aware selection."""
        self._t0 = time.perf_counter()
        budget_note = ""
        baseline = self.evaluate(Pipeline(), "baseline", force=True)
        self._baseline_cases = baseline.per_case
        rejected: dict[str, str] = {}
        best_setting: dict[str, Trial] = {}
        try:
            # Stage 2: screening in two passes, so that a small budget is not spent on the
            # grids of the first candidates. Pass 1 evaluates the first (mildest) setting of
            # every candidate; pass 2 continues the grids of the candidates in the order of
            # their pass-1 result and stops a grid once harm grows with strength.
            names = [n for n in self.space.screening if n != "identity"]
            first: dict[str, Trial] = {}
            for name in names:
                grid = self.space.screening[name]
                if grid:
                    first[name] = self._screen(name, grid[0], best_setting)
            order = sorted(first, key=lambda n: (not first[n].feasible, first[n].objective))
            for name in order:
                if self._mildest_clearly_harmful(first[name]):
                    continue
                for params in self.space.screening[name][1:]:
                    trial = self._screen(name, params, best_setting)
                    best_j = best_setting[name].objective if name in best_setting else math.inf
                    if not trial.feasible or (
                        trial.objective > 1.0 and trial.objective > best_j + self.harm_step
                    ):
                        break
            for name in names:
                screened = [
                    t
                    for t in self.trials
                    if t.stage == "screening" and t.pipeline.steps[-1].name == name
                ]
                if not screened:
                    continue
                if name not in best_setting:
                    reasons = sorted({v for t in screened for v in t.score["violations"]})
                    rejected[name] = (
                        "infeasible: " + "; ".join(reasons) if reasons else "infeasible"
                    )
                elif best_setting[name].objective > 1 - self.space.min_screen_gain:
                    rejected[name] = (
                        f"no gain: best J = {best_setting[name].objective:.3f} "
                        f"(needs <= {1 - self.space.min_screen_gain:.3f})"
                    )
            survivors = sorted(
                (n for n in best_setting if n not in rejected),
                key=lambda n: best_setting[n].objective,
            )
            # Stage 3: combinations of the best settings of the top survivors, chosen for
            # diversity (best survivor of each role first), so that near-ties among redundant
            # smoothing filters do not crowd out complementary operators
            top = _diverse_top(survivors, self.space.top_k)
            for r in range(2, min(self.space.max_steps, len(top)) + 1):
                for combo in itertools.combinations(top, r):
                    if sum(get_operator(n).category == "spatial" for n in combo) > 1:
                        continue
                    specs = [best_setting[n].pipeline.steps[-1] for n in combo]
                    for order in _allowed_orders(specs):
                        self.evaluate(Pipeline(order), "combination")
            # Stage 4: refinement of the best structures built from survivors
            structures = self._best_structures(n=2, allowed=set(survivors))
            for trial in structures:
                self._refine(trial)
        except BudgetExhausted as err:
            budget_note = f"stopped early: {err}"
            log.warning("optimisation %s", budget_note)
            for name in self.space.screening:
                if name == "identity" or name in rejected or name in best_setting:
                    continue
                if not any(
                    t.stage == "screening" and t.pipeline.steps[-1].name == name
                    for t in self.trials
                ):
                    rejected[name] = "not screened: budget exhausted"
        survivors = sorted(
            (n for n in best_setting if n not in rejected), key=lambda n: best_setting[n].objective
        )
        feasible = [t for t in self.trials if t.feasible and np.isfinite(t.objective)]
        best = (
            min(feasible, key=lambda t: (t.objective, t.pipeline.n_steps)) if feasible else baseline
        )
        selected = self._select(feasible, best, baseline)
        return OptimizationResult(
            trials=self.trials,
            baseline=baseline,
            best=best,
            selected=selected,
            rejected=rejected,
            survivors=survivors,
            pareto=pareto_front(self.trials),
            budget_note=budget_note,
            seconds=time.perf_counter() - self._t0,
            space=self.space.to_dict(),
        )

    def _screen(self, name: str, params: dict[str, Any], best: dict[str, Trial]) -> Trial:
        """Evaluate one single-operator setting and keep the best feasible one per operator."""
        trial = self.evaluate(Pipeline([OpSpec.create(name, **params)]), "screening")
        if trial.feasible and (name not in best or trial.objective < best[name].objective):
            best[name] = trial
        return trial

    @staticmethod
    def _mildest_clearly_harmful(trial: Trial) -> bool:
        """Whether the mildest setting already failed, or worsened J by more than 10 %."""
        failed = any(v.startswith("failed") for v in trial.score.get("violations", []))
        return (not trial.feasible and failed) or trial.objective > 1.10

    def _best_structures(self, n: int, allowed: set[str]) -> list[Trial]:
        """Best feasible trial per distinct structure (operator names), survivors only."""
        best: dict[tuple[str, ...], Trial] = {}
        for t in self.trials:
            if not t.feasible or t.stage == "baseline" or t.objective >= 1.0:
                continue
            key = tuple(s.name for s in t.pipeline.steps[len(self.space.prefix) :])
            if not key or not set(key) <= allowed:
                continue
            if key not in best or t.objective < best[key].objective:
                best[key] = t
        return sorted(best.values(), key=lambda t: t.objective)[:n]

    def _tunable(
        self, steps: Sequence[OpSpec]
    ) -> list[tuple[int, str, tuple[float, float, bool], str]]:
        out = []
        for i, s in enumerate(steps):
            for pname, rng in self.space.refine.get(s.name, {}).items():
                kind = get_operator(s.name).param(pname).kind
                out.append((i, pname, rng, kind))
        return out

    def _refine(self, start: Trial) -> None:
        steps = list(start.pipeline.steps[len(self.space.prefix) :])
        tunable = self._tunable(steps)
        if not tunable or self.budget.refine_trials <= 0:
            return
        if self.use_optuna:
            self._refine_optuna(steps, tunable)
        else:
            self._refine_coordinate(steps, tunable)

    def _build(self, steps: Sequence[OpSpec], values: dict[tuple[int, str], float]) -> Pipeline:
        new = []
        for i, s in enumerate(steps):
            upd = {p: v for (j, p), v in values.items() if j == i}
            new.append(s.with_params(**upd) if upd else s)
        return Pipeline(new)

    def _refine_optuna(self, steps: list[OpSpec], tunable) -> None:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=optuna.exceptions.ExperimentalWarning)
            sampler = optuna.samplers.TPESampler(
                seed=self.seed,
                n_startup_trials=max(3, self.budget.refine_trials // 3),
                multivariate=True,
            )
        study = optuna.create_study(direction="minimize", sampler=sampler)
        start = {f"{i}:{p}": steps[i].kwargs[p] for i, p, _, _ in tunable}
        study.enqueue_trial(start)

        def objective(trial: optuna.Trial) -> float:
            values = {}
            for i, p, (lo, hi, logscale), kind in tunable:
                name = f"{i}:{p}"
                if kind == "int":
                    values[(i, p)] = trial.suggest_int(name, int(lo), int(hi), log=logscale)
                else:
                    values[(i, p)] = trial.suggest_float(name, lo, hi, log=logscale)
            try:
                t = self.evaluate(self._build(steps, values), "refinement")
            except BudgetExhausted as err:  # end the study quietly; run() handles the budget
                exhausted.append(err)
                trial.study.stop()
                raise optuna.TrialPruned() from None
            # infeasible trials are penalised but stay comparable; cap infinite values
            return float(min(t.objective + (0.0 if t.feasible else 1.0), 1e6))

        exhausted: list[BudgetExhausted] = []
        study.optimize(
            objective, n_trials=self.budget.refine_trials, catch=(ValueError, FloatingPointError)
        )
        if exhausted:
            raise exhausted[0]

    def _refine_coordinate(self, steps: list[OpSpec], tunable) -> None:
        current = {(i, p): float(steps[i].kwargs[p]) for i, p, _, _ in tunable}
        best = self.evaluate(self._build(steps, current), "refinement")
        factor = 1.5
        used = 0
        while used < self.budget.refine_trials and factor > 1.05:
            improved = False
            for i, p, (lo, hi, logscale), kind in tunable:
                for direction in (1 / factor, factor):
                    if used >= self.budget.refine_trials:
                        break
                    val = current[(i, p)]
                    cand = (
                        val * direction
                        if logscale or val > 0
                        else val + (hi - lo) * (direction - 1)
                    )
                    cand = float(np.clip(cand, lo, hi))
                    if kind == "int":
                        cand = float(round(cand))
                    if cand == val:
                        continue
                    trial_vals = {**current, (i, p): cand}
                    t = self.evaluate(self._build(steps, trial_vals), "refinement")
                    used += 1
                    if t.feasible and t.objective < best.objective:
                        best, current, improved = t, trial_vals, True
            if not improved:
                factor = math.sqrt(factor)

    def _select(self, feasible: list[Trial], best: Trial, baseline: Trial) -> Trial:
        """Runtime- and complexity-aware choice among near-best feasible trials.

        Among trials within ``runtime_epsilon`` of the best objective, the simplest (fewest
        steps, then lowest objective) is preferred, so no preprocessing wins whenever the gain
        is marginal. A different near-best trial replaces it only if it is clearly faster
        (total time per Mpx at least ``1 - speedup_margin`` lower). The margin keeps the choice
        stable against run-to-run timing noise.
        """
        if not feasible:
            return baseline
        limit = best.objective * (1 + self.runtime_epsilon)
        near = sorted(
            (t for t in feasible if t.objective <= limit),
            key=lambda t: (t.pipeline.n_steps, t.objective),
        )
        choice = near[0]
        allowed = [
            t for t in near if t.objective <= baseline.objective * (1 + self.cfg.speed_tradeoff)
        ]
        if allowed:
            fastest = min(allowed, key=lambda t: t.score["total_s_per_mpx"])
            if (
                fastest.score["total_s_per_mpx"]
                < (1 - self.speedup_margin) * choice.score["total_s_per_mpx"]
            ):
                choice = fastest
        return choice


# --------------------------------------------------------------------------------------------
# Validation on held-out cases and decision
# --------------------------------------------------------------------------------------------


@dataclass
class DecisionConfig:
    """Rules for accepting a pipeline over no preprocessing (applied to held-out cases).

    Attributes
    ----------
    min_rel_gain : float
        Required improvement of the geometric-mean objective (``J <= 1 - min_rel_gain``).
    require_ci_below_one : bool
        Also require the upper bound of the bootstrap 95 % interval of the displacement-error
        ratio to be below 1 (consistent improvement, not a fluctuation).
    min_fraction_improved : float
        Fraction of held-out cases whose displacement error must improve.
    max_case_degradation : float
        No held-out case may get worse by more than this relative amount.
    n_bootstrap : int
        Bootstrap resamples for the confidence interval of the objective.
    """

    min_rel_gain: float = 0.03
    require_ci_below_one: bool = True
    min_fraction_improved: float = 0.75
    max_case_degradation: float = 0.10
    n_bootstrap: int = 2000


def validate_on_holdout(
    evaluator: PipelineEvaluator,
    candidate: Pipeline,
    objective: ObjectiveConfig | None = None,
    baseline: Pipeline | None = None,
    seed: int = 0,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Score a candidate against the baseline on held-out cases (never used in the search).

    Returns
    -------
    dict
        ``score`` (as :func:`score`), per-case ratios, fraction of cases improved, a bootstrap
        95 % interval of the displacement ratio, a one-sided sign-test p-value and the raw
        per-case metrics of candidate and baseline.
    """
    cfg = objective or ObjectiveConfig()
    base_p = baseline or Pipeline()
    base = evaluator.evaluate(base_p)
    cand = evaluator.evaluate(candidate)
    sc = score(cand, base, cfg)
    ratios = np.asarray(sc["case_ratios"], dtype=float)
    finite = np.isfinite(ratios)
    rng = np.random.default_rng(seed)
    lo = hi = float("nan")
    if finite.sum() >= 2:
        logs = np.log(np.maximum(ratios[finite], 1e-9))
        boots = np.exp(rng.choice(logs, (n_bootstrap, logs.size), replace=True).mean(axis=1))
        lo, hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    improved = int(np.sum(ratios[finite] < 1.0))
    n = int(finite.sum())
    # one-sided sign test: P(X >= improved | p = 0.5)
    p_sign = (
        float(sum(math.comb(n, k) for k in range(improved, n + 1)) / 2**n) if n else float("nan")
    )
    return jsonable(
        {
            "kind": "synthetic_ground_truth",
            "split": evaluator.cases[0].split,
            "n_cases": len(evaluator.cases),
            "candidate": candidate.to_dict(),
            "baseline": base_p.to_dict(),
            "score": sc,
            "case_ratios": ratios.tolist(),
            "fraction_improved": improved / n if n else float("nan"),
            "disp_ratio_ci95": [lo, hi],
            "sign_test_p": p_sign,
            "candidate_cases": cand,
            "baseline_cases": base,
        }
    )


def decide(validation: dict[str, Any], cfg: DecisionConfig | None = None) -> dict[str, Any]:
    """Accept the candidate only with a validated, consistent improvement.

    Returns
    -------
    dict
        ``accept`` (bool) and ``reasons`` (list of str, the checks that passed or failed).
    """
    cfg = cfg or DecisionConfig()
    sc = validation["score"]
    reasons, ok = [], True
    if validation["candidate"]["steps"] == validation["baseline"]["steps"]:
        return {
            "accept": False,
            "reasons": ["candidate equals the baseline (no preprocessing selected)"],
        }
    j = sc["objective"]
    if not (np.isfinite(j) and j <= 1 - cfg.min_rel_gain):
        ok = False
        reasons.append(
            f"held-out objective J = {j:.3f} does not reach the required {1 - cfg.min_rel_gain:.3f}"
        )
    else:
        reasons.append(f"held-out objective J = {j:.3f} <= {1 - cfg.min_rel_gain:.3f}")
    hi = validation["disp_ratio_ci95"][1]  # None (JSON for NaN) with fewer than 2 cases
    hi = float("nan") if hi is None else float(hi)
    if cfg.require_ci_below_one:
        if not np.isfinite(hi):
            ok = False
            reasons.append("no bootstrap interval (fewer than 2 finite held-out cases)")
        elif hi >= 1.0:
            ok = False
            reasons.append(
                f"bootstrap 95 % interval of the error ratio reaches {hi:.3f} (not below 1)"
            )
        else:
            reasons.append(f"bootstrap 95 % interval of the error ratio below 1 (upper {hi:.3f})")
    frac = validation["fraction_improved"]
    frac = float("nan") if frac is None else float(frac)
    if not (frac >= cfg.min_fraction_improved):
        ok = False
        reasons.append(
            f"only {100 * frac:.0f} % of held-out cases improved (needs "
            f"{100 * cfg.min_fraction_improved:.0f} %)"
        )
    else:
        reasons.append(f"{100 * frac:.0f} % of held-out cases improved")
    ratios = np.asarray(validation["case_ratios"], dtype=float)
    scored = ratios[~np.isnan(ratios)]
    worst = float(scored.max()) if scored.size else np.inf
    if worst > 1 + cfg.max_case_degradation:
        ok = False
        reasons.append(f"worst held-out case degrades by {100 * (worst - 1):.0f} %")
    if not sc["feasible"]:
        ok = False
        reasons.append("held-out constraints violated: " + "; ".join(sc["violations"]))
    return {"accept": ok, "reasons": reasons}
