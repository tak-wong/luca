"""Synthetic benchmark of the preprocessing agent (Phase 4: beneficial vs harmful preprocessing).

Each *scenario* is a generating process with exact ground truth (analytic dot pattern, random
smooth or cracked field, defined degradations). For every scenario and estimator the agent

1. diagnoses a separate demonstration pair of the scenario (split ``demo``),
2. searches on calibration cases, decides on validation cases, and
3. is scored once on test cases that neither the search nor the decision saw.

The same test cases also score fixed *reference strategies* (manual choices such as Gaussian
smoothing, CLAHE or sharpening), so that beneficial and harmful preprocessing can be told apart
for each estimator. All numbers are synthetic-ground-truth results, not experimental findings.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from rficlib.prep.agent import PreprocessingAgent
from rficlib.prep.config import AgentConfig
from rficlib.prep.data import jsonable
from rficlib.prep.estimators import DisplacementEstimator
from rficlib.prep.optimize import StagedOptimizer, decide, score, validate_on_holdout
from rficlib.prep.pipeline import Pipeline
from rficlib.prep.synthetic import SyntheticCase, make_dot_case

#: Generating processes (keyword arguments of :func:`rficlib.prep.synthetic.make_dot_case`).
SCENARIOS: dict[str, dict[str, Any]] = {
    "low_noise": {"noise_sigma": 2.0},
    "high_noise": {"noise_sigma": 14.0},
    "intensity_change": {"noise_sigma": 4.0, "gain_cur": 1.25, "offset_cur": 15.0},
    "blur_mismatch": {"noise_sigma": 4.0, "blur_cur_px": 1.2},
    "crack": {"noise_sigma": 8.0, "family": "crack"},
    "scan_noise": {"noise_sigma": 10.0, "noise_corr_xy_px": (0.8, 0.0)},
}

#: Fixed manual strategies scored on the test split of every scenario.
REFERENCE_STRATEGIES: dict[str, list[Any]] = {
    "identity": [],
    "gaussian_1.0": [("gaussian", {"sigma_px": 1.0})],
    "gaussian_2.0": [("gaussian", {"sigma_px": 2.0})],
    "nl_means": [("nl_means", {"h_rel": 0.9})],
    "clahe": [("clahe", {})],
    "unsharp": [("unsharp", {"radius_px": 1.0, "amount": 0.6})],
    "normalize": [("normalize", {"mode": "per_image"})],
    "hist_match": [("hist_match", {})],
    "match_blur": [("match_blur", {})],
    "rescale_2": [("rescale", {"factor": 2.0})],
}


def scenario_cases(
    name: str, split: str, n: int, shape: tuple[int, int], base_seed: int = 0
) -> list[SyntheticCase]:
    """Cases of one scenario and split (seeds derived from scenario, split and index)."""
    kwargs = dict(SCENARIOS[name])
    seed = base_seed + 1000 * (list(SCENARIOS).index(name) + 1)
    return [
        make_dot_case(f"{name}-{split}-{i:03d}", split, i, shape=shape, base_seed=seed, **kwargs)
        for i in range(n)
    ]


def run_scenario(
    name: str,
    estimator: DisplacementEstimator,
    config: AgentConfig | None = None,
    shape: tuple[int, int] = (256, 256),
    n_calibration: int = 4,
    n_validation: int = 4,
    n_test: int = 6,
    base_seed: int = 0,
    details: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Diagnose, search, decide and test one scenario for one estimator.

    Returns
    -------
    dict
        Diagnosis summary, optimisation summary, validation, decision, test result of the
        chosen pipeline and test scores of all :data:`REFERENCE_STRATEGIES`
        (``kind = "synthetic_ground_truth"``). With ``details=True`` a second dict holds the
        objects (``diagnosis``, ``optimization``, ``validation``, ``test``) for plotting.
    """
    cfg = config or AgentConfig()
    t0 = time.perf_counter()
    agent = PreprocessingAgent(cfg, estimator)
    demo = scenario_cases(name, "demo", 1, shape, base_seed)[0].as_pair()
    report = agent.inspect(demo)
    diag = agent.diagnose(demo, report)
    cases = {
        split: scenario_cases(name, split, n, shape, base_seed)
        for split, n in (
            ("calibration", n_calibration),
            ("validation", n_validation),
            ("test", n_test),
        )
    }
    baseline = Pipeline(diag.prefix)
    optimizer = StagedOptimizer(
        agent.evaluator(cases["calibration"]),
        diag.search_space(cfg.search),
        cfg.objective,
        cfg.budget,
        seed=cfg.seed,
        use_optuna=cfg.search.use_optuna,
    )
    opt = optimizer.run()
    candidate = opt.selected.pipeline
    validation = validate_on_holdout(
        agent.evaluator(cases["validation"]), candidate, cfg.objective, baseline, seed=cfg.seed
    )
    decision = decide(validation, cfg.decision)
    chosen = candidate if decision["accept"] else baseline
    test_ev = agent.evaluator(cases["test"])
    test = validate_on_holdout(test_ev, chosen, cfg.objective, baseline, seed=cfg.seed)
    base_cases = test_ev.evaluate(baseline)
    references = {}
    for key, steps in REFERENCE_STRATEGIES.items():
        p = Pipeline([*baseline.steps, *Pipeline(steps).steps])
        sc = score(test_ev.evaluate(p), base_cases, cfg.objective)
        references[key] = {
            "pipeline": p.label(),
            "objective": sc["objective"],
            "disp_ratio": sc["disp_ratio"],
            "strain_ratio": sc["strain_ratio"],
            "feasible": sc["feasible"],
            "violations": sc["violations"],
        }
    summary = jsonable(
        {
            "kind": "synthetic_ground_truth",
            "scenario": name,
            "scenario_params": SCENARIOS[name],
            "estimator": estimator.describe(),
            "shape": list(shape),
            "n_cases": {k: len(v) for k, v in cases.items()},
            "diagnosis": {
                "findings": [f.code for f in diag.findings],
                "candidates": diag.candidates,
                "prefix": [s.label() for s in diag.prefix],
            },
            "optimization": {
                "baseline_rmse_px": opt.baseline.score["rmse_mean_px"],
                "best": opt.best.pipeline.label(),
                "best_objective": opt.best.objective,
                "selected": candidate.label(),
                "selected_objective": opt.selected.objective,
                "rejected": opt.rejected,
                "n_trials": len(opt.trials),
                "seconds": opt.seconds,
            },
            "validation": {
                k: validation[k]
                for k in ("score", "case_ratios", "fraction_improved", "disp_ratio_ci95")
            },
            "decision": decision,
            "chosen": chosen.label(),
            "test": {
                k: test[k] for k in ("score", "case_ratios", "fraction_improved", "disp_ratio_ci95")
            },
            "test_baseline_rmse_px": float(np.mean([m["rmse_px"] for m in base_cases])),
            "references": references,
            "seconds": time.perf_counter() - t0,
        }
    )
    if details:
        objects = {"diagnosis": diag, "optimization": opt, "validation": validation, "test": test}
        return summary, objects
    return summary


def summary_markdown(
    results: list[dict[str, Any]], failures: list[dict[str, Any]] | None = None
) -> str:
    """Markdown tables of a benchmark run (objective J on the test split; < 1 is better).

    ``failures`` (scenario, estimator, error) are listed in a separate section.
    """
    lines = [
        "# Synthetic benchmark of the preprocessing agent",
        "",
        "All values are synthetic-ground-truth results on test cases that neither the search nor "
        "the accept decision saw. J = geometric mean of (displacement RMSE ratio^0.7 x strain RMSE "
        "ratio^0.3) against no preprocessing; J < 1 is better; `*` marks a constraint violation "
        "(coverage, detail flattening, crack jump or runtime).",
        "",
        "## Agent decisions",
        "",
        "| scenario | estimator | baseline RMSE (px) | chosen pipeline | accepted | J test | "
        "disp. ratio test | 95 % CI |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        t = r["test"]["score"]
        ci = r["test"]["disp_ratio_ci95"]
        accepted = "yes" if r["decision"]["accept"] else "no"
        lines.append(
            f"| {r['scenario']} | {r['estimator']['name']} | {r['test_baseline_rmse_px']:.4f} | "
            f"`{r['chosen']}` | {accepted} | {t['objective']:.3f} | "
            f"{t['disp_ratio']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |"
        )
    keys = list(REFERENCE_STRATEGIES)
    lines += [
        "",
        "## Fixed reference strategies (J on the test split)",
        "",
        "| scenario | estimator | " + " | ".join(keys) + " |",
        "|---|---|" + "|".join("---" for _ in keys) + "|",
    ]
    for r in results:
        cells = []
        for k in keys:
            ref = r["references"][k]
            j = ref["objective"]
            cells.append(
                ("inf" if not np.isfinite(j) else f"{j:.3f}") + ("" if ref["feasible"] else "*")
            )
        lines.append(f"| {r['scenario']} | {r['estimator']['name']} | " + " | ".join(cells) + " |")
    if failures:
        lines += ["", "## Failed runs", "", "| scenario | estimator | error |", "|---|---|---|"]
        lines += [f"| {f['scenario']} | {f['estimator']} | {f['error']} |" for f in failures]
    lines.append("")
    return "\n".join(lines)
