"""Synthetic benchmark: does the agent tell beneficial from harmful preprocessing?

Runs :func:`rficlib.prep.benchmark.run_scenario` for every scenario x estimator and writes
``benchmark.json`` (all numbers) and ``benchmark.md`` (tables) to a new directory.

Examples (from the repository root)::

    # quick interactive check (about 1-3 min on a login node)
    uv run --project codes python codes/scripts/prep_benchmark.py --quick

    # full run, e.g. in a SLURM job (see codes/scripts/slurm/prep_benchmark.sbatch)
    uv run --project codes python codes/scripts/prep_benchmark.py \
        --estimators subset_dic,tvl1,dictr --out .cache/prep_runs/benchmark_full

All results are synthetic ground truth; they are not experimental findings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from rficlib.paths import REPO_ROOT
from rficlib.prep.benchmark import SCENARIOS, run_scenario, summary_markdown
from rficlib.prep.config import AgentConfig, CalibrationConfig
from rficlib.prep.estimators import make_estimator
from rficlib.prep.optimize import Budget
from rficlib.prep.provenance import software_versions, utc_timestamp

ESTIMATOR_PARAMS = {"subset_dic": {"subset_px": 21, "search_px": 6}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--scenarios", default=",".join(SCENARIOS), help="comma-separated scenario names"
    )
    p.add_argument(
        "--estimators", default="subset_dic,tvl1", help="comma-separated estimator names"
    )
    p.add_argument("--shape", type=int, default=256, help="case side (px)")
    p.add_argument("--n-cal", type=int, default=4)
    p.add_argument("--n-val", type=int, default=4)
    p.add_argument("--n-test", type=int, default=6)
    p.add_argument("--budget", type=int, default=40, help="maximum pipelines per search")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--estimator-params",
        type=json.loads,
        default={},
        help='JSON with keyword arguments per estimator, e.g. \'{"dictr": {"model_key": "v2u"}}\'',
    )
    p.add_argument(
        "--quick", action="store_true", help="small cases and budget for interactive runs"
    )
    p.add_argument("--out", type=Path, help="new output directory")
    args = p.parse_args(argv)
    if args.quick:
        args.shape, args.n_cal, args.n_val, args.n_test, args.budget = 192, 3, 3, 4, 20
    cfg = AgentConfig(
        calibration=CalibrationConfig(grid_step_px=16),
        budget=Budget(max_evaluations=args.budget, refine_trials=6),
        seed=args.seed,
    )
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = args.out or REPO_ROOT / ".cache" / "prep_runs" / f"{stamp}-benchmark"
    out.mkdir(parents=True, exist_ok=False)
    meta = {
        "created": utc_timestamp(),
        "software": software_versions(),
        "args": vars(args) | {"out": str(out)},
        "config": cfg.to_dict(),
    }
    results, failures = [], []
    for est_name in args.estimators.split(","):
        params = ESTIMATOR_PARAMS.get(est_name, {}) | args.estimator_params.get(est_name, {})
        for name in args.scenarios.split(","):
            try:
                est = make_estimator(est_name, **params)
                shape = (args.shape, args.shape)
                r = run_scenario(
                    name, est, cfg, shape, args.n_cal, args.n_val, args.n_test, args.seed
                )
            except Exception as exc:  # record and continue with the next scenario
                failures.append(
                    {
                        "scenario": name,
                        "estimator": est_name,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                )
                print(f"{name:17s} {est_name:10s} FAILED: {type(exc).__name__}: {exc}", flush=True)
            else:
                results.append(r)
                j = r["test"]["score"]["objective"]
                print(
                    f"{name:17s} {est_name:10s} chosen={r['chosen']:45s} J_test={j:.3f} "
                    f"({r['seconds']:.0f} s)",
                    flush=True,
                )
            # write after every scenario so that a time limit does not lose finished results
            doc = {"meta": meta, "results": results, "failures": failures}
            (out / "benchmark.json").write_text(json.dumps(doc, indent=1, default=str))
            (out / "benchmark.md").write_text(summary_markdown(results, failures))
    print(f"results in {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
