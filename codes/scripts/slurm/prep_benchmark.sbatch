#!/bin/bash
# Full synthetic benchmark of the preprocessing agent (Phase 4: beneficial vs harmful steps).
# Submit from the repository root (by a human):  sbatch codes/scripts/slurm/prep_benchmark.sbatch
# Results: .cache/prep_runs/benchmark_<jobid>/{classic,dictr}/benchmark.{md,json}
#
#SBATCH --job-name=rfic-prep-bench
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --output=rfic-prep-bench-%j.out
##SBATCH --partition=<partition>  # TODO: set a partition you can use (sinfo -s); GPU for dictr
##SBATCH --constraint=<gpu-type>  # TODO: optional, for the DICTr part

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source codes/env.sh
OUT=".cache/prep_runs/benchmark_${SLURM_JOB_ID:-local}"

# Classical estimators (CPU): 6 scenarios x 2 estimators, 4/4/6 cases of 256 px, 40 evaluations
uv run --project codes python codes/scripts/prep_benchmark.py \
    --estimators subset_dic,tvl1 --out "$OUT/classic"

# Zero-shot DICTr (GPU, staged model; see rficlib.dictr). DICTr infers on 256 px tiles after
# downsampling, so the cases must be larger than 256 px.
uv run --project codes python codes/scripts/prep_benchmark.py \
    --estimators dictr --shape 384 --budget 30 --out "$OUT/dictr" || echo "DICTr part failed"
