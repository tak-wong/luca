#!/bin/bash
# Run the inference ensemble (rficlib.ensemble, default members) on both example pairs.
#
# Before submitting, on the login node, from the repository root:
#   uv sync --project codes          # compute nodes may have no network
#   uv run --project codes python codes/scripts/run_ensemble.py --list-members
# Submit from the repository root with a new output folder, for example:
#   OUT_DIR=/path/to/fields/ensemble-$(date +%Y%m%d) sbatch codes/scripts/run_ensemble.slurm
#
# Fill in the TODO lines for your Maxwell account (partition, time limit, GPU request).
#SBATCH --job-name=rfic-ensemble
#SBATCH --partition=TODO
#SBATCH --time=TODO
#SBATCH --nodes=1
#SBATCH --output=rfic-ensemble-%j.log
# TODO: add the GPU request your partition needs (for example --constraint or --gres).

set -euo pipefail
: "${OUT_DIR:?set OUT_DIR to a new folder for the FieldSet files}"
mkdir -p "$OUT_DIR"
source codes/env.sh

# Members whose weights are not staged make the run fail; add --skip-missing to run without them.
run() {
    uv run --project codes --no-sync python codes/scripts/run_ensemble.py --dataset example "$@"
}
run --ref "Referenz oben.tif" --tar "Test 1634N oben.tif" --out "$OUT_DIR/tif.npz"
run --ref "Referenz 2500 oben.bmp" --tar "Test 78k oben2500.bmp" --out "$OUT_DIR/bmp.npz"
