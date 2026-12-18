#!/usr/bin/env bash
# One-time setup of LUCA on Linux or WSL2. Safe to re-run.
#   bash codes/bootstrap.sh              # Python, codes/.venv, data check, models, tests
#   SKIP_MODELS=1 bash codes/bootstrap.sh  # without downloading the models (~0.7 GB)
# Installs Python and the virtual environment inside the repository (see codes/env.sh).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"

echo "== LUCA setup in $RFIC_ROOT"
case "$RFIC_ROOT" in
  /mnt/[a-z]/*) echo "WARN: the repository is on a Windows drive; WSL is much slower there. Move it under ~." >&2 ;;
esac
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' not found. See https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

echo "-- Data root: $RFIC_DATA_ROOT"
if [ -f "$RFIC_DATA_ROOT/example/SHA256SUMS.sha256" ]; then
  (cd "$RFIC_DATA_ROOT/example" && sha256sum -c SHA256SUMS.sha256)
else
  echo "WARN: no example/ dataset with checksums under $RFIC_DATA_ROOT." >&2
fi

echo "-- Python and virtual environment (several GB: PyTorch with its CUDA libraries)"
(cd "$here" && uv python install)
uv sync --project "$here"

if [ -z "${SKIP_MODELS:-}" ]; then
  echo "-- Third-party models (DICTr, RAFT, SEA-RAFT) into $RFIC_DATA_ROOT/models"
  uv run --project "$here" python "$here/scripts/fetch_models.py"
fi

echo "-- Checks"
uv run --project "$here" python -c \
  'import torch; print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())'
uv run --project "$here" python "$here/scripts/run_ensemble.py" --list-members
uv run --project "$here" pytest "$here" -q

echo
echo "Done. Try: uv run --project codes python codes/scripts/run_rfic.py --help"
