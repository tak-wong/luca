# shellcheck shell=bash
# LUCA project environment. Keeps the Python interpreter, the uv cache and all tool caches inside
# the repository, so nothing is written to your home directory.
#   source codes/env.sh
# (codes/bootstrap.sh and codes/scripts/run_overall_uq.sh source it themselves.)

RFIC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RFIC_ROOT

# Data root: the folder that holds one subfolder per dataset (`<data root>/<dataset-id>/`) and the
# third-party models (`<data root>/models/<model-id>/`). Default: datasets/ in this repository,
# which contains the example images. Order: codes/env.local.sh (personal, untracked) >
# RFIC_DATA_ROOT already set in the environment > datasets/.
# shellcheck source=/dev/null
[ -f "$RFIC_ROOT/codes/env.local.sh" ] && source "$RFIC_ROOT/codes/env.local.sh"
RFIC_DATA_ROOT="${RFIC_DATA_ROOT:-$RFIC_ROOT/datasets}"
export RFIC_DATA_ROOT

export XDG_CACHE_HOME="$RFIC_ROOT/.cache"                   # generic tool caches (torch hub, …)
export UV_CACHE_DIR="$RFIC_ROOT/.cache/uv"                  # uv package cache
export UV_PYTHON_INSTALL_DIR="$RFIC_ROOT/.cache/uv-python"  # uv-managed interpreters
export UV_PYTHON_PREFERENCE="only-managed"   # use the uv-managed Python in .cache/, not the system one
export UV_PYTHON_DOWNLOADS="manual"          # Python is installed explicitly by bootstrap.sh
export UV_LINK_MODE="copy"                   # cache and venv may sit on different filesystems
# codes/.venv may be a symlink to a larger disk; point uv at the real directory.
if [ -L "$RFIC_ROOT/codes/.venv" ]; then
  UV_PROJECT_ENVIRONMENT="$(readlink -f "$RFIC_ROOT/codes/.venv")"
  export UV_PROJECT_ENVIRONMENT
fi
export MPLCONFIGDIR="$RFIC_ROOT/.cache/matplotlib"   # matplotlib font cache and config
