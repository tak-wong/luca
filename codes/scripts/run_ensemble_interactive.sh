#!/bin/bash
# Run the inference ensemble on image pairs on the GPU of an interactive compute node.
#
# Usage (from anywhere; the script works from the repository root):
#   bash codes/scripts/run_ensemble_interactive.sh
#
# Settings (environment variables):
#   PAIRS      comma-separated pair labels from PAIR_TABLE below; default: tif,bmp (example pairs).
#              processed: the preprocessed float TIFF pair in <data root>/prep_results/.
#   MEMBERS    comma-separated member names; default: the list saved by the last
#              codes/scripts/select_members.py run (SELECTION_FILE), so the selection need not
#              be repeated; without that file one primary member per family
#              (dictr-v2s, raft-large, searaft-spring-m).
#              MEMBERS=default runs the ensemble's default set and skips unstaged members.
#   SELECTION_FILE  member list to use by default; default codes/selection/latest.members.txt.
#   DEVICE     auto (least occupied GPU; default), cuda:N, or cpu.
#   OUT_DIR    output folder; default .cache/fields/ensemble-<date>-<time> (gitignored).
#   CROP       "ROW0 COL0 ROWS COLS" to run on a crop only (quick test).
#   OVERWRITE  1 to replace existing .npz files in OUT_DIR.
# Example:
#   PAIRS=processed MEMBERS=dictr-v2s DEVICE=cuda:1 bash codes/scripts/run_ensemble_interactive.sh
#
# Writes OUT_DIR/<label>.npz per pair (rficlib.ensemble.FieldSet) and OUT_DIR/run.log.
# Do not run full images on a login node: this needs a GPU, or DEVICE=cpu with a CROP.

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source codes/env.sh
set -euo pipefail

PAIRS="${PAIRS:-tif,bmp}"
SELECTION_FILE="${SELECTION_FILE:-codes/selection/latest.members.txt}"
if [[ -n "${MEMBERS:-}" ]]; then
  members_from="MEMBERS"
elif [[ -s "$SELECTION_FILE" ]]; then
  MEMBERS="$(tr -d '[:space:]' <"$SELECTION_FILE")"
  members_from="$SELECTION_FILE"
else
  # One primary member per family, chosen by design and training data, not by a selection run:
  # DICTr v2 supervised (newest DICTr, trained on DIC speckle with true displacements), RAFT large
  # (torchvision's default weights, broadest training mix C+T+SKHT), SEA-RAFT M fine-tuned on
  # Spring (larger released model; high-resolution, fine-detail training data).
  MEMBERS="dictr-v2s,raft-large,searaft-spring-m"
  members_from="built-in default (no $SELECTION_FILE)"
fi
DEVICE="${DEVICE:-auto}"
OUT_DIR="${OUT_DIR:-.cache/fields/ensemble-$(date +%Y%m%d-%H%M%S)}"

# label|dataset|reference|deformed|extra run_ensemble.py arguments
PAIR_TABLE=(
  "tif|example|Referenz oben.tif|Test 1634N oben.tif|"
  "bmp|example|Referenz 2500 oben.bmp|Test 78k oben2500.bmp|"
  # float32, data bar already cut off; about 0.1 % of the pixels lie below 0 (down to -37)
  "processed|prep_results|processed_ref.tif|processed_cur.tif|--no-crop-bottom-band --clip-gray"
)
declare -A PAIR_ROW
for row in "${PAIR_TABLE[@]}"; do
  PAIR_ROW[${row%%|*}]="$row"
done
IFS=',' read -r -a selected <<<"$PAIRS"
for label in "${selected[@]}"; do
  if [[ -z "${PAIR_ROW[$label]:-}" ]]; then
    echo "Unknown pair '$label' in PAIRS; choose from: ${PAIR_TABLE[*]%%|*}" >&2
    exit 1
  fi
done

if [[ "$DEVICE" != cpu ]] && ! nvidia-smi -L >/dev/null 2>&1; then
  echo "No GPU visible on $(hostname). Run on a GPU compute node, or set DEVICE=cpu with a CROP." >&2
  exit 1
fi
if [[ "$DEVICE" == cpu && -z "${CROP:-}" ]]; then
  echo "DEVICE=cpu on full images takes very long; set CROP (for example CROP='600 800 768 768')." >&2
  exit 1
fi

args=(--device "$DEVICE")
if [[ "$MEMBERS" == default ]]; then
  args+=(--skip-missing)
else
  args+=(--members "$MEMBERS")
fi
if [[ -n "${CROP:-}" ]]; then
  read -r -a crop <<<"$CROP"
  args+=(--crop "${crop[@]}")
fi
if [[ "${OVERWRITE:-0}" == 1 ]]; then
  args+=(--overwrite)
fi

mkdir -p "$OUT_DIR"
exec > >(tee -a "$OUT_DIR/run.log") 2>&1
echo "$(date -Iseconds) on $(hostname), commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "pairs: $PAIRS; members: $MEMBERS (from $members_from)"
echo "device: $DEVICE; output: $OUT_DIR${CROP:+; crop: $CROP}"
if [[ "$DEVICE" != cpu ]]; then
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
fi

for label in "${selected[@]}"; do
  IFS='|' read -r _ dataset ref tar extra <<<"${PAIR_ROW[$label]}"
  read -r -a extra_args <<<"$extra"
  echo
  echo "=== $label: $dataset/$ref / $tar"
  uv run --project codes python codes/scripts/run_ensemble.py "${args[@]}" --dataset "$dataset" \
    --ref "$ref" --tar "$tar" "${extra_args[@]}" --out "$OUT_DIR/$label.npz"
done
echo
echo "done in ${SECONDS} s; results in $OUT_DIR"
