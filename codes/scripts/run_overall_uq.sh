#!/usr/bin/env bash
# Overall test with all uncertainty stages on both example pairs. Needs a GPU.
#
#   bash codes/scripts/run_overall_uq.sh            # 10 noise draws
#   DRAWS=2 bash codes/scripts/run_overall_uq.sh    # quick trial
#   DEVICE=cuda:1 bash codes/scripts/run_overall_uq.sh
#   MEMBERS=dictr-v2s,raft-large bash codes/scripts/run_overall_uq.sh
#   SELECT=searaft-spring-s bash codes/scripts/run_overall_uq.sh   # model of the final result
#
# Models: MEMBERS, else the selection saved by select_members.py
# (codes/selection/latest.members.txt). Every step uses the same models.
#
# Final result (tif/final, bmp/final): SELECT, else the model with the best round trip.
#
# 1. TIFF pair and 2. BMP pair: full workflow (run_rfic.py) with stages 1 to 4 and the joint
#    propagation of image noise and models.
# 3. Known displacements, without filters and 4. with the filters found in step 1: is the
#    uncertainty an error bar?
# Results: output/runs/overall-<time>/{tif,bmp,check,check-filters}

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source codes/env.sh
set -euo pipefail

draws=${DRAWS:-10}
device=${DEVICE:-cuda}
selection=codes/selection/latest.members.txt
members=${MEMBERS:-}
if [[ -z "$members" ]]; then
    if [[ ! -s "$selection" ]]; then
        echo "$selection is missing; run codes/scripts/select_members.py or set MEMBERS." >&2
        exit 1
    fi
    members=$(tr -d '[:space:]' <"$selection")
fi
choice=()
if [[ -n "${SELECT:-}" ]]; then
    choice=(--select "$SELECT")
fi
data=$RFIC_DATA_ROOT/example
out=output/runs/overall-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"

run() { uv run --project codes python "$@"; }

{
    echo "models: $members; draws: $draws; device: $device"
    echo "=== 1/4 TIFF pair"
    run codes/scripts/run_rfic.py "$data/Referenz oben.tif" "$data/Test 1634N oben.tif" \
        --draws "$draws" --members "$members" --device "$device" --out "$out/tif" \
        "${choice[@]}"
    echo "=== 2/4 BMP pair"
    run codes/scripts/run_rfic.py "$data/Referenz 2500 oben.bmp" "$data/Test 78k oben2500.bmp" \
        --draws "$draws" --members "$members" --device "$device" --out "$out/bmp" \
        "${choice[@]}"
    echo "=== 3/4 known displacements, no filters"
    run codes/scripts/check_field_uq.py --draws "$draws" --members "$members" --device "$device" \
        --out "$out/check"
    echo "=== 4/4 known displacements, filters of the TIFF run"
    run codes/scripts/check_field_uq.py --draws "$draws" --members "$members" --device "$device" \
        --pairs tif --filters-from "$out/tif" --out "$out/check-filters"
    echo "done; results in $out"
} 2>&1 | tee "$out/run.log"
