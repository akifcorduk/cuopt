#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One probe mode on the 240 benchmark dumps and the 17 local dumps (Mac), in default and in
# primal-only mode, and its comparison with the base mode 0 (run first when it is missing).
#
#   mac_runs.sh <build dir> <runs dir> <label> <mode> [base label] [base mode]
#
# Environment: BENCH (directory of the 240 dumps), LOCAL (directory of the 17 dumps),
# JOBS (default 3). Writes <runs dir>/<set>_<default|primal>_<label>.jsonl and the comparison
# as .txt and .json next to it.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$1"
runs="$2"
label="$3"
mode="$4"
base_label="${5:-base}"
base_mode="${6:-0}"
jobs="${JOBS:-3}"
bench="${BENCH:?directory of the 240 dumps}"
local_dumps="${LOCAL:?directory of the 17 dumps}"
mkdir -p "$runs"

run() {  # <set> <dumps> <default|primal> <label> <mode>
  local out="$runs/$1_$3_$4.jsonl"
  local flag=()
  if [[ "$3" == primal ]]; then flag=(--primal); fi
  if [[ -f "$out" && "$out" -nt "$build/gprs_presolve" ]]; then return; fi
  python3 "$here/run_set.py" --tool "$build/gprs_presolve" --dumps "$2" --out "$out" \
    --mode "$5" --jobs "$jobs" ${flag[@]+"${flag[@]}"}
}

for set in b240 l17; do
  dumps="$bench"
  if [[ "$set" == l17 ]]; then dumps="$local_dumps"; fi
  for kind in default primal; do
    run "$set" "$dumps" "$kind" "$base_label" "$base_mode"
    run "$set" "$dumps" "$kind" "$label" "$mode"
    python3 "$here/compare_modes.py" "$runs/${set}_${kind}_${base_label}.jsonl" \
      "$runs/${set}_${kind}_${label}.jsonl" --label "$label (mode $mode) against $base_label, $set, $kind" \
      --json "$runs/cmp_${set}_${kind}_${label}_vs_${base_label}.json" \
      > "$runs/cmp_${set}_${kind}_${label}_vs_${base_label}.txt"
  done
done
grep -h "^==\|hash differs\|geometric\|above 1.005\|fixed point\|^work\|stopped\|limited\|status differs" \
  "$runs"/cmp_*_"${label}"_vs_"${base_label}".txt
