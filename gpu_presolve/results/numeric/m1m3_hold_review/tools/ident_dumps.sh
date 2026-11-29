#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ident_dumps.sh: identity on the 240 benchmark dumps and the 17 local dumps, default options
# and --primal-only, 3 jobs (vident.py):
#   base          the base as it is
#   merged_today  the merged engine (15ae1c320) with its four switches in today's position
#   merged_asis   the merged engine as it is
#   hold_today    the hold tip with the three switches of M1 in today's position
#   hold_asis     the hold tip as it is
#   hold_pin      the hold tip with --implied-band rounding
# release builds; then the assertion builds of the merged engine (today) and of the hold tip
# (today, pin) on the 17 and on 40 of the 240 picked by size (every sixth of the dumps sorted by
# file size).
set -uo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
bench=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench
local_dumps=/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps
out="$V/ident_dumps"
mkdir -p "$out"
log="$V/logs/ident_dumps.log"
m1_today=(--singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term)
all_today=("${m1_today[@]}" --implied-band tolerance-share)
pin=(--implied-band rounding)
forty="$(python3 - "$bench" <<'EOF'
import os, sys
d = sys.argv[1]
names = sorted((os.path.getsize(os.path.join(d, n)), n[:-4]) for n in os.listdir(d) if n.endswith(".csr"))
print(",".join(n for _, n in names[::6]))
EOF
)"
echo "forty by size: $forty" > "$out/forty.txt"
run() { # <tag> <binary> <240|17|40> <mode> [flags]
  local tag="$1" bin="$2" which="$3" mode="$4"
  shift 4
  local extra=()
  if [[ "$mode" == primal ]]; then extra=(--primal-only); fi
  local dir="$out/${tag}_${which}_${mode}"
  if [[ -d "$dir" ]]; then return; fi
  local t0=$SECONDS
  case "$which" in
    240) python3 "$V/scripts/vident.py" run "$bin" "$bench" "$dir" 2 -- ${extra[@]+"${extra[@]}"} "$@" >> "$log" 2>&1 ;;
    40) python3 "$V/scripts/vident.py" run "$bin" "$bench" "$dir" 2 --only "$forty" -- ${extra[@]+"${extra[@]}"} "$@" >> "$log" 2>&1 ;;
    17) python3 "$V/scripts/vident.py" run "$bin" "$local_dumps" "$dir" 2 -- ${extra[@]+"${extra[@]}"} "$@" >> "$log" 2>&1 ;;
  esac
  echo "  $(date +%H:%M:%S) ${tag}_${which}_${mode} in $((SECONDS - t0)) s" >> "$log"
}
for which in 17 240; do
  for mode in default primal; do
    run base "$V/build_base/release/gprs_presolve" "$which" "$mode"
    run merged_today "$V/build_merged/release/gprs_presolve" "$which" "$mode" "${all_today[@]}"
    run merged_asis "$V/build_merged/release/gprs_presolve" "$which" "$mode"
    run hold_today "$V/build_hold/release/gprs_presolve" "$which" "$mode" "${m1_today[@]}"
    run hold_asis "$V/build_hold/release/gprs_presolve" "$which" "$mode"
    run hold_pin "$V/build_hold/release/gprs_presolve" "$which" "$mode" "${pin[@]}"
  done
done
for which in 17 40; do
  for mode in default primal; do
    run mergedassert_today "$V/build_merged/assert/gprs_presolve" "$which" "$mode" "${all_today[@]}"
    run holdassert_today "$V/build_hold/assert/gprs_presolve" "$which" "$mode" "${m1_today[@]}"
    run holdassert_pin "$V/build_hold/assert/gprs_presolve" "$which" "$mode" "${pin[@]}"
    run holdassert_asis "$V/build_hold/assert/gprs_presolve" "$which" "$mode"
  done
done
echo "$(date +%H:%M:%S) end" >> "$log"
