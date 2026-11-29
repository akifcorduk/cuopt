#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# identity_review.sh <tree (gpu_presolve dir)> <base gprs_presolve> <new gprs_presolve> <out dir>
# The review's own run of gates G1 and G2 of step M1c: the engine before the step (base), the
# new engine with --subtraction-shift factor (today's position) and as it is (exact), on the 240
# benchmark dumps and the 17 local dumps, at the default options and with --primal-only.
# tools/run_engine.py --set all --reps 1 --jobs 3; the comparison is identity_table.py of this
# directory (every field of the run reports, not tools/compare_runs.py alone).
set -uo pipefail
tree="$1"
base="$2"
new="$3"
out="$4"
bench="${BENCH_DUMPS:-/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench}"
local_dumps="${LOCAL_DUMPS:-/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps}"
names=""
for dump in "$local_dumps"/*.csr; do
  names="${names:+$names,}$(basename "$dump" .csr)"
done
mkdir -p "$out"
run() { # <name> <tool> <set: 240|17> [tool args]
  local name="$1" tool="$2" which="$3"
  shift 3
  local args=()
  for a in "$@"; do args+=("--tool-arg=$a"); done
  if [[ "$which" == 240 ]]; then
    python3 "$tree/tools/run_engine.py" --tool "$tool" --dumps "$bench" --out "$out/$name" \
      --set all --testbed "$tree/testbed/benchmark240.json" --reps 1 --jobs 3 \
      ${args[@]+"${args[@]}"} > "$out/$name.txt" 2>&1
  else
    python3 "$tree/tools/run_engine.py" --tool "$tool" --dumps "$local_dumps" --out "$out/$name" \
      --set all --testbed "$tree/testbed/testbed.json" --only "$names" --reps 1 --jobs 3 \
      ${args[@]+"${args[@]}"} > "$out/$name.txt" 2>&1
  fi
  echo "$name: exit $?; $(tail -1 "$out/$name.txt")"
}
for which in 240 17; do
  for mode in default primal; do
    extra=()
    if [[ "$mode" == primal ]]; then extra=(--primal-only); fi
    run "base_${which}_${mode}" "$base" "$which" ${extra[@]+"${extra[@]}"}
    run "factor_${which}_${mode}" "$new" "$which" ${extra[@]+"${extra[@]}"} \
      --subtraction-shift factor
    run "exact_${which}_${mode}" "$new" "$which" ${extra[@]+"${extra[@]}"}
  done
done
