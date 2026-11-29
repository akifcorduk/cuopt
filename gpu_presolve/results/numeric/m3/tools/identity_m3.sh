#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# identity_m3.sh <tree (gpu_presolve dir)> <base gprs_presolve> <new gprs_presolve> <out dir>
# Gates G1 and G2 of milestone M3 on the instance dumps: the engine of the branch with
# --implied-band tolerance-share (today's position, G1) and with --implied-band rounding (the
# new position, G2) against the engine of the base, on the 240 benchmark dumps and the 17 local
# dumps, default options and primal-only mode. tools/run_engine.py with --reps 1 --jobs 3, then
# tools/compare_runs.py and results/numeric/m3/tools/sizes.py.
set -uo pipefail
tree="$1"; base="$2"; new="$3"; out="$4"
# The two dump directories of this Mac; BENCH_DUMPS and LOCAL_DUMPS name others.
bench="${BENCH_DUMPS:-/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench}"
local_dumps="${LOCAL_DUMPS:-/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps}"
names=""
for dump in "$local_dumps"/*.csr; do
  names="${names:+$names,}$(basename "$dump" .csr)"
done
mkdir -p "$out"
log="$out/log.txt"
: > "$log"
run() { # <name> <tool> <set: 240|17> [tool args]
  local name="$1" tool="$2" which="$3"
  shift 3
  local args=()
  for a in "$@"; do args+=("--tool-arg=$a"); done
  local t0=$SECONDS
  if [[ "$which" == 240 ]]; then
    python3 "$tree/tools/run_engine.py" --tool "$tool" --dumps "$bench" --out "$out/$name" --set all \
      --testbed "$tree/testbed/benchmark240.json" --reps 1 --jobs 3 ${args[@]+"${args[@]}"} \
      > "$out/$name.txt" 2>&1
  else
    python3 "$tree/tools/run_engine.py" --tool "$tool" --dumps "$local_dumps" --out "$out/$name" --set all \
      --testbed "$tree/testbed/testbed.json" --only "$names" --reps 1 --jobs 3 ${args[@]+"${args[@]}"} \
      > "$out/$name.txt" 2>&1
  fi
  echo "$name: exit $? in $((SECONDS - t0)) s; $(tail -1 "$out/$name.txt")" >> "$log"
}
for which in 240 17; do
  for mode in default primal; do
    extra=()
    if [[ "$mode" == primal ]]; then extra=(--primal-only); fi
    run "base_${which}_${mode}" "$base" "$which" ${extra[@]+"${extra[@]}"}
    run "today_${which}_${mode}" "$new" "$which" ${extra[@]+"${extra[@]}"} --implied-band tolerance-share
    run "new_${which}_${mode}" "$new" "$which" ${extra[@]+"${extra[@]}"} --implied-band rounding
  done
done
for which in 240 17; do
  for mode in default primal; do
    for side in today new; do
      echo "== ${side}_${which}_${mode} against base_${which}_${mode}" >> "$log"
      python3 "$tree/tools/compare_runs.py" "$out/base_${which}_${mode}" "$out/${side}_${which}_${mode}" >> "$log" 2>&1
      echo "exit $?" >> "$log"
      python3 "$tree/results/numeric/m3/tools/sizes.py" "$out/base_${which}_${mode}" "$out/${side}_${which}_${mode}" >> "$log" 2>&1
    done
  done
done
cat "$log"
