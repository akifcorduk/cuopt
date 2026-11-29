#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# identity_assert.sh <tree (gpu_presolve dir)> <out dir of identity_m3.sh>
#                    <gprs_presolve of the assertion build of the branch> <out dir>
# The assertion build of the branch on the 240 benchmark dumps and the 17 local dumps, in both
# positions of implied_band, default options and primal-only mode, each against the run of the
# release build of the base that identity_m3.sh made (base_<set>_<mode>): no assertion fails
# and no compared field differs.
set -uo pipefail
tree="$1"; release="$2"; tool="$3"; out="$4"
bench="${BENCH_DUMPS:-/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench}"
local_dumps="${LOCAL_DUMPS:-/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps}"
names=""
for dump in "$local_dumps"/*.csr; do
  names="${names:+$names,}$(basename "$dump" .csr)"
done
mkdir -p "$out"
log="$out/log.txt"
: > "$log"
for which in 240 17; do
  for mode in default primal; do
    for side in today new; do
      args=()
      if [[ "$mode" == primal ]]; then args+=("--tool-arg=--primal-only"); fi
      if [[ "$side" == today ]]; then
        args+=("--tool-arg=--implied-band" "--tool-arg=tolerance-share")
      fi
      name="assert_${side}_${which}_${mode}"
      if [[ "$which" == 240 ]]; then
        python3 "$tree/tools/run_engine.py" --tool "$tool" --dumps "$bench" --out "$out/$name" \
          --set all --testbed "$tree/testbed/benchmark240.json" --reps 1 --jobs 3 \
          ${args[@]+"${args[@]}"} > "$out/$name.txt" 2>&1
      else
        python3 "$tree/tools/run_engine.py" --tool "$tool" --dumps "$local_dumps" --out "$out/$name" \
          --set all --testbed "$tree/testbed/testbed.json" --only "$names" --reps 1 --jobs 3 \
          ${args[@]+"${args[@]}"} > "$out/$name.txt" 2>&1
      fi
      echo "$name: exit $?; $(tail -1 "$out/$name.txt")" >> "$log"
      echo "== $name against base_${which}_${mode} (release build of the base)" >> "$log"
      python3 "$tree/tools/compare_runs.py" "$release/base_${which}_${mode}" "$out/$name" >> "$log" 2>&1
      echo "exit $?" >> "$log"
    done
  done
done
cat "$log"
