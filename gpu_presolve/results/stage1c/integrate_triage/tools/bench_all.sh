#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# bench_all.sh <release|assert>: the engine of the project branch (base) and the integrated
# engine (head) on the 240 local dumps and the 17 local dumps, default and primal-only, one
# run of tools/run_engine.py each with 3 processes, and the comparisons of
# tools/compare_runs.py. For the head also the limit off (--parallel-skew-units inf), default
# mode.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_6b42f600-a56-1/gpu_presolve
build=$1
for set in d240 d17; do
  JOBS=3 bash "$S/scripts/bench.sh" "$S/build_base/$build/gprs_presolve" "$set" "$S/runs/base_$build" default
  JOBS=3 bash "$S/scripts/bench.sh" "$S/build/$build/gprs_presolve" "$set" "$S/runs/head_$build" default
  JOBS=3 bash "$S/scripts/bench.sh" "$S/build_base/$build/gprs_presolve" "$set" "$S/runs/base_$build" primal --primal-only
  JOBS=3 bash "$S/scripts/bench.sh" "$S/build/$build/gprs_presolve" "$set" "$S/runs/head_$build" primal --primal-only
  JOBS=3 bash "$S/scripts/bench.sh" "$S/build/$build/gprs_presolve" "$set" "$S/runs/head_$build" inf --parallel-skew-units inf
  for label in default primal; do
    echo "== $build $set $label: base against head" >> "$S/runs/compare_$build.txt"
    python3 "$W/tools/compare_runs.py" "$S/runs/base_$build/$set/$label" "$S/runs/head_$build/$set/$label" \
      >> "$S/runs/compare_$build.txt" 2>&1
    echo "exit $?" >> "$S/runs/compare_$build.txt"
  done
  echo "== $build $set: base default against head with --parallel-skew-units inf" >> "$S/runs/compare_$build.txt"
  python3 "$W/tools/compare_runs.py" "$S/runs/base_$build/$set/default" "$S/runs/head_$build/$set/inf" \
    >> "$S/runs/compare_$build.txt" 2>&1
  echo "exit $?" >> "$S/runs/compare_$build.txt"
done
echo "finished $(date +%H:%M:%S)" >> "$S/runs/compare_$build.txt"
