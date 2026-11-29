#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The Mac checks of the merged M2 branch: both host builds with all unit tests of the merged
# tree and of the base, then the reduced-model results of the release builds on the 240 and the
# 17 local dumps, default and primal-only, merged against base. At most 2 processes at a time.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/gpu_m2_impl/integrate
BENCH=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench
LOCAL=/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps
say() { echo "$(date +%T) $*"; }

for tree in merged base; do
  say "build $tree"
  JOBS=2 GPRS_BUILD_DIR=$S/build_$tree bash "$S/$tree/gpu_presolve/build_host_local.sh" \
    > "$S/build_$tree.log" 2>&1
  say "build $tree: exit $?; $(grep -E 'tests,|both builds' "$S/build_$tree.log" | tr '\n' ';')"
done

names=$(ls "$LOCAL" | sed -n 's/\.csr$//p' | paste -sd, -)
run() { # <tree> <build> <set name> <args...>
  local tree=$1 build=$2 set=$3
  shift 3
  local out=$S/runs/${tree}_$build
  mkdir -p "$out"
  python3 "$S/$tree/gpu_presolve/tools/run_engine.py" --tool "$S/build_$tree/$build/gprs_presolve" \
    --reps 1 --jobs 2 --out "$out/$set" "$@" > "$out/$set.log" 2>&1
  local code=$?
  say "${tree}_$build $set: exit $code; $(python3 -c "
import json
s = json.load(open('$out/$set/summary.json'))
print(len(s['instances']), 'instances,', s['failures'], 'with a failure')" 2>&1)"
}
all_sets() { # <tree> <build>
  local G=$S/$1/gpu_presolve
  run "$1" "$2" b240_default --dumps "$BENCH" --testbed "$G/testbed/benchmark240.json" --set all
  run "$1" "$2" b240_primal --dumps "$BENCH" --testbed "$G/testbed/benchmark240.json" --set all \
    --tool-arg=--primal-only
  run "$1" "$2" l17_default --dumps "$LOCAL" --set all --only "$names"
  run "$1" "$2" l17_primal --dumps "$LOCAL" --set all --only "$names" --tool-arg=--primal-only
}
compare() { # <build of merged>
  for set in b240_default b240_primal l17_default l17_primal; do
    say "== merged_$1/$set against base_release/$set"
    python3 "$S/merged/gpu_presolve/tools/compare_runs.py" "$S/runs/base_release/$set" \
      "$S/runs/merged_$1/$set" | tail -4
    say "compare exit ${PIPESTATUS[0]}"
  done
}
all_sets base release
all_sets merged release
compare release
all_sets merged assert
compare assert
say "chain ended"
