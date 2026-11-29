#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# final_check.sh <commit>: the export check of a commit of this branch. git archive of the commit,
# build_host_local.sh (assertion and release build, 3 jobs, the unit tests of both), the wrong
# engines on the export (vmutants.sh), then, with the tools and the release build of the export:
# unit_tests.py, the catalogue under the judge and gprs_fuzz --skew --columns on the seeds of the
# check, each against what the hold tip (ac40d4a39) gave: the commit changes no engine source.
set -uo pipefail
commit="$1"
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
repo=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2
L="$V/logs"
rm -rf "$V/export_final" "$V/build_final" "$V/mutants_final"
mkdir -p "$V/export_final"
git -C "$repo" archive "$commit" gpu_presolve | tar -x -C "$V/export_final"
E="$V/export_final/gpu_presolve"
{
  echo "The export check of commit $commit (git archive, build_host_local.sh with 3 jobs)."
  JOBS=3 GPRS_BUILD_DIR="$V/build_final" bash "$E/build_host_local.sh" > "$L/build_final.log" 2>&1
  echo "build_host_local.sh: exit $?"
  grep -h "pending by milestone\|tests, \|== both" "$L/build_final.log"
  echo "engine sources against the hold tip: $(diff -r "$V/export_hold/gpu_presolve/src" "$E/src" | wc -l | tr -d ' ') lines differ in src, $(diff -r "$V/export_hold/gpu_presolve/include" "$E/include" | wc -l | tr -d ' ') in include"
  echo "== unit_tests.py on the release build"
  python3 "$E/tools/numeric/unit_tests.py" "$V/build_final/release/gprs_numeric" --table "$V/tooltest/model_tests_final.tsv" 2>&1 | tail -2
  cmp "$V/tooltest/model_tests_final.tsv" "$E/results/numeric/m1m3_hold/tests/model_tests.tsv" && echo "the table equals the stored m1m3_hold/tests/model_tests.tsv"
  echo "== judge.py catalogue on the release build"
  python3 "$E/tools/numeric/judge.py" catalogue "$V/build_final/release/gprs_numeric" "$V/catalogue/final" | tail -1
  cmp "$V/catalogue/final.tsv" "$E/results/numeric/m1m3_hold/catalogue/hold.tsv" && echo "the table equals the stored m1m3_hold/catalogue/hold.tsv"
  echo "== gprs_fuzz --skew --columns, 3,000,015 models from 5500800000000, release build"
  python3 "$V/scripts/vfuzz.py" run "$V/build_final/release/gprs_fuzz" "$V/fuzz/final_skew_columns" 5500800000000 200001 3 --skew --columns
  same=0
  for k in 0 1 2; do cmp -s "$V/fuzz/final_skew_columns/part.$k.txt" "$V/fuzz/hold_skew_columns/part.$k.txt" && same=$((same + 1)); done
  echo "part files equal to those of the hold tip byte for byte: $same of 3"
} > "$L/export_check.txt" 2>&1
bash "$V/scripts/vmutants.sh" "$E" "$V/mutants_final" none v_pin_sets_share v_flag_ignored v_flag_rounding_ignored \
  ib_default_rounding ib_pin_nothing ib_share ib_no_share ib_swapped ib_wide ib_lower_end ib_upper_end ib_count_all \
  ib_count_one_end ib_count_none fs_band ib_no_slack ib_strict > "$L/mutants_final.txt" 2>&1
echo "$(date +%H:%M:%S) final_check done" >> "$L/after_mutants.log"
