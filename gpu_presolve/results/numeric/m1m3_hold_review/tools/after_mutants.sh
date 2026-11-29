#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# after_mutants.sh: the single-process checks, one after the other.
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2/gpu_presolve
T="$V/export_hold/gpu_presolve/tools/numeric"
H="$V/build_hold/release"
B="$V/build_base/release"
L="$V/logs"
python3 "$V/scripts/judged_table.py" "$V/judged" skew skew_singletons skew_kept probing_wide skew_columns \
  skew_columns_singletons skew_kept_columns > "$L/judged_table.txt" 2>&1
python3 "$V/scripts/verdict_moves.py" "$V/catalogue/diff_base_hold.txt" "$V/catalogue/diff_base_hold_critics.txt" \
  "$V/catalogue/diff_merged_hold.txt" "$V/catalogue/diff_merged_hold_critics.txt" > "$L/verdict_moves.txt" 2>&1
python3 "$V/scripts/tests_moves.py" "$L" > "$L/tests_moves.txt" 2>&1
{
  for m in dense_5500800142434 dense_5500800029457 huge_equations_5500500189686; do
    echo "===== skew $m: judge.py model, the hold tip, the standard sets"
    python3 "$T/judge.py" model "$H/gprs_numeric" "$V/lost/$m.txt"
    echo "----- the hold tip with --column-crossing column-tolerance, default set"
    python3 "$T/judge.py" model "$H/gprs_numeric" "$V/lost/$m.txt" --sets default --flags "--column-crossing column-tolerance"
    echo "----- the base, default set"
    python3 "$T/judge.py" model "$B/gprs_numeric" "$V/lost/$m.txt" --sets default
    echo "----- the hold tip, families (trace_model.py)"
    python3 "$V/scripts/trace_model.py" "$H/gprs_numeric" "$V/lost/$m.txt" "flags" \
      "flags --column-crossing column-tolerance" "flags --singleton-rounding column" "flags --rest-error with-own-term" \
      "flags --implied-band rounding" "only doubleton" "only doubleton,propagation" "only doubleton,row_rules" \
      "only doubleton,propagation,row_rules" "off propagation" "off doubleton" "off row_rules"
    echo "----- the base, families"
    python3 "$V/scripts/trace_model.py" "$B/gprs_numeric" "$V/lost/$m.txt" "flags" "only doubleton,propagation" \
      "off propagation" "off doubleton"
  done
} > "$L/lost_models.txt" 2>&1
{
  echo "== gprs_fuzz of the hold tip with the old pinned name"
  "$H/gprs_fuzz" 5500000000000 10 --pin implied_band_tolerance_share 2>&1 | head -5
  echo "exit ${PIPESTATUS[0]}"
  echo "== attack_dump of the hold tip with the old name"
  "$V/judged/attack_dump_hold" --seed 5500800029457 --profile dense --skew --columns --set implied_band_tolerance_share 2>&1 | cut -c1-200 | head -3
  echo "exit ${PIPESTATUS[0]}"
  echo "== gprs_presolve of the hold tip: --implied-band with a wrong name, and without a value"
  "$H/gprs_presolve" /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps/fhnw-binpack4-4.csr --implied-band share 2>&1 | cut -c1-120 | head -2
  echo "exit ${PIPESTATUS[0]}"
  "$H/gprs_presolve" /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps/fhnw-binpack4-4.csr --implied-band 2>&1 | cut -c1-120 | head -2
  echo "exit ${PIPESTATUS[0]}"
} > "$L/refusals.txt" 2>&1
{
  echo "== unit_tests.py of the hold export on its release build"
  python3 "$T/unit_tests.py" "$H/gprs_numeric" --table "$V/tooltest/model_tests_hold.tsv" 2>&1 | tail -4
  echo "exit ${PIPESTATUS[0]}"
  cmp "$V/tooltest/model_tests_hold.tsv" "$W/results/numeric/m1m3_hold/tests/model_tests.tsv" && echo "the table equals the stored m1m3_hold/tests/model_tests.tsv"
  for name in v_flag_ignored v_flag_rounding_ignored; do
    echo "== unit_tests.py with gprs_numeric of the wrong tree $name"
    python3 "$T/unit_tests.py" "$V/mutants/$name/gprs_numeric" --table "$V/tooltest/model_tests_$name.tsv" 2>&1 | tail -6 | cut -c1-300
    echo "exit ${PIPESTATUS[0]}"
  done
  echo "== judge_selftest.py"
  python3 "$T/judge_selftest.py" 2>&1 | tail -2
  echo "exit ${PIPESTATUS[0]}"
} > "$L/unit_tests_tool.txt" 2>&1
python3 "$V/scripts/repin.py" "$V/export_hold/gpu_presolve" "$H" "$V/repin" > "$L/repin.txt" 2>&1
echo "$(date +%H:%M:%S) after_mutants done" >> "$L/after_mutants.log"
