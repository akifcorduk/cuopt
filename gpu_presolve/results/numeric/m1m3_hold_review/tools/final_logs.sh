#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# final_logs.sh: the logs of the tool tests, of the two traced planted models and of the two
# controls of the random identity, as they are stored. One process at a time.
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2/gpu_presolve
R="$W/results/numeric"
L="$V/logs"
OLD="$V/export_hold/gpu_presolve/tools/numeric"
NEW="$W/tools/numeric"
{
  echo "== tooltest_judge.py on tools/numeric of the hold tip (ac40d4a39)"
  python3 "$V/scripts/tooltest_judge.py" "$OLD"
  echo
  echo "== tooltest_judge.py on tools/numeric of this branch (campaign.py corrected)"
  python3 "$V/scripts/tooltest_judge.py" "$NEW"
  echo
  echo "== tooltest_campaign.py: campaign.py run of this branch on seed 9105, 1,500 models, knobs k1, k2, k8,"
  echo "   sets default and off_row_rules, through six drivers; the counters against the raw lines"
  rm -rf "$V/tooltest/run"
  python3 "$V/scripts/tooltest_campaign.py" "$NEW" "$V/tooltest/run" 9105 1500 \
    "base=$V/build_base/release/gprs_numeric" "m1=$V/build_m1/release/gprs_numeric" \
    "m3=$V/build_m3/release/gprs_numeric" "merged=$V/build_merged/release/gprs_numeric" \
    "hold=$V/build_hold/release/gprs_numeric" "holdpin=$V/build_hold/release/gprs_numeric@--implied-band rounding" |
    cut -c1-400
  echo
  echo "== totals that campaign.py of M3 wrote (seed 9105, 1,500 models, knobs k1, k2, k8, the driver of M3)"
  rm -rf "$V/tooltest/m3_form"
  python3 "$V/export_m3/gpu_presolve/tools/numeric/campaign.py" run "$V/build_m3/release/gprs_numeric" 9105 1500 \
    "$V/tooltest/m3_form" --sets default,off_row_rules --knobs k1,k2,k8 | grep "^knob\|^guard" | cut -c1-330
  echo "-- campaign.py total of the hold tip on them"
  python3 "$OLD/campaign.py" total "$V/tooltest/m3_form" | grep "^knob\|^guard\|^counters" | cut -c1-330
  echo "-- campaign.py total of this branch on them"
  python3 "$NEW/campaign.py" total "$V/tooltest/m3_form" | grep "^knob\|^guard\|^counters" | cut -c1-330
  echo
  echo "== campaign.py total on stored totals: the hold tip | this branch | the tool of the milestone"
  for d in m3/planted m1/planted/baseline m1/planted/baseline_knobs s0/planted s0/planted_knobs; do
    python3 "$OLD/campaign.py" total "$R/$d" > "$V/tooltest/old.txt"
    python3 "$NEW/campaign.py" total "$R/$d" > "$V/tooltest/new.txt"
    same="differ"; cmp -s "$V/tooltest/old.txt" "$V/tooltest/new.txt" && same="equal"
    own="-"
    case "$d" in
      m3/*) python3 "$V/export_m3/gpu_presolve/tools/numeric/campaign.py" total "$R/$d" > "$V/tooltest/own.txt"
        own="the tool of M3: $(diff "$V/tooltest/own.txt" "$V/tooltest/new.txt" | grep -c '^[<>]') lines differ; stored totals.tsv: $(diff "$R/$d/totals.tsv" "$V/tooltest/new.txt" | grep -c '^[<>]') lines differ" ;;
      m1/*) python3 "$V/export_m1/gpu_presolve/tools/numeric/campaign.py" total "$R/$d" > "$V/tooltest/own.txt"
        own="the tool of M1: $(diff "$V/tooltest/own.txt" "$V/tooltest/new.txt" | grep -c '^[<>]') lines differ" ;;
    esac
    echo "$d: $(wc -l < "$V/tooltest/new.txt" | tr -d ' ') lines, the hold tip and this branch $same; $own"
  done
  echo "-- the line that the tool of M3 does not print, on results/numeric/m3/planted:"
  python3 "$NEW/campaign.py" total "$R/m3/planted" | diff "$R/m3/planted/totals.tsv" - | grep '^[<>]'
} > "$L/tooltest.txt" 2>&1
{
  H="$V/build_hold/release/gprs_numeric"; B="$V/build_base/release/gprs_numeric"
  M="$V/planted/models/planted_9104_1956.txt"
  echo "===== planted seed 9104 model 1956"; grep "^[MCR]" "$M"
  echo "-- the hold tip"
  python3 "$V/scripts/trace_model.py" "$H" "$M" "off propagation" "off propagation --singleton-rounding column" \
    "only row_rules" "only row_rules,dual_fixing" "only row_rules,dual_fixing --singleton-rounding column"
  echo "-- the base"
  python3 "$V/scripts/trace_model.py" "$B" "$M" "off propagation" "only row_rules,dual_fixing"
  M="$V/planted/models/planted_9102_23182.txt"
  echo "===== planted seed 9102 model 23182"; grep "^[MCR]" "$M"
  echo "-- the hold tip"
  python3 "$V/scripts/trace_model.py" "$H" "$M" "off propagation" "off propagation --singleton-rounding column" \
    "off propagation,tightening" "only tightening" "only row_rules,tightening" \
    "only row_rules,tightening --singleton-rounding column"
  echo "-- the base"
  python3 "$V/scripts/trace_model.py" "$B" "$M" "off propagation" "only tightening" "only row_rules,tightening"
} > "$L/planted_trace.txt" 2>&1
{
  echo "The pending tests that set the band of rounding, and their siblings: gprs_tests of the release"
  echo "build of the hold tip (ac40d4a39) with the name as its filter, which prints what the checks of a"
  echo "pending test report."
  for name in numeric_A4_skew_columns_7701400149608 numeric_A5_skew_huge_parallel_9200500011310 \
    numeric_A5_skew_huge_equations_4300500178824 numeric_strengthened_planted_22_5039 \
    numeric_VS1_planted_11_7124 numeric_band_of_rounding_times_the_growth; do
    echo "== $name"
    "$V/build_hold/release/gprs_tests" "$name" 2>&1 | sed "s|$V/export_hold/gpu_presolve/||g" | cut -c1-260
  done
} > "$L/pending.txt" 2>&1
VR_SERIAL=1 python3 "$V/scripts/vrandom.py" "$V/ident_random/control_big_hold_merged" 5610000000000 9000 \
  "$V/ident/ident_merged" "" "$V/ident/ident_hold" "" 2>&1 | sed 's/, stderr a:.*//' > "$L/control_big_hold_merged.txt"
VR_SERIAL=1 python3 "$V/scripts/vrandom.py" "$V/ident_random/control_big_merged_m1" 5620000000000 9000 \
  "$V/ident/ident_m1" "" "$V/ident/ident_merged" "" 2>&1 | sed 's/, stderr a:.*//' > "$L/control_big_merged_m1.txt"
echo "$(date +%H:%M:%S) final_logs done" >> "$L/after_mutants.log"
