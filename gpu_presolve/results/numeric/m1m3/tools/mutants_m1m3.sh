#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# mutants_m1m3.sh <tree (gpu_presolve dir)> <release build dir of the tree> <work dir> <jobs>
# The wrong engines of both milestones on the merged tree (check/make_mutants.py), each as a
# release build of the library with the tests of the tree, through
# results/numeric/m1/tools/run_mutants.sh: one line per engine with the totals of gprs_tests
# and the tests that fail, in <work dir>/mutants.txt.
#   M1: the sixteen of the milestone, the five older ones whose text anchors it moved and the
#       eight of its review
#   M3: the nine of the milestone, fs_band (an older one of the band) and the two of its review
# First every wrong engine of the file is written once (make_mutants.py without a name): a
# text anchor that the merge moved stops the script.
set -uo pipefail
tree="$1"; release="$2"; work="$3"; jobs="$4"
mkdir -p "$work"
if ! python3 "$tree/check/make_mutants.py" "$work/all" > "$work/all.log" 2>&1; then
  tail -3 "$work/all.log"
  exit 1
fi
echo "anchors: $(grep -c ': ' "$work/all.log") wrong engines of check/make_mutants.py written" > "$work/mutants.txt"
rm -rf "$work/all"
m1=(m1_slack_column m1_closure_column m1_delete_first m1_rest_own m1_verdict_column
  m1_cross_silent m1_row_leaves m1_rest_stale m1_rest_order m1_no_value_above
  m1_crossed_rounded m1_propagation_silent m1_propagation_column m1_propagation_row
  m1_propagation_no_reach m1_explicit_silent r_singleton r_singleton_round m_propcut
  m_bound_sparse r_explicit m1_stays_upper_only m1_stays_lower_only m1_slack_row_below_one
  m1_rest_max_as_min m1_rest_no_floor m1_crossed_lower_only m1_crossed_upper_only
  m1_explicit_upper_silent)
m3=(ib_share ib_no_share ib_swapped ib_wide ib_lower_end ib_upper_end ib_count_all
  ib_count_one_end ib_count_none fs_band ib_no_slack ib_strict)
bash "$tree/results/numeric/m1/tools/run_mutants.sh" "$tree" "$release" "$work/run" "$jobs" \
  "${m1[@]}" "${m3[@]}" >> "$work/mutants.txt" 2>&1
grep -c ": exit " "$work/mutants.txt"
