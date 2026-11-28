#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# mutant_all.sh: the 33 wrong engines of src/rules_parallel_rows.cpp through the tests, in the
# assertion build and in the release build, three processes at a time.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
R="$S/head_export/gpu_presolve"
a=(m_parallel_swap m_parallel_ratio m_parallel_tight m_parallel_loose r_parallel_fixed a_sub_sign a_sub_side a_sub_factor a_sub_single a_sub_inequality a_sub_record)
b=(a_sub_swap a_sub_unit a_sub_small a_sub_keep a_sub_half pr_keep_index pr_fixed_roles pr_cross_kept pr_no_drift pr_sub_no_drift pq_takes_sides)
c=(pq_closed_onto_side pr_keep_smaller pr_tie_index pr_chain_free pr_owed_of_kept pr_side_free pr_equation_free pr_target_free pr_share_one pr_side_blind ps_takes_skewed)
rm -rf "$S/mut_work"
for kind in assert release; do
  bash "$S/scripts/mutant_tests.sh" "$R" "$S/build" "$S/mut" "$S/mut_work" "$kind" "${a[@]}" &
  bash "$S/scripts/mutant_tests.sh" "$R" "$S/build" "$S/mut" "$S/mut_work" "$kind" "${b[@]}" &
  bash "$S/scripts/mutant_tests.sh" "$R" "$S/build" "$S/mut" "$S/mut_work" "$kind" "${c[@]}" &
  wait
  echo "$kind done $(date +%H:%M:%S)" >> "$S/mut_work/log.txt"
done
echo finished >> "$S/mut_work/log.txt"
