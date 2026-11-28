#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# sizes.sh: analysis/bench240_stage1c.py for the integrated engine (head) and for the engine
# of the project branch (base), own runs on the 240 local dumps (release build), against the
# HiGHS reference m2_a, and the head against the base as "the engine before". Also the two
# runs against the stored run of the merge (results/bench240/s1c_m2_merged). Output in $S/an.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_6b42f600-a56-1/gpu_presolve
cd "$W" || exit 1
R=results/bench240
A=analysis/bench240_stage1c.py
mkdir -p "$S/an"
means() {
  echo "== $1"
  grep -A3 '^instances  .*nonzeros  ' "$2" | head -3 | cut -c1-110
  grep '^all  ' "$2" | head -1 | cut -c1-110
}
for mode in default primal; do
  python3 $A --engine "$S/runs/head_release/d240/$mode" --ref "$R/stage1c_refs/m2_a" \
    --before "$S/runs/base_release/d240/$mode" > "$S/an/head_${mode}_vs_m2_a.txt" 2>&1
  means "integrated engine, $mode, against m2_a (before: the engine of the project branch)" \
    "$S/an/head_${mode}_vs_m2_a.txt"
  python3 $A --engine "$S/runs/base_release/d240/$mode" --ref "$R/stage1c_refs/m2_a" \
    --before "$R/s1c_m1_mac/$mode" > "$S/an/base_${mode}_vs_m2_a.txt" 2>&1
  means "engine of the project branch, $mode, against m2_a" "$S/an/base_${mode}_vs_m2_a.txt"
  echo "-- $mode: instances where the integrated engine leaves more than the engine of the project branch:"
  sed -n '/more nonzeros, rows or columns than/,/^$/p' "$S/an/head_${mode}_vs_m2_a.txt" | head -8 | cut -c1-150
  for engine in base head; do
    echo "-- $mode: own run of $engine against the stored run $R/s1c_m2_merged/$mode (tools/compare_runs.py):"
    python3 tools/compare_runs.py "$S/runs/${engine}_release/d240/$mode" "$R/s1c_m2_merged/$mode" 2>&1 | tail -3 | cut -c1-200
  done
done
