#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# last.sh: after the export check: the stored scripts against the copies that ran, the wrong
# engines against the stored table of the hold, and the tables into the results directory.
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2/gpu_presolve
L="$V/logs"
until grep -q "final_check done" "$L/after_mutants.log"; do sleep 5; done
bash "$V/scripts/stored_check.sh" > "$L/stored_check.txt" 2>&1
python3 "$V/scripts/mutants_compare.py" "$L/mutants_final.txt" "$W/results/numeric/m1m3_hold/gates/wrong_engines.txt" > "$L/mutants_compare.txt" 2>&1
bash "$V/scripts/store.sh" > "$L/store.log" 2>&1
echo "store.sh: exit $?" >> "$L/store.log"
echo "$(date +%H:%M:%S) last done" >> "$L/after_mutants.log"
