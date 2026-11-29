#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# All wrong engines of check/make_mutants.py (117) and those of my_mutants.py (9), two
# processes at a time, one line per engine and oracle in work/table.txt.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
work="$S/mut/work"
rm -f "$work/table.txt"
bash "$S/mut/run_mutant.sh" real_engine "$S/export/gpu_presolve/src" "$work"
for d in "$S"/mut/mysrc/*/ "$S"/mut/src/*/; do
  name="$(basename "$d")"
  bash "$S/mut/run_mutant.sh" "$name" "$d/src" "$work"
done
echo "done" >> "$work/finished.txt"
