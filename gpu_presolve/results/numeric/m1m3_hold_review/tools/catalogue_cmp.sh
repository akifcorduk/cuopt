#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# catalogue_cmp.sh: the tables of the judge on the catalogue and on the critics' models, byte for
# byte (cmp): the hold tip with --implied-band rounding against the merged engine as it is, the
# hold tip as it is against M1 alone, and each against the stored table of its engine.
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
R=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2/gpu_presolve/results/numeric
C="$V/catalogue"
same() { # <title> <a> <b>
  if cmp -s "$2" "$3"; then echo "equal    $1"; else echo "DIFFER   $1 ($(diff "$2" "$3" | grep -c '^[<>]') lines)"; fi
}
for ext in tsv txt; do
  same "hold tip with the flag | merged engine, catalogue .$ext" "$C/hold_pin.$ext" "$C/merged_asis.$ext"
  same "hold tip with the flag | merged engine, critics .$ext" "$C/hold_pin_critics.$ext" "$C/merged_asis_critics.$ext"
  same "hold tip as it is | M1 alone, catalogue .$ext" "$C/hold_asis.$ext" "$C/m1_asis.$ext"
  same "hold tip as it is | M1 alone, critics .$ext" "$C/hold_asis_critics.$ext" "$C/m1_asis_critics.$ext"
  same "merged engine | stored m1m3/catalogue/m1m3.$ext" "$C/merged_asis.$ext" "$R/m1m3/catalogue/m1m3.$ext"
  same "merged engine | stored m1m3/catalogue/critics_m1m3.$ext" "$C/merged_asis_critics.$ext" "$R/m1m3/catalogue/critics_m1m3.$ext"
  same "M1 alone | stored m1/catalogue/m1.$ext" "$C/m1_asis.$ext" "$R/m1/catalogue/m1.$ext"
  same "M1 alone | stored m1/catalogue/critics_m1.$ext" "$C/m1_asis_critics.$ext" "$R/m1/catalogue/critics_m1.$ext"
  same "hold tip as it is | stored m1m3_hold/catalogue/hold.$ext" "$C/hold_asis.$ext" "$R/m1m3_hold/catalogue/hold.$ext"
  same "hold tip as it is | stored m1m3_hold/catalogue/critics_hold.$ext" "$C/hold_asis_critics.$ext" "$R/m1m3_hold/catalogue/critics_hold.$ext"
  same "base | stored s0/catalogue/tip.$ext" "$C/base_asis.$ext" "$R/s0/catalogue/tip.$ext"
  same "base | stored s0/catalogue/critics_tip.$ext" "$C/base_asis_critics.$ext" "$R/s0/catalogue/critics_tip.$ext"
done
same "control: hold tip as it is | merged engine, catalogue .tsv (must differ)" "$C/hold_asis.tsv" "$C/merged_asis.tsv"
same "control: hold tip as it is | merged engine, critics .tsv (must differ)" "$C/hold_asis_critics.tsv" "$C/merged_asis_critics.tsv"
J="$V/export_hold/gpu_presolve/tools/numeric/judge.py"
echo "-- judge.py compare, the base against the hold tip as it is (catalogue): results that go to WRONG"
python3 "$J" compare "$C/base_asis.tsv" "$C/hold_asis.tsv" > "$C/diff_base_hold.txt"
tail -1 "$C/diff_base_hold.txt"
grep -c "exact  *->  *WRONG\|tol  *->  *WRONG" "$C/diff_base_hold.txt"
grep -B6 "exact  *->  *WRONG\|tol  *->  *WRONG" "$C/diff_base_hold.txt" | grep -v "^ " | head
python3 "$J" compare "$C/base_asis_critics.tsv" "$C/hold_asis_critics.tsv" > "$C/diff_base_hold_critics.txt"
tail -1 "$C/diff_base_hold_critics.txt"
grep -c "exact  *->  *WRONG\|tol  *->  *WRONG" "$C/diff_base_hold_critics.txt"
echo "-- the merged engine against the hold tip as it is: what the hold gives up"
python3 "$J" compare "$C/merged_asis.tsv" "$C/hold_asis.tsv" > "$C/diff_merged_hold.txt"
tail -1 "$C/diff_merged_hold.txt"
python3 "$J" compare "$C/merged_asis_critics.tsv" "$C/hold_asis_critics.tsv" > "$C/diff_merged_hold_critics.txt"
tail -1 "$C/diff_merged_hold_critics.txt"
