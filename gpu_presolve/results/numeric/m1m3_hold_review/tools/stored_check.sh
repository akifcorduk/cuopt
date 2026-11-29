#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# stored_check.sh: the stored copies of the table scripts (formatted by the commit hooks) give
# what the copies of the scratch directory gave.
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2/gpu_presolve
T="$W/results/numeric/m1m3_hold_review/tools"
L="$V/logs"
same() { if cmp -s "$1" "$2"; then echo "equal   $3"; else echo "DIFFER  $3"; fi; }
python3 "$T/g4_table.py" "$V/fuzz" > "$V/tooltest/s_g4.txt" 2>&1; same "$V/tooltest/s_g4.txt" "$L/g4_table.txt" g4_table.py
python3 "$T/judged_table.py" "$V/judged" skew skew_singletons skew_kept probing_wide skew_columns skew_columns_singletons skew_kept_columns > "$V/tooltest/s_judged.txt" 2>&1; same "$V/tooltest/s_judged.txt" "$L/judged_table.txt" judged_table.py
python3 "$T/readme_m1m3.py" "$W/results/numeric/m1m3" > "$V/tooltest/s_readme.txt" 2>&1; same "$V/tooltest/s_readme.txt" "$L/readme_m1m3.txt" readme_m1m3.py
python3 "$T/g3.py" "$V/planted" 9101 9102 9103 9104 > "$V/tooltest/s_g3.txt" 2>&1; same "$V/tooltest/s_g3.txt" "$L/g3.txt" g3.py
python3 "$T/tests_moves.py" "$L" > "$V/tooltest/s_moves.txt" 2>&1; same "$V/tooltest/s_moves.txt" "$L/tests_moves.txt" tests_moves.py
python3 "$T/verdict_moves.py" "$V/catalogue/diff_base_hold.txt" "$V/catalogue/diff_base_hold_critics.txt" "$V/catalogue/diff_merged_hold.txt" "$V/catalogue/diff_merged_hold_critics.txt" > "$V/tooltest/s_verdict.txt" 2>&1; same "$V/tooltest/s_verdict.txt" "$L/verdict_moves.txt" verdict_moves.py
python3 "$T/fuzz_m1_hold.py" "$V/fuzz" > "$V/tooltest/s_m1.txt" 2>&1; python3 "$V/scripts/fuzz_m1_hold.py" "$V/fuzz" > "$V/tooltest/r_m1.txt" 2>&1; same "$V/tooltest/s_m1.txt" "$V/tooltest/r_m1.txt" fuzz_m1_hold.py
python3 "$T/tooltest_judge.py" "$W/tools/numeric" > "$V/tooltest/s_tj.txt" 2>&1; python3 "$V/scripts/tooltest_judge.py" "$W/tools/numeric" > "$V/tooltest/r_tj.txt" 2>&1; same "$V/tooltest/s_tj.txt" "$V/tooltest/r_tj.txt" tooltest_judge.py
python3 "$T/vident.py" cmp "$V/ident_dumps/base_240_default" "$V/ident_dumps/hold_asis_240_default" --ignore instance > "$V/tooltest/s_vi.txt" 2>&1; python3 "$V/scripts/vident.py" cmp "$V/ident_dumps/base_240_default" "$V/ident_dumps/hold_asis_240_default" --ignore instance > "$V/tooltest/r_vi.txt" 2>&1; same "$V/tooltest/s_vi.txt" "$V/tooltest/r_vi.txt" "vident.py cmp"
python3 "$T/vfuzz.py" sum "$V/fuzz/hold_skew_columns" > "$V/tooltest/s_vf.txt" 2>&1; python3 "$V/scripts/vfuzz.py" sum "$V/fuzz/hold_skew_columns" > "$V/tooltest/r_vf.txt" 2>&1; same "$V/tooltest/s_vf.txt" "$V/tooltest/r_vf.txt" "vfuzz.py sum"
python3 "$T/trace_model.py" "$V/build_hold/release/gprs_numeric" "$V/lost/dense_5500800142434.txt" "flags" "only doubleton" > "$V/tooltest/s_tm.txt" 2>&1; python3 "$V/scripts/trace_model.py" "$V/build_hold/release/gprs_numeric" "$V/lost/dense_5500800142434.txt" "flags" "only doubleton" > "$V/tooltest/r_tm.txt" 2>&1; same "$V/tooltest/s_tm.txt" "$V/tooltest/r_tm.txt" trace_model.py
for f in "$T"/*.py; do python3 -m py_compile "$f" || echo "DOES NOT COMPILE $f"; done
for f in "$T"/*.sh; do bash -n "$f" || echo "SYNTAX $f"; done
rm -rf "$T/__pycache__"
echo "wrong engines of check/make_mutants.py that find their text:"
rm -rf "$V/all_mutants"
python3 "$V/export_final/gpu_presolve/check/make_mutants.py" "$V/all_mutants" > "$V/tooltest/all_mutants.txt" 2>&1
echo "exit $?, $(grep -c ': ' "$V/tooltest/all_mutants.txt") written"
rm -rf "$V/all_mutants"
