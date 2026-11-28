#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# repair_check.sh <step>...: the guard of this attack (simple probing leaves a kept row of the
# parallel rows that has a gap) in my worktree.
#  copy       the worktree's gpu_presolve (sources, tests, tools, check) into export/repair
#  build      both builds and all tests (build_host_local.sh, JOBS=2) into build/repair
#  failfirst  the new test file without the four lines that name the new option and counter,
#             compiled against the tree of the merge commit and linked with its library, both
#             builds: the test must fail there
#  mutants    check/make_mutants.py of the repaired tree applies; the engine sp_kept_gap (the
#             guard removed) fails the new test
#  dumps      the repaired engine on the 240 and the 17, default and primal-only
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_07e41900-973-2/gpu_presolve
R=$S/export/repair/gpu_presolve
for step in "$@"; do
  case $step in
    copy)
      rm -rf "$S/export/repair"
      mkdir -p "$R"
      for d in src include tests tools check analysis testbed CMakeLists.txt build_host_local.sh; do cp -R "$W/$d" "$R/"; done
      rm -rf "$R/tools/__pycache__" "$R/check/__pycache__"
      echo "copied: $(diff -rq "$S/export/merged/gpu_presolve/src" "$R/src" | wc -l) source files differ from the merge commit"
      ;;
    build)
      (cd "$R" && GPRS_BUILD_DIR=$S/build/repair JOBS=2 ./build_host_local.sh > "$S/logs/build_repair.log" 2>&1; echo "exit $?" >> "$S/logs/build_repair.log")
      grep -n 'tests, \|^exit\|^FAIL\|error' "$S/logs/build_repair.log" | cut -c1-160 | head -20
      ;;
    failfirst)
      mkdir -p "$S/repair"
      grep -v 'probing_kept_refused\|probing_kept_row_gaps' "$W/tests/test_columns_probing_merged.cpp" > "$S/repair/test_before.cpp"
      # The block that ran with the option on asserted the wrong result; without the option
      # line it would assert it of the same engine. Keep only the first block of the test.
      python3 - "$S/repair/test_before.cpp" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
a = s.index('    // With the option the row is taken as any other')
b = s.index('  }\n}\n', a)
s = s[:a] + s[b:]
a = s.index('// What the guard leaves as it was')
s = s[:a]
open(p, 'w').write(s)
EOF
      T=$S/export/merged/gpu_presolve
      for k in assert release; do
        flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$T/include" "-I$T/tests")
        if [[ $k == assert ]]; then flags+=(-DGPRS_ASSERT=1); fi
        sed "s|\"../check/structure_check.hpp\"|\"$T/check/structure_check.hpp\"|" "$S/repair/test_before.cpp" > "$S/repair/test_before_$k.cpp"
        c++ "${flags[@]}" -c "$S/repair/test_before_$k.cpp" -o "$S/repair/test_before_$k.o" || exit 1
        c++ "${flags[@]}" "$S/repair/test_before_$k.o" "$S/build/merged/$k/obj/tests_main.o" "$S/build/merged/$k/libgprs_host.a" -o "$S/repair/tests_before_$k" || exit 1
        "$S/repair/tests_before_$k" > "$S/repair/tests_before_$k.txt" 2>&1
        echo "on the merge commit, $k build: exit $?: $(grep -c '^FAIL' "$S/repair/tests_before_$k.txt") test failed; $(grep 'a point off' "$S/repair/tests_before_$k.txt" | tr '\n' ';' | cut -c1-200) $(tail -1 "$S/repair/tests_before_$k.txt")"
      done
      ;;
    mutants)
      rm -rf "$S/repair/mutants"
      python3 "$R/check/make_mutants.py" "$S/repair/mutants" > "$S/repair/make_mutants.txt" 2>&1
      echo "make_mutants: exit $?, engines $(grep -c ': /' "$S/repair/make_mutants.txt")"
      M=$S/repair/mutants/sp_kept_gap/src
      flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$R/include")
      c++ "${flags[@]}" -c "$M/rules_simple_probing.cpp" -o "$S/repair/sp_kept_gap.o" || exit 1
      objs=()
      for f in "$S"/build/repair/release/obj/src_*.o; do
        if [[ $f == *src_rules_simple_probing.o ]]; then objs+=("$S/repair/sp_kept_gap.o"); else objs+=("$f"); fi
      done
      c++ "${flags[@]}" "$S"/build/repair/release/obj/tests_*.o "${objs[@]}" -o "$S/repair/tests_sp_kept_gap" || exit 1
      "$S/repair/tests_sp_kept_gap" > "$S/repair/tests_sp_kept_gap.txt" 2>&1
      echo "sp_kept_gap: tests exit $?, failed: $(grep '^FAIL' "$S/repair/tests_sp_kept_gap.txt" | awk '{print $2}' | tr '\n' ' ') | $(tail -1 "$S/repair/tests_sp_kept_gap.txt")"
      ;;
    dumps)
      for dset in d17 d240; do
        bash "$S/tools/run_dumps.sh" repair release "$dset" default
        bash "$S/tools/run_dumps.sh" repair release "$dset" default_primal --primal-only
        for label in default default_primal; do
          python3 "$S/tools/cmp_runs.py" "$S/runs/repair_release/$dset/$label/summary.json" "$S/runs/merged_release/$dset/$label/summary.json" | head -6
        done
      done
      ;;
  esac
done
