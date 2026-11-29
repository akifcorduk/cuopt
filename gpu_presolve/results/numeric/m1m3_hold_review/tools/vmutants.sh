#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# vmutants.sh <tree (gpu_presolve dir of an export or of the worktree)> <work dir> <name>...
# Own runner of the wrong engines: for each name a full copy of include, src, tests, check and
# the headers of tools, with the wrong text of check/make_mutants.py (or of own_mutants.py for
# the names that start with v_) in place, every source of src/ and tests/ compiled in the
# release form of build_host_local.sh (3 compilers at a time), gprs_tests linked and run.
# One line per engine: the totals and the tests that fail.
set -uo pipefail
tree="$1"; work="$2"; shift 2
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
mkdir -p "$work"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off)
for name in "$@"; do
  dir="$work/$name"
  rm -rf "$dir"; mkdir -p "$dir/tree/tools" "$dir/obj"
  cp -R "$tree/include" "$tree/tests" "$tree/check" "$tree/src" "$dir/tree/"
  cp "$tree"/tools/*.hpp "$tree"/tools/*.cpp "$dir/tree/tools/"
  if [[ "$name" == v_* ]]; then
    python3 "$V/scripts/own_mutants.py" "$dir/tree" "$name" > "$dir/make.log" 2>&1 || { echo "$name: $(cat "$dir/make.log")"; continue; }
  elif [[ "$name" != none ]]; then
    python3 "$tree/check/make_mutants.py" "$dir/mutant" "$name" > "$dir/make.log" 2>&1 || { echo "$name: $(cat "$dir/make.log")"; continue; }
    rm -rf "$dir/tree/src"
    cp -R "$dir/mutant/$name/src" "$dir/tree/src"
    for part in include tools; do
      if [[ -d "$dir/mutant/$name/$part" ]]; then cp -R "$dir/mutant/$name/$part/." "$dir/tree/$part/"; fi
    done
    # what the wrong engine changes, as a count of differing files against the tree
    changed=$(diff -rq "$tree/src" "$dir/tree/src" | wc -l; diff -rq "$tree/include" "$dir/tree/include" | wc -l; diff -q "$tree/tools/switch_values.hpp" "$dir/tree/tools/switch_values.hpp" | wc -l)
    echo "$name: files that differ in src, include, tools/switch_values.hpp: $(echo $changed)" > "$dir/changed.txt"
  fi
  pids=(); bad=0
  for src in "$dir"/tree/src/*.cpp "$dir"/tree/tests/*.cpp; do
    obj="$dir/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
    c++ "${flags[@]}" "-I$dir/tree/include" -c "$src" -o "$obj" 2>> "$dir/compile.log" &
    pids+=("$!")
    if ((${#pids[@]} >= 3)); then
      for p in "${pids[@]}"; do wait "$p" || bad=1; done
      pids=()
    fi
  done
  for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done
  if ((bad)); then echo "$name: does not compile ($dir/compile.log)"; continue; fi
  ar rcs "$dir/libgprs_host.a" "$dir"/obj/src_*.o
  c++ "${flags[@]}" "$dir"/obj/tests_*.o "$dir/libgprs_host.a" -o "$dir/gprs_tests" || { echo "$name: does not link"; continue; }
  "$dir/gprs_tests" > "$dir/tests.txt" 2> "$dir/tests.err"
  code=$?
  # the tools of a wrong tree that names a tool header: gprs_numeric for unit_tests.py
  if [[ "$name" == v_* ]]; then
    c++ "${flags[@]}" "-I$dir/tree/include" "$dir/tree/tools/gprs_numeric.cpp" "$dir/obj/tests_oracle.o" "$dir/libgprs_host.a" -o "$dir/gprs_numeric" 2>> "$dir/compile.log"
    c++ "${flags[@]}" "-I$dir/tree/include" "$dir/tree/tools/gprs_fuzz.cpp" "$dir/obj/tests_oracle.o" "$dir/libgprs_host.a" -o "$dir/gprs_fuzz" 2>> "$dir/compile.log"
    c++ "${flags[@]}" "-I$dir/tree/include" "$dir/tree/tools/gprs_presolve.cpp" "$dir/libgprs_host.a" -o "$dir/gprs_presolve" 2>> "$dir/compile.log"
  fi
  total=$(tail -1 "$dir/tests.txt")
  failing=$(grep '^FAIL ' "$dir/tests.txt" | sed 's/^FAIL //' | tr '\n' ' ')
  echo "$name: exit $code | $total | $(grep -c '^FAIL ' "$dir/tests.txt") fail: $failing"
  rm -rf "$dir/obj" "$dir/mutant"
done
