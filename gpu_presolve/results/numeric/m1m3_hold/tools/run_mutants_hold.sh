#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# run_mutants_hold.sh <tree (gpu_presolve dir)> <release build dir> <work dir> <jobs> <name>...
# Each wrong engine of check/make_mutants.py as a release build of the library with the tests
# of the tree: prints, per engine, the totals of gprs_tests and the tests that fail. It is
# results/numeric/m1/tools/run_mutants.sh with one addition: a wrong engine whose text is in a
# file outside src/ (make_mutants.py writes <name>/include/... or <name>/tools/... beside
# <name>/src) gets that file over the one of the tree, and every test is compiled against it.
# For the others the library and the tests that include a header of src/ are compiled, and the
# objects of every other test are those of the release build of the tree
# (build_host_local.sh, <release build dir>/obj). The flags are those of that build.
set -uo pipefail
tree="$1"; release="$2"; work="$3"; jobs="$4"; shift 4
mkdir -p "$work"
rm -rf "$work/src"
python3 "$tree/check/make_mutants.py" "$work/src" "$@" > "$work/make.log" || { cat "$work/make.log"; exit 1; }
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off)
for name in "$@"; do
  dir="$work/build/$name"
  rm -rf "$dir"; mkdir -p "$dir/tree" "$dir/obj"
  # The tests include internal headers by ../src, ../check and ../tools: a tree with the wrong
  # sources beside them.
  cp -R "$tree/include" "$tree/tests" "$tree/check" "$dir/tree/"
  mkdir -p "$dir/tree/tools"
  cp "$tree"/tools/*.hpp "$dir/tree/tools/"
  cp -R "$work/src/$name/src" "$dir/tree/src"
  outside=0
  for part in include tools; do
    if [[ -d "$work/src/$name/$part" ]]; then
      cp -R "$work/src/$name/$part/." "$dir/tree/$part/"
      outside=1
    fi
  done
  sources=("$dir"/tree/src/*.cpp)
  if ((outside)); then
    sources+=("$dir"/tree/tests/*.cpp)
  else
    while IFS= read -r test; do
      sources+=("$dir/tree/tests/$(basename "$test")")
    done < <(grep -l '"\.\./src/' "$tree"/tests/*.cpp)
  fi
  pids=(); bad=0
  for src in "${sources[@]}"; do
    obj="$dir/obj/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
    c++ "${flags[@]}" "-I$dir/tree/include" -c "$src" -o "$obj" 2>> "$dir/compile.log" &
    pids+=("$!")
    if ((${#pids[@]} >= jobs)); then
      for p in "${pids[@]}"; do wait "$p" || bad=1; done
      pids=()
    fi
  done
  for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done
  if ((bad)); then echo "$name: does not compile ($dir/compile.log)"; continue; fi
  objects=("$dir"/obj/*.o)
  for obj in "$release"/obj/tests_*.o; do
    if [[ ! -e "$dir/obj/$(basename "$obj")" ]]; then objects+=("$obj"); fi
  done
  c++ "${flags[@]}" "${objects[@]}" -o "$dir/gprs_tests" || { echo "$name: does not link"; continue; }
  "$dir/gprs_tests" > "$dir/tests.txt" 2> "$dir/tests.err"
  code=$?
  total=$(tail -1 "$dir/tests.txt")
  failing=$(grep '^FAIL ' "$dir/tests.txt" | sed 's/^FAIL //' | tr '\n' ' ')
  echo "$name: exit $code | $total | $failing"
  rm -rf "$dir/obj" "$dir/tree"
done
