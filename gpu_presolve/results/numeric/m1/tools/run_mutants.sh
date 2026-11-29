#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# run_mutants.sh <tree (gpu_presolve dir)> <release build dir> <work dir> <jobs> <name>...
# Each wrong engine of check/make_mutants.py as a release build of the library with the tests
# of the tree: prints, per engine, the totals of gprs_tests and the tests that fail.
# The library of a wrong engine and the tests that include a header of src/ are compiled; the
# objects of every other test are those of the release build of the tree (build_host_local.sh,
# <release build dir>/obj), which no file of src/ enters. The flags are those of that build.
set -uo pipefail
tree="$1"; release="$2"; work="$3"; jobs="$4"; shift 4
mkdir -p "$work"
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
  sources=("$dir"/tree/src/*.cpp)
  while IFS= read -r test; do
    sources+=("$dir/tree/tests/$(basename "$test")")
  done < <(grep -l '"\.\./src/' "$tree"/tests/*.cpp)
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
