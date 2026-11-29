#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# wrong_engines.sh <tree (gpu_presolve dir)> <release build dir of that tree> <work dir> <name>...
# The review's runner of wrong engines (check/make_mutants.py): for each name the sources that
# the wrong engine changes are compiled again (they are .cpp files of src; a changed header
# stops the script), linked with the other objects of the release build, and the tests are run.
# Prints per engine the last line of the test run and the tests that fail. One compiler at a
# time.
set -uo pipefail
tree="$1"
build="$2"
work="$3"
shift 3
mkdir -p "$work"
python3 "$tree/check/make_mutants.py" "$work/src" "$@" > "$work/make.log" || {
  cat "$work/make.log"
  exit 1
}
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$tree/include")
for name in "$@"; do
  dir="$work/build/$name"
  rm -rf "$dir"
  mkdir -p "$dir"
  objects=()
  bad=0
  for src in "$work/src/$name/src"/*; do
    file="$(basename "$src")"
    if cmp -s "$src" "$tree/src/$file"; then continue; fi
    if [[ "$file" != *.cpp ]]; then
      echo "$name: changes the header $file, not built here"
      bad=1
      break
    fi
    # Beside the sources of the tree, so that the internal headers are found.
    cp "$src" "$dir/$file"
    if ! c++ "${flags[@]}" "-I$tree/src" -c "$dir/$file" -o "$dir/src_${file%.cpp}.o" \
      2> "$dir/compile.log"; then
      echo "$name: does not compile ($dir/compile.log)"
      bad=1
      break
    fi
    objects+=("src_${file%.cpp}.o")
  done
  if ((bad)); then continue; fi
  link=()
  for obj in "$build"/obj/src_*.o "$build"/obj/tests_*.o; do
    replaced=0
    for o in ${objects[@]+"${objects[@]}"}; do
      if [[ "$(basename "$obj")" == "$o" ]]; then replaced=1; fi
    done
    if ((replaced)); then link+=("$dir/$(basename "$obj")"); else link+=("$obj"); fi
  done
  c++ -std=c++17 -O2 "${link[@]}" -o "$dir/gprs_tests" || {
    echo "$name: does not link"
    continue
  }
  "$dir/gprs_tests" > "$dir/tests.txt" 2> "$dir/tests.err"
  code=$?
  total=$(tail -1 "$dir/tests.txt")
  failing=$(grep '^FAIL ' "$dir/tests.txt" | sed 's/^FAIL //' | tr '\n' ' ')
  echo "$name: exit $code | ${#objects[@]} source(s) | $total | $failing"
done
