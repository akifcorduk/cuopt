#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# mutant_tests.sh <root> <build dir> <mutants dir> <work dir> <assert|release> <name>...
# Each wrong engine whose text lies in src/rules_parallel_rows.cpp, through the tests: the
# source of the wrong engine is compiled with the flags of build_host_local.sh (-Werror) and
# linked with the other objects of the build and its test objects. One line per engine in
# <work dir>/<build>.table.txt: name, build verdict, tests run, tests failed, exit code, and the
# first failing tests.
set -uo pipefail
root="$1"
build="$2"
mut="$3"
work="$4"
kind="$5"
shift 5
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$root/include")
[[ "$kind" == assert ]] && flags+=(-DGPRS_ASSERT=1)
mkdir -p "$work"
for name in "$@"; do
  src="$mut/$name/src"
  out="$work/$kind.$name"
  mkdir -p "$out"
  changed=()
  for f in "$src"/*; do
    cmp -s "$f" "$root/src/$(basename "$f")" || changed+=("$(basename "$f")")
  done
  if [[ "${changed[*]}" != "rules_parallel_rows.cpp" ]]; then
    echo "$name - changes ${changed[*]}: not this script's case" >> "$work/$kind.table.txt"
    continue
  fi
  if ! c++ "${flags[@]}" "-I$src" -c "$src/rules_parallel_rows.cpp" -o "$out/rows.o" \
    2> "$out/compile.txt"; then
    echo "$name build_failed" >> "$work/$kind.table.txt"
    continue
  fi
  objs=()
  for o in "$build/$kind"/obj/src_*.o; do
    [[ "$(basename "$o")" == src_rules_parallel_rows.o ]] || objs+=("$o")
  done
  c++ "${flags[@]}" "$build/$kind"/obj/tests_*.o "${objs[@]}" "$out/rows.o" -o "$out/gprs_tests" ||
    {
      echo "$name link_failed" >> "$work/$kind.table.txt"
      continue
    }
  "$out/gprs_tests" > "$out/tests.txt" 2>&1
  code=$?
  total="$(grep -o '^[0-9]* tests, [0-9]* failed' "$out/tests.txt" | tail -1)"
  failed="$(grep -c '^FAIL ' "$out/tests.txt")"
  first="$(grep '^FAIL ' "$out/tests.txt" | head -4 | awk '{print $2}' | tr '\n' ' ')"
  echo "$name built | ${total:-no total line} | FAIL lines $failed | exit $code | $first" \
    >> "$work/$kind.table.txt"
  rm -f "$out/gprs_tests" "$out/rows.o"
done
