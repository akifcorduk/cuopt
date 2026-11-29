#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# tests_in_todays_position.sh <tree (gpu_presolve dir)> <work dir> <jobs> [<build> ...]
# Gate G1 for the unit tests of the merged tree: a copy of the tree in which the defaults of
# the four new switches (singleton_rounding, column_crossing, rest_error, implied_band) are
# today's positions, the engine before the two milestones, and nothing else is changed; the
# tests of the builds that are named (assert, release; both without a name; flags of
# build_host_local.sh). The tests that fail are those that state a default or run a new
# position at the default options; tests_today_table.py says for each what it was in the base.
# Writes <work dir>/<build>.tests.txt (the lines of the tests) and .tests.err (the reports of
# the checks that fail) and prints the totals.
set -uo pipefail
tree="$1"; work="$2"; jobs="$3"; shift 3
builds=("$@")
if ((${#builds[@]} == 0)); then builds=(assert release); fi
rm -rf "$work"; mkdir -p "$work/tree"
cp -R "$tree/include" "$tree/src" "$tree/tests" "$tree/check" "$tree/tools" "$work/tree/"
python3 - "$work/tree/include/gprs/presolve.hpp" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
for old, new in (
    (
        "  singleton_rounding_t singleton_rounding = singleton_rounding_t::row;\n",
        "  singleton_rounding_t singleton_rounding = singleton_rounding_t::column;\n",
    ),
    (
        "  column_crossing_t column_crossing = column_crossing_t::row_judges;\n",
        "  column_crossing_t column_crossing = column_crossing_t::column_tolerance;\n",
    ),
    (
        "  rest_error_t rest_error = rest_error_t::rest_only;\n",
        "  rest_error_t rest_error = rest_error_t::with_own_term;\n",
    ),
    (
        "  implied_band_t implied_band = implied_band_t::rounding;\n",
        "  implied_band_t implied_band = implied_band_t::tolerance_share;\n",
    ),
):
    if text.count(old) != 1:
        sys.exit("a default is found %d times: %s" % (text.count(old), old))
    text = text.replace(old, new)
open(path, "w").write(text)
EOF
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$work/tree/include")
for build in "${builds[@]}"; do
  define=()
  if [[ "$build" == assert ]]; then define=(-DGPRS_ASSERT=1); fi
  mkdir -p "$work/$build"
  pids=(); bad=0
  for src in "$work"/tree/src/*.cpp "$work"/tree/tests/*.cpp; do
    obj="$work/$build/$(basename "$(dirname "$src")")_$(basename "$src" .cpp).o"
    c++ "${flags[@]}" ${define[@]+"${define[@]}"} -c "$src" -o "$obj" &
    pids+=("$!")
    if ((${#pids[@]} >= jobs)); then
      for p in "${pids[@]}"; do wait "$p" || bad=1; done
      pids=()
    fi
  done
  for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done
  if ((bad)); then echo "$build: does not compile"; continue; fi
  c++ "${flags[@]}" "$work/$build"/*.o -o "$work/$build/gprs_tests" || { echo "$build: does not link"; continue; }
  "$work/$build/gprs_tests" > "$work/$build.tests.txt" 2> "$work/$build.tests.err"
  echo "$build: exit $? | $(tail -1 "$work/$build.tests.txt")"
  rm -rf "${work:?}/$build"
done
