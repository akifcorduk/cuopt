#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# tests_in_todays_position.sh <tree (gpu_presolve dir)> <work dir> <jobs>
# Gate G1 for the unit tests: a copy of the tree in which the default of options_t::implied_band
# is the tolerance share, the engine before the option, and nothing else is changed; the tests
# of both builds (flags of build_host_local.sh). The tests that fail are those that state the
# default or run the new position at the defaults; every other test passes. Prints the totals
# and the tests that fail, per build.
set -uo pipefail
tree="$1"; work="$2"; jobs="$3"
rm -rf "$work"; mkdir -p "$work/tree"
cp -R "$tree/include" "$tree/src" "$tree/tests" "$tree/check" "$tree/tools" "$work/tree/"
python3 - "$work/tree/include/gprs/presolve.hpp" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = "  implied_band_t implied_band = implied_band_t::rounding;\n"
if text.count(old) != 1:
    sys.exit("the default of implied_band is found %d times" % text.count(old))
new = "  implied_band_t implied_band = implied_band_t::tolerance_share;\n"
open(path, "w").write(text.replace(old, new))
EOF
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$work/tree/include")
for build in assert release; do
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
  "$work/$build/gprs_tests" > "$work/$build.tests.txt" 2>&1
  echo "$build: exit $? | $(tail -1 "$work/$build.tests.txt")"
  grep '^FAIL ' "$work/$build.tests.txt" | sed 's/^FAIL /    /'
done
