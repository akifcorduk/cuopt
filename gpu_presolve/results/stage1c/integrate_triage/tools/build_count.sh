#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# build_count.sh <gpu_presolve root> <release build dir of that root> <generated dir>
# The counting engine of results/stage1c/attack_extreme_seeds/tools/patch_count.py for the
# tree: the patched parallel rows with the other objects of the release build, and the two
# patched tools. Leaves <generated dir>/gprs_fuzz and <generated dir>/gprs_presolve.
set -euo pipefail
root="$1"
build="$2"
gen="$3"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$root/include")
c++ "${flags[@]}" "-I$root/src" -c "$gen/rules_parallel_rows.cpp" -o "$gen/rows.o" &
c++ "${flags[@]}" "-I$root/tools" "-I$root" -c "$gen/gprs_fuzz.cpp" -o "$gen/fuzz.o" &
c++ "${flags[@]}" "-I$root/tools" -c "$gen/gprs_presolve.cpp" -o "$gen/presolve.o" &
wait
objs=()
for o in "$build"/obj/src_*.o; do
  [[ "$(basename "$o")" == src_rules_parallel_rows.o ]] || objs+=("$o")
done
c++ "${flags[@]}" "$gen/fuzz.o" "$build/obj/tests_oracle.o" "${objs[@]}" "$gen/rows.o" -o "$gen/gprs_fuzz"
c++ "${flags[@]}" "$gen/presolve.o" "${objs[@]}" "$gen/rows.o" -o "$gen/gprs_presolve"
echo "built $gen/gprs_fuzz and $gen/gprs_presolve"
