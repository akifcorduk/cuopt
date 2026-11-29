#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Builds draw_compare: the draw of tools/gprs_fuzz.cpp of commit 20f600536 against
# tools/switch_values.hpp of this tree.
#
#   build_draw_compare.sh <old tree> <build dir> <output binary>
#
# <old tree>: a tree of commit 20f600536, for example
#   git archive 20f600536 gpu_presolve/tools gpu_presolve/tests/oracle.hpp gpu_presolve/check \
#     gpu_presolve/include | tar -x -C <old tree>
# <build dir>: a release build of build_host_local.sh of this tree (obj/tests_oracle.o and
# libgprs_host.a are linked).

set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../../../../.." && pwd)"
old="$1"
build="$2"
out="$3"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off)
tmp="$(mktemp -d)"
c++ "${flags[@]}" "-I$old/gpu_presolve/include" \
  "-DOLD_FUZZ=\"$old/gpu_presolve/tools/gprs_fuzz.cpp\"" -c "$here/draw_old.cpp" -o "$tmp/draw_old.o"
c++ "${flags[@]}" "-I$project/include" -c "$here/draw_compare.cpp" -o "$tmp/draw_compare.o"
c++ "${flags[@]}" "$tmp/draw_compare.o" "$tmp/draw_old.o" "$build/obj/tests_oracle.o" \
  "$build/libgprs_host.a" -o "$out"
rm -rf "$tmp"
echo "built $out"
