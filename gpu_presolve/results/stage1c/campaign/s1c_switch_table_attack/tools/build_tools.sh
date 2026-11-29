#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Builds the tools of this directory against a build of build_host_local.sh.
#
#   build_tools.sh <build dir> <out dir>
#
# <build dir>/release holds libgprs_host.a and obj/tests_oracle.o of the tree. <out dir> gets
#   draw_check   the draw of commit 20f600536 against the draw of the tree (draw_check.cpp);
#                tools/gprs_fuzz.cpp of that commit is read from git into <out dir>
#   old_fuzz     gprs_fuzz of commit 20f600536, linked with the library of the tree (the engine
#                sources of the two commits are equal: git diff of src and include is empty)
#   attack_dump  the model of a seed, or a model file, with its result as a trace for the
#                exact judge (attack_dump.cpp)
#   balance_check  probing_balance above 2 against 2 on generated models (balance_check.cpp)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../../../../.." && pwd)"
build="$1"
out="$2"
mkdir -p "$out/old"
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$project/include" "-I$project/tools")
if [[ "$(uname -m)" == "x86_64" ]]; then flags+=(-mfma); fi
if [[ -n "$(git -C "$project" diff 20f600536 HEAD --stat -- src include)" ]]; then
  echo "build_tools.sh: the engine sources differ from commit 20f600536" >&2
  exit 1
fi
git -C "$project" show 20f600536:gpu_presolve/tools/gprs_fuzz.cpp > "$out/old/gprs_fuzz_old.cpp"
lib=("$build/release/obj/tests_oracle.o" "$build/release/libgprs_host.a")
c++ "${flags[@]}" -Wno-unused-function "-DOLD_FUZZ=\"$out/old/gprs_fuzz_old.cpp\"" \
  "$here/draw_check.cpp" "${lib[@]}" -o "$out/draw_check"
c++ "${flags[@]}" "$out/old/gprs_fuzz_old.cpp" "${lib[@]}" -o "$out/old_fuzz"
c++ "${flags[@]}" -Wno-unused-function "-DNEW_FUZZ=\"$project/tools/gprs_fuzz.cpp\"" \
  "$here/attack_dump.cpp" "${lib[@]}" -o "$out/attack_dump"
c++ "${flags[@]}" -Wno-unused-function "-DNEW_FUZZ=\"$project/tools/gprs_fuzz.cpp\"" \
  "$here/balance_check.cpp" "${lib[@]}" -o "$out/balance_check"
echo "built: $(ls "$out" | tr '\n' ' ')"
