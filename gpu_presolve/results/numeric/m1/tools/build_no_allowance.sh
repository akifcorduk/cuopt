#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# build_no_allowance.sh <tree (gpu_presolve dir)> <release build dir> <out dir>
# gprs_fuzz of the tree with the oracle's allowance slack_in_objective taken away: the oracle
# of tests/oracle.cpp with `slack` set to 0 in check_result, linked with the library and the
# campaign tool of the release build. For the question of milestone M1 whether the allowance
# can go: the seeds and models that fail with this tool and pass with the tree's need it.
set -euo pipefail
tree="$1"; release="$2"; out="$3"
mkdir -p "$out/tests"
cp "$tree/tests/oracle.hpp" "$out/tests/"
sed 's|  double slack = slack_in_objective(c.model, options.tol);|  double slack = 0. * slack_in_objective(c.model, options.tol);|' \
  "$tree/tests/oracle.cpp" > "$out/tests/oracle.cpp"
if cmp -s "$tree/tests/oracle.cpp" "$out/tests/oracle.cpp"; then
  echo "build_no_allowance.sh: the line of the allowance is not in tests/oracle.cpp" >&2
  exit 1
fi
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$tree/include")
c++ "${flags[@]}" -c "$out/tests/oracle.cpp" -o "$out/oracle.o"
c++ "${flags[@]}" "$release/obj/tools_gprs_fuzz.o" "$out/oracle.o" "$release/libgprs_host.a" \
  -o "$out/gprs_fuzz"
echo "$out/gprs_fuzz"
