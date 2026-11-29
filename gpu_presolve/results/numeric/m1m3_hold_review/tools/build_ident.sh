#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# build_ident.sh: the identity tool of the hold tree (tools/gprs_ident.cpp, tests/oracle.cpp)
# against the headers and the release library of each export; and against the assertion library
# of the hold. One compiler at a time.
set -uo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
src="$V/export_hold/gpu_presolve"
mkdir -p "$V/ident"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off)
for name in base m1 m3 merged hold; do
  c++ "${flags[@]}" "-I$V/export_$name/gpu_presolve/include" "$src/tools/gprs_ident.cpp" \
    "$src/tests/oracle.cpp" "$V/build_$name/release/libgprs_host.a" -o "$V/ident/ident_$name"
  echo "ident_$name: exit $?"
done
c++ "${flags[@]}" -DGPRS_ASSERT=1 "-I$V/export_hold/gpu_presolve/include" "$src/tools/gprs_ident.cpp" \
  "$src/tests/oracle.cpp" "$V/build_hold/assert/libgprs_host.a" -o "$V/ident/ident_hold_assert"
echo "ident_hold_assert: exit $?"
