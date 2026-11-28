#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ident_build.sh: tools/gprs_ident.cpp of the integrated tree, built against the headers and
# the library of the engine of the project branch (base) and of the integrated engine (head),
# release and assertion build. The generator is the integrated tree's tests/oracle.cpp for
# both, as tools/run_ident.sh does it.
set -euo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
R="$S/head_export/gpu_presolve"
B="$S/base_export/gpu_presolve"
mkdir -p "$S/ident"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off)
one() { # <include dir> <build dir> <kind> <out>
  local extra=()
  [[ "$3" == assert ]] && extra=(-DGPRS_ASSERT=1)
  c++ "${flags[@]}" ${extra[@]+"${extra[@]}"} "-I$1" "$R/tools/gprs_ident.cpp" "$R/tests/oracle.cpp" \
    "$2/$3/libgprs_host.a" -o "$4"
}
one "$B/include" "$S/build_base" release "$S/ident/ident_base_release" &
one "$R/include" "$S/build" release "$S/ident/ident_head_release" &
one "$B/include" "$S/build_base" assert "$S/ident/ident_base_assert" &
wait
one "$R/include" "$S/build" assert "$S/ident/ident_head_assert"
ls -la "$S/ident"
