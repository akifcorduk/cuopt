#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cc.sh <source.cpp> <out binary> <engine: merged|sw|sp|pr|base> <release|assert> [extra flags]
# One scratch program against my build of an engine, with the include paths of that engine's
# exported tree: include/, tests/, check/, src/, tools/. Links the library and the oracle.
set -euo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
src=$1
out=$2
engine=$3
kind=$4
shift 4
tree=${TREE:-$S/export/$engine/gpu_presolve}
bdir=${BDIR:-$S/build/$engine}
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include" "-I$tree/tests" "-I$tree/check" "-I$tree/src" "-I$tree/tools")
if [[ $kind == assert ]]; then flags+=(-DGPRS_ASSERT=1); fi
c++ "${flags[@]}" "$@" "$src" "$bdir/$kind/obj/tests_oracle.o" "$bdir/$kind/libgprs_host.a" -o "$out"
echo "built $out"
