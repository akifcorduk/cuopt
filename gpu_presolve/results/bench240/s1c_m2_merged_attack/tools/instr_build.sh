#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# instr_build.sh: the scratch copy instr/gpu_presolve of the merged engine, whose simple probing
# prints every row it takes when GPRS_PROBE_TRACE is set (row, whether a parallel record names
# it as its kept row, the two gaps and their error bounds). Release flags; every other object
# is that of my release build. Builds instr/build/gprs_presolve and instr/build/prow_probe.
set -euo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
G=$S/instr/gpu_presolve
O=$S/instr/build
mkdir -p "$O"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$G/include")
c++ "${flags[@]}" -c "$G/src/rules_simple_probing.cpp" -o "$O/rules_simple_probing.o"
objs=()
for f in "$S"/build/merged/release/obj/src_*.o; do
  if [[ $f == *src_rules_simple_probing.o ]]; then objs+=("$O/rules_simple_probing.o"); else objs+=("$f"); fi
done
c++ "${flags[@]}" "$S/build/merged/release/obj/tools_gprs_presolve.o" "${objs[@]}" -o "$O/gprs_presolve"
c++ "${flags[@]}" "-I$G/tests" "-I$G/check" "-I$G/src" "-I$G/tools" -DPROBE_CHAIN -DPROBE_UNEQUAL \
  "$S/known/prow/probe.cpp" "${objs[@]}" -o "$O/prow_probe"
echo "built $O/gprs_presolve and $O/prow_probe"
