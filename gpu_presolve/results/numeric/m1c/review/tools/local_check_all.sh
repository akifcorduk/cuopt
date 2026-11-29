#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# local_check_all.sh <local_check binary> <out file> [flags of the tool]
# local_check.cpp on the 240 benchmark dumps (structure check; no stored points on this
# machine) and on the 17 local dumps with the points of local_dumps/solutions and
# solutions_long (structure and crush check), one process, one instance after the other.
set -uo pipefail
tool="$1"
out="$2"
shift 2
bench="${BENCH_DUMPS:-/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench}"
local_dumps="${LOCAL_DUMPS:-/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps}"
: > "$out"
for dump in "$bench"/*.csr; do
  name="$(basename "$dump" .csr)"
  "$tool" "$dump" "$@" 2>&1 | sed "s/^/240 $name /" >> "$out"
done
for dump in "$local_dumps"/*.csr; do
  name="$(basename "$dump" .csr)"
  sols=()
  for dir in solutions solutions_long; do
    if [[ -f "$local_dumps/$dir/$name.gprssol" ]]; then
      sols+=(--solutions "$local_dumps/$dir/$name.gprssol")
    fi
  done
  "$tool" "$dump" ${sols[@]+"${sols[@]}"} "$@" 2>&1 | sed "s/^/17 $name /" >> "$out"
done
for which in 240 17; do
  for mode in default primal; do
    lines=$(grep -c "^$which [^ ]* $mode " "$out")
    silent=$(grep "^$which [^ ]* $mode " "$out" | grep -c "structure silent")
    crushed=$(grep "^$which [^ ]* $mode " "$out" | grep -vc "crush points 0 none")
    crush_ok=$(grep "^$which [^ ]* $mode " "$out" | grep -c "crush points [0-9]* ok")
    echo "the $which, $mode: $lines results, structure silent on $silent, with points" \
      "$crushed, crush check passed on $crush_ok"
  done
done
