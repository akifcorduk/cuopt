#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Part 4 e: builds the engine with the counters of patch_cand.py (release flags) and runs it on
# the 240 benchmark dumps and the 17 local dumps, default options, and on random models
# (first seed 13000000000, 100,000 seeds per profile, no option). Two processes at most.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
ref="$S/export/gpu_presolve"
out="$S/cand/gen"
python3 -I "$S/cand/patch_cand.py" "$ref" "$out" || exit 1
mkdir -p "$out/obj"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$ref/include")
pids=()
for f in "$out"/src/*.cpp; do
  n="$(basename "$f" .cpp)"
  c++ "${flags[@]}" -c "$f" -o "$out/obj/src_$n.o" &
  pids+=("$!")
  if ((${#pids[@]} >= ${JOBS:-2})); then
    for p in "${pids[@]}"; do wait "$p" || exit 1; done
    pids=()
  fi
done
if ((${#pids[@]} > 0)); then
  for p in "${pids[@]}"; do wait "$p" || exit 1; done
fi
rm -f "$out/lib.a"
ar rcs "$out/lib.a" "$out"/obj/src_*.o
c++ "${flags[@]}" "-I$out/src" -c "$out/gprs_presolve.cpp" -o "$out/gprs_presolve.o" || exit 1
c++ "${flags[@]}" "$out/gprs_presolve.o" "$out/lib.a" -o "$out/gprs_presolve" || exit 1
c++ "${flags[@]}" "-I$out/src" "-I$ref/tools" "-I$ref" -c "$out/gprs_fuzz.cpp" -o "$out/gprs_fuzz.o" || exit 1
c++ "${flags[@]}" "$out/gprs_fuzz.o" "$S/build/release/obj/tests_oracle.o" "$out/lib.a" -o "$out/gprs_fuzz" || exit 1
: > "$out/dumps.txt"
for f in "$S"/../csr_dumps_bench/*.csr \
  /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps/*.csr; do
  echo "== $(basename "$f")" >> "$out/dumps.txt"
  "$out/gprs_presolve" "$f" >> "$out/dumps.txt" 2>&1
done
"$out/gprs_fuzz" 13000000000 100000 > "$out/fuzz.txt" 2>&1
echo finished >> "$out/dumps.txt"
