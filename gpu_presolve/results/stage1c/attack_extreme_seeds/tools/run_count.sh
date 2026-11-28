#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Part 2 c: what the skew limit stops, with the counting engine (patch_count.py), one process.
#   random models: first seed 12000000000, 200,000 seeds per profile, no option, --singletons,
#   --columns, with the limit at 0, 64, 4000 and inf (9,000,000 models per limit);
#   the 240 benchmark dumps and the 17 local dumps, default options, the same four limits.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
out="$S/count/out"
mkdir -p "$out"
for limit in 0 64 4000 inf; do
  for tag in plain sing cols; do
    opt=()
    [[ $tag == sing ]] && opt=(--singletons)
    [[ $tag == cols ]] && opt=(--columns)
    "$S/count/gen/gprs_fuzz" 12000000000 200000 ${opt[@]+"${opt[@]}"} --parallel-skew-units "$limit" \
      > "$out/fuzz.$limit.$tag.txt" 2>&1
    echo "fuzz $limit $tag exit $?" >> "$out/log.txt"
  done
done
for limit in 0 64 4000 inf; do
  : > "$out/dumps.$limit.txt"
  for f in "$S"/../csr_dumps_bench/*.csr \
    /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps/*.csr; do
    echo "== $(basename "$f")" >> "$out/dumps.$limit.txt"
    "$S/count/gen/gprs_presolve" "$f" --parallel-skew-units "$limit" >> "$out/dumps.$limit.txt" 2>&1
  done
  echo "dumps $limit done" >> "$out/log.txt"
done
echo finished >> "$out/log.txt"
