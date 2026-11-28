#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# count_dumps.sh <limit>...: what the skew limit stops on the 240 benchmark dumps and the 17
# local dumps, default options, with the counting engine of the integrated tree
# (results/stage1c/attack_extreme_seeds/tools/patch_count.py, build_count.sh), one process.
# One line per limit: the sums of the 18 counters over the 257 files, in the order of
# patch_count.py.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
out="$S/count_out"
mkdir -p "$out"
for limit in "$@"; do
  : > "$out/dumps.$limit.txt"
  for f in "$S"/../csr_dumps_bench/*.csr \
    /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps/*.csr; do
    "$S/count_gen/gprs_presolve" "$f" --parallel-skew-units "$limit" | grep "^attack_counts" \
      >> "$out/dumps.$limit.txt"
  done
  awk -v limit="$limit" '{for (i = 2; i <= NF; ++i) s[i] += $i; n = NF}
       END {printf "dumps limit=%s files=%d attack_counts", limit, NR;
            for (i = 2; i <= n; ++i) printf " %d", s[i]; printf "\n"}' "$out/dumps.$limit.txt" \
    >> "$out/counts.txt"
done
