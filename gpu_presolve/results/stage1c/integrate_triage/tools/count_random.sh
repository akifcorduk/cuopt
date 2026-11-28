#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# count_random.sh <limit>...: what the skew limit stops on random models as the generator
# draws them, with the counting engine of the integrated tree (patch_count.py), one process:
# first seed 12000000000 (the attack's), 200,000 seeds per profile, 15 profiles, no profile
# option, --singletons, --columns and --probing: 12,000,000 models per limit.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
out="$S/count_out"
mkdir -p "$out"
for limit in "$@"; do
  for tag in plain sing cols prob; do
    opt=()
    [[ $tag == sing ]] && opt=(--singletons)
    [[ $tag == cols ]] && opt=(--columns)
    [[ $tag == prob ]] && opt=(--probing)
    "$S/count_gen/gprs_fuzz" 12000000000 200000 ${opt[@]+"${opt[@]}"} --parallel-skew-units "$limit" \
      > "$out/fuzz.$limit.$tag.txt" 2>&1
    echo "random limit=$limit options=$tag $(grep '^models' "$out/fuzz.$limit.$tag.txt" | awk '{print $1, $2, $7, $8}') $(grep '^attack_counts' "$out/fuzz.$limit.$tag.txt")" >> "$out/counts.txt"
  done
done
