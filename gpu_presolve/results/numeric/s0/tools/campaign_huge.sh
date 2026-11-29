#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_huge.sh <tree (gpu_presolve dir)> <build dir> <out dir> <models per run> <processes>
# The profiles in which the 17 seeds of class C2 were found (open_ends, huge_parallel,
# huge_equations), each without a flag and with --singletons, --columns and --switches:
# what the removed allowance offset_rounding used to cover.
set -uo pipefail
tree="$1"; build="$2"; out="$3"; count="$4"; procs="$5"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5
log="$out/log.txt"
echo "$(date +%H:%M:%S) start" >> "$log"
first=4200000000000
for profile in open_ends huge_parallel huge_equations; do
  for flag in plain singletons columns switches; do
    name="release_${profile}_${flag}"
    args=(--profile "$profile")
    if [[ "$flag" != plain ]]; then args+=("--$flag"); fi
    t0=$SECONDS
    bash "$tree/tools/run_campaign.sh" "$build/release/gprs_fuzz" "$out/$name" "$first" "$count" "$procs" \
      "${args[@]}" > "$out/$name.txt" 2>&1
    code=$?
    echo "$(date +%H:%M:%S) $name: exit $code in $((SECONDS - t0)) s, first seed $first, seeds $count, flags '${args[*]}', $(head -1 "$out/$name.txt")" >> "$log"
    first=$((first + 100000000000))
  done
done
echo "$(date +%H:%M:%S) end" >> "$log"
