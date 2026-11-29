#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_huge_m1.sh <tree (gpu_presolve dir)> <gprs_fuzz> <out dir> <models per run> <procs>
#                     [<profiles, default "open_ends huge_parallel huge_equations">]
# The profiles with huge bounds (open_ends, huge_parallel, huge_equations), each without a flag
# and with --singletons, --columns and --switches, through one gprs_fuzz with GPRS_FUZZ_LIST=1:
# the question of milestone M1 whether the oracle's allowance slack_in_objective can go, asked
# with the tool of build_no_allowance.sh. The seeds are those of results/numeric/s0/tools/
# campaign_huge.sh, whichever profiles a call runs (two calls can share the work).
set -uo pipefail
tree="$1"; tool="$2"; out="$3"; count="$4"; procs="$5"
wanted=" ${6:-open_ends huge_parallel huge_equations} "
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
log="$out/log.txt"
echo "$(date +%H:%M:%S) start" >> "$log"
first=4200000000000
for profile in open_ends huge_parallel huge_equations; do
  for flag in plain singletons columns switches; do
    name="${profile}_${flag}"
    if [[ "$wanted" != *" $profile "* ]]; then
      first=$((first + 100000000000))
      continue
    fi
    args=(--profile "$profile")
    if [[ "$flag" != plain ]]; then args+=("--$flag"); fi
    t0=$SECONDS
    bash "$tree/tools/run_campaign.sh" "$tool" "$out/$name" "$first" "$count" "$procs" \
      "${args[@]}" > "$out/$name.txt" 2>&1
    code=$?
    echo "$(date +%H:%M:%S) $name: exit $code in $((SECONDS - t0)) s, first seed $first, seeds $count, flags '${args[*]}', $(head -1 "$out/$name.txt")" >> "$log"
    first=$((first + 100000000000))
  done
done
echo "$(date +%H:%M:%S) end" >> "$log"
