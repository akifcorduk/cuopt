#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_m3.sh <tree (gpu_presolve dir)> <gprs_fuzz of the base> <gprs_fuzz of the branch>
#                <out dir> <seeds per profile> [first seed]
# Gate G4 of milestone M3: gprs_fuzz of the base and of the branch on the same seeds, through
# tools/run_campaign.sh with 3 processes, GPRS_FUZZ_SHOW=5 and GPRS_FUZZ_LIST=1 (one line per
# oracle failure), in the eight flag sets: none, --columns, --singletons, --probing --switches,
# --skew, --skew-singletons, --skew-kept, --probing-wide. 200001 seeds per profile are 3,000,015
# models per flag set. An empty name for the base runs the branch alone.
set -uo pipefail
tree="$1"; base="$2"; new="$3"; out="$4"; count="$5"; first="${6:-4300000000000}"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
log="$out/log.txt"
echo "$(date +%H:%M:%S) start: seeds per profile $count, first seed $first" >> "$log"
run() { # <name> <binary> <first seed> [flags]
  local name="$1" bin="$2" seed="$3"
  shift 3
  local t0=$SECONDS
  bash "$tree/tools/run_campaign.sh" "$bin" "$out/$name" "$seed" "$count" 3 "$@" \
    > "$out/$name.txt" 2>&1
  local code=$?
  echo "$(date +%H:%M:%S) $name: exit $code in $((SECONDS - t0)) s, first seed $seed, flags '$*', $(head -1 "$out/$name.txt")" >> "$log"
}
k=0
for set in "plain:" "columns:--columns" "singletons:--singletons" "probing_switches:--probing --switches" \
  "skew:--skew" "skew_singletons:--skew-singletons" "skew_kept:--skew-kept" "probing_wide:--probing-wide"; do
  name="${set%%:*}"
  read -r -a flags <<< "${set#*:}"
  seed=$((first + k * 100000000))
  k=$((k + 1))
  if [[ -n "$base" ]]; then run "${name}_base" "$base" "$seed" ${flags[@]+"${flags[@]}"}; fi
  run "${name}_new" "$new" "$seed" ${flags[@]+"${flags[@]}"}
done
echo "$(date +%H:%M:%S) end" >> "$log"
cat "$log"
