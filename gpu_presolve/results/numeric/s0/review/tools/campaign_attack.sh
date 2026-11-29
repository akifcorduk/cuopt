#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# campaign_attack.sh <tree (gpu_presolve dir)> <build dir> <out dir> <first seed base>
# The reviewer's campaign of S0: gprs_fuzz through tools/run_campaign.sh with 3 processes,
# GPRS_FUZZ_SHOW=5, 200,001 seeds per profile (3,000,015 models) per flag set in the release
# build and 66,669 (1,000,035 models) in the assertion build, with seeds of its own.
set -uo pipefail
tree="$1"; build="$2"; out="$3"; base="$4"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5
log="$out/log.txt"
echo "$(date +%H:%M:%S) start" >> "$log"
run() { # <name> <build> <first seed> <seeds per profile> [flags]
  local name="$1" b="$2" first="$3" count="$4"
  shift 4
  local t0=$SECONDS
  bash "$tree/tools/run_campaign.sh" "$build/$b/gprs_fuzz" "$out/$name" "$first" "$count" 3 "$@" \
    > "$out/$name.txt" 2>&1
  local code=$?
  echo "$(date +%H:%M:%S) $name: exit $code in $((SECONDS - t0)) s, first seed $first, seeds per profile $count, flags '$*', $(head -1 "$out/$name.txt")" >> "$log"
}
run release_plain release $((base)) 200001
run release_columns release $((base + 100000000000)) 200001 --columns
run release_singletons release $((base + 200000000000)) 200001 --singletons
run release_probing_switches release $((base + 300000000000)) 200001 --probing --switches
run assert_plain assert $((base + 400000000000)) 66669
run assert_columns assert $((base + 500000000000)) 66669 --columns
run assert_singletons assert $((base + 600000000000)) 66669 --singletons
run assert_probing_switches assert $((base + 700000000000)) 66669 --probing --switches
echo "$(date +%H:%M:%S) end" >> "$log"
