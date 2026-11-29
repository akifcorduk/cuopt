#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_s0.sh <tree (gpu_presolve dir)> <build dir> <out dir>
# The campaign gate of S0: gprs_fuzz through tools/run_campaign.sh with 3 processes,
# GPRS_FUZZ_SHOW=5: 3,000,000 models per flag set in the release build and 1,000,000 in the
# assertion build, flag sets none, --columns, --singletons, --probing --switches.
set -uo pipefail
tree="$1"; build="$2"; out="$3"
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
run release_plain release 4100000000000 200001
run release_columns release 4100100000000 200001 --columns
run release_singletons release 4100200000000 200001 --singletons
run release_probing_switches release 4100300000000 200001 --probing --switches
run assert_plain assert 4100400000000 66669
run assert_columns assert 4100500000000 66669 --columns
run assert_singletons assert 4100600000000 66669 --singletons
run assert_probing_switches assert 4100700000000 66669 --probing --switches
echo "$(date +%H:%M:%S) end" >> "$log"
