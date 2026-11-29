#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_assert.sh <tree (gpu_presolve dir)> <gprs_fuzz of the assertion build> <out dir>
# The assertion build of the branch under gprs_fuzz, tools/run_campaign.sh with 3 processes:
# 66669 seeds per profile (1,000,035 models) without a flag, with --singletons and with
# --free-singletons, in the new position and, for the last one, with the rounded factor as
# well. An assertion that fires ends its process, which run_campaign.sh reports.
set -uo pipefail
tree="$1"
bin="$2"
out="$3"
mkdir -p "$out"
run() { # <name> <first seed> [flags]
  local name="$1" first="$2"
  shift 2
  local t0=$SECONDS
  bash "$tree/tools/run_campaign.sh" "$bin" "$out/$name" "$first" 66669 3 "$@" \
    > "$out/$name.txt" 2>&1
  echo "$name: exit $? in $((SECONDS - t0)) s, first seed $first, flags '$*', $(head -1 "$out/$name.txt")"
}
run plain 6400000000000
run singletons 6400100000000 --singletons
run free 6400200000000 --free-singletons
run free_factor 6400200000000 --free-singletons --subtraction-shift factor
