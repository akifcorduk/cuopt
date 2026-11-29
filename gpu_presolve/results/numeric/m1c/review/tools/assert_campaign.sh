#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# assert_campaign.sh <gprs_fuzz of the assertion build> <out dir> [seeds per profile]
# The assertion build of the engine on five flag sets, one process, 66,667 seeds per profile
# (1,000,005 models per set), first seeds 8200000000000 + k * 100000000: a process that ends
# without its summary lines stopped at an assertion.
set -uo pipefail
tool="$1"
out="$2"
count="${3:-66667}"
mkdir -p "$out"
sets=(
  "plain"
  "singletons --singletons"
  "columns --columns"
  "free --free-singletons"
  "free_singletons --free-singletons --singletons"
  "free_factor --free-singletons --subtraction-shift factor"
)
k=0
for entry in "${sets[@]}"; do
  read -r name flags <<< "$entry"
  first=$((8200000000000 + k * 100000000))
  k=$((k + 1))
  # shellcheck disable=SC2086
  "$tool" "$first" "$count" $flags > "$out/$name.txt" 2>&1
  code=$?
  echo "$name: exit $code | $(grep -c '^structure ' "$out/$name.txt") summary |" \
    "$(grep '^models ' "$out/$name.txt" | cut -d'|' -f1)" \
    "| $(grep -ci 'assert' "$out/$name.txt") lines with an assertion"
done
