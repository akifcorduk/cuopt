#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# run_planted.sh <campaign.py> <out root> <name=driver> ...
# The 100,000 planted models of the validity critique (seeds 11, 12 with 10,000 models and 21
# to 24 with 20,000) through each driver, at most three processes at a time.
set -uo pipefail
tool="$1"; root="$2"; shift 2
jobs=()
for pair in "11 10000" "12 10000" "21 20000" "22 20000" "23 20000" "24 20000"; do
  read -r seed count <<< "$pair"
  for item in "$@"; do
    name="${item%%=*}"; driver="${item#*=}"
    python3 "$tool" run "$driver" "$seed" "$count" "$root/$name" ${EXTRA:-} > /dev/null &
    jobs+=("$!")
    if ((${#jobs[@]} >= 3)); then
      for j in "${jobs[@]}"; do wait "$j"; done
      jobs=()
    fi
  done
done
for j in ${jobs[@]+"${jobs[@]}"}; do wait "$j"; done
for item in "$@"; do
  name="${item%%=*}"
  echo "== $name"
  python3 "$tool" total "$root/$name"
done
