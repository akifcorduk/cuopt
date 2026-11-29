#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# c1_seeds.sh <name=gprs_fuzz binary> ...
# The 13 campaign seeds of class C1 (an optimum 1.1e-9 to 2.2e-9 below the base optimum)
# through each gprs_fuzz: one line per seed and tool with the exit code, the oracle failures
# and the first failure line. The seeds of the campaigns with --switches drew from the table
# of 17 values (--table 17).
set -uo pipefail
seeds=(
  "open_ends 5302642968 --singletons"
  "huge_parallel 10100538218"
  "dense 1000003670828"
  "huge_parallel 1000052005627"
  "huge_equations 1000052005627"
  "dense 1000070054017"
  "open_ends 1000294564032 --columns"
  "bounded_continuous 1000427998608 --singletons"
  "binary 2000288957215 --columns --switches --table 17"
  "huge_parallel 2000219054768 --columns --switches --table 17"
  "huge_parallel 2000290657558 --columns --switches --table 17"
  "huge_equations 2000046240541 --switches --table 17"
  "binary 2000143400775 --singletons --switches --table 17"
)
for item in "$@"; do
  name="${item%%=*}"; tool="${item#*=}"
  bad=0
  for s in "${seeds[@]}"; do
    read -r profile seed flags <<< "$s"
    # shellcheck disable=SC2086
    out=$("$tool" "$seed" 1 --profile "$profile" $flags 2>&1)
    code=$?
    fails=$(echo "$out" | grep "^models " | sed "s/.* failures \([0-9]*\) reduced-outside.*/\1/")
    echo "$name | $profile $seed $flags | exit $code | oracle failures $fails | $(echo "$out" | grep "^FAIL" | cut -c1-200)"
    if [[ "$code" != 0 ]]; then bad=$((bad + 1)); fi
  done
  echo "$name: $bad of ${#seeds[@]} seeds fail"
done
