#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# c2_seeds.sh <name=build dir with gprs_fuzz> ...
# The 17 campaign seeds of class C2 through gprs_fuzz of each build: one line per seed and
# build with the exit code and the oracle failures.
set -uo pipefail
seeds=(
  "open_ends 403349198"
  "huge_parallel 1000074524938"
  "huge_equations 1000149468558 --singletons"
  "open_ends 1000110929538 --singletons"
  "equations 1000118664898 --singletons"
  "huge_parallel 1000209869848 --columns"
  "huge_parallel 1000242124018 --columns"
  "huge_parallel 1000342975398"
  "huge_equations 1000409012258 --singletons"
  "huge_parallel 1000409012258 --singletons"
  "open_ends 1000407955258 --singletons"
  "huge_equations 2000441508493 --singletons --switches"
  "huge_equations 2000221017098 --columns --switches"
  "huge_equations 2000282741238 --columns --switches"
  "huge_equations 2000054779158 --switches"
  "huge_parallel 2000054779158 --switches"
  "huge_parallel 2000078578158 --switches"
)
for item in "$@"; do
  name="${item%%=*}"; dir="${item#*=}"
  bad=0
  for s in "${seeds[@]}"; do
    read -r profile seed flags <<< "$s"
    # shellcheck disable=SC2086
    out=$("$dir/gprs_fuzz" "$seed" 1 --profile "$profile" $flags 2>&1)
    code=$?
    fails=$(echo "$out" | grep "^models " | sed "s/.* failures \([0-9]*\) reduced-outside.*/\1/")
    echo "$name | $profile $seed $flags | exit $code | oracle failures $fails | $(echo "$out" | grep "^FAIL" | cut -c1-160)"
    if [[ "$code" != 0 ]]; then bad=$((bad + 1)); fi
  done
  echo "$name: $bad of ${#seeds[@]} seeds fail"
done
