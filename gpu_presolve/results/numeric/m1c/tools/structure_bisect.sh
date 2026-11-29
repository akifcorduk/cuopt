#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# structure_bisect.sh <gprs_fuzz> <profile> <first seed> <seeds> [gprs_fuzz flags]
# One seed on which the structure check fails. gprs_fuzz names a structure failure only where
# the oracle passes; on a model that the oracle cannot decide it counts it (the line
# "structure", field "failed"). The range of seeds is halved until one seed is left.
set -uo pipefail
bin="$1"
profile="$2"
first="$3"
count="$4"
shift 4
flags=("$@")
failed() { # <first seed> <seeds>
  "$bin" "$1" "$2" --profile "$profile" ${flags[@]+"${flags[@]}"} 2> /dev/null |
    awk '$1 == "structure" {print $5}'
}
total=$(failed "$first" "$count")
echo "$profile: $total structure failures on $count seeds from $first"
if [[ "${total:-0}" == 0 ]]; then exit 0; fi
while ((count > 1)); do
  half=$((count / 2))
  if [[ "$(failed "$first" "$half")" != 0 ]]; then
    count=$half
  else
    first=$((first + half))
    count=$((count - half))
  fi
done
echo "$profile seed $first: $("$bin" "$first" 1 --profile "$profile" ${flags[@]+"${flags[@]}"} |
  grep "^structure\|^  part" | cut -c1-160 | tr '\n' ' ')"
