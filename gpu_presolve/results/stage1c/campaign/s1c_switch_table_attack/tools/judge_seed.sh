#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One seed of the campaign under several option sets, each judged exactly.
#
#   judge_seed.sh <attack_dump> <work dir> <profile> <seed> "<options of the campaign>" <more>...
#
# "<options of the campaign>" is one argument with the options that make the model (as
# "--skew-singletons --probing", "" for none). Each <more> is one argument with further
# options of attack_dump for one run, as "--set parallel_drift_share_0 --off doubleton" ("" for
# none). Prints per run the line of exact_judge.py behind "<profile> <seed> [<more>] |".
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dump="$1"
work="$2"
profile="$3"
seed="$4"
campaign="$5"
shift 5
mkdir -p "$work"
k=0
for options in "$@"; do
  k=$((k + 1))
  trace="$work/$profile.$seed.$k.jsonl"
  # shellcheck disable=SC2086
  "$dump" --seed "$seed" --profile "$profile" $campaign $options > "$trace"
  python3 -I "$here/exact_judge.py" "$trace" --label "$profile $seed [$options]"
done
