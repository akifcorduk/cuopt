#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The wrong results that parallel_drift_share 0 adds in the skew runs, once more at the
# defaults with the parallel rows switched off, and with the value and the doubleton equations
# switched off: whose failure it is.
#
#   drift_without_parallel_rows.sh <triage of the added failures> <attack_dump> <work dir>
#
# <triage of the added failures> is the output of triage_added.sh. For every line of it that is
# class=engine with the value pinned, prints the exact judgement of the same model at the
# defaults without the parallel rows, and with the value without the doubleton equations.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
triage="$1"
dump="$2"
work="$3"
mkdir -p "$work"
options_of() {
  case "$1" in
    skew) echo "--skew" ;;
    skew_singletons) echo "--skew-singletons" ;;
    skew_kept) echo "--skew-kept" ;;
    skew_columns) echo "--skew --columns" ;;
    skew_kept_columns) echo "--skew-kept --columns" ;;
    skew_singletons_probing) echo "--skew-singletons --probing" ;;
  esac
}
: > "$work/batch.txt"
n=0
grep " pinned | class=engine" "$triage" | while read -r set value profile seed _rest; do
  n=$((n + 1))
  # shellcheck disable=SC2046
  "$dump" --seed "$seed" --profile "$profile" $(options_of "$set") --off parallel_rows \
    > "$work/$n.off.jsonl" 2> /dev/null
  # shellcheck disable=SC2046
  "$dump" --seed "$seed" --profile "$profile" $(options_of "$set") --set "$value" \
    --off doubleton > "$work/$n.nodbl.jsonl" 2> /dev/null
  echo "$set $profile $seed defaults_without_parallel_rows | $work/$n.off.jsonl" >> "$work/batch.txt"
  echo "$set $profile $seed ${value}_without_doubleton | $work/$n.nodbl.jsonl" >> "$work/batch.txt"
done
python3 -I "$here/exact_judge.py" --batch "$work/batch.txt"
