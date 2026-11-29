#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Exact judgement of the failures that a pinned value adds (compare_pins.py --added), each at
# the defaults and with the value: two lines per failure.
#
#   triage_added.sh <added file> <attack_dump> <work dir> [max per set and value]
#
# A line of the added file is "<set> <value> <profile> <seed> <message>"; the options of a set
# are those of run_attack.sh. Prints "<set> <value> <profile> <seed> default|pinned | <the line
# of exact_judge.py>".
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
added="$1"
dump="$2"
work="$3"
max="${4:-1000000}"
mkdir -p "$work"
options_of() {
  case "$1" in
    skew) echo "--skew" ;;
    skew_singletons) echo "--skew-singletons" ;;
    skew_kept) echo "--skew-kept" ;;
    skew_columns) echo "--skew --columns" ;;
    skew_kept_columns) echo "--skew-kept --columns" ;;
    skew_singletons_probing) echo "--skew-singletons --probing" ;;
    wide) echo "--probing-wide" ;;
    wide_columns) echo "--probing-wide --columns" ;;
    wide_singletons) echo "--probing-wide --singletons" ;;
    plain) echo "" ;;
    *) echo "--$1" ;;
  esac
}
: > "$work/batch.txt"
n=0
last=""
while read -r set value profile seed _rest; do
  if [[ "$set $value" != "$last" ]]; then
    last="$set $value"
    taken=0
  fi
  taken=$((taken + 1))
  if ((taken > max)); then continue; fi
  n=$((n + 1))
  # shellcheck disable=SC2046
  "$dump" --seed "$seed" --profile "$profile" $(options_of "$set") > "$work/$n.default.jsonl" 2> /dev/null
  echo "$set $value $profile $seed default | $work/$n.default.jsonl" >> "$work/batch.txt"
  # A line with the value "default" is a failure of the run at the defaults: one judgement.
  if [[ "$value" == default ]]; then continue; fi
  # shellcheck disable=SC2046
  "$dump" --seed "$seed" --profile "$profile" $(options_of "$set") --set "$value" \
    > "$work/$n.pinned.jsonl" 2> /dev/null
  echo "$set $value $profile $seed pinned | $work/$n.pinned.jsonl" >> "$work/batch.txt"
done < "$added"
python3 -I "$here/exact_judge.py" --batch "$work/batch.txt"
