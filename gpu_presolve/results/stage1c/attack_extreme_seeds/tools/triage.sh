#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# triage.sh <campaign output with LIST lines> <--knob|--knob-singletons|--knob-kept> <skew units>
#           [max] [trace binary]
# Classifies every oracle failure of a --skew campaign (classify.py): one line per failure,
#   <profile> <seed> | class=... kind=... first=... status=... model=... final=... oracle=...
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
list="$1"
knob="$2"
units="$3"
max="${4:-1000000}"
trace="${5:-$S/trace/knob/attack_trace}"
tmp="$(mktemp -d "$S/part5/tmp.XXXXXX")"
n=0
grep -h "^LIST " "$list" | head -n "$max" | while read -r _ profile seed _rest; do
  n=$((n + 1))
  "$trace" --seed "$seed" --profile "$profile" "$knob" --skew "$units" > "$tmp/$n.jsonl" 2> /dev/null
  echo "$profile $seed | $tmp/$n.jsonl" >> "$tmp/batch.txt"
done
[[ -f "$tmp/batch.txt" ]] && python3 -I "$S/exact/classify.py" --batch "$tmp/batch.txt" --steps
rm -rf "$tmp"
