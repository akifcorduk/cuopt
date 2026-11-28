#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# skew_triage.sh <campaign dir with part.*.txt, or one such file> <skew|skew-singletons|skew-kept>
#                <units> <out>
# The exact triage of every oracle failure of a skew run on the integrated engine, with the
# attack's tools (results/stage1c/attack_extreme_seeds/tools): each listed seed is traced on
# the trace build of the integrated tree (mk.sh with -DHAS_SKEW_OPTION -DHAS_UNEQUAL_OPTION
# -DHAS_SKEW_KNOB), and classify.py solves the model as the presolve got it and the stored
# models of the steps in rational arithmetic. One line per failure in <out>:
#   <profile> <seed> | class=... kind=... first=... status=... model=... final=... oracle=...
# The run must be one without --switches: the trace tool draws the options of the seed only.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
T="$S/head_export/gpu_presolve/results/stage1c/attack_extreme_seeds/tools"
dir="$1"
knob="$2"
units="$3"
out="$4"
flag=--knob
[[ "$knob" == skew-singletons ]] && flag=--knob-singletons
[[ "$knob" == skew-kept ]] && flag=--knob-kept
tmp="$(mktemp -d "$S/triage_tmp.XXXXXX")"
n=0
if [[ -d "$dir" ]]; then
  cat "$dir"/part.*.txt | grep "^LIST " > "$tmp/list.txt"
else
  grep "^LIST " "$dir" > "$tmp/list.txt"
fi
listed=$(wc -l < "$tmp/list.txt" | tr -d ' ')
while read -r _ profile seed _rest; do
  n=$((n + 1))
  "$S/trace_head/attack_trace" --seed "$seed" --profile "$profile" "$flag" --skew "$units" \
    > "$tmp/$n.jsonl" 2> /dev/null
  echo "$profile $seed | $tmp/$n.jsonl" >> "$tmp/batch.txt"
done < "$tmp/list.txt"
if [[ -f "$tmp/batch.txt" ]]; then
  python3 -I "$T/classify.py" --batch "$tmp/batch.txt" --steps > "$out"
else
  : > "$out"
fi
rm -rf "$tmp"
echo "$(date +%H:%M:%S) $knob $units $(basename "$dir"): $listed failures listed, $(wc -l < "$out" | tr -d ' ') classified" >> "$S/camp/triage_log.txt"
