#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# judge_all_failures.sh <out dir of fuzz_sets.sh> <flag set name> "<options of the campaign>"
# Every oracle failure of a flag set, of the base or of the tip, judged exactly for the model
# that the presolve got (attack_dump and exact_judge.py of
# results/stage1c/campaign/s1c_switch_table_attack/tools): with the engine of the base
# (attack_dump built from the export of the base against its library) and with the tip at its
# defaults. One line per seed and engine in <out dir>/<name>.all_judged.txt; then the counts
# by class and kind per engine.
set -uo pipefail
A="${ATTACK_DIR:?the scratch directory of the review}"
out="$1"; name="$2"; campaign="$3"
work="$A/dump"
mkdir -p "$work/$name"
tools="$A/export_tip/gpu_presolve/results/stage1c/campaign/s1c_switch_table_attack/tools"
read -r -a options <<< "$campaign"
: > "$out/$name.all_judged.txt"
grep -h "^LIST " "$out/${name}_base"/part.*.txt "$out/${name}_new"/part.*.txt | awk '{print $2, $3}' |
  sort -u | while read -r profile seed; do
    for side in base new; do
      bin="$work/attack_dump_tip"
      if [[ "$side" == base ]]; then bin="$work/attack_dump_base"; fi
      trace="$work/$name/$profile.$seed.$side.jsonl"
      if [[ ! -s "$trace" ]]; then
        "$bin" --seed "$seed" --profile "$profile" ${options[@]+"${options[@]}"} > "$trace"
      fi
      python3 -I "$tools/exact_judge.py" "$trace" --label "$profile $seed $side" \
        >> "$out/$name.all_judged.txt"
    done
  done
for side in base new; do
  echo "== $name, $side: failing seeds judged $(grep -c " $side | " "$out/$name.all_judged.txt")"
  grep " $side | " "$out/$name.all_judged.txt" |
    awk '{c = ""; k = ""; for (i = 1; i <= NF; i++) { if ($i ~ /^class=/) c = $i; if ($i ~ /^kind=/) k = $i } print c, k}' |
    sort | uniq -c | sort -rn
done
