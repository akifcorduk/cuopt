#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# judge_new_failures.sh <out dir of fuzz_sets.sh> <flag set name> "<options of the campaign>"
# The oracle failures of a flag set that the tip has and the base has not, and those that the
# base has and the tip has not, each judged exactly for the model that the presolve got
# (attack_dump and exact_judge.py of results/stage1c/campaign/s1c_switch_table_attack/tools):
# with the engine of the base (attack_dump built from the export of the base against its
# library), with the tip at its defaults and with the tip at --set
# implied_band_tolerance_share. One line per seed and engine in <out dir>/<name>.new_judged.txt.
set -uo pipefail
A="${ATTACK_DIR:?the scratch directory of the review}"
out="$1"; name="$2"; campaign="$3"
work="$A/dump"
mkdir -p "$work/$name"
for which in tip base; do
  tree="$A/export_$which/gpu_presolve"
  tools="$tree/results/stage1c/campaign/s1c_switch_table_attack/tools"
  if [[ ! -x "$work/attack_dump_$which" ]]; then
    c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include" "-I$tree/tools" \
      -Wno-unused-function "-DNEW_FUZZ=\"$tree/tools/gprs_fuzz.cpp\"" "$tools/attack_dump.cpp" \
      "$A/build_$which/release/obj/tests_oracle.o" "$A/build_$which/release/libgprs_host.a" \
      -o "$work/attack_dump_$which" || exit 1
  fi
done
tools="$A/export_tip/gpu_presolve/results/stage1c/campaign/s1c_switch_table_attack/tools"
read -r -a options <<< "$campaign"
list() { grep -h "^LIST " "$out/$1"/part.*.txt | awk '{print $2, $3}' | sort; }
list "${name}_base" > "$work/$name.base.list"
list "${name}_new" > "$work/$name.new.list"
: > "$out/$name.new_judged.txt"
{
  comm -13 "$work/$name.base.list" "$work/$name.new.list" | sed 's/^/added /'
  comm -23 "$work/$name.base.list" "$work/$name.new.list" | sed 's/^/gone /'
} | while read -r kind profile seed; do
  for side in base new today; do
    extra=()
    bin="$work/attack_dump_tip"
    if [[ "$side" == today ]]; then extra=(--set implied_band_tolerance_share); fi
    if [[ "$side" == base ]]; then bin="$work/attack_dump_base"; fi
    trace="$work/$name/$profile.$seed.$side.jsonl"
    "$bin" --seed "$seed" --profile "$profile" ${options[@]+"${options[@]}"} \
      ${extra[@]+"${extra[@]}"} > "$trace"
    python3 -I "$tools/exact_judge.py" "$trace" --label "$kind $profile $seed $side" \
      >> "$out/$name.new_judged.txt"
  done
done
echo "base $(wc -l < "$work/$name.base.list") new $(wc -l < "$work/$name.new.list")"
cat "$out/$name.new_judged.txt"
