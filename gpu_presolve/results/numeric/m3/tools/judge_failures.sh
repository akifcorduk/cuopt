#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# judge_failures.sh <tree (gpu_presolve dir)> <build dir of the branch> <work dir>
#                   <out dir of campaign_m3.sh> <flag set> "<options of the campaign>"
# Every oracle failure of a flag set of gate G4, of the base or of the branch, judged exactly
# for the model that the presolve got (attack_dump and exact_judge.py of
# results/stage1c/campaign/s1c_switch_table_attack/tools, built against the branch): one line
# per seed and position of implied_band, the branch as it is ("new") and with
# --set implied_band_tolerance_share ("today", the base), in <work dir>/<flag set>.judged.txt.
# Prints the counts by class and kind for each position and for each pair of them
# (judge_tally.py).
set -uo pipefail
tree="$1"; build="$2"; work="$3"; out="$4"; name="$5"; campaign="$6"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tools="$tree/results/stage1c/campaign/s1c_switch_table_attack/tools"
mkdir -p "$work/$name"
if [[ ! -x "$work/attack_dump" ]]; then
  c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include" "-I$tree/tools" \
    -Wno-unused-function "-DNEW_FUZZ=\"$tree/tools/gprs_fuzz.cpp\"" "$tools/attack_dump.cpp" \
    "$build/release/obj/tests_oracle.o" "$build/release/libgprs_host.a" -o "$work/attack_dump" || exit 1
fi
read -r -a options <<< "$campaign"
: > "$work/$name.judged.txt"
grep -h "^LIST " "$out/${name}_base"/part.*.txt "$out/${name}_new"/part.*.txt | awk '{print $2, $3}' |
  sort -u | while read -r profile seed; do
    for side in new today; do
      extra=()
      if [[ "$side" == today ]]; then extra=(--set implied_band_tolerance_share); fi
      trace="$work/$name/$profile.$seed.$side.jsonl"
      "$work/attack_dump" --seed "$seed" --profile "$profile" ${options[@]+"${options[@]}"} \
        ${extra[@]+"${extra[@]}"} > "$trace"
      python3 -I "$tools/exact_judge.py" "$trace" --label "$profile $seed $side" \
        >> "$work/$name.judged.txt"
      rm -f "$trace"
    done
  done
python3 "$here/judge_tally.py" "$work/$name.judged.txt"
