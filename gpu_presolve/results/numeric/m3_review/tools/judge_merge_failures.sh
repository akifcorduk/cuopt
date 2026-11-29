#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# judge_merge_failures.sh <flag set name> "<options of the campaign>"
# Every oracle failure of a flag set of run_fuzz_merge.sh, judged exactly for the model that the
# presolve got, with the scratch merge of M1 and M3 at its defaults ("m1m3") and with --set
# implied_band_tolerance_share ("m1"). One line per seed and position in
# merge_runs/fuzz/<name>.judged.txt, then the counts by class and kind.
set -uo pipefail
A="${ATTACK_DIR:?the scratch directory of the review}"
name="$1"; campaign="$2"
out="$A/merge_runs/fuzz"
work="$A/dump"
tree="$A/merge/gpu_presolve"
tools="$tree/results/stage1c/campaign/s1c_switch_table_attack/tools"
mkdir -p "$work/merge_$name"
if [[ ! -x "$work/attack_dump_merge" ]]; then
  c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$tree/include" "-I$tree/tools" \
    -Wno-unused-function "-DNEW_FUZZ=\"$tree/tools/gprs_fuzz.cpp\"" "$tools/attack_dump.cpp" \
    "$A/build_merge/obj/tests_oracle.o" "$A/build_merge/libgprs_host.a" \
    -o "$work/attack_dump_merge" || exit 1
fi
read -r -a options <<< "$campaign"
: > "$out/$name.judged.txt"
grep -h "^LIST " "$out/${name}_m1"/part.*.txt "$out/${name}_m1m3"/part.*.txt | awk '{print $2, $3}' |
  sort -u | while read -r profile seed; do
    for side in m1 m1m3; do
      extra=()
      if [[ "$side" == m1 ]]; then extra=(--set implied_band_tolerance_share); fi
      trace="$work/merge_$name/$profile.$seed.$side.jsonl"
      "$work/attack_dump_merge" --seed "$seed" --profile "$profile" ${options[@]+"${options[@]}"} \
        ${extra[@]+"${extra[@]}"} > "$trace"
      python3 -I "$tools/exact_judge.py" "$trace" --label "$profile $seed $side" \
        >> "$out/$name.judged.txt"
      rm -f "$trace"
    done
  done
for side in m1 m1m3; do
  echo "== $name, $side: failing seeds judged $(grep -c " $side | " "$out/$name.judged.txt")"
  grep " $side | " "$out/$name.judged.txt" |
    awk '{c = ""; k = ""; for (i = 1; i <= NF; i++) { if ($i ~ /^class=/) c = $i; if ($i ~ /^kind=/) k = $i } print c, k}' |
    sort | uniq -c | sort -rn
done
