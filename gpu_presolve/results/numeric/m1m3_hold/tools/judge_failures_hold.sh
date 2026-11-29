#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# judge_failures_hold.sh <tree (gpu_presolve dir)> <release build dir of the tree>
#                        <export of the base (gpu_presolve dir)> <release build dir of the base>
#                        <work dir> <out dir of fuzz_hold.sh> <flag set> "<options of the set>"
# Every oracle failure of a flag set of gate G4, of any of the sides that ran (base, new, and
# merged and pin where they ran), judged exactly for the model that the presolve got
# (attack_dump and exact_judge.py of results/stage1c/campaign/s1c_switch_table_attack/tools),
# in three positions:
#   base  attack_dump built from the export of the base against its library
#   new   the tree as it is (the band at the tolerance share by default)
#   pin   the tree with --set implied_band_rounding (the merged engine of 15ae1c320)
# One line per seed and position in <work dir>/<flag set>.judged.txt (three processes of the
# judge); judge_table_hold.py counts them.
set -uo pipefail
tree="$1"; build="$2"; base_tree="$3"; base_build="$4"; work="$5"; out="$6"; name="$7"; campaign="$8"
tools="$tree/results/stage1c/campaign/s1c_switch_table_attack/tools"
mkdir -p "$work/$name"
dump() { # <tree> <build dir> <binary>
  if [[ ! -x "$3" ]]; then
    c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$1/include" "-I$1/tools" \
      -Wno-unused-function "-DNEW_FUZZ=\"$1/tools/gprs_fuzz.cpp\"" "$tools/attack_dump.cpp" \
      "$2/release/obj/tests_oracle.o" "$2/release/libgprs_host.a" -o "$3" || exit 1
  fi
}
dump "$tree" "$build" "$work/attack_dump_new"
dump "$base_tree" "$base_build" "$work/attack_dump_base"
read -r -a options <<< "$campaign"
pin=(--set implied_band_rounding)
: > "$work/$name.list"
cat "$out/base_$name"/part.*.txt "$out/new_$name"/part.*.txt "$out/merged_$name"/part.*.txt \
  "$out/pin_$name"/part.*.txt 2> /dev/null | grep "^LIST " | awk '{print $2, $3}' | sort -u |
  while read -r profile seed; do
    for side in base new pin; do
      bin="$work/attack_dump_new"; extra=()
      case "$side" in
        base) bin="$work/attack_dump_base" ;;
        pin) extra=("${pin[@]}") ;;
      esac
      trace="$work/$name/$profile.$seed.$side.jsonl"
      "$bin" --seed "$seed" --profile "$profile" ${options[@]+"${options[@]}"} \
        ${extra[@]+"${extra[@]}"} > "$trace"
      echo "$profile $seed $side | $trace" >> "$work/$name.list"
    done
  done
if [[ ! -s "$work/$name.list" ]]; then
  : > "$work/$name.judged.txt"
  echo 0
  exit 0
fi
awk -v prefix="$work/$name.list.p" '{print > (prefix (NR % 3))}' "$work/$name.list"
pids=()
for part in "$work/$name.list.p"?; do
  python3 -I "$tools/exact_judge.py" --batch "$part" > "$part.judged" &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
cat "$work/$name.list.p"?.judged | sort > "$work/$name.judged.txt"
rm -rf "${work:?}/$name" "$work/$name.list.p"?*
wc -l < "$work/$name.judged.txt"
