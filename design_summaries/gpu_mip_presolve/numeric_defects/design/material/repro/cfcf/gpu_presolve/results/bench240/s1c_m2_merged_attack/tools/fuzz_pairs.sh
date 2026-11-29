#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# fuzz_pairs.sh <release|assert> <first seed> <seeds per profile>
# Each parent's own gprs_fuzz against the merged gprs_fuzz, profile by profile, with the other
# later family switched off by GPRS_FUZZ_OFF on both sides. When the two tools draw the same
# models and options and the engines are one with that family off, every summary line that
# both print is equal: models, structure, crush, columns (and probing for simple probing,
# sides and accepted for the parallel rows). This does not go through tools/gprs_ident.cpp.
#   sp (97e798e44) against merged, GPRS_FUZZ_OFF=parallel_rows, 12 profiles,
#      kinds none, --singletons, --columns, --probing
#   pr (ff6af6000) against merged, GPRS_FUZZ_OFF=simple_probing, 15 profiles,
#      kinds none, --singletons, --columns
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
build=$1
first=$2
count=$3
out=$S/fuzz_pairs/$build
mkdir -p "$out"
old="default integer equations parallel scaled open_ends dense binary parallel_equations bounded_continuous huge_parallel huge_equations"
all="$old parallel_scale scale_pair scale_chain"
pairs=0
differ=0
models=0
# pair <parent> <family off> <line pattern> <profile> <tag> <options>...
pair() {
  local parent=$1 off=$2 pattern=$3 profile=$4 tag=$5
  shift 5
  GPRS_FUZZ_OFF=$off "$S/build/$parent/$build/gprs_fuzz" "$first" "$count" --profile "$profile" "$@" 2>&1 |
    grep "$pattern" > "$out/${parent}_${profile}_$tag.txt"
  GPRS_FUZZ_OFF=$off "$S/build/merged/$build/gprs_fuzz" "$first" "$count" --profile "$profile" "$@" 2>&1 |
    grep "$pattern" > "$out/merged_${off}_${profile}_$tag.txt"
  pairs=$((pairs + 1))
  models=$((models + $(awk '/^models /{print $2}' "$out/${parent}_${profile}_$tag.txt")))
  if ! cmp -s "$out/${parent}_${profile}_$tag.txt" "$out/merged_${off}_${profile}_$tag.txt"; then
    differ=$((differ + 1))
    echo "DIFFER $parent $profile $tag"
    diff "$out/${parent}_${profile}_$tag.txt" "$out/merged_${off}_${profile}_$tag.txt" | cut -c1-300 | head -6
  fi
}
for profile in $old; do
  k=0
  for kind in "" "--singletons" "--columns" "--probing"; do
    # shellcheck disable=SC2086
    pair sp parallel_rows '^models \|^structure \|^crush \|^columns \|^probing \|^FAIL\|^MISSED\|^SECOND\|^STRUCTURE' "$profile" "k$k" $kind
    k=$((k + 1))
  done
done
echo "sp against merged with the parallel rows off: profile runs $pairs, differing $differ, models per side $models"
pairs=0
differ=0
models=0
for profile in $all; do
  k=0
  for kind in "" "--singletons" "--columns"; do
    # shellcheck disable=SC2086
    pair pr simple_probing '^models \|^structure \|^crush \|^columns \|^sides \|^accepted \|^FAIL\|^MISSED\|^SECOND\|^STRUCTURE\|^SIDES\|^ACCEPTED' "$profile" "k$k" $kind
    k=$((k + 1))
  done
done
echo "pr against merged with simple probing off: profile runs $pairs, differing $differ, models per side $models"
