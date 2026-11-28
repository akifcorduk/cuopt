#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ident_random.sh <release|assert> <first seed> <seeds per profile> <tag> <args of the head>
# The identity tool on random models: the engine of the project branch (base) against the
# integrated engine (head), the models and options of the campaign without --switches: 15
# profiles, the kinds no profile option, --singletons, --columns, --probing, the modes default
# and primal, chunk hashes of 1000 seeds per profile. Two processes at a time (one per engine).
# Writes $S/ident/out/<tag>_<build>.txt: one line per mode and kind and a line of totals.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_triage
O=$S/ident/out
build=$1
first=$2
count=$3
tag=$4_$build
args_b=${5:-}
a=$S/ident/ident_base_$build
b=$S/ident/ident_head_$build
mkdir -p "$O"
rm -f "$O/$tag".*.txt "$O/$tag.txt"
lines=0
differ=0
models=0
for mode in default primal; do
  for kind in plain singletons columns probing; do
    flag=()
    if [[ "$kind" != plain ]]; then flag=("--$kind"); fi
    "$a" random "$first" "$count" "$mode" ${flag[@]+"${flag[@]}"} \
      > "$O/$tag.a.$mode.$kind.txt" 2> "$O/$tag.a.$mode.$kind.err" &
    pid=$!
    # shellcheck disable=SC2086
    "$b" random "$first" "$count" "$mode" ${flag[@]+"${flag[@]}"} $args_b \
      > "$O/$tag.b.$mode.$kind.txt" 2> "$O/$tag.b.$mode.$kind.err"
    wait "$pid"
    n=$(wc -l < "$O/$tag.a.$mode.$kind.txt" | tr -d ' ')
    d=$(diff "$O/$tag.a.$mode.$kind.txt" "$O/$tag.b.$mode.$kind.txt" | grep -c '^<')
    m=$(awk '/^models/ {print $2}' "$O/$tag.a.$mode.$kind.err")
    lines=$((lines + n))
    differ=$((differ + d))
    models=$((models + ${m:-0}))
    echo "$tag $mode $kind: models ${m:-?}, chunk lines $n, differing $d" >> "$O/$tag.txt"
  done
done
echo "$tag total: base [] against head [$args_b] | first seed $first, $count seeds per profile: models $models, chunk lines $lines, differing $differ" >> "$O/$tag.txt"
echo "$(date +%H:%M:%S) $tag: models $models, chunk lines $lines, differing $differ" >> "$S/ident/log.txt"
