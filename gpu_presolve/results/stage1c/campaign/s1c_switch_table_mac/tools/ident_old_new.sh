#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The tool of commit 20f600536 with --switches against the new tool with --switches --table 17,
# and both without --switches: the outputs byte for byte.
#   ident_old_new.sh <old bin dir> <new bin dir> <out dir> <first seed> <seeds per profile>
# Each of the builds release and assert, each kind of options; at most 2 processes at a time.
set -uo pipefail
old="$1"
new="$2"
out="$3"
first="$4"
count="$5"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
differ=0
runs=0
k=0
for build in release assert; do
  for kind in "" "--singletons" "--columns" "--probing" "--probing --columns" "--skew" "--skew-singletons" "--skew-kept --columns"; do
    for sw in "--switches" ""; do
      name="${build}_$(echo "$kind" | tr -d ' -')_$([ -n "$sw" ] && echo sw || echo plain)"
      n=$count
      [ "$build" = assert ] && n=$((count / 2))
      seed=$((first + k * count))
      k=$((k + 1))
      # shellcheck disable=SC2086
      "$old/$build/gprs_fuzz" "$seed" "$n" $kind $sw > "$out/$name.old.txt" 2>&1 &
      p1=$!
      table=""
      [ -n "$sw" ] && table="--table 17"
      # shellcheck disable=SC2086
      "$new/$build/gprs_fuzz" "$seed" "$n" $kind $sw $table > "$out/$name.new.txt" 2>&1 &
      p2=$!
      wait $p1
      wait $p2
      runs=$((runs + 1))
      models=$(grep -m1 "^models " "$out/$name.old.txt" | cut -d' ' -f2)
      lists=$(grep -c "^LIST " "$out/$name.old.txt")
      with=$(grep -c "^LIST .* switches " "$out/$name.old.txt")
      if cmp -s "$out/$name.old.txt" "$out/$name.new.txt"; then
        echo "equal  $name: first seed $seed, seeds per profile $n, models $models, LIST lines $lists, with drawn values $with, bytes $(wc -c < "$out/$name.old.txt" | tr -d ' ')"
      else
        echo "DIFFER $name: first seed $seed, seeds per profile $n"
        differ=$((differ + 1))
      fi
    done
  done
done
echo "runs $runs, differ $differ"
