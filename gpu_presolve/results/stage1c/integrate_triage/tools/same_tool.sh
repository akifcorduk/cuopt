#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# same_tool.sh <old gprs_fuzz> <new gprs_fuzz> <out dir> <first seed> <seeds per profile>
# The fuzz tool before and after the skew options, same engine and oracle, no skew option:
# the two outputs must be equal byte for byte, for every set of profile options.
set -uo pipefail
old="$1"
new="$2"
out="$3"
first="$4"
count="$5"
mkdir -p "$out"
n=0
for opts in "" "--singletons" "--columns" "--probing" "--switches" "--singletons --switches" \
  "--columns --switches" "--probing --switches" "--probing --columns" \
  "--probing --singletons --switches"; do
  n=$((n + 1))
  read -r -a o <<< "$opts"
  "$old" "$first" "$count" ${o[@]+"${o[@]}"} > "$out/old.$n.txt" 2>&1 &
  "$new" "$first" "$count" ${o[@]+"${o[@]}"} > "$out/new.$n.txt" 2>&1
  wait
  if cmp -s "$out/old.$n.txt" "$out/new.$n.txt"; then
    echo "set $n [$opts]: equal, $(grep '^models' "$out/new.$n.txt" | cut -d' ' -f1-8)"
  else
    echo "set $n [$opts]: DIFFER"
  fi
done
