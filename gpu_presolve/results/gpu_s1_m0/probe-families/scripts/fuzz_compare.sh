#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Two probe modes on the random models of tools/gprs_fuzz.cpp: every model is presolved in
# mode a (GPRS_PROBE) and in mode b (GPRS_FUZZ_COMPARE), and the tool counts the models whose
# status or reduced model differs and sums the sizes of the reduced models. Three generator
# settings (plain, --singletons, --columns), one process each.
#
#   fuzz_compare.sh <build dir> <out dir> <first seed> <seeds per profile> <label:a:b> ...
#
# Prints the line "compare" of each run: models, status_differs, hash_differs, models where b
# is larger or smaller in rows, columns or nonzeros, and the sums of rows, columns and
# nonzeros of a and of b over the models with the same status and a reduced model.

set -uo pipefail

build="$1"
out="$2"
first="$3"
count="$4"
shift 4
mkdir -p "$out"
for entry in "$@"; do
  IFS=':' read -r label a b <<< "$entry"
  pids=()
  for setting in plain singletons columns; do
    option=()
    if [[ "$setting" != plain ]]; then option=("--$setting"); fi
    GPRS_PROBE="$a" GPRS_FUZZ_COMPARE="$b" "$build/gprs_fuzz" "$first" "$count" \
      ${option[@]+"${option[@]}"} > "$out/compare_${label}_${setting}.txt" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  echo "== $label: mode $a (a) against mode $b (b), seeds $first + $count per profile"
  for setting in plain singletons columns; do
    grep -h "^compare " "$out/compare_${label}_${setting}.txt" | sed "s/^/   $setting: /"
  done
done
