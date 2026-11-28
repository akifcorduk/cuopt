#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ident_matrix.sh <release|assert> <first seed> <seeds per profile> [comparison]...
# The identity matrix on random models: the merged tree's tools/gprs_ident.cpp, built against
# the headers and my library of each engine, run line by line through tools/ident_stream.py.
# 15 profiles x seeds x 4 kinds (none, --singletons, --columns, --probing) x 2 modes
# (default, primal) per comparison. Results: ident/<build>/<comparison>__<kind>_<mode>.txt and
# one line each in ident/<build>/summary.txt.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
build=$1
first=$2
count=$3
shift 3
out=$S/ident/$build
mkdir -p "$out"
T=$S/export/merged/gpu_presolve
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off)
if [[ $build == assert ]]; then flags+=(-DGPRS_ASSERT=1); fi
for e in merged sw sp pr; do
  if [[ ! -x $out/ident_$e ]]; then
    c++ "${flags[@]}" "-I$S/export/$e/gpu_presolve/include" "$T/tools/gprs_ident.cpp" "$T/tests/oracle.cpp" \
      "$S/build/$e/$build/libgprs_host.a" -o "$out/ident_$e" || exit 1
  fi
done
PB="--set parallel_keep_larger=0 --set parallel_drift_share=inf --set parallel_tolerance_share=inf --set parallel_side_share=inf --set parallel_unequal_sides=1"
# comparison | engine a | arguments a | engine b | arguments b
table=(
  "e1|merged|--off parallel_rows|sp|--off parallel_rows"
  "e2|merged|--off simple_probing|pr|--off simple_probing"
  "e6|merged|--off simple_probing --off parallel_rows|sw|--off simple_probing --off parallel_rows"
  "e3|merged|--off simple_probing $PB|sw|--off simple_probing"
  "e5|merged|$PB|sp|"
  "e4a|merged||sp|"
  "e4b|merged||pr|"
)
want=("$@")
for row in "${table[@]}"; do
  IFS='|' read -r name ea aa eb ab <<< "$row"
  if ((${#want[@]} > 0)); then
    hit=0
    for w in "${want[@]}"; do [[ $w == "$name" ]] && hit=1; done
    ((hit)) || continue
  fi
  k=0
  for kind in "" "--singletons" "--columns" "--probing"; do
    for mode in default primal; do
      tag="${name}__$(echo "none$kind" | tr -d ' -')_$mode"
      # shellcheck disable=SC2086
      python3 "$S/tools/ident_stream.py" "$name $build $mode $kind" "$out/$tag.txt" \
        -- "$out/ident_$ea" random "$first" "$count" "$mode" $kind --verbose $aa \
        -- "$out/ident_$eb" random "$first" "$count" "$mode" $kind --verbose $ab >> "$out/summary.txt" 2>&1
      k=$((k + 1))
    done
  done
done
echo "ident_matrix $build done"
