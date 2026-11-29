#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The model files of the catalogue of numerical defects, into one directory.
#
#   collect_models.sh <numeric_defects/models directory> <out dir>
#
# Copies every .txt model below the directory of the catalogue, the models of
# results/stage1c/attack_extreme_seeds of the tree, and those of
# results/bench240/s1c_m2_merged_attack, which are in commit fcf572dae and not in the tree, as
# <out dir>/<source>__<name>.txt. A file whose first line is none of the three headers of a
# model file (attack_dump.cpp, read_model) is left out (lists, traces).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../../../../.." && pwd)"
catalogue="$1"
out="$2"
mkdir -p "$out"
take() {
  local source="$1" file="$2"
  if head -n 1 "$file" | grep -Eq '^([0-9]+ [0-9]+( [-+0-9a-fx.p]+)?|M [0-9]+ [0-9]+ [0-9]+)$'; then
    cp "$file" "$out/${source}__$(basename "$file")"
  fi
}
for dir in "$catalogue"/*/; do
  for file in "$dir"*.txt; do
    [[ -f "$file" ]] && take "$(basename "$dir")" "$file"
  done
done
for part in "$project"/results/stage1c/attack_extreme_seeds/part*/models; do
  for file in "$part"/*.txt; do
    [[ -f "$file" ]] && take "extreme_$(basename "$(dirname "$part")")" "$file"
  done
done
scratch="$(mktemp -d)"
for name in both_800068 stack_a stack_c; do
  git -C "$project" show \
    "fcf572dae:gpu_presolve/results/bench240/s1c_m2_merged_attack/models/$name.txt" \
    > "$scratch/$name.txt" 2> /dev/null && take merged "$scratch/$name.txt"
done
rm -rf "$scratch"
ls "$out" | wc -l
