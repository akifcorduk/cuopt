#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# merge_diffs.sh: for each file that both branches touch, compare what the merge commit adds to
# each parent with what the other branch added to the base (changed lines only, no context).
# B base, O = M1 (first parent), T = M3 (second parent), M = merge commit bad91931c.
set -uo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
repo=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2
B=2f83cdca41c35b81ee9e73e0e1fa7e73a83f7080
O=1a55696bb
T=d0059828b2c062b55b5873c7673190ee60372014
M=bad91931c
out="$V/merge_diffs"
mkdir -p "$out"
changed() { # <from> <to> <file>: the changed lines, without hunk heads
  git -C "$repo" diff -U0 "$1" "$2" -- "$3" | grep -v '^@@' | grep -v '^index ' | grep -v '^diff ' \
    | grep -v '^--- ' | grep -v '^+++ '
}
git -C "$repo" diff --name-only "$B" "$O" -- gpu_presolve/src gpu_presolve/include gpu_presolve/tools gpu_presolve/tests gpu_presolve/check | sort > "$out/files_m1.txt"
git -C "$repo" diff --name-only "$B" "$T" -- gpu_presolve/src gpu_presolve/include gpu_presolve/tools gpu_presolve/tests gpu_presolve/check | sort > "$out/files_m3.txt"
comm -12 "$out/files_m1.txt" "$out/files_m3.txt" > "$out/files_both.txt"
while read -r f; do
  tag="$(echo "$f" | tr '/' '_')"
  changed "$B" "$T" "$f" > "$out/$tag.m3_on_base"
  changed "$O" "$M" "$f" > "$out/$tag.m3_on_m1"
  changed "$B" "$O" "$f" > "$out/$tag.m1_on_base"
  changed "$T" "$M" "$f" > "$out/$tag.m1_on_m3"
  a="same"; cmp -s "$out/$tag.m3_on_base" "$out/$tag.m3_on_m1" || a="DIFFER"
  b="same"; cmp -s "$out/$tag.m1_on_base" "$out/$tag.m1_on_m3" || b="DIFFER"
  echo "$f: M3's lines on base vs on M1: $a ($(wc -l < "$out/$tag.m3_on_base") | $(wc -l < "$out/$tag.m3_on_m1")); M1's lines on base vs on M3: $b ($(wc -l < "$out/$tag.m1_on_base") | $(wc -l < "$out/$tag.m1_on_m3"))"
done < "$out/files_both.txt"
