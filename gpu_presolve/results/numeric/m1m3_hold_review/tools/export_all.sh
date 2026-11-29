#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# export_all.sh: git archive exports of the five commits into $V/export_<name>
set -euo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
repo=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_9d2de29d-7f6-2
while read -r name commit; do
  dir="$V/export_$name"
  rm -rf "$dir"
  mkdir -p "$dir"
  git -C "$repo" archive "$commit" gpu_presolve | tar -x -C "$dir"
  echo "$name $commit $(find "$dir/gpu_presolve/src" -name '*.cpp' | wc -l) src files"
done <<LIST
base 2f83cdca41c35b81ee9e73e0e1fa7e73a83f7080
m1 d26ff81d4960e55badc22782eef4df96167ad9a4
m3 d0059828b2c062b55b5873c7673190ee60372014
merged 15ae1c3200b3c14d535467880900a6102e21c435
hold ac40d4a39457433eafc29a0db99dbeb2af87bcee
LIST
