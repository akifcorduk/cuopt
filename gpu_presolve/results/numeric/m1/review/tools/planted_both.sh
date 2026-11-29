#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# planted_both.sh <tree (gpu_presolve dir)> <base gprs_numeric> <new gprs_numeric> <out dir>
#                 <procs> <count> <sets> <knobs or -> <first seed> <seeds>
# The planted-class campaign (tools/numeric/campaign.py run) of the base and of the branch on
# the same seeds, <procs> seeds at a time, a base run and a branch run alternating; then the
# totals of both directories (<out dir>/base, <out dir>/new).
set -uo pipefail
tree="$1"; base="$2"; new="$3"; out="$4"; procs="$5"; count="$6"; sets="$7"; knobs="$8"
first="$9"; seeds="${10}"
tool="$tree/tools/numeric/campaign.py"
mkdir -p "$out/base" "$out/new"
args=(--sets "$sets")
if [[ "$knobs" != - ]]; then args+=(--knobs "$knobs"); fi
jobs=()
for ((seed = first; seed < first + seeds; ++seed)); do
  for side in base new; do
    driver="$base"
    if [[ "$side" == new ]]; then driver="$new"; fi
    if [[ -s "$out/$side/seed_$seed.json" ]]; then continue; fi
    python3 "$tool" run "$driver" "$seed" "$count" "$out/$side" "${args[@]}" > /dev/null &
    jobs+=("$!")
    if ((${#jobs[@]} >= procs)); then
      for j in "${jobs[@]}"; do wait "$j"; done
      jobs=()
    fi
  done
done
for j in ${jobs[@]+"${jobs[@]}"}; do wait "$j"; done
for side in base new; do
  python3 "$tool" total "$out/$side" > "$out/$side/totals.tsv"
done
echo "$(date +%H:%M:%S) done: seeds $first to $((first + seeds - 1)), $count models each, sets $sets, knobs $knobs"
