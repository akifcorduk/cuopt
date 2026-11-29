#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# planted_run.sh <tree (gpu_presolve dir)> <gprs_numeric> <out dir> <procs> <count> <sets>
#                <knobs or -> <first seed> <seeds>
# The planted-class campaign (tools/numeric/campaign.py run) on <seeds> seeds from <first seed>
# on, <count> models each, <procs> seeds at a time; then the totals of the directory.
# <sets> is "default" or "all" (the default options, primal-only mode and every family off in
# turn); <knobs> is the argument of --knobs, or - for none.
set -uo pipefail
tree="$1"; driver="$2"; out="$3"; procs="$4"; count="$5"; sets="$6"; knobs="$7"
first="$8"; seeds="$9"
tool="$tree/tools/numeric/campaign.py"
mkdir -p "$out"
args=(--sets "$sets")
if [[ "$knobs" != - ]]; then args+=(--knobs "$knobs"); fi
jobs=()
for ((seed = first; seed < first + seeds; ++seed)); do
  if [[ -s "$out/seed_$seed.json" ]]; then continue; fi
  python3 "$tool" run "$driver" "$seed" "$count" "$out" "${args[@]}" > /dev/null &
  jobs+=("$!")
  if ((${#jobs[@]} >= procs)); then
    for j in "${jobs[@]}"; do wait "$j"; done
    jobs=()
  fi
done
for j in ${jobs[@]+"${jobs[@]}"}; do wait "$j"; done
python3 "$tool" total "$out" > "$out/totals.tsv"
tail -12 "$out/totals.tsv"
