#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# planted_review.sh <tree (gpu_presolve dir)> <gprs_numeric before the step> <new gprs_numeric>
#                   <out dir> <models per seed> <seed> ...
# Gate G3 of step M1c as the review ran it: the planted-class campaign under the exact judge
# (tools/numeric/campaign.py run ... --sets all: the defaults, primal-only and every family
# off in turn) for each seed with the engine before the step and with the new one, 3 processes
# at a time or $PROCS; then planted_compare.py on the two verdict files of each seed.
set -uo pipefail
tree="$1"
before="$2"
new="$3"
out="$4"
count="$5"
shift 5
mkdir -p "$out/base" "$out/new"
jobs=()
for seed in "$@"; do
  jobs+=("base $before $seed" "new $new $seed")
done
pids=()
for job in "${jobs[@]}"; do
  read -r name tool seed <<< "$job"
  python3 "$tree/tools/numeric/campaign.py" run "$tool" "$seed" "$count" "$out/$name" \
    --sets all > "$out/$name/run_$seed.txt" 2>&1 &
  pids+=("$!")
  if ((${#pids[@]} >= ${PROCS:-3})); then
    for pid in "${pids[@]}"; do wait "$pid"; done
    pids=()
  fi
done
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
python3 "$(dirname "${BASH_SOURCE[0]}")/planted_compare.py" "$out/base" "$out/new" "$@"
