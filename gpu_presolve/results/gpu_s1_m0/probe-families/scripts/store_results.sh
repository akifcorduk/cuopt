#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Copies the reduced results of a runs directory into the branch: the comparisons and the
# strength notes as they are, the runs as one CSV file, and the tables of the report.
#
#   store_results.sh <runs dir> <machine: mac|node> <sets, e.g. b240,l17>
#
# Writes results/gpu_s1_m0/probe-families/<machine>/.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runs="$1"
machine="$2"
sets="$3"
out="$here/../$machine"
mkdir -p "$out/comparisons" "$out/strength"
cp "$runs"/cmp_*.json "$runs"/cmp_*.txt "$out/comparisons/"
if ls "$runs"/strength_*.jsonl > /dev/null 2>&1; then cp "$runs"/strength_*.jsonl "$out/strength/"; fi
python3 "$here/reduce_runs.py" "$runs" "$out/runs.csv" --machine "$machine"
python3 "$here/gate_table.py" "$runs" --sets "$sets" --out "$out/gate_table.txt"
: > "$out/steps_table.txt"
: > "$out/counters.txt"
IFS=',' read -r -a names <<< "$sets"
for name in "${names[@]}"; do
  for kind in default primal; do
    if [[ ! -f "$runs/${name}_${kind}_base.jsonl" ]]; then continue; fi
    if [[ -f "$runs/${name}_${kind}_p5_fused.jsonl" && -f "$runs/${name}_${kind}_p5_c4.jsonl" ]]; then
      python3 "$here/steps_table.py" "$runs" "$name" "$kind" >> "$out/steps_table.txt"
      echo >> "$out/steps_table.txt"
    fi
    labels=()
    for file in "$runs/${name}_${kind}"_*.jsonl; do
      label="$(basename "$file" .jsonl)"
      labels+=("${label#"${name}_${kind}_"}")
    done
    python3 "$here/counter_table.py" "$runs" "$name" "$kind" "${labels[@]}" >> "$out/counters.txt"
  done
done
du -sh "$out"
