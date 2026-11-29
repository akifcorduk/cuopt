#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The tables of the node runs of node_runs.sh <tag>, written to $R/final_<tag> (on the node,
# inside the dev container): tables.txt, timing.csv, families.csv, correctness.csv, the build
# report and the log of the runs. The HiGHS seconds are those of hybrid step 1: its
# main/highs.csv, and for the nine on this node the summary of its one pass.
# Usage: make_tables.sh <tag>

set -u -o pipefail

TAG=${1:?usage: make_tables.sh <tag>}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step3
SRC=$DEPS/src/m2_hy3/gpu_presolve
OUT=$R/final_$TAG

mkdir -p "$OUT"
args=()
[ -d "$R/check_$TAG" ] && args+=(--check "$R/check_$TAG")
[ -d "$R/nohash_$TAG" ] && args+=(--nohash "$R/nohash_$TAG")
python3 "$R/hybrid_step3_table.py" "$R/time_$TAG" "$OUT" "${args[@]}" \
  --step1-highs "$SRC/results/hybrid/step1/main/highs.csv" \
  --highs-nine "$DEPS/results/hybrid/step1/highs_a4ad/nine_1/summary.csv" > /dev/null
echo "tables: exit $?"
cp "$R/m2_hy3.txt" "$OUT/build_m2_hy3.txt"
grep -h "tests passed\|Test *#\|: end, exit\|: start\|pass [0-9] done\|dumps, \|all steps" \
  "$R/runs_$TAG.log" > "$OUT/node_runs_log.txt"
ls -la "$OUT"
