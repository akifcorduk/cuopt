#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The tables of the node runs of node_runs.sh <tag>, written to $R/final_<tag> (on the node,
# inside the dev container): tables.txt, timing.csv, sizes.csv, correctness.csv, the summaries
# of the checks, the build report and the log of the runs. The HiGHS seconds are those of
# hybrid step 1: its main/highs.csv, and for the nine on this node the summary of its one pass.
# Usage: make_tables.sh <tag> [<time tag>]   (the timed passes of another tag)

set -u -o pipefail

TAG=${1:?usage: make_tables.sh <tag> [<time tag>]}
TIME_TAG=${2:-$TAG}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step5
SRC=$DEPS/src/m2_hy5/gpu_presolve
OUT=$R/final_$TAG

mkdir -p "$OUT"
args=()
[ -d "$R/sizes_$TAG" ] && args+=(--sizes "$R/sizes_$TAG")
[ -d "$R/det_$TAG" ] && args+=(--det "$R/det_$TAG")
python3 "$SRC/tools/hybrid_step5_table.py" "$R/time_$TIME_TAG" "$OUT" "${args[@]}" \
  --step1-highs "$SRC/results/hybrid/step1/main/highs.csv" \
  --highs-nine "$DEPS/results/hybrid/step1/highs_a4ad/nine_1/summary.csv" > /dev/null
echo "tables: exit $?"
cp "$DEPS/results/gpu_s1_m2/hy5/m2_hy5.txt" "$OUT/build_m2_hy5.txt"
for name in large dev all solver_dev forced_large forced_dev forced_all forced_solver_dev; do
  [ -f "$R/check_$TAG/$name.txt" ] && cp "$R/check_$TAG/$name.txt" "$OUT/check_$name.txt"
done
# The device phase in the presolves that the checks ran (the default mode of each instance).
python3 "$SRC/tools/hybrid_step4_checks.py" "$R/check_$TAG" > "$OUT/check_phase.txt"
grep -h ": end, exit\|: start\|pass [0-9] done\|dumps, \|all steps\|tests passed" \
  "$R"/runs_"$TAG"_*.log > "$OUT/node_runs_log.txt"
ls -la "$OUT"
