#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The tables of the node runs of node_runs.sh <tag>, written to $R/final_<tag> (on the node,
# inside the dev container): main (the three passes of both tools on the nine, the 35 and the
# 240, with the HiGHS seconds beside them), pages (the supplementary run with huge pages) and
# check (the first pass with six processes side by side: results only, its times are not
# times). Usage: make_tables.sh <tag>

set -u -o pipefail

TAG=${1:?usage: make_tables.sh <tag>}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step1
SRC=$DEPS/src/m2_hy1/gpu_presolve
T=$SRC/results/stage1/timing
H=$R/highs_$TAG
OUT=$R/final_$TAG

node=$H/bench_large_1/summary.json,$H/bench_large_2/summary.json,$H/bench_large_3/summary.json
node=$node,$H/nine_1/summary.json
stored=""
for k in 1 2 3; do
  stored=$stored,$T/viking215_v4_bench240/ref_all_$k/summary.json
  stored=$stored,$T/viking215_v4pre/ref_large_$k/summary.json
  stored=$stored,$T/viking215_v4pre/ref_dev_$k/summary.json
done

mkdir -p "$OUT"
python3 "$R/hybrid_step1_table.py" "$R/time_$TAG" "$OUT/main" \
  --highs "HiGHS-S1ref-this-node=$node" \
  --highs "HiGHS-S1ref-viking215=${stored#,}" \
  --highs "HiGHS-stock-stored=$SRC/results/bench240/highs_stock/summary.json" \
  > /dev/null
echo "main: exit $?"
if [ -d "$R/pages_$TAG" ]; then
  python3 "$R/hybrid_step1_table.py" "$R/pages_$TAG" "$OUT/pages" > /dev/null
  echo "pages: exit $?"
fi
if [ -d "$R/check_$TAG" ]; then
  python3 "$R/hybrid_step1_table.py" "$R/check_$TAG" "$OUT/check" > /dev/null
  echo "check: exit $?"
  rm -f "$OUT/check/timing.csv" "$OUT/check/families.csv" "$OUT/check/tables.txt"
fi
mkdir -p "$OUT/highs"
for d in "$H"/*/; do
  [ -f "$d/summary.csv" ] && cp "$d/summary.csv" "$OUT/highs/$(basename "$d").csv"
done
cp "$R/m2_hy1.txt" "$OUT/build_m2_hy1.txt"
{
  echo "== the three passes of both tools (started by hand with the command of the step main)"
  cat "$R/time1.log"
  echo "== node_runs.sh $TAG pages highs240 ctest highs9"
  grep -h "tests passed\|Test *#\|: end, exit\|: start\|pass [0-9] done\|all steps" "$R/after1.log"
} > "$OUT/node_runs_log.txt" 2> /dev/null
ls -R "$OUT" | head -40
