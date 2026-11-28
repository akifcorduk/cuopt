#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# M0 probe "state without history" on the node: the tables (tables.sh) of every run directory
# that node_driver.sh left, into $OUT/tables. Reads reports only; no engine run.
#
#   node_tables.sh
#
# runs      the reports of the first reservation (node ipp2-0043): the 240 and the 31
# runs_n47  the reports of the second reservation (node ipp2-0047): the 240, the 31, the nine

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
OUT=$DEPS/results/gpu_s1_m0/probe-state
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TREE="$(cd "$HERE/../.." && pwd)"
mkdir -p "$OUT/tables"

one() {
  local runs=$1 set=$2 stored=$3 name=$4 prefix=$5
  if [ ! -d "$OUT/$runs/$set/base" ]; then
    echo "no reports in $OUT/$runs/$set"
    return
  fi
  bash "$HERE/tables.sh" "$OUT/$runs/$set" "$TREE/results/$stored" "$name" \
    "$OUT/tables/$prefix" > /dev/null || echo "tables failed: $runs $set"
  echo "$prefix: $(head -1 "$OUT/tables/$prefix.brief.txt")"
}

one runs_n47 bench240 bench240/s1c_m1sw/release_all/summary.json \
  "the 240, node ipp2-0047" n47_bench240
one runs_n47 dev31 stage1/host/s1c_m1sw/release_dev/summary.json \
  "the 31, node ipp2-0047" n47_dev31
one runs_n47 nine stage1/host/s1c_m1sw/release_large/summary.json \
  "the nine, node ipp2-0047" n47_nine
one runs bench240 bench240/s1c_m1sw/release_all/summary.json \
  "the 240, node ipp2-0043" n43_bench240
one runs dev31 stage1/host/s1c_m1sw/release_dev/summary.json \
  "the 31, node ipp2-0043" n43_dev31
echo NODE_TABLES_DONE
