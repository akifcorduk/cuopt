#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Three loops of the largest instances side by side (as in the equality pass when two runs
# ended with SIGSEGV) and, beside them, the two small instances of the nine in turn with the
# base and the new build. Every tool runs with the preloaded handler (backtrace and the maps).
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
S=$R/stress4_vp648
OLD=$DEPS/build/m2_hy7/device/gprs_presolve_device
DEV=$DEPS/build/m2_hy8/device/gprs_presolve_device
FULL="--state-build device --start-filters --device-rounds"
N=${1:-40}
mkdir -p "$S"
rm -f "$S/stop"
gcc -O1 -g -shared -fPIC -o "$S/segv_bt.so" "$R/segv_bt.c" || { echo "COMPILE_FAILED"; exit 1; }
echo "$(date -u +%FT%TZ) STRESS4_START n=$N load $(cut -d' ' -f1-3 /proc/loadavg)"
big() {
  local inst=$1 k=0 tool
  while [ ! -f "$S/stop" ]; do
    tool=$OLD; [ $((k % 2)) -eq 1 ] && tool=$DEV
    # shellcheck disable=SC2086
    SEGV_BT_PREFIX=$S/bt.big.$inst LD_PRELOAD=$S/segv_bt.so "$tool" "$DEPS/csr_dumps/$inst.csr" \
      --json "$S/big.$inst.json" $FULL > /dev/null 2> "$S/big.$inst.err"
    echo "BIG $inst $((k % 2)) $?" >> "$S/big.log"
    k=$((k + 1))
  done
}
big neos-4535459-waipa &
big hawaiiv10-130 &
big dlr2 &
for i in $(seq 1 "$N"); do
  for c in "base square47 $OLD" "off square47 $DEV --no-device-parallel-rows" "on square47 $DEV" "base usafa $OLD" "off usafa $DEV --no-device-parallel-rows" "on usafa $DEV"; do
    set -- $c
    side=$1; inst=$2; tool=$3; extra=${4:-}
    # shellcheck disable=SC2086
    SEGV_BT_PREFIX=$S/bt.$side.$inst LD_PRELOAD=$S/segv_bt.so "$tool" "$DEPS/csr_dumps/$inst.csr" \
      --json "$S/run.json" $FULL $extra > /dev/null 2> "$S/run.err"
    code=$?
    echo "RUN $side $inst $code" >> "$S/runs.log"
    [ "$code" -ne 0 ] && echo "$(date -u +%FT%TZ) BAD $side $inst exit $code loop $i"
  done
done
touch "$S/stop"
wait
sort "$S/runs.log" | uniq -c
sort "$S/big.log" | uniq -c
echo "$(date -u +%FT%TZ) STRESS4_ENDED load $(cut -d' ' -f1-3 /proc/loadavg)"
