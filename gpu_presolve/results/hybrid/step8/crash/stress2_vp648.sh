#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Many copies of the two small instances of the nine side by side, the base and the new build
# with and without the sub-step in turn, each with a preloaded handler that writes a backtrace.
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
S=$R/stress2_vp648
OLD=$DEPS/build/m2_hy7/device/gprs_presolve_device
DEV=$DEPS/build/m2_hy8/device/gprs_presolve_device
FULL="--state-build device --start-filters --device-rounds"
WORKERS=${1:-10}
LOOPS=${2:-25}
mkdir -p "$S"
gcc -O1 -g -shared -fPIC -o "$S/segv_bt.so" "$R/segv_bt.c" || { echo "COMPILE_FAILED"; exit 1; }
echo "$(date -u +%FT%TZ) STRESS2_START workers $WORKERS loops $LOOPS load $(cut -d' ' -f1-3 /proc/loadavg)"
worker() {
  local w=$1 i c side inst tool extra code
  for i in $(seq 1 "$LOOPS"); do
    for c in "base square47 $OLD" "off square47 $DEV --no-device-parallel-rows" "on square47 $DEV" "base usafa $OLD" "off usafa $DEV --no-device-parallel-rows" "on usafa $DEV"; do
      set -- $c
      side=$1; inst=$2; tool=$3; extra=${4:-}
      # shellcheck disable=SC2086
      SEGV_BT_PREFIX=$S/bt.$side.$inst LD_PRELOAD=$S/segv_bt.so "$tool" "$DEPS/csr_dumps/$inst.csr" \
        --json "$S/w$w.json" $FULL $extra > /dev/null 2> "$S/w$w.err"
      code=$?
      echo "RUN $side $inst $code" >> "$S/w$w.log"
      if [ "$code" -ne 0 ]; then cp "$S/w$w.err" "$S/err.$side.$inst.w$w.$i"; echo "$(date -u +%FT%TZ) BAD $side $inst exit $code worker $w loop $i"; fi
    done
  done
}
for w in $(seq 1 "$WORKERS"); do worker "$w" & done
wait
cat "$S"/w*.log | sort | uniq -c
echo "$(date -u +%FT%TZ) STRESS2_ENDED load $(cut -d' ' -f1-3 /proc/loadavg)"
