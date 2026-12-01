#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The base and the new build with all threads of a run on one CPU, so that the helper threads
# of the transfer layer fall behind the calling thread. The preloaded handler writes a backtrace.
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
S=$R/starve_vp648
OLD=$DEPS/build/m2_hy7/device/gprs_presolve_device
DEV=$DEPS/build/m2_hy8/device/gprs_presolve_device
FULL="--state-build device --start-filters --device-rounds"
N=${1:-15}
mkdir -p "$S"
gcc -O1 -g -shared -fPIC -o "$S/segv_bt.so" "$R/segv_bt.c" || { echo "COMPILE_FAILED"; exit 1; }
CPU=$(taskset -cp $$ | sed 's/.*: //' | cut -d, -f1 | cut -d- -f1)
echo "$(date -u +%FT%TZ) STARVE_START n=$N cpu $CPU load $(cut -d' ' -f1-3 /proc/loadavg)"
for _ in $(seq 1 "$N"); do
  for c in "base square47 $OLD" "off square47 $DEV --no-device-parallel-rows" "on square47 $DEV" "base usafa $OLD" "off usafa $DEV --no-device-parallel-rows" "on usafa $DEV"; do
    set -- $c
    side=$1; inst=$2; tool=$3; extra=${4:-}
    # shellcheck disable=SC2086
    SEGV_BT_PREFIX=$S/bt.$side.$inst LD_PRELOAD=$S/segv_bt.so taskset -c "$CPU" "$tool" "$DEPS/csr_dumps/$inst.csr" \
      --json "$S/run.json" $FULL $extra > /dev/null 2> "$S/run.err"
    echo "RUN $side $inst $?" >> "$S/runs.log"
  done
done
sort "$S/runs.log" | uniq -c
for f in "$S"/bt.*; do [ -f "$f" ] && { echo "== $(basename "$f")"; head -5 "$f" | cut -c1-200; }; done 2> /dev/null | head -60
echo "$(date -u +%FT%TZ) STARVE_ENDED"
