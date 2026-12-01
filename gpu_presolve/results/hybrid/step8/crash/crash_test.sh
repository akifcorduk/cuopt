#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Repeats the two runs that ended with SIGSEGV in the equality pass, and the base beside them.
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
T=$R/crash_test
mkdir -p "$T"
OLD=$DEPS/build/m2_hy7/device/gprs_presolve_device
DEV=$DEPS/build/m2_hy8/device/gprs_presolve_device
FULL="--state-build device --start-filters --device-rounds"
N=${1:-12}
echo "$(date -u +%FT%TZ) CRASH_TEST_START n=$N gdb=$(which gdb 2> /dev/null)"
for i in $(seq 1 "$N"); do
  for c in "new_off usafa $DEV --no-device-parallel-rows" "new_on square47 $DEV" "new_on usafa $DEV" "new_off square47 $DEV --no-device-parallel-rows" "base usafa $OLD" "base square47 $OLD"; do
    set -- $c
    side=$1; inst=$2; tool=$3; extra=${4:-}
    # shellcheck disable=SC2086
    "$tool" "$DEPS/csr_dumps/$inst.csr" --json "$T/$inst.$side.json" $FULL $extra > /dev/null 2> "$T/$inst.$side.err"
    code=$?
    echo "$(date -u +%FT%TZ) RUN $i $side $inst exit $code"
    [ "$code" -ne 0 ] && cp "$T/$inst.$side.err" "$T/$inst.$side.err.$i"
  done
done
echo "$(date -u +%FT%TZ) CRASH_TEST_ENDED"
