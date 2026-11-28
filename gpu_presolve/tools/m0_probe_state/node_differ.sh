#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# M0 probe "state without history" on the node: what differs on an instance of the nine under
# a switch. Builds gprs_quality of the probe build, then prints the first family call that
# differs (trace_diff.py) and the arrays of the two reduced models that differ
# (reduced_diff.py). Every build and run is under the lock of the timing runs. No time of
# this script is a result.
#
#   node_differ.sh <instance of csr_dumps> <VAR=value> ...
#
# Start it detached; the output is <result dir>/differ_<instance>.txt, its last line is
# DIFFER_DONE. Restartable: a finished part is kept in <result dir>/differ_<instance>.<part>.

set -u -o pipefail

NAME=${1:?usage: node_differ.sh <instance> <VAR=value> ...}
shift
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
BUILD=$DEPS/build/m0_probe-state/release
OUT=$DEPS/results/gpu_s1_m0/probe-state
LOCK=/home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK=/tmp/m0_probe_state_differ
DUMP=$DEPS/csr_dumps/$NAME.csr
mkdir -p "$WORK"

echo "$(date -u +%FT%TZ) $NAME with $*, hostname $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
if [ ! -x "$BUILD/gprs_quality" ]; then
  bash "$LOCK" probe-state cmake --build "$BUILD" -j 14 --target gprs_quality \
    > "$OUT/differ_build.log" 2>&1 || echo "build of gprs_quality failed"
  sleep 20
fi
if [ ! -s "$OUT/differ_$NAME.trace" ]; then
  bash "$LOCK" probe-state python3 "$HERE/trace_diff.py" "$BUILD/gprs_presolve" "$DUMP" \
    "$WORK" "$@" > "$OUT/differ_$NAME.trace.tmp" 2>&1 &&
    mv "$OUT/differ_$NAME.trace.tmp" "$OUT/differ_$NAME.trace"
  sleep 20
fi
if [ ! -s "$OUT/differ_$NAME.reduced" ]; then
  bash "$LOCK" probe-state python3 "$HERE/reduced_diff.py" "$BUILD/gprs_quality" "$DUMP" \
    "$WORK" "$@" > "$OUT/differ_$NAME.reduced.tmp" 2>&1 &&
    mv "$OUT/differ_$NAME.reduced.tmp" "$OUT/differ_$NAME.reduced"
fi
rm -rf "$WORK"
cat "$OUT/differ_$NAME.trace" "$OUT/differ_$NAME.reduced" 2> /dev/null | cut -c1-600
echo DIFFER_DONE
