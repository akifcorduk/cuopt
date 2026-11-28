#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# M0 probe "state without history" on the node: builds gprs_presolve of this source tree and
# times the probe modes against the base, one process at a time, every build and every timed
# run under the lock of the timing runs (tools/with_node_lock.sh of the synced tree).
#
# Start it detached, inside the dev container:
#   setsid nohup bash <this file> <full commit hash> > <log> 2>&1 < /dev/null &
# The source tree is $DEPS/src/m0_probe-state at that commit (a git worktree made beforehand).
# Restartable: the build leaves a marker with the commit, run_modes.py skips a run that has a
# report. Progress is the log; the last line is "driver done" or names what failed.
#
# Passes: three over the 240 benchmark dumps and over the 31 testbed dumps below 1e7 nonzeros,
# the modes one after the other in every pass (base, new, ...), then one over the nine dumps
# above. One locked command is one mode on one set in one pass.
#
# Environment: M0_PASSES (default 3), M0_SETS (default "bench240 dev31 nine"),
# M0_MODES / M0_NINE_MODES (names of the table below), M0_RUNS (default runs: the directory
# of the reports under the result directory), M0_YIELD (default 20: seconds without the lock
# after every locked command).

set -u -o pipefail

COMMIT=${1:?usage: node_driver.sh <full commit hash>}
LABEL=probe-state
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_$LABEL
BUILD=$DEPS/build/m0_$LABEL
OUT=$DEPS/results/gpu_s1_m0/$LABEL
LOCK=/home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
TOOLS=$SRC/gpu_presolve/tools/m0_probe_state
STORED=$DEPS/build/s1c_m1sw/release/gprs_presolve
PASSES=${M0_PASSES:-3}
SETS=${M0_SETS:-bench240 dev31 nine}
MODES=${M0_MODES:-base unpatched act_lazy act_lazyrow lists_scan rowsums storage all}
NINE_MODES=${M0_NINE_MODES:-base act_lazy act_lazyrow lists_scan rowsums storage all}
# Reports go to $OUT/$RUNS; another name keeps the reports of an earlier node apart.
RUNS=${M0_RUNS:-runs}

say() { echo "$(date -u +%FT%TZ) $*"; }

mode_spec() {
  case "$1" in
    base) echo "base:GPRS_PROBE_REPORT=1" ;;
    unpatched) echo "unpatched:TOOL=$STORED" ;;
    act_lazy) echo "act_lazy:GPRS_PROBE_ACT=lazy" ;;
    act_lazyrow) echo "act_lazyrow:GPRS_PROBE_ACT=lazyrow" ;;
    lists_scan) echo "lists_scan:GPRS_PROBE_LISTS=scan" ;;
    lists_sort) echo "lists_sort:GPRS_PROBE_LISTS=sort" ;;
    rowsums) echo "rowsums:GPRS_PROBE_ROWSUMS=lanes" ;;
    storage) echo "storage:GPRS_PROBE_STORAGE=sorted" ;;
    act_storage) echo "act_storage:GPRS_PROBE_ACT=lazy,GPRS_PROBE_STORAGE=sorted" ;;
    all) echo "all:GPRS_PROBE_ACT=lazy,GPRS_PROBE_LISTS=scan,GPRS_PROBE_ROWSUMS=lanes,GPRS_PROBE_STORAGE=sorted" ;;
    *) echo "" ;;
  esac
}

set_args() {
  case "$1" in
    bench240) echo "--dumps $DEPS/csr_dumps_bench --testbed $SRC/gpu_presolve/testbed/benchmark240.json --set all" ;;
    dev31) echo "--dumps $DEPS/csr_dumps_dev --testbed $SRC/gpu_presolve/testbed/testbed.json --set dev" ;;
    nine) echo "--dumps $DEPS/csr_dumps --testbed $SRC/gpu_presolve/testbed/testbed.json --set large" ;;
  esac
}

mkdir -p "$BUILD" "$OUT"
say "start, pid $$, commit $COMMIT, load $(cut -d' ' -f1-3 /proc/loadavg), passes $PASSES, sets $SETS"
say "machine: hostname $(hostname), $(nproc) CPUs, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), GPU $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2> /dev/null | head -1)"
if [ "$(git -C "$SRC" rev-parse HEAD 2> /dev/null)" != "$COMMIT" ]; then
  say "the source tree $SRC is not at $COMMIT: stopping"
  exit 1
fi

if [ "$(cat "$BUILD/built" 2> /dev/null)" != "$COMMIT" ]; then
  say "build"
  if ! bash "$LOCK" "$LABEL" bash -c "cmake -S $SRC/gpu_presolve -B $BUILD/release -G Ninja > $BUILD/configure.log 2>&1 && cmake --build $BUILD/release -j 16 --target gprs_presolve > $BUILD/build.log 2>&1"; then
    say "build failed, see $BUILD/build.log: stopping"
    exit 1
  fi
  echo "$COMMIT" > "$BUILD/built"
  # Reports of another build are not mixed with this one.
  if [ -d "$OUT/$RUNS" ] && [ "$(cat "$OUT/$RUNS/commit" 2> /dev/null)" != "$COMMIT" ]; then
    mv "$OUT/$RUNS" "$OUT/$RUNS.$(date -u +%s)"
  fi
fi
mkdir -p "$OUT/$RUNS"
echo "$COMMIT" > "$OUT/$RUNS/commit"
hostname > "$OUT/$RUNS/hostname"
TOOL=$BUILD/release/gprs_presolve
say "tool $TOOL $(sha256sum "$TOOL" | cut -c1-16), stored $(sha256sum "$STORED" | cut -c1-16)"

failed=0
run() {
  local set=$1 pass=$2 mode=$3 spec
  spec=$(mode_spec "$mode")
  if [ -z "$spec" ]; then
    say "unknown mode $mode"
    failed=1
    return
  fi
  # shellcheck disable=SC2046
  if ! bash "$LOCK" "$LABEL" python3 "$TOOLS/run_modes.py" --tool "$TOOL" \
    --out "$OUT/$RUNS/$set" --first-pass "$pass" --passes 1 --timeout 3600 --mode "$spec" \
    $(set_args "$set"); then
    say "run failed: $set pass $pass mode $mode"
    failed=1
  fi
  # The lock goes to whoever asks first after a release, and the waiting works poll: without a
  # pause this driver takes it again at once and the others wait for the whole chain.
  sleep "${M0_YIELD:-20}"
}

for ((pass = 0; pass < PASSES; ++pass)); do
  for set in $SETS; do
    [ "$set" = nine ] && continue
    for mode in $MODES; do
      run "$set" "$pass" "$mode"
    done
  done
done
case " $SETS " in
  *" nine "*)
    for mode in $NINE_MODES; do
      run nine 0 "$mode"
    done
    ;;
esac
say "driver done, failed $failed, load $(cut -d' ' -f1-3 /proc/loadavg)"
