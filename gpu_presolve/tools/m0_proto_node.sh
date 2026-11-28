#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype", on the GPU node: builds the branch
# (release, assertions, trace) with CMake and Ninja as tools/stage1c_engine_runs.sh does, runs
# the tests of each build, the checks of the batch prototype on the 240 benchmark dumps and on
# the 31 dumps of the testbed (tools/m0_proto_check.sh, hashes and counts only, nothing timed)
# and the step files of some instances with their replays (tools/m0_step_dump.sh). No GPU is
# used.
#
#   m0_proto_node.sh            (inside the container; start it detached)
#
# Source tree: $DEPS/src/m0_prototype, a detached worktree at the commit to build.
# Builds: $DEPS/build/m0_prototype/<release|assert|trace>. Results: $DEPS/results/gpu_s1_m0/
# prototype/<first 12 characters of the commit>; its directory small/ holds what goes into the
# repository. Every build and run goes through the node lock, one short command at a time.
# Restartable: a build whose tests passed for the commit of the source tree, and a part whose
# .done file exists, are skipped.
# Environment: STEP_INSTANCES (default "unitcal_7 momentum1"; a dump is looked for in
# csr_dumps_dev, then in csr_dumps_bench), KEEP_STEPS=0 removes the step files after their
# replay (default 1: they stay for the device task), BUILD_JOBS (default: half the CPUs of the
# container, at most 16; 14 on a node with 28 CPUs).
# Nothing here is a timing. The host seconds that the replays print are of the machine and the
# load of the run (small/node.txt names both) and are not compared with another machine's.

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype
BUILD=$DEPS/build/m0_prototype
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  prototype)
instances="${STEP_INSTANCES:-unitcal_7 momentum1}"
keep_steps="${KEEP_STEPS:-1}"
half=$(($(nproc) / 2))
build_jobs="${BUILD_JOBS:-$((half < 16 ? half : 16))}"
run_jobs=$((half < 8 ? half : 8))

say() { echo "$(date -u +%FT%TZ) $*"; }

commit="$(git -C "$SRC" rev-parse HEAD)"
OUT=$DEPS/results/gpu_s1_m0/prototype/${commit:0:12}
SMALL=$OUT/small
mkdir -p "$BUILD" "$OUT" "$SMALL"
say "start: $commit on $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
{
  echo "commit $commit"
  echo "host $(hostname), $(nproc) CPUs, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "compiler $(c++ --version | head -1); $(cmake --version | head -1)"
  echo "started $(date -u +%FT%TZ), load $(cut -d' ' -f1-3 /proc/loadavg)"
} > "$SMALL/node.txt"

for kind in release assert trace; do
  if [[ "$(cat "$BUILD/$kind.commit" 2> /dev/null)" == "$commit" ]]; then
    say "$kind: built and tested before"
    continue
  fi
  flags=""
  [[ "$kind" == assert ]] && flags="-DGPRS_ASSERT=ON"
  [[ "$kind" == trace ]] && flags="-DGPRS_TRACE=ON"
  "${LOCK[@]}" bash -c "cmake -S $SRC/gpu_presolve -B $BUILD/$kind -G Ninja $flags \
    > $BUILD/$kind.configure.log 2>&1 && cmake --build $BUILD/$kind -j $build_jobs \
    > $BUILD/$kind.build.log 2>&1"
  if [[ $? != 0 ]]; then
    say "$kind: build FAILED, see $BUILD/$kind.build.log"
    grep -m5 -B2 -A6 "error" "$BUILD/$kind.build.log"
    exit 1
  fi
  "${LOCK[@]}" bash -c "$BUILD/$kind/gprs_tests > $BUILD/$kind.tests.log 2>&1"
  say "$kind: $(tail -1 "$BUILD/$kind.tests.log")"
  if ! tail -1 "$BUILD/$kind.tests.log" | grep -q "tests, 0 failed"; then
    grep -v "^pass " "$BUILD/$kind.tests.log" | head -20
    exit 1
  fi
  echo "$commit" > "$BUILD/$kind.commit"
done
for kind in release assert trace; do
  echo "$kind: $(tail -1 "$BUILD/$kind.tests.log")"
done > "$SMALL/tests.txt"

# check <label> <dumps dir> <stored summary>...
check() {
  local label=$1 dumps=$2
  shift 2
  if [[ -f "$OUT/$label.done" ]]; then
    say "$label: done before"
    return
  fi
  "${LOCK[@]}" env JOBS="$run_jobs" WORK="$OUT/reports" bash "$SRC/gpu_presolve/tools/m0_proto_check.sh" \
    "$BUILD/release/gprs_presolve" "$dumps" "$OUT" "$label" "$@" > "$OUT/$label.log" 2>&1
  local code=$?
  say "$label: exit code $code"
  grep -A2 "^== " "$OUT/${label}_compare.txt" | grep -v "^--\|^base "
  cp "$OUT/${label}"_*.csv "$OUT/${label}_compare.txt" "$SMALL/"
  [[ $code == 0 ]] && echo "$commit" > "$OUT/$label.done"
}
check bench240 "$DEPS/csr_dumps_bench" \
  "$SRC/gpu_presolve/results/bench240/s1c_m1sw/release_all/summary.json"
check dev31 "$DEPS/csr_dumps_dev" \
  "$SRC/gpu_presolve/results/stage1/host/s1c_m1sw/release_dev/summary.json" \
  "$SRC/gpu_presolve/results/stage1/host/s1c_m1sw/assert_status/summary.json"

mkdir -p "$SMALL/steps"
for instance in $instances; do
  if [[ -f "$OUT/steps/$instance.done" ]]; then
    say "steps of $instance: done before"
    continue
  fi
  dump=$DEPS/csr_dumps_dev/$instance.csr
  [[ -f "$dump" ]] || dump=$DEPS/csr_dumps_bench/$instance.csr
  "${LOCK[@]}" bash "$SRC/gpu_presolve/tools/m0_step_dump.sh" "$BUILD/release" "$OUT/steps" \
    "$dump" > "$OUT/steps.$instance.log" 2>&1
  code=$?
  say "steps of $instance: exit code $code, \
$(grep -c ' 0 differ' "$OUT/steps/$instance.replay.txt") of \
$(grep -c 'differ' "$OUT/steps/$instance.replay.txt") replays without a difference"
  ls -l "$OUT/steps/$instance".*.step | awk '{printf "%.1f MB %s\n", $5 / 1e6, $9}' |
    sed "s|$OUT/steps/||" > "$SMALL/steps/$instance.file_sizes.txt"
  sed "s|$OUT/steps/||g" "$OUT/steps/$instance.replay.txt" > "$SMALL/steps/$instance.replay.txt"
  cp "$OUT/steps/$instance.steps.csv" "$OUT/steps/$instance.digests.txt" "$SMALL/steps/"
  if [[ "$keep_steps" != 1 ]]; then
    rm -f "$OUT/steps/$instance".*.step
  fi
done
echo "ended $(date -u +%FT%TZ), load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$SMALL/node.txt"
say "end"
