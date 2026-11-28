#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype", on the GPU node: builds the branch
# (release, assertions, trace) with CMake and Ninja as tools/stage1c_engine_runs.sh does, runs
# the tests of each build, the checks of the batch prototype on the 240 benchmark dumps
# (tools/m0_proto_check.sh, hashes and counts only) and the step files of one instance with
# their replays (tools/m0_step_dump.sh). No GPU is used.
#
#   m0_proto_node.sh            (inside the container; start it detached)
#
# Source tree: $DEPS/src/m0_prototype, a detached worktree at the commit to build.
# Builds: $DEPS/build/m0_prototype/<release|assert|trace>. Results: $DEPS/results/gpu_s1_m0/
# prototype. Every build and run goes through the node lock, one short command at a time.
# Restartable: a build whose tests passed for the commit of the source tree, and a part whose
# .done file exists, are skipped. Environment: STEP_INSTANCE (default unitcal_7, from
# csr_dumps_dev).

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype
BUILD=$DEPS/build/m0_prototype
OUT=$DEPS/results/gpu_s1_m0/prototype
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  prototype)
instance="${STEP_INSTANCE:-unitcal_7}"

say() { echo "$(date -u +%FT%TZ) $*"; }

mkdir -p "$BUILD" "$OUT"
commit="$(git -C "$SRC" rev-parse HEAD)"
say "start: $commit on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg)"

for kind in release assert trace; do
  if [[ "$(cat "$BUILD/$kind.commit" 2> /dev/null)" == "$commit" ]]; then
    say "$kind: built and tested before"
    continue
  fi
  flags=""
  [[ "$kind" == assert ]] && flags="-DGPRS_ASSERT=ON"
  [[ "$kind" == trace ]] && flags="-DGPRS_TRACE=ON"
  "${LOCK[@]}" bash -c "cmake -S $SRC/gpu_presolve -B $BUILD/$kind -G Ninja $flags \
    > $BUILD/$kind.configure.log 2>&1 && cmake --build $BUILD/$kind -j 16 \
    > $BUILD/$kind.build.log 2>&1"
  if [[ $? != 0 ]]; then
    say "$kind: build FAILED, see $BUILD/$kind.build.log"
    exit 1
  fi
  "${LOCK[@]}" bash -c "$BUILD/$kind/gprs_tests > $BUILD/$kind.tests.log 2>&1"
  say "$kind: $(tail -1 "$BUILD/$kind.tests.log")"
  if ! tail -1 "$BUILD/$kind.tests.log" | grep -q "tests, 0 failed"; then
    exit 1
  fi
  echo "$commit" > "$BUILD/$kind.commit"
done

if [[ ! -f "$OUT/bench240.done" ]]; then
  "${LOCK[@]}" env JOBS=8 WORK="$OUT/reports" bash "$SRC/gpu_presolve/tools/m0_proto_check.sh" \
    "$BUILD/release/gprs_presolve" "$DEPS/csr_dumps_bench" "$OUT" bench240 \
    "$SRC/gpu_presolve/results/bench240/s1c_m1sw/release_all/summary.json" \
    > "$OUT/bench240.log" 2>&1
  code=$?
  say "bench240: exit code $code"
  grep -A2 "^== " "$OUT/bench240_compare.txt" | grep -v "^--\|^base "
  [[ $code == 0 ]] && echo "$commit" > "$OUT/bench240.done"
else
  say "bench240: done before"
fi

if [[ ! -f "$OUT/steps/$instance.done" ]]; then
  "${LOCK[@]}" bash "$SRC/gpu_presolve/tools/m0_step_dump.sh" "$BUILD/release" "$OUT/steps" \
    "$DEPS/csr_dumps_dev/$instance.csr" > "$OUT/steps.log" 2>&1
  say "steps of $instance: exit code $?, $(grep -c ' 0 differ' "$OUT/steps/$instance.replay.txt") \
replays without a difference, $(grep -c 'differ' "$OUT/steps/$instance.replay.txt") replays"
else
  say "steps of $instance: done before"
fi
say "end"
