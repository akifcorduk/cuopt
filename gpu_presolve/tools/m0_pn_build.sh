#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype-node", on the GPU node: builds the
# branch (release, assertions, trace) with CMake and Ninja and runs the tests of each build.
#
#   m0_pn_build.sh              (inside the container; start it detached)
#
# Source tree: $DEPS/src/m0_prototype-node, a detached worktree at the commit to build.
# Builds: $DEPS/build/m0_prototype-node/<release|assert|trace>. Every build and every test run
# is one hold of the node lock, with 20 s between two holds.
# Restartable: a build whose tests passed for the commit of the source tree is skipped
# (<kind>.commit). A later commit builds into the same trees, so only what changed is compiled.
# Environment: KINDS (default "release assert trace"), BUILD_JOBS (default: half the CPUs of
# the container, at most 14).

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype-node
BUILD=$DEPS/build/m0_prototype-node
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  prototype-node)
kinds="${KINDS:-release assert trace}"
half=$(($(nproc) / 2))
build_jobs="${BUILD_JOBS:-$((half < 14 ? half : 14))}"

say() { echo "$(date -u +%FT%TZ) $*"; }

commit="$(git -C "$SRC" rev-parse HEAD)"
mkdir -p "$BUILD"
say "start: $commit on $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg), $build_jobs build jobs"
failed=0
for kind in $kinds; do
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
    failed=1
    continue
  fi
  sleep 20
  "${LOCK[@]}" bash -c "$BUILD/$kind/gprs_tests > $BUILD/$kind.tests.log 2>&1"
  say "$kind: $(tail -1 "$BUILD/$kind.tests.log")"
  if ! tail -1 "$BUILD/$kind.tests.log" | grep -q "tests, 0 failed"; then
    grep -v "^pass " "$BUILD/$kind.tests.log" | head -20
    failed=1
    continue
  fi
  echo "$commit" > "$BUILD/$kind.commit"
  sleep 20
done
say "end, failed $failed"
exit "$failed"
