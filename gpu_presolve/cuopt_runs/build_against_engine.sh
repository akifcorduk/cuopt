#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# After an engine change: compiles what depends on the engine's headers besides the engine
# itself, and runs its tests.
#   1. The cuOpt adapter: the target NUMOPT_INTERNAL_TEST in the cuOpt build tree of this
#      worktree (cpp/build), which takes the engine sources from gpu_presolve/, and the gprs
#      tests of that binary.
#   2. The device code (gpu_presolve/device) of the engine version <tag>, twice: against the
#      release library that tools/stage1c_engine_runs.sh built for that tag, and with
#      -DGPRS_ASSERT=ON against its assertion library; the tests of both by CTest, and
#      state_build_test --memory (the build while another allocation holds the device memory)
#      where the device project of <tag> does not have it among its CTests yet.
# The synced tree must hold the engine of <tag>.
#
# Start it detached from the worktree root, inside the dev container:
#   setsid nohup bash gpu_presolve/cuopt_runs/build_against_engine.sh <tag> \
#     > /dev/null 2>&1 < /dev/null &
# Logs: $DEPS/results/stage1c/dependents/<tag>/<step>.log (another directory with the
# environment variable GPRS_DEPENDENTS_OUT); steps.log has one line per step; ENDED lists the
# failed steps (empty: none).

set -u -o pipefail

TAG=${1:?usage: build_against_engine.sh <tag>}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
OUT=${GPRS_DEPENDENTS_OUT:-$DEPS/results/stage1c/dependents/$TAG}
SRC=$DEPS/src/$TAG
BUILD=$DEPS/build/$TAG
mkdir -p "$OUT"
rm -f "$OUT/ENDED"
FAILED=""

# run <step> <command>...
run() {
  local step_name=$1 code
  shift
  echo "$(date +%F\ %T) $step_name: start" >> "$OUT/steps.log"
  "$@" > "$OUT/$step_name.log" 2>&1
  code=$?
  [ "$code" -eq 0 ] || FAILED="$FAILED $step_name"
  echo "$(date +%F\ %T) $step_name: end, exit $code" >> "$OUT/steps.log"
  return "$code"
}

if run adapter_build ninja -C cpp/build -j 24 NUMOPT_INTERNAL_TEST; then
  TEST=$(find cpp/build -name NUMOPT_INTERNAL_TEST -type f -perm -u+x | head -1)
  run adapter_tests "$TEST" --gtest_filter='*gprs*'
fi

# device <step prefix> <build directory> <host library> <cmake arguments>...
device() {
  local name=$1 dir=$2 library=$3
  shift 3
  run "${name}_configure" cmake -S "$SRC/gpu_presolve/device" -B "$dir" -G Ninja \
    -DGPRS_HOST_LIBRARY="$library" "$@" || return 1
  run "${name}_build" cmake --build "$dir" -j 16 || return 1
  run "${name}_tests" ctest --test-dir "$dir" --output-on-failure
  # The memory test is a CTest of the device project from M2 of the GPU plan on.
  if ! ctest --test-dir "$dir" -N | grep -q state_build_test_memory; then
    run "${name}_memory" "$dir/state_build_test" --memory
  fi
}

device device "$BUILD/device" "$BUILD/release/libgprs_host.a"
device device_assert "$BUILD/device_assert" "$BUILD/assert/libgprs_host.a" -DGPRS_ASSERT=ON

echo "$FAILED" > "$OUT/ENDED"
[ -z "$FAILED" ]
