#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Stage 1 GPU plan, milestone M0, task "bits": builds this source tree on the GPU node and runs
# the bit test of the shared arithmetic in its six builds, the atomics checks, the link-order
# and contraction checks and the library reductions. Every step runs under the node lock and is skipped when it is done, so a second
# start continues where the first stopped.
#
# The tree is the detached worktree $DEPS/src/m0_bits; results go to
# $DEPS/results/gpu_s1_m0/bits/<first 12 characters of the commit>.
# Start it detached inside the dev container:
#   setsid nohup bash $DEPS/src/m0_bits/gpu_presolve/device/test/m0_bits_node.sh \
#     > $DEPS/results/gpu_s1_m0/bits/driver.log 2>&1 < /dev/null &
#
# Environment: RANDOM_INPUTS (inputs per case of the bit test, default 10485760).

set -u -o pipefail

LABEL=bits
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_$LABEL
G=$SRC/gpu_presolve
BUILD=$DEPS/build/m0_$LABEL
COMMIT=$(git -C "$SRC" rev-parse HEAD)
OUT=$DEPS/results/gpu_s1_m0/$LABEL/${COMMIT:0:12}
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  "$LABEL")
RANDOM_INPUTS=${RANDOM_INPUTS:-10485760}
VARIANTS=(value_bits_test value_bits_test_fmad value_bits_test_debug value_bits_test_sm_70
  value_bits_test_cuopt_today value_bits_test_cuopt_fmad_off)
FAILED=""

mkdir -p "$OUT" "$BUILD"
say() { echo "$(date -u +%F\ %T) $*"; }
say "driver start: commit $COMMIT on $(hostname), results in $OUT"

# step <must pass: yes|no> <name> <shell command>
# With `yes` the step is done only when the command ends with 0; with `no` its exit code is a
# result (a test that is expected to fail) and is kept in <name>.exit.
step() {
  local must_pass=$1 name=$2 command=$3 code
  if [ -f "$OUT/$name.done" ]; then
    say "$name: done before, exit $(cat "$OUT/$name.exit")"
    return 0
  fi
  say "$name: start, load $(cut -d' ' -f1-3 /proc/loadavg)"
  "${LOCK[@]}" bash -c "$command" > "$OUT/$name.log" 2>&1
  code=$?
  echo "$code" > "$OUT/$name.exit"
  say "$name: end, exit $code"
  if [ "$must_pass" = no ] || [ "$code" -eq 0 ]; then
    touch "$OUT/$name.done"
    return 0
  fi
  FAILED="$FAILED $name"
  return 1
}

# At most half the CPUs of the node for a build.
JOBS=$(($(nproc) / 2))
JOBS=$((JOBS > 24 ? 24 : (JOBS < 1 ? 1 : JOBS)))
step yes host_build "cmake -S $G -B $BUILD/host -G Ninja && cmake --build $BUILD/host -j $JOBS"
step no host_tests "$BUILD/host/gprs_tests"
if step yes device_configure "cmake -S $G/device -B $BUILD/device -G Ninja \
  -DGPRS_HOST_LIBRARY=$BUILD/host/libgprs_host.a -DCMAKE_EXPORT_COMPILE_COMMANDS=ON" &&
  step yes device_build "cmake --build $BUILD/device -j 12 --target ${VARIANTS[*]}"; then
  for variant in "${VARIANTS[@]}"; do
    # The cost of the self-test is taken in the build that must pass.
    timing=""
    if [ "$variant" = value_bits_test ]; then timing="--time-self-test"; fi
    step no "$variant" \
      "$BUILD/device/$variant --random $RANDOM_INPUTS $timing --json $OUT/$variant.json"
  done
  # The build that must pass once more, on other random inputs and other rows.
  step no value_bits_test_seed2 "$BUILD/device/value_bits_test --random $RANDOM_INPUTS \
    --seed 77003 --json $OUT/value_bits_test_seed2.json"
fi

CHECKS=$G/device/test/compile_checks
step no atomics_native "bash $CHECKS/atomics.sh $BUILD/atomics_native $OUT/atomics_native.jsonl native"
step no atomics_sm_70 "bash $CHECKS/atomics.sh $BUILD/atomics_sm_70 $OUT/atomics_sm_70.jsonl sm_70"
step no odr "bash $CHECKS/odr_check.sh $BUILD/odr $OUT/odr.jsonl"
step no contract "bash $CHECKS/contract_check.sh $BUILD/contract $OUT/contract.jsonl"
if step yes reduce_build \
  "nvcc -std=c++17 -O2 -arch=native $CHECKS/reduce_check.cu -o $BUILD/reduce_check"; then
  step no reduce_run_1 "$BUILD/reduce_check > $OUT/reduce_run_1.jsonl"
  step no reduce_run_2 "$BUILD/reduce_check > $OUT/reduce_run_2.jsonl"
fi

# What was used.
{
  echo "commit $COMMIT"
  echo "host $(hostname), $(nproc) CPUs, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version \
    --format=csv,noheader
  nvcc --version | tail -2
  g++ --version | head -1
  ldd --version | head -1
  cmake --version | head -1
  if [ -f "$BUILD/device/compile_commands.json" ]; then
    echo "compile commands of the two sides:"
    grep -E '"command"' "$BUILD/device/compile_commands.json" | grep -E 'bits_device|bits_host' |
      sed -e 's/^ *"command": "//' -e 's/",$//'
  fi
} > "$OUT/info.txt" 2>&1

say "driver end: failed steps:${FAILED:- none}"
echo "$FAILED" > "$OUT/ENDED"
