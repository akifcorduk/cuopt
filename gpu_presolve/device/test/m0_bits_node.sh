#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Stage 1 GPU plan, milestone M0, task "bits": builds this source tree on the GPU node and runs
# the bit test of the shared arithmetic in its seven builds, the atomics checks, the link-order
# and contraction checks and the library reductions.
#
# The steps are run in five groups. A group takes the node lock once and holds it for two to
# three minutes; a step is skipped when it is done, so a second start continues where the
# first stopped.
#
# The tree is the detached worktree $DEPS/src/m0_bits; results go to
# $DEPS/results/gpu_s1_m0/bits/<first 12 characters of the commit>.
# Start it detached inside the dev container:
#   setsid nohup bash $DEPS/src/m0_bits/gpu_presolve/device/test/m0_bits_node.sh \
#     > $DEPS/results/gpu_s1_m0/bits/driver.log 2>&1 < /dev/null &
# m0_bits_node.sh <group> runs the steps of one group without the lock; the driver calls itself
# that way under the lock.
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
VARIANTS_A=(value_bits_test value_bits_test_fmad value_bits_test_debug value_bits_test_sm_70)
VARIANTS_B=(value_bits_test_wrong_fold value_bits_test_cuopt_today value_bits_test_cuopt_fmad_off)
CHECKS=$G/device/test/compile_checks
GROUPS_ALL=(build bits_a bits_b atomics checks)
FAILED=""

mkdir -p "$OUT" "$BUILD"
say() { echo "$(date -u +%F\ %T) $*"; }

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
  bash -c "$command" > "$OUT/$name.log" 2>&1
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

# bit_test <build> [options]: one build of the bit test.
bit_test() {
  local variant=$1
  shift
  step no "$variant" \
    "$BUILD/device/$variant --random $RANDOM_INPUTS $* --json $OUT/$variant.json"
}

group() {
  case $1 in
    build)
      # At most half the CPUs of the node for a build.
      local jobs=$(($(nproc) / 2))
      jobs=$((jobs > 24 ? 24 : (jobs < 1 ? 1 : jobs)))
      step yes host_build \
        "cmake -S $G -B $BUILD/host -G Ninja && cmake --build $BUILD/host -j $jobs" || return 1
      step no host_tests "$BUILD/host/gprs_tests"
      step yes device_configure "cmake -S $G/device -B $BUILD/device -G Ninja \
        -DGPRS_HOST_LIBRARY=$BUILD/host/libgprs_host.a -DCMAKE_EXPORT_COMPILE_COMMANDS=ON" ||
        return 1
      step yes device_build "cmake --build $BUILD/device -j 12 --target \
        ${VARIANTS_A[*]} ${VARIANTS_B[*]}" || return 1
      step yes reduce_build \
        "nvcc -std=c++17 -O2 -arch=native $CHECKS/reduce_check.cu -o $BUILD/reduce_check"
      ;;
    bits_a)
      [ -f "$OUT/device_build.done" ] || return 1
      # The cost of the self-test is taken in the build that must pass.
      bit_test value_bits_test --time-self-test
      for variant in "${VARIANTS_A[@]:1}"; do
        bit_test "$variant"
      done
      ;;
    bits_b)
      [ -f "$OUT/device_build.done" ] || return 1
      for variant in "${VARIANTS_B[@]}"; do
        bit_test "$variant"
      done
      # The build that must pass once more, on other random inputs and other rows.
      step no value_bits_test_seed2 "$BUILD/device/value_bits_test --random $RANDOM_INPUTS \
        --seed 77003 --json $OUT/value_bits_test_seed2.json"
      ;;
    atomics)
      step no atomics_native \
        "bash $CHECKS/atomics.sh $BUILD/atomics_native $OUT/atomics_native.jsonl native"
      step no atomics_sm_70 \
        "bash $CHECKS/atomics.sh $BUILD/atomics_sm_70 $OUT/atomics_sm_70.jsonl sm_70"
      ;;
    checks)
      step no odr "bash $CHECKS/odr_check.sh $BUILD/odr $OUT/odr.jsonl"
      step no contract "bash $CHECKS/contract_check.sh $BUILD/contract $OUT/contract.jsonl"
      step no self_test_host \
        "bash $CHECKS/self_test_host_check.sh $BUILD/self_test_host $OUT/self_test_host.jsonl"
      step no cuopt_flags \
        "bash $CHECKS/cuopt_flags_compile.sh $BUILD/cuopt_flags $OUT/cuopt_flags.jsonl"
      [ -f "$OUT/reduce_build.done" ] || return 1
      step no reduce_run_1 "$BUILD/reduce_check > $OUT/reduce_run_1.jsonl"
      step no reduce_run_2 "$BUILD/reduce_check > $OUT/reduce_run_2.jsonl"
      ;;
    *)
      say "unknown group $1"
      return 2
      ;;
  esac
  [ -z "$FAILED" ]
}

if [ $# -gt 0 ]; then
  group "$1"
  exit $?
fi

say "driver start: commit $COMMIT on $(hostname), results in $OUT"
for name in "${GROUPS_ALL[@]}"; do
  if [ -f "$OUT/group_$name.done" ]; then
    say "group $name: done before"
    continue
  fi
  say "group $name: asks for the lock"
  "${LOCK[@]}" bash "$0" "$name"
  code=$?
  say "group $name: end, exit $code"
  if [ "$code" -eq 0 ]; then
    touch "$OUT/group_$name.done"
  else
    FAILED="$FAILED $name"
  fi
done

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

say "driver end: failed groups:${FAILED:- none}"
echo "$FAILED" > "$OUT/ENDED"
