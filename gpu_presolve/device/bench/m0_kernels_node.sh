#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Stage 1 GPU plan, milestone M0, task "device kernels" (amendment AM-33 (b) and (e)): builds
# this source tree on the GPU node and runs bench/m0_kernels.cu on the special model, the 31,
# the nine and ten of the 240 (m0_kernels_instances.txt), in alternating passes with the engine
# of the project branch (the release build s1c_m1sw), whose seconds per family are the host
# side of the comparison on the same machine.
#
# Every locked command takes a few minutes at most and the driver sleeps 20 s between two of
# them. A step is skipped when its result exists, so a second start continues where the first
# stopped.
#
# The tree is the detached worktree $DEPS/src/m0_device-kernels; results go to
# $DEPS/results/gpu_s1_m0/device-kernels/<first 12 characters of the commit> (or $OUT).
# Start it detached inside the dev container:
#   setsid nohup bash $DEPS/src/m0_device-kernels/gpu_presolve/device/bench/m0_kernels_node.sh \
#     > $DEPS/results/gpu_s1_m0/device-kernels/driver.log 2>&1 < /dev/null &
# m0_kernels_node.sh <group> [arguments] runs one group without the lock; the driver calls
# itself that way under the lock. Groups: build, special, run <pass> <instance>...
#
# Environment: PASSES (default 5), SETS (default "31 ten nine"), BATCH_SECONDS, OUT.

set -u -o pipefail

LABEL=device-kernels
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_$LABEL
G=$SRC/gpu_presolve
BUILD=$DEPS/build/m0_$LABEL
COMMIT=$(git -C "$SRC" rev-parse HEAD)
OUT=${OUT:-$DEPS/results/gpu_s1_m0/$LABEL/${COMMIT:0:12}}
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  "$LABEL")
ENGINE=$DEPS/build/s1c_m1sw/release/gprs_presolve
TOOL=$BUILD/device/m0_kernels
LIST=$G/device/bench/m0_kernels_instances.txt
PASSES=${PASSES:-5}
SETS=${SETS:-31 ten nine}
export OUT

mkdir -p "$OUT" "$BUILD"
say() { echo "$(date -u +%F\ %T) $*"; }

dump_of() {
  local d
  for d in csr_dumps_dev csr_dumps csr_dumps_bench; do
    if [ -f "$DEPS/$d/$1.csr" ]; then
      echo "$DEPS/$d/$1.csr"
      return 0
    fi
  done
  return 1
}

# step <name> <shell command>: done only when the command ends with 0.
step() {
  local name=$1 command=$2 code
  if [ -f "$OUT/$name.done" ]; then
    say "$name: done before"
    return 0
  fi
  say "$name: start, load $(cut -d' ' -f1-3 /proc/loadavg)"
  bash -c "$command" > "$OUT/$name.log" 2>&1
  code=$?
  say "$name: end, exit $code"
  [ "$code" -eq 0 ] && touch "$OUT/$name.done"
  return "$code"
}

# One instance in one pass: the engine and the benchmark, the engine first in odd passes.
one() {
  local pass=$1 name=$2 dir=$OUT/pass$1 dump heavy=0 reps="" nnz
  mkdir -p "$dir"
  dump=$(dump_of "$name") || {
    say "pass $pass $name: no dump"
    return 1
  }
  [ "$pass" -eq 1 ] && heavy=1
  nnz=$(awk -v n="$name" '$2 == n { print $5 }' "$LIST")
  # Long runs: fewer repetitions.
  if [ "${nnz:-0}" -ge 10000000 ]; then reps="--min-reps 3 --max-reps 10 --budget 0.2"; fi
  engine() {
    [ -f "$dir/$name.engine.exit" ] && return 0
    "$ENGINE" "$dump" --json "$dir/$name.engine.json" > "$dir/$name.engine.log" 2>&1
    echo $? > "$dir/$name.engine.exit"
  }
  bench() {
    [ -f "$dir/$name.exit" ] && return 0
    # shellcheck disable=SC2086
    "$TOOL" "$dump" --json "$dir/$name.json" --name "$name" --heavy-checks $heavy $reps \
      > "$dir/$name.log" 2>&1
    echo $? > "$dir/$name.exit"
  }
  say "pass $pass $name: start on $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
  if [ $((pass % 2)) -eq 1 ]; then
    engine
    bench
  else
    bench
    engine
  fi
  say "pass $pass $name: end, engine exit $(cat "$dir/$name.engine.exit"), benchmark exit $(cat "$dir/$name.exit")"
}

group() {
  local name=$1
  shift
  case $name in
    build)
      # At most half the CPUs of the node, and at most 14 jobs.
      local jobs=$(($(nproc) / 2))
      jobs=$((jobs > 14 ? 14 : (jobs < 1 ? 1 : jobs)))
      step host_build \
        "cmake -S $G -B $BUILD/host -G Ninja && cmake --build $BUILD/host -j $jobs" || return 1
      step device_configure "cmake -S $G/device -B $BUILD/device -G Ninja \
        -DGPRS_HOST_LIBRARY=$BUILD/host/libgprs_host.a" || return 1
      step device_build \
        "cmake --build $BUILD/device -j $jobs --target m0_kernels m0_host_check" || return 1
      ;;
    special)
      step special "$TOOL --special --json $OUT/special.json" || return 1
      ;;
    special_small)
      step special_small "$TOOL --special 0.02 --json $OUT/special_small.json" || return 1
      ;;
    run)
      local pass=$1 instance
      shift
      for instance in "$@"; do
        one "$pass" "$instance"
      done
      ;;
    *)
      say "unknown group $name"
      return 2
      ;;
  esac
}

if [ $# -gt 0 ]; then
  group "$@"
  exit $?
fi

locked() {
  say "asks for the lock: $*"
  "${LOCK[@]}" bash "$0" "$@"
  local code=$?
  say "locked command ended, exit $code: $*"
  sleep 20
  return "$code"
}

say "driver start: commit $COMMIT on $(hostname), $(nproc) CPUs, results in $OUT"
# A group that is done asks for no lock.
if [ ! -f "$OUT/device_build.done" ]; then
  locked build || {
    say "driver end: the build failed"
    exit 1
  }
fi
[ -f "$OUT/special_small.done" ] || locked special_small
[ -f "$OUT/special.done" ] || locked special

# Batches: the lock is taken once per batch, and it is not fair, so a batch is as long as a
# locked command may be. The seconds of an instance are estimated from its size (12 s, 1 s per
# million nonzeros, 2 s per million rows and columns); a batch ends before its estimate passes
# BATCH_SECONDS (default 240).
batches() {
  awk -v sets=" $SETS " -v limit="${BATCH_SECONDS:-240}" '
    $1 != "#" && index(sets, " " $1 " ") {
      seconds = 12 + 1e-6 * $5 + 2e-6 * ($3 + $4)
      if (line != "" && sum + seconds > limit) { print line; line = ""; sum = 0 }
      line = line (line == "" ? "" : " ") $2; sum += seconds
    }
    END { if (line != "") print line }' "$LIST"
}

for pass in $(seq 1 "$PASSES"); do
  say "pass $pass: start on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg)"
  while read -r batch; do
    missing=0
    for instance in $batch; do
      { [ -f "$OUT/pass$pass/$instance.exit" ] && [ -f "$OUT/pass$pass/$instance.engine.exit" ]; } ||
        missing=1
    done
    if [ "$missing" -eq 0 ]; then
      say "pass $pass: done before: $batch"
      continue
    fi
    # shellcheck disable=SC2086
    locked run "$pass" $batch < /dev/null
  done < <(batches)
  say "pass $pass: end"
  touch "$OUT/pass$pass.done"
done

{
  echo "commit $COMMIT"
  echo "host $(hostname), $(nproc) CPUs, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version \
    --format=csv,noheader
  nvcc --version | tail -2
  g++ --version | head -1
  cmake --version | head -1
} > "$OUT/info.txt" 2>&1
say "driver end"
touch "$OUT/ENDED"
