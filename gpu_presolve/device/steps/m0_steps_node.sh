#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Stage 1 GPU plan, milestone M0, task "device-steps", on the GPU node: builds this source tree
# (host library with the batch prototype and the step dump, device step bench), writes step
# files of the host batch engine and runs the device steps on them.
#
#   m0_steps_node.sh build            host library (release), device project, under the lock
#   m0_steps_node.sh dump <set>       step files of an instance set (no GPU, no lock)
#   m0_steps_node.sh bench <set>      device steps on the step files of a set (lock per file)
#   m0_steps_node.sh all <set>        dump and bench, instance by instance; step files of the
#                                     sets large and nine are removed after their bench
#   m0_steps_node.sh go <set>         dump, then build and bench with the first chunk of the
#                                     bench under the lock of the build
# Sets: special (the model of the special cases, step_special.cpp), named (the ten instances
# that AM-33 names), mid (five instances between 5e4 and 1e5 nonzeros), large (the 30 of the
# 240 from 1e6 nonzeros), nine (three of the nine), env (the instance names in the environment
# variable INSTANCES), or one instance name.
#
# Source tree: $DEPS/src/m0_device-steps (a detached worktree). Builds: $DEPS/build/
# m0_device-steps/<release|device>. Results: $DEPS/results/gpu_s1_m0/device-steps. Step files
# are large (40 bytes per nonzero and more) and go to the local disk of the container,
# $STEPS (default /tmp/gpu_s1_m0_device-steps): the scratch has no room for them. They are
# written again when the node changes.
# Restartable: every part leaves a .done file and is skipped when it exists.
# Environment: MODE (GPRS_BATCH of the dumps, default 31), REPS (timed repetitions, default
# 30), BENCH_ARGS (more arguments of step_bench), CHUNK_SECONDS (a locked command of the bench
# starts no new step file after this many seconds, default 200), BUILD_JOBS (default: half the
# CPUs, at most 14).

set -u -o pipefail

LABEL=device-steps
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_$LABEL
G=$SRC/gpu_presolve
BUILD=$DEPS/build/m0_$LABEL
# PASS=<n> (from 2) repeats the bench of a set into the directory pass<n> of the results: the
# steps of a pass are timed host, device, host, device, ... file by file, and the passes show
# how far the smallest time of a step moves on a shared machine.
OUT=$DEPS/results/gpu_s1_m0/$LABEL${PASS:+/pass$PASS}
STEPS=${STEPS:-/tmp/gpu_s1_m0_$LABEL}
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  "$LABEL")
MODE=${MODE:-31}
REPS=${REPS:-30}
CHUNK_SECONDS=${CHUNK_SECONDS:-220}
HANDOVER_REPS=${HANDOVER_REPS:-5}
MOCK_REPS=${MOCK_REPS:-200}
BENCH_ARGS=${BENCH_ARGS:-}
half=$(($(nproc) / 2))
BUILD_JOBS=${BUILD_JOBS:-$((half < 14 ? half : 14))}

NAMED="unitcal_7 momentum1 neos-827175 atlanta-ip irish-electricity snp-02-004-104 \
neos-3555904-turama neos-5093327-huahum neos-2987310-joes neos-1122047"
MID="air05 neos-1171737 istanbul-no-cutoff net12 radiationm18-12-05"
LARGE="physiciansched3-3 neos-848589 ex10 gfd-schedulen180f7d50m30k18 bab6 s250r10 \
neos-5049753-cuanza highschool1-aigio k1mushroom splice1k1 savsched1 s100 ns1760995 co-100 bab2 \
neos-3402294-bobin neos-5104907-jarama ns1644855 supportcase22 supportcase12 roi5alpha10n8 \
supportcase7 neos-4647030-tutaki neos-5114902-kasavu supportcase19 neos-5052403-cygnet \
neos-2075418-temuka neos-3402454-bohle square41 square47"
NINE="neos-4332810-sesia hawaiiv10-130 dlr2"

mkdir -p "$OUT" "$BUILD" "$STEPS"
say() { echo "$(date -u +%FT%TZ) $*"; }

# A command under the node lock. The helper looks for the lock every 30 s, and works that take
# it again within that time never let it see the lock free (this driver waited 13 minutes
# behind two of them). So the driver watches the lock directory itself and calls the helper
# when it is gone; the helper still takes the lock, by its own rule. A stale lock is left to
# the helper. After its own command the driver stays away for LOCK_PAUSE seconds (default 45),
# longer than the helper's 30 s, so that every work that waits gets the lock first.
LOCK_DIR=$DEPS/results/stage1c/engine_runs/lock
LOCK_PAUSE=${LOCK_PAUSE:-45}
locked() {
  local age
  while [ -d "$LOCK_DIR" ]; do
    age=$(($(date +%s) - $(stat -c %Y "$LOCK_DIR/heartbeat" 2> /dev/null || echo 0)))
    [ "$age" -ge 300 ] && break
    sleep 2
  done
  "${LOCK[@]}" "$@"
}
node() { echo "$(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"; }

instances_of() {
  case $1 in
    named) echo "$NAMED" ;;
    mid) echo "$MID" ;;
    large) echo "$LARGE" ;;
    nine) echo "$NINE" ;;
    env) echo "${INSTANCES:-}" ;;
    *) echo "$1" ;;
  esac
}

dump_of() {
  local name=$1 dir
  for dir in csr_dumps_bench csr_dumps_dev csr_dumps; do
    if [ -f "$DEPS/$dir/$name.csr" ]; then
      echo "$DEPS/$dir/$name.csr"
      return 0
    fi
  done
  return 1
}

build_all() {
  local commit
  commit=$(git -C "$SRC" rev-parse HEAD)
  say "build: $commit on $(node), $BUILD_JOBS jobs"
  cmake -S "$G" -B "$BUILD/release" -G Ninja > "$BUILD/release.configure.log" 2>&1 &&
    cmake --build "$BUILD/release" -j "$BUILD_JOBS" > "$BUILD/release.build.log" 2>&1 || {
    say "build: host FAILED, see $BUILD/release.build.log"
    return 1
  }
  say "build: host library built"
  if [ -f "$G/device/steps/step_bench.cpp" ]; then
    cmake -S "$G/device" -B "$BUILD/device" -G Ninja \
      -DGPRS_HOST_LIBRARY="$BUILD/release/libgprs_host.a" > "$BUILD/device.configure.log" 2>&1 &&
      cmake --build "$BUILD/device" -j "$BUILD_JOBS" --target step_bench step_special \
        > "$BUILD/device.build.log" 2>&1 || {
      say "build: device FAILED, see $BUILD/device.build.log"
      return 1
    }
    say "build: device bench built"
  fi
  echo "$commit" > "$BUILD/built.commit"
}

# The steps of one instance that get a file: step_select.py for the small sets; for the sets
# large and nine the first step of each family and one late step (the largest list after the
# first call, or the last step of the first call with at least 100 rows).
select_steps() {
  local index=$1 kind=$2
  if [ "$kind" = small ]; then
    python3 "$G/tools/step_select.py" "$index"
  else
    python3 "$G/device/steps/late_step_select.py" "$index"
  fi
}

dump_one() {
  local name=$1 kind=$2 dump select
  if [ -f "$STEPS/$name.done" ]; then
    say "dump $name: done before"
    return 0
  fi
  if [ "$name" = special ]; then
    # The model of the special cases (step_special.cpp): every step gets a file.
    [ -x "$BUILD/device/step_special" ] || return 1
    rm -f "$STEPS/$name".*.step "$STEPS/$name.steps.csv"
    "$BUILD/device/step_special" "$STEPS" "$MODE" special > "$OUT/special.model.txt" || return 1
    cp "$STEPS/$name.steps.csv" "$OUT/$name.steps.csv"
    touch "$STEPS/$name.done"
    say "dump $name: $(ls "$STEPS/$name".*.step 2> /dev/null | wc -l) files"
    return 0
  fi
  dump=$(dump_of "$name") || {
    say "dump $name: no dump file"
    return 1
  }
  rm -f "$STEPS/$name".*.step "$STEPS/$name.steps.csv"
  say "dump $name: index, $(node)"
  GPRS_BATCH=$MODE GPRS_STEP_DUMP=$STEPS GPRS_STEP_SELECT=none \
    "$BUILD/release/gprs_presolve" "$dump" > /dev/null || {
    say "dump $name: the index run FAILED"
    return 1
  }
  select=$(select_steps "$STEPS/$name.steps.csv" "$kind")
  say "dump $name: steps $select"
  GPRS_BATCH=$MODE GPRS_STEP_DUMP=$STEPS GPRS_STEP_SELECT=$select \
    "$BUILD/release/gprs_presolve" "$dump" > /dev/null || {
    say "dump $name: the dump run FAILED"
    return 1
  }
  cp "$STEPS/$name.steps.csv" "$OUT/$name.steps.csv"
  echo "$select" > "$OUT/$name.select.txt"
  touch "$STEPS/$name.done"
  say "dump $name: $(ls "$STEPS/$name".*.step 2> /dev/null | wc -l) files," \
    "$(du -shc "$STEPS/$name".*.step 2> /dev/null | tail -1 | cut -f1)"
}

# The step files of one instance that have no result yet.
pending_of() {
  local name=$1 step
  for step in "$STEPS/$name".*.step; do
    [ -f "$step" ] || continue
    [ -f "$OUT/$(basename "$step" .step).done" ] || echo "$step"
  done
}

# Under the lock: step files of the given instances until the budget of seconds is used. One
# locked command stays short, and the lock is asked for once per chunk, not once per file.
bench_chunk() {
  local begin=$SECONDS name step base code once
  for name in "$@"; do
    for step in $(pending_of "$name"); do
      base=$(basename "$step" .step)
      say "bench $base: start, $(node)"
      # The hand-over of the state and the fixed-cost mocks once per instance.
      once=""
      if [ ! -f "$OUT/$name.once" ]; then
        once="--handover $HANDOVER_REPS --mocks $MOCK_REPS"
        touch "$OUT/$name.once"
      fi
      # shellcheck disable=SC2086
      "$BUILD/device/step_bench" "$step" --reps "$REPS" --json "$OUT/$base.json" $once \
        $BENCH_ARGS > "$OUT/$base.log" 2>&1
      code=$?
      say "bench $base: end, exit $code, $(tail -1 "$OUT/$base.log")"
      echo "$code" > "$OUT/$base.exit"
      # Today's engine summed a row again inside this step, which the device step does not do:
      # the same step once more on the state with every activity summed from scratch.
      if grep -q '"refresh": [1-9]' "$OUT/$base.json" 2> /dev/null; then
        # shellcheck disable=SC2086
        "$BUILD/device/step_bench" "$step" --fresh --reps "$REPS" --json "$OUT/$base.fresh.json" \
          $BENCH_ARGS > "$OUT/$base.fresh.log" 2>&1
        say "bench $base, fresh activities: exit $?, $(tail -1 "$OUT/$base.fresh.log")"
      fi
      touch "$OUT/$base.done"
      if ((SECONDS - begin > CHUNK_SECONDS)); then return 0; fi
    done
  done
}

bench_one() {
  local name=$1
  while [ -n "$(pending_of "$name")" ]; do
    locked bash "$0" bench_chunk "$name"
    sleep "$LOCK_PAUSE"
  done
}

kind_of() {
  case $1 in
    large | nine) echo big ;;
    *) echo small ;;
  esac
}

command=${1:-}
set_name=${2:-named}
case $command in
  build)
    locked bash "$0" build_locked
    ;;
  build_locked)
    build_all
    ;;
  bench_chunk)
    shift
    bench_chunk "$@"
    ;;
  go)
    # Build and the first chunk of the bench under one lock, then the rest of the set.
    names=$(instances_of "$set_name")
    for name in $names; do
      dump_one "$name" "$(kind_of "$set_name")"
    done
    # shellcheck disable=SC2086
    locked bash "$0" go_locked $names
    sleep "$LOCK_PAUSE"
    bash "$0" bench "$set_name"
    ;;
  go_locked)
    shift
    build_all && bench_chunk "$@"
    ;;
  dump)
    for name in $(instances_of "$set_name"); do
      dump_one "$name" "$(kind_of "$set_name")"
    done
    say "dump $set_name: end"
    ;;
  bench)
    # Chunks over the whole set: a chunk goes on with the next instance.
    names=$(instances_of "$set_name")
    while true; do
      left=""
      for name in $names; do
        [ -n "$(pending_of "$name")" ] && left="$left $name"
      done
      [ -n "$left" ] || break
      # shellcheck disable=SC2086
      locked bash "$0" bench_chunk $left
      sleep "$LOCK_PAUSE"
    done
    say "bench $set_name: end"
    ;;
  all)
    for name in $(instances_of "$set_name"); do
      if [ -f "$OUT/$name.all.done" ]; then
        say "all $name: done before"
        continue
      fi
      dump_one "$name" "$(kind_of "$set_name")" || continue
      bench_one "$name"
      touch "$OUT/$name.all.done"
      if [ "$(kind_of "$set_name")" = big ] && [ "${KEEP_STEPS:-0}" != 1 ]; then
        rm -f "$STEPS/$name".*.step "$STEPS/$name.done"
      fi
    done
    say "all $set_name: end"
    ;;
  *)
    echo "usage: m0_steps_node.sh build | dump <set> | bench <set> | all <set>" >&2
    exit 2
    ;;
esac
