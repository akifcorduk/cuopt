#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The runs of hybrid step 4 on the node (inside the dev container); each step is skipped when
# its marker exists.
#   look    one pass on the nine, one process at a time: the hybrid of step 3 and the hybrid
#           with the device phase (a first look at the seconds)
#   sizes   one pass, four instances side by side (results only): the CPU tool with
#           --start-filters and the hybrid with the device phase, for the reduced sizes
#   check   gprs_check_device with the device phase behind its presolve calls, without a
#           solver: presolve status, structure check and crush check with the stored solution
#           files, in default and primal-only mode, on the nine, the 35 and the 240 (the
#           recipes of tools/stage1c_engine_runs.sh)
#   time    three passes, one process at a time, the sides in turn per dump: the CPU tool at its
#           defaults, the CPU tool with --huge-pages, the hybrid of step 3 (device state build,
#           device start filters), the hybrid with the device phase
#   solver  the solver checks of the recipe on the 35 (LP 120 s, MIP 300 s, four threads)
#   ctest   the tests of the device project without those that need the GPU alone
#   check_forced   the checks without a solver once more, with both shares of the phase at 0
#   entries, entries_sizes   the continuous bounds of the phase for columns of other lengths
#           (--device-continuous-min-entries 1 and 3, --device-integer-bounds): seconds on
#           the nine, reduced sizes on every set
# The solver checks of this step ran with GPRS_DEVICE_ROUND_SHARE=0 GPRS_DEVICE_KEEP_SHARE=0
# in the environment (the phase kept wherever it finds something).
# The sets: nine = $DEPS/csr_dumps, dev = $DEPS/csr_dumps_dev (35), bench = $DEPS/csr_dumps_bench
# (the 240). Usage: node_runs.sh <tag> [<step> ...]   (default: sizes check time)

set -u -o pipefail

TAG=${1:?usage: node_runs.sh <tag> [<step> ...]}
shift
STEPS=${*:-sizes check time}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step4
B=$DEPS/build/m2_hy4
SRC=$DEPS/src/m2_hy4
HOST=$B/release/gprs_presolve
DEVICE=$B/device/gprs_presolve_device
HYBRID=$DEVICE,--state-build,device,--start-filters
ROUNDS=$HYBRID,--device-rounds
SETS="nine=$DEPS/csr_dumps dev=$DEPS/csr_dumps_dev bench=$DEPS/csr_dumps_bench"
STATS=(--stats-dir "$DEPS/results/stage1/dumps_dev_stats"
  --stats-dir gpu_presolve/results/stage1/refs/stage1c
  --stats-dir gpu_presolve/results/stage1/refs/stage1c_large
  --stats-dir "$DEPS/results/bench240/stats")
SOLUTIONS=(--solutions-dir "$DEPS/solutions" --solutions-dir "$DEPS/solutions_external"
  --solutions-dir "$DEPS/solutions_bench")
NO_SOLVER=(--lp-time-limit 0 --mip-time-limit 0)

say() { echo "$(date -u +%FT%TZ) $*"; }

step() {
  local name=$1 code
  shift
  if [ -f "$R/$TAG.$name.done" ]; then
    say "$name: done before"
    return 0
  fi
  say "$name: start, load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  "$@"
  code=$?
  [ "$code" -eq 0 ] && touch "$R/$TAG.$name.done"
  say "$name: end, exit $code"
}

run() { python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" "$@"; }

# check <result directory> <runner arguments>...: the check tool with the device phase. The
# lines of the runner (one per instance, then the counts) go to <result directory>.txt as well.
check() {
  local out=$1
  shift
  mkdir -p "$(dirname "$out")"
  (cd "$SRC" && GPRS_STATE_BUILD=device GPRS_START_FILTERS=1 GPRS_DEVICE_ROUNDS=1 \
    python3 gpu_presolve/check/run_check.py --tool "$B/device/gprs_check_device" \
    "${STATS[@]}" "${SOLUTIONS[@]}" --skip-done --out "$out" "$@") | tee "$out.txt"
}

# checks <prefix of the result directories>
checks() {
  local code=0 at=${1:-}
  check "$R/check_$TAG/${at}large" --dumps "$DEPS/csr_dumps" --set large "${NO_SOLVER[@]}" \
    --cost-variants 1 --push-points 1 --require-points --jobs 3 || code=1
  check "$R/check_$TAG/${at}dev" --dumps "$DEPS/csr_dumps_dev" --set dev "${NO_SOLVER[@]}" \
    --jobs 8 || code=1
  check "$R/check_$TAG/${at}all" --dumps "$DEPS/csr_dumps_bench" \
    --testbed gpu_presolve/testbed/benchmark240.json --set all "${NO_SOLVER[@]}" \
    --cost-variants 1 --push-points 4 --jobs 8 || code=1
  return $code
}

forced_checks() {
  GPRS_DEVICE_ROUND_SHARE=0 GPRS_DEVICE_KEEP_SHARE=0 checks forced_
}

mkdir -p "$R"
for name in $STEPS; do
  case "$name" in
    look)
      step look run --out "$R/look_$TAG" --passes 1 --jobs 1 --side "hybrid=$HYBRID" \
        --side "rounds=$ROUNDS" "nine=$DEPS/csr_dumps"
      ;;
    sizes)
      # shellcheck disable=SC2086
      step sizes run --out "$R/sizes_$TAG" --passes 1 --jobs 4 \
        --side "cpu_filters=$HOST,--start-filters" --side "rounds=$ROUNDS" $SETS
      ;;
    check)
      step check checks
      ;;
    check_forced)
      # The same checks with both shares of the phase at 0: the phase is kept whenever its
      # first round finds anything, and its rounds go on while one finds anything.
      step check_forced forced_checks
      ;;
    time)
      # shellcheck disable=SC2086
      step time run --out "$R/time_$TAG" --passes 3 --jobs 1 --side "cpu=$HOST" \
        --side "cpu_huge=$HOST,--huge-pages" --side "hybrid=$HYBRID" --side "rounds=$ROUNDS" $SETS
      ;;
    solver)
      step solver check "$R/check_$TAG/solver_dev" --dumps "$DEPS/csr_dumps_dev" --set dev \
        --lp-time-limit 120 --mip-time-limit 300 --jobs 8 --threads 4
      ;;
    ctest)
      step ctest ctest --test-dir "$B/device" --output-on-failure -LE device_alone
      ;;
    entries)
      # The continuous bounds of the phase for columns of other lengths: the nine, one pass,
      # one process at a time (seconds); the default is 8 entries.
      step entries run --out "$R/entries_$TAG" --passes 1 --jobs 1 --side "hybrid=$HYBRID" \
        --side "rounds=$ROUNDS" --side "rounds_e1=$ROUNDS,--device-continuous-min-entries,1" \
        --side "rounds_e3=$ROUNDS,--device-continuous-min-entries,3" \
        --side "rounds_int=$ROUNDS,--device-integer-bounds" "nine=$DEPS/csr_dumps"
      ;;
    entries_sizes)
      # ... and their reduced sizes on every set (results only, four side by side).
      # shellcheck disable=SC2086
      step entries_sizes run --out "$R/entries_sizes_$TAG" --passes 1 --jobs 4 \
        --side "cpu_filters=$HOST,--start-filters" \
        --side "rounds=$ROUNDS,--device-continuous-min-entries,3" \
        --side "rounds_e1=$ROUNDS,--device-continuous-min-entries,1" $SETS
      ;;
    *) say "unknown step $name" ;;
  esac
done
say "all steps ended"
