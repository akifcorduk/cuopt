#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Hybrid step 8 (parallel rows on the device) on one node, inside the dev container. The base
# is the build of step 7 (m2_hy7), the new build is m2_hy8. Steps:
#   before  where the parallel rows of the host spent their time before this step: the rule
#           counters of the full hybrid of the base (the stored timed passes of step 7 on
#           2u2g-spr-0417 when they are on the scratch, else one pass of the base here)
#   ctest   the device CTest of the new build on this node
#   equal   one pass with the hash on all 284 dumps: the base, the new build without the
#           sub-step (must equal the base), with it, with it again (determinism), with
#           --transfer staged and with one helper thread
#   check   gprs_check_device without a solver on the 284 dumps, the sub-step on
#   solver  the solver checks on the dev set
#   time    three alternating passes, four sides, no hash, one process at a time
#   tables  step8_table.py on the timed passes
# Usage: node_runs.sh <node tag> [<step> ...]   (a step that ended is skipped at a restart;
# the passes continue behind the runs that exist, so a node that went away in the middle of a
# step is the same node tag again only when it is the same node)
set -u -o pipefail
TAG=${1:?usage: node_runs.sh <node tag> [<step> ...]}
shift
STEPS=${*:-before equal check time tables}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
BASE=$DEPS/build/m2_hy7
NEW=$DEPS/build/m2_hy8
SRC=$DEPS/src/m2_hy8
FULL=--state-build,device,--start-filters,--device-rounds
OLD=$BASE/device/gprs_presolve_device
DEV=$NEW/device/gprs_presolve_device
CPU=$NEW/release/gprs_presolve
SETS="nine=$DEPS/csr_dumps dev=$DEPS/csr_dumps_dev bench=$DEPS/csr_dumps_bench"
STORED=$DEPS/results/hybrid/step7/time_spr0417_2
STATS=(--stats-dir "$DEPS/results/stage1/dumps_dev_stats"
  --stats-dir gpu_presolve/results/stage1/refs/stage1c
  --stats-dir gpu_presolve/results/stage1/refs/stage1c_large
  --stats-dir "$DEPS/results/bench240/stats")
SOLUTIONS=(--solutions-dir "$DEPS/solutions" --solutions-dir "$DEPS/solutions_external"
  --solutions-dir "$DEPS/solutions_bench")
NO_SOLVER=(--lp-time-limit 0 --mip-time-limit 0)

say() { echo "$(date -u +%FT%TZ) $*"; }
run() { python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" "$@"; }
step() {
  local name=$1 code
  shift
  if [ -f "$R/$TAG.$name.done" ]; then say "$name: done before"; return 0; fi
  say "$name: start on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader), scratch $(df -h --output=avail "$DEPS" | tail -1)"
  "$@"
  code=$?
  [ "$code" -eq 0 ] && touch "$R/$TAG.$name.done"
  say "$name: end, exit $code, load $(cut -d' ' -f1-3 /proc/loadavg)"
}
before() {
  if [ -d "$STORED/pass1" ]; then
    python3 "$R/step8_before.py" "$STORED" e2 > "$R/before_stored_spr0417.txt" || return 1
    say "before: from the stored passes of step 7 ($STORED)"
  else
    # shellcheck disable=SC2086
    run --out "$R/before_$TAG" --passes 1 --jobs 1 --side "e2=$OLD,$FULL,--no-hash" $SETS ||
      return 1
    python3 "$R/step8_before.py" "$R/before_$TAG" e2 > "$R/before_$TAG.txt"
  fi
}
device_ctest() {
  ctest --test-dir "$NEW/device" > "$R/ctest_$TAG.log" 2>&1
  local code=$?
  grep -E "tests passed|tests failed|Skipped|Failed" "$R/ctest_$TAG.log" | tail -6
  return $code
}
equal() {
  # shellcheck disable=SC2086
  run --out "$R/equal_$TAG" --passes 1 --jobs 4 \
    --side "base=$OLD,$FULL" \
    --side "off=$DEV,$FULL,--no-device-parallel-rows" \
    --side "on=$DEV,$FULL" \
    --side "on_again=$DEV,$FULL" \
    --side "on_staged=$DEV,$FULL,--transfer,staged" \
    --side "on_1_thread=$DEV,$FULL,--transfer-threads,1" \
    $SETS || return 1
  python3 "$R/step8_equal.py" "$R/equal_$TAG" | tee "$R/equal_$TAG.txt"
}
# check <result directory> <runner arguments>...: the check tool with the device phase, the
# sub-step on (its default). The lines of the runner go to <result directory>.txt as well.
check() {
  local out=$1
  shift
  mkdir -p "$(dirname "$out")"
  (cd "$SRC" && GPRS_STATE_BUILD=device GPRS_START_FILTERS=1 GPRS_DEVICE_ROUNDS=1 \
    python3 gpu_presolve/check/run_check.py --tool "$NEW/device/gprs_check_device" \
    "${STATS[@]}" "${SOLUTIONS[@]}" --skip-done --out "$out" "$@") | tee "$out.txt"
}
checks() {
  local code=0
  check "$R/check_$TAG/large" --dumps "$DEPS/csr_dumps" --set large "${NO_SOLVER[@]}" \
    --cost-variants 1 --push-points 1 --require-points --jobs 3 || code=1
  check "$R/check_$TAG/dev" --dumps "$DEPS/csr_dumps_dev" --set dev "${NO_SOLVER[@]}" \
    --jobs 8 || code=1
  check "$R/check_$TAG/all" --dumps "$DEPS/csr_dumps_bench" \
    --testbed gpu_presolve/testbed/benchmark240.json --set all "${NO_SOLVER[@]}" \
    --cost-variants 1 --push-points 4 --jobs 8 || code=1
  return $code
}
solver() {
  check "$R/check_$TAG/solver_dev" --dumps "$DEPS/csr_dumps_dev" --set dev \
    --lp-time-limit 120 --mip-time-limit 300 --jobs 8 --threads 4
}
timed() {
  # shellcheck disable=SC2086
  run --out "$R/time_$TAG" --passes 3 --jobs 1 \
    --side "a=$CPU,--no-hash" \
    --side "e2=$OLD,$FULL,--no-hash" \
    --side "p0=$DEV,$FULL,--no-device-parallel-rows,--no-hash" \
    --side "p=$DEV,$FULL,--no-hash" \
    $SETS
}
tables() {
  python3 "$R/step8_table.py" "$R/time_$TAG" > "$R/tables_$TAG.txt" || return 1
  python3 "$R/step8_before.py" "$R/time_$TAG" p > "$R/after_$TAG.txt"
}

mkdir -p "$R"
say "node_runs: $STEPS; new build from $(git -C "$SRC" rev-parse HEAD); $(lscpu | grep "Model name" | sed "s/  */ /g"), $(nproc) CPUs, $(nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader)"
for name in $STEPS; do
  case "$name" in
    before) step before before ;;
    ctest) step ctest device_ctest ;;
    equal) step equal equal ;;
    check) step check checks ;;
    solver) step solver solver ;;
    time) step time timed ;;
    tables) step tables tables ;;
    *) say "unknown step $name" ;;
  esac
done
say "ALL_STEPS_ENDED"
