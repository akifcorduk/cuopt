#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Hybrid step 9 (the implied side of a ranged row) on one node, inside the dev container. The
# base is the build that step 8 was timed with (m2_hy11), the new build is m2_hy13. Steps:
#   equal   one pass with the hash on all 284 dumps, CPU tool and full hybrid: the base, the
#           new build with --no-implied-sides (must equal the base), the new build, and of it
#           the CPU tool with --start-filters (must equal the CPU tool without) and the hybrid
#           a second time (determinism)
#   sizes   step9_sizes.py: per instance the reduced sizes of every side next to the HiGHS
#           Stage 1 reference (results/hybrid/combined/highs; the 35 of dev have none)
#   check   gprs_check_device without a solver on the 284 dumps, the rule on (its default)
#   time    three alternating passes, five sides, no hash, one process at a time
#   tables  step9_table.py on the timed passes
#   solver  (not in the default steps) the solver checks on the instances whose result the
#           rule changes: SOLVER_DEV of the dev set, SOLVER_BENCH of the 240
# Usage: node_runs.sh <node tag> [<step> ...]   (a step that ended is skipped at a restart;
# the passes continue behind the runs that exist)
set -u -o pipefail
TAG=${1:?usage: node_runs.sh <node tag> [<step> ...]}
shift
STEPS=${*:-equal sizes check time tables}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step9
BASE=$DEPS/build/m2_hy11
NEW=$DEPS/build/m2_hy13
SRC=$DEPS/src/m2_hy13
FULL=--state-build,device,--start-filters,--device-rounds
OFF=--no-implied-sides
SETS="nine=$DEPS/csr_dumps dev=$DEPS/csr_dumps_dev bench=$DEPS/csr_dumps_bench"
STATS=(--stats-dir "$DEPS/results/stage1/dumps_dev_stats"
  --stats-dir gpu_presolve/results/stage1/refs/stage1c
  --stats-dir gpu_presolve/results/stage1/refs/stage1c_large
  --stats-dir "$DEPS/results/bench240/stats")
SOLUTIONS=(--solutions-dir "$DEPS/solutions" --solutions-dir "$DEPS/solutions_external"
  --solutions-dir "$DEPS/solutions_bench")
NO_SOLVER=(--lp-time-limit 0 --mip-time-limit 0)
CHECK_JOBS=${CHECK_JOBS:-6}
SOLVER_DEV=${SOLVER_DEV:-supportcase12,rd-rplusc-21,istanbul-no-cutoff,ns1830653,unitcal_7,wachplan}
SOLVER_BENCH=${SOLVER_BENCH:-icir97_tension,lectsched-5-obj,csched007,csched008,dws008-01,roll3000,neos-4387871-tavua,rocI-4-11,rocII-5-11,traininstance6,physiciansched3-3,irish-electricity,cryptanalysiskb128n5obj14,cryptanalysiskb128n5obj16}

say() { echo "$(date -u +%FT%TZ) $*"; }
run() { python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" "$@"; }
step() {
  local name=$1 code
  shift
  if [ -f "$R/$TAG.$name.done" ]; then
    say "$name: done before"
    return 0
  fi
  say "$name: start on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader), scratch $(df -h --output=avail "$DEPS" | tail -1)"
  "$@"
  code=$?
  [ "$code" -eq 0 ] && touch "$R/$TAG.$name.done"
  say "MILESTONE $name: exit $code, load $(cut -d' ' -f1-3 /proc/loadavg)"
}
equal() {
  # shellcheck disable=SC2086
  run --out "$R/equal_$TAG" --passes 1 --jobs 4 \
    --side "cpu_base=$BASE/release/gprs_presolve" \
    --side "cpu_off=$NEW/release/gprs_presolve,$OFF" \
    --side "cpu_on=$NEW/release/gprs_presolve" \
    --side "cpu_on_filters=$NEW/release/gprs_presolve,--start-filters" \
    --side "base=$BASE/device/gprs_presolve_device,$FULL" \
    --side "off=$NEW/device/gprs_presolve_device,$FULL,$OFF" \
    --side "on=$NEW/device/gprs_presolve_device,$FULL" \
    --side "on_again=$NEW/device/gprs_presolve_device,$FULL" \
    $SETS || return 1
  python3 "$R/step9_equal.py" "$R/equal_$TAG" | tee "$R/equal_$TAG.txt"
}
sizes() {
  local highs=$SRC/gpu_presolve/results/hybrid/combined/highs
  python3 "$R/step9_sizes.py" "$R/equal_$TAG" "$R/sizes_$TAG.csv" "$highs/nine_plain.csv" \
    "$highs/bench_large_plain.csv" "$highs/bench_small_plain.csv" | tee "$R/sizes_$TAG.txt"
}
# check <result directory> <runner arguments>...: the check tool with the device phase. The
# lines of the runner go to <result directory>.txt as well.
check() {
  local out=$1
  shift
  mkdir -p "$(dirname "$out")"
  (cd "$SRC" && GPRS_STATE_BUILD=device GPRS_START_FILTERS=1 GPRS_DEVICE_ROUNDS=1 \
    python3 gpu_presolve/check/run_check.py --tool "$NEW/device/gprs_check_device" \
    "${STATS[@]}" "${SOLUTIONS[@]}" --skip-done --out "$out" "$@") | tee "$out.txt" | tail -4
}
checks() {
  local code=0
  check "$R/check_$TAG/large" --dumps "$DEPS/csr_dumps" --set large "${NO_SOLVER[@]}" \
    --cost-variants 1 --push-points 1 --require-points --jobs 3 || code=1
  check "$R/check_$TAG/dev" --dumps "$DEPS/csr_dumps_dev" --set dev "${NO_SOLVER[@]}" \
    --jobs "$CHECK_JOBS" || code=1
  check "$R/check_$TAG/all" --dumps "$DEPS/csr_dumps_bench" \
    --testbed gpu_presolve/testbed/benchmark240.json --set all "${NO_SOLVER[@]}" \
    --cost-variants 1 --push-points 4 --jobs "$CHECK_JOBS" || code=1
  return $code
}
solver() {
  local code=0
  check "$R/check_$TAG/solver_dev" --dumps "$DEPS/csr_dumps_dev" --set dev \
    --only "$SOLVER_DEV" --lp-time-limit 120 --mip-time-limit 300 --jobs 3 --threads 4 || code=1
  check "$R/check_$TAG/solver_bench" --dumps "$DEPS/csr_dumps_bench" \
    --testbed gpu_presolve/testbed/benchmark240.json --set all --only "$SOLVER_BENCH" \
    --lp-time-limit 120 --mip-time-limit 120 --jobs 4 --threads 4 || code=1
  return $code
}
timed() {
  # shellcheck disable=SC2086
  run --out "$R/time_$TAG" --passes 3 --jobs 1 \
    --side "a0=$NEW/release/gprs_presolve,$OFF,--no-hash" \
    --side "a=$NEW/release/gprs_presolve,--no-hash" \
    --side "p=$BASE/device/gprs_presolve_device,$FULL,--no-hash" \
    --side "r0=$NEW/device/gprs_presolve_device,$FULL,$OFF,--no-hash" \
    --side "r=$NEW/device/gprs_presolve_device,$FULL,--no-hash" \
    $SETS
}
tables() {
  python3 "$R/step9_table.py" "$R/time_$TAG" | tee "$R/tables_$TAG.txt"
}

mkdir -p "$R"
say "node_runs: $STEPS; new build from $(git -C "$SRC" rev-parse HEAD); $(lscpu | grep "Model name" | sed "s/  */ /g"), $(nproc) CPUs, $(nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader)"
for name in $STEPS; do
  case "$name" in
    equal) step equal equal ;;
    sizes) step sizes sizes ;;
    check) step check checks ;;
    time) step time timed ;;
    tables) step tables tables ;;
    solver) step solver solver ;;
    *) say "unknown step $name" ;;
  esac
done
say "ALL_STEPS_ENDED"
