#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The runs of hybrid step 5 on the node (inside the dev container); each step is skipped when
# its marker exists. The device phase has its two new sub-steps (doubleton equations, singleton
# columns) on wherever it is on.
#   sizes   one pass, four instances side by side (results only): the CPU tool with
#           --start-filters and the hybrid with the device phase, for the reduced sizes
#   sizes_forced   the same with both shares of the phase at 0 (the phase kept wherever its
#           first round finds something)
#   det     three passes of the hybrid with the device phase, four side by side (results only):
#           status, sizes and hash of every pass (the timed passes run without the hash)
#   check   gprs_check_device with the device phase behind its presolve calls, without a
#           solver: presolve status, structure check and crush check with the stored solution
#           files, in default and primal-only mode, on the nine, the 35 and the 240 (the
#           recipes of tools/stage1c_engine_runs.sh)
#   check_forced   the same with both shares of the phase at 0
#   solver, solver_forced   the solver checks of the recipe on the 31 of the dev set (LP 120 s,
#           MIP 300 s, four threads), at the default shares and with both shares at 0
#   time    three passes, one process at a time, the sides in turn per dump, every side with
#           --no-hash: a the CPU tool at its defaults, b the CPU tool with --huge-pages, c the
#           hybrid of step 3 (device state build, device start filters), d the hybrid with the
#           device phase of step 4 (the two new sub-steps off), e the hybrid with everything
#   entries_sizes   the continuous bounds of the phase for columns from 8 and from 3 entries
#           (the default is every column): reduced sizes on every set
#   entries the same two and the default on the nine, one process at a time (seconds)
#           (the runs of tag k2 are those of commit ba265d38, where the default was 8: their
#           sides are rounds = 8, rounds_e3 = 3, rounds_e1 = 1, and in entries_sizes rounds = 3)
#   ctest   the tests of the device project without those that need the GPU alone
#   highs9  the Stage 1 reference (HiGHS, build diag2, variant stage1c, as in step 1) on the
#           nine, one pass, one process at a time: the timed passes of this step ran on
#           another node than those of steps 1 to 4, so the reference is run again beside them
#   highs30 the same reference on the instances of the 240 from 1e6 nonzeros: up to three
#           passes, as many as end within 15 minutes
# The sets: nine = $DEPS/csr_dumps, dev = $DEPS/csr_dumps_dev (35), bench = $DEPS/csr_dumps_bench
# (the 240). Usage: node_runs.sh <tag> [<step> ...]   (default: sizes det check check_forced)

set -u -o pipefail

TAG=${1:?usage: node_runs.sh <tag> [<step> ...]}
shift
STEPS=${*:-sizes det check check_forced}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step5
B=$DEPS/build/m2_hy5
SRC=$DEPS/src/m2_hy5
HOST=$B/release/gprs_presolve
DIAG2=$DEPS/build/baseline_diag2/baseline_tool
NEW=simple_probing,dual_fixing_substitution,implied_equations,implied_integer_conversion
STAGE1_OFF=probing,enumeration,clique_substitutions,clique_merging,implied_integers,aggregator,sparsify,fourier_motzkin,strengthen_inequalities,dominated_columns,parallel_columns,$NEW
COLUMN_RULES_OFF=9175456
DEVICE=$B/device/gprs_presolve_device
HYBRID=$DEVICE,--state-build,device,--start-filters
ROUNDS=$HYBRID,--device-rounds
# The phase of step 4: without the two new sub-steps, continuous bounds from 8 entries.
ROUNDS4=$ROUNDS,--no-device-doubleton,--no-device-singleton-cols,--device-continuous-min-entries,8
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
  say "$name: start on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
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

solver() {
  check "$R/check_$TAG/${1:-}solver_dev" --dumps "$DEPS/csr_dumps_dev" --set dev \
    --lp-time-limit 120 --mip-time-limit 300 --jobs 8 --threads 4
}

forced_solver() {
  GPRS_DEVICE_ROUND_SHARE=0 GPRS_DEVICE_KEEP_SHARE=0 solver forced_
}

# The reference of step 1 (its node_runs.sh): presolve seconds of baseline_tool.
reference() {
  python3 "$SRC/gpu_presolve/baseline/run_baseline.py" --tool "$DIAG2" --jobs 1 --skip-done \
    --env "HIGHS_DIAG_OFF=$STAGE1_OFF" --presolve-rule-off "$COLUMN_RULES_OFF" "$@"
}

highs30() {
  local names pass begin=$SECONDS last
  names=$(python3 -c "
import json, sys
t = json.load(open(sys.argv[1]))
print(','.join(e['name'] for e in t['main'] + t['status'] if e.get('nnz', 0) >= 1000000))
" "$SRC/gpu_presolve/testbed/benchmark240.json")
  for pass in 1 2 3; do
    last=$SECONDS
    reference --testbed "$SRC/gpu_presolve/testbed/benchmark240.json" --set all \
      --variant stage1c --time-limit 900 --only "$names" \
      --out "$R/highs_$TAG/bench_large_$pass" || return 1
    say "highs30: pass $pass done in $((SECONDS - last)) s"
    # The next pass only when it ends within 15 minutes from the start.
    [ $((SECONDS - begin + SECONDS - last)) -gt 900 ] && break
  done
  return 0
}

mkdir -p "$R"
for name in $STEPS; do
  case "$name" in
    sizes)
      # shellcheck disable=SC2086
      step sizes run --out "$R/sizes_$TAG" --passes 1 --jobs 4 \
        --side "cpu_filters=$HOST,--start-filters" --side "rounds=$ROUNDS" $SETS
      ;;
    sizes_forced)
      # shellcheck disable=SC2086
      step sizes_forced run --out "$R/sizes0_$TAG" --passes 1 --jobs 4 \
        --side "cpu_filters=$HOST,--start-filters" \
        --side "rounds=$ROUNDS,--device-round-share,0,--device-keep-share,0" $SETS
      ;;
    det)
      # shellcheck disable=SC2086
      step det run --out "$R/det_$TAG" --passes 3 --jobs 4 --side "rounds=$ROUNDS" $SETS
      ;;
    check)
      step check checks
      ;;
    check_forced)
      step check_forced forced_checks
      ;;
    solver)
      step solver solver
      ;;
    solver_forced)
      step solver_forced forced_solver
      ;;
    time)
      # shellcheck disable=SC2086
      step time run --out "$R/time_$TAG" --passes 3 --jobs 1 --side "cpu=$HOST,--no-hash" \
        --side "cpu_huge=$HOST,--huge-pages,--no-hash" --side "hybrid=$HYBRID,--no-hash" \
        --side "rounds4=$ROUNDS4,--no-hash" --side "rounds=$ROUNDS,--no-hash" $SETS
      ;;
    entries_sizes)
      # shellcheck disable=SC2086
      step entries_sizes run --out "$R/entries_sizes_$TAG" --passes 1 --jobs 4 \
        --side "cpu_filters=$HOST,--start-filters" \
        --side "rounds_e8=$ROUNDS,--device-continuous-min-entries,8" \
        --side "rounds_e3=$ROUNDS,--device-continuous-min-entries,3" $SETS
      ;;
    entries)
      step entries run --out "$R/entries_$TAG" --passes 1 --jobs 1 \
        --side "rounds=$ROUNDS,--no-hash" \
        --side "rounds_e3=$ROUNDS,--device-continuous-min-entries,3,--no-hash" \
        --side "rounds_e8=$ROUNDS,--device-continuous-min-entries,8,--no-hash" \
        "nine=$DEPS/csr_dumps"
      ;;
    highs9)
      step highs9 reference --testbed "$SRC/gpu_presolve/testbed/testbed.json" --set large \
        --variant stage1c_large --time-limit 3600 --out "$R/highs_$TAG/nine_1"
      ;;
    highs30) step highs30 highs30 ;;
    ctest)
      step ctest ctest --test-dir "$B/device" --output-on-failure -LE device_alone
      ;;
    *) say "unknown step $name" ;;
  esac
done
say "all steps ended"
