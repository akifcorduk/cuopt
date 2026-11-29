#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The runs of hybrid step 1 on the node (inside the dev container), one process at a time, in
# this order; each step is skipped when its marker exists.
#   main      three passes of the host tool and the device tool, in turn, on the nine, the 35
#             and the 240 dumps (tools/hybrid_step1_run.py)
#   pages     two passes on the nine with huge pages on both sides and, on the device side, host
#             arrays that are not filled before the download (supplementary)
#   highs240  the Stage 1 reference (HiGHS, build diag2, variant stage1c) on the instances of
#             the 240 from 1e6 nonzeros, three passes
#   ctest     the tests of the device project without those that need the GPU alone
#   highs9    the same reference on the nine, one pass
# Usage: node_runs.sh <build tag> [<step> ...]   (default: every step)

set -u -o pipefail

TAG=${1:?usage: node_runs.sh <build tag> [<step> ...]}
shift
STEPS=${*:-main pages highs240 ctest highs9}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step1
B=$DEPS/build/m2_hy1
SRC=$DEPS/src/m2_hy1/gpu_presolve
DIAG2=$DEPS/build/baseline_diag2/baseline_tool
NEW=simple_probing,dual_fixing_substitution,implied_equations,implied_integer_conversion
STAGE1_OFF=probing,enumeration,clique_substitutions,clique_merging,implied_integers,aggregator,sparsify,fourier_motzkin,strengthen_inequalities,dominated_columns,parallel_columns,$NEW
COLUMN_RULES_OFF=9175456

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

run_tools() {
  python3 "$R/hybrid_step1_run.py" --host-tool "$B/release/gprs_presolve" \
    --device-tool "$B/device/gprs_presolve_device" "$@"
}

reference() {
  python3 "$SRC/baseline/run_baseline.py" --tool "$DIAG2" --jobs 1 --skip-done \
    --env "HIGHS_DIAG_OFF=$STAGE1_OFF" --presolve-rule-off "$COLUMN_RULES_OFF" "$@"
}

highs240() {
  local names pass
  names=$(python3 -c "
import json, sys
t = json.load(open(sys.argv[1]))
print(','.join(e['name'] for e in t['main'] + t['status'] if e.get('nnz', 0) >= 1000000))
" "$SRC/testbed/benchmark240.json")
  for pass in 1 2 3; do
    reference --testbed "$SRC/testbed/benchmark240.json" --set all --variant stage1c \
      --time-limit 900 --only "$names" --out "$R/highs_$TAG/bench_large_$pass" || return 1
  done
}

for name in $STEPS; do
  case "$name" in
    main)
      step main run_tools --out "$R/time_$TAG" --passes 3 --jobs 1 \
        "nine=$DEPS/csr_dumps" "dev=$DEPS/csr_dumps_dev" "bench=$DEPS/csr_dumps_bench"
      ;;
    pages)
      step pages run_tools --out "$R/pages_$TAG" --passes 2 --jobs 1 --host-arg=--huge-pages \
        --device-arg=--huge-pages --device-arg=--host-arrays --device-arg=untouched \
        "nine=$DEPS/csr_dumps"
      ;;
    highs240) step highs240 highs240 ;;
    ctest)
      step ctest ctest --test-dir "$B/device" --output-on-failure -LE device_alone
      ;;
    highs9)
      step highs9 reference --testbed "$SRC/testbed/testbed.json" --set large \
        --variant stage1c_large --time-limit 3600 --out "$R/highs_$TAG/nine_1"
      ;;
    *) say "unknown step $name" ;;
  esac
done
say "all steps ended"
