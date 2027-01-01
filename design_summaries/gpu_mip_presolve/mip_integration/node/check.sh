#!/bin/bash
# usage: check.sh [assert|release] [model list]     (inside the container)
# 1. the unit tests of the presolve core;
# 2. the MIP path on every model of the list with the rules that keep every feasible point:
#    each known point must stay feasible in the reduced problem and come back;
# 3. the MIP path with the rules of the default solve path (reductions and times only).
# Logs in /tmp/gmp/check_<kind>_{unit,keep,dual}.log.
kind=${1:-assert}
list=${2:-/tmp/gmp/models240.txt}
bin=$(find /tmp/gmp/$kind -name PRESOLVE_CORE_TEST -type f | head -1)
[ -x "$bin" ] || { echo "no PRESOLVE_CORE_TEST in /tmp/gmp/$kind"; exit 1; }
points=/home/scratch.acoerduek_sw/gpu_presolve_deps/solutions_bench
"$bin" --gtest_filter='presolve_core.*-presolve_core.model_sweep:presolve_core.mip_path_sweep' \
  > /tmp/gmp/check_${kind}_unit.log 2>&1
echo "unit rc=$? $(grep -c '^\[       OK' /tmp/gmp/check_${kind}_unit.log) ok, $(grep -c '^\[  FAILED' /tmp/gmp/check_${kind}_unit.log) failed lines"
PRESOLVE_CORE_MODEL_LIST=$list PRESOLVE_CORE_MIP_PATH=1 PRESOLVE_CORE_SOLUTION_DIR=$points \
  "$bin" --rmm_mode=pool --gtest_filter='presolve_core.mip_path_sweep' \
  > /tmp/gmp/check_${kind}_keep.log 2>&1
echo "keep rc=$? models $(grep -c '^PSC_MIP ' /tmp/gmp/check_${kind}_keep.log) errors $(grep -c '^PSC_MIP_ERROR' /tmp/gmp/check_${kind}_keep.log)"
PRESOLVE_CORE_MODEL_LIST=$list PRESOLVE_CORE_MIP_PATH=1 PRESOLVE_CORE_MIP_DUAL=1 \
  "$bin" --rmm_mode=pool --gtest_filter='presolve_core.mip_path_sweep' \
  > /tmp/gmp/check_${kind}_dual.log 2>&1
echo "dual rc=$? models $(grep -c '^PSC_MIP ' /tmp/gmp/check_${kind}_dual.log) errors $(grep -c '^PSC_MIP_ERROR' /tmp/gmp/check_${kind}_dual.log)"
