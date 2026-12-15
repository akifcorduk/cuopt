#!/bin/bash
# usage: check.sh <tag> <lp time limit> <list of model paths>   : end-to-end LP path check (presolve_lp, solve, undo_lp)
tag=$1; tl=$2; list=$3
export PRESOLVE_CORE_LP_PATH=1 PRESOLVE_CORE_HOST=0 PRESOLVE_CORE_CHECK_DUAL=1 PRESOLVE_CORE_RELAX=1
PRESOLVE_CORE_CHECK_LP=$tl PRESOLVE_CORE_MODEL_LIST=$list ${PSC_TEST:-/tmp/lpp/build/tests/internal/PRESOLVE_CORE_TEST} --gtest_filter=presolve_core.model_sweep > /tmp/lpp/check_$tag.log 2>&1
grep -E "PSC_LPPATH " /tmp/lpp/check_$tag.log | sed -E "s/PSC_LPPATH model=([^ ]+) status=([0-9]+) .*red_rows=([0-9]+) red_cols=([0-9]+) red_nnz=([0-9]+) t_call=([0-9.]+) .* (obj=.*)/\1 st=\2 \3x\4x\5 call=\6 \7/" | cut -c1-330
grep -E "PSC_LPPATH_DUALS" /tmp/lpp/check_$tag.log | sed -E "s/PSC_LPPATH_DUALS model=/   duals /" | cut -c1-140
grep -iE "what\(\)|exception|terminate|Segmentation|Aborted" /tmp/lpp/check_$tag.log | head -5
