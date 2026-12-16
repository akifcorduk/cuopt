#!/bin/bash
# usage: check.sh <tag> <lp time limit> <list of model paths>   : end-to-end LP path check (presolve_lp, solve, undo_lp)
# One line per model: reduced size, presolve call time, bounds taken from rows, and the verdicts
# (path_ok: the LP path as the solver calls it; lp_equal, postsolve_ok, dual_ok: the core alone).
tag=$1; tl=$2; list=$3
export PRESOLVE_CORE_LP_PATH=1 PRESOLVE_CORE_HOST=0 PRESOLVE_CORE_CHECK_DUAL=1 PRESOLVE_CORE_RELAX=1
PRESOLVE_CORE_CHECK_LP=$tl PRESOLVE_CORE_MODEL_LIST=$list ${PSC_TEST:-/tmp/lpp/build/tests/internal/PRESOLVE_CORE_TEST} --gtest_filter=presolve_core.model_sweep > /tmp/lpp/check_$tag.log 2>&1
pick() { awk -v keys="$1" 'BEGIN{n=split(keys,k,",")} {m="";for(i=1;i<=NF;i++){for(j=1;j<=n;j++){if(index($i,k[j]"=")==1)m=m" "$i}};print m}'; }
grep -E "^PSC_LPPATH " /tmp/lpp/check_$tag.log | pick "model,red_rows,red_cols,red_nnz,t_call,obj,dual_identity,dual_gap,tightened,sweeps,rounds,after_sweep,obj_apart,path_ok" | cut -c1-330
grep -E "^PSC_SWEEP " /tmp/lpp/check_$tag.log | pick "model,lp_equal,postsolve_ok,dual_ok" | sed "s/^/   core/" | cut -c1-160
grep -iE "what\(\)|exception|terminate|Segmentation|Aborted|PSC_SWEEP_ERROR" /tmp/lpp/check_$tag.log | head -5
grep -E "^\[  (PASSED|FAILED)" /tmp/lpp/check_$tag.log | head -3
echo "path_ok: $(grep -c "path_ok=yes" /tmp/lpp/check_$tag.log) yes, $(grep -c "path_ok=NO" /tmp/lpp/check_$tag.log) NO, $(grep -c "path_ok=unsolved" /tmp/lpp/check_$tag.log) unsolved; dual_ok: $(grep -c "dual_ok=yes" /tmp/lpp/check_$tag.log) yes, $(grep -c "dual_ok=NO" /tmp/lpp/check_$tag.log) NO; postsolve_ok: $(grep -c "postsolve_ok=yes" /tmp/lpp/check_$tag.log) yes, $(grep -c "postsolve_ok=NO" /tmp/lpp/check_$tag.log) NO; lp_equal: $(grep -c "lp_equal=yes" /tmp/lpp/check_$tag.log) yes, $(grep -c "lp_equal=NO" /tmp/lpp/check_$tag.log) NO, $(grep -c "lp_equal=solver" /tmp/lpp/check_$tag.log) solver, $(grep -c "lp_equal=carried" /tmp/lpp/check_$tag.log) carried"
grep -E "^PSC_CARRY " /tmp/lpp/check_$tag.log | cut -c1-200
echo "objective of the path against no presolve: $(grep "^PSC_LPPATH " /tmp/lpp/check_$tag.log | grep -o "obj_apart=[^ ]*" | awk -F= '{ if ($2 < 0) u++; else if ($2 <= 1e-3) y++; else n++ } END { printf "%d within 1e-3, %d further apart, %d without a pair", y, n, u }')"
grep "^PSC_LPPATH " /tmp/lpp/check_$tag.log | awk '{m="";a=-1;for(i=1;i<=NF;i++){if(index($i,"model=")==1)m=$i; if(index($i,"obj_apart=")==1){split($i,b,"=");a=b[2]}}; if (a > 1e-3) print "   apart: " m " " a}'

