#!/usr/bin/env bash
# The repository's exact judge on the seed, min3 and the default-option failures with each candidate
# (tip + hand.diff, build/tip_hand/gprs_numeric). One line per model and candidate: the verdict of every set.
V="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve
for m in seed v_min3 v_min3_factors_3_7 v_default_min_dyadic v_default_min_decimal v_default_min_lost v_default_obj_A2_13885; do
  echo "== $m"
  for c in "engine:X=1" "A:GPRS_SUB=1" "A2:GPRS_SUB=2" "B:GPRS_SUB=3" "C:GPRS_EXTRACT=1" "C2:GPRS_EXTRACT=2"; do
    n=${c%%:*}; e=${c#*:}
    printf "  %-7s" $n
    env $e python3 -B tools/numeric/judge.py model $V/build/tip_hand/gprs_numeric $V/judge_models/$m.txt | grep "^   [a-z0-9_]* *\(exact\|tol\|WRONG\)" | awk '{printf "%s:%s ", $1, $2}'
    echo
  done
done
