#!/bin/bash
# usage: try.sh <method> <time-limit> <off-letters or -> <model path>...   : one GPU presolve run per model, short report
method=$1; tl=$2; off=$3; shift 3
export CUDA_MODULE_LOADING=EAGER
[ "$off" != "-" ] && export CUOPT_GPU_PRESOLVE_OFF=$off
for p in "$@"; do
  n=$(basename "$p" .mps)
  o=$(${CUOPT_CLI:-/tmp/lpp/build/cuopt_cli} --relaxation --presolve ${PRE:-3} --method $method --time-limit $tl "$p" 2>&1)
  echo "$n off=$off | $(echo "$o" | grep -E "Presolved problem" | head -1 | sed -E "s/.*problem: //") | call $(echo "$o" | grep -E "GPU presolve call|PSLP presolve time" | sed -E "s/.*(call|time): //" | cut -c1-9) | $(echo "$o" | grep -E "^Status" | sed -E "s/Status: ([A-Za-z ]+[a-z]) +Objective: ([^ ]+) +Iterations: ([0-9]+) +Time: ([0-9.]+)s/\1 \2 it=\3 t=\4/") $(echo "$o" | grep -oE "Solved with [a-z A-Z]+")"
  [ -n "$VERBOSE" ] && echo "$o" | grep -E "GPU fold|GPU parallel|GPU presolve:|GPU presolve removed|GPU postsolve" | cut -c1-230
done
