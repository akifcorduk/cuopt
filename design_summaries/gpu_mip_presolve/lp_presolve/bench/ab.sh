#!/bin/bash
# usage: ab.sh <tag> <method> <time-limit> <list with "name path" lines>
# For each model: one run with PSLP (--presolve 2), then one with the GPU presolve
# (--presolve 3), in the mode of benchmark_lp_mittelmann.sh (eager module loading).
# Full logs stay on the node's local disk (/tmp/lpp/results/<tag>); the lines the table needs
# go to scratch_bench/results/<tag>/{pslp,gpu}/<name>.log next to this script, so they
# survive the node. A model whose two short logs have a wall line is skipped at a restart.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tag=$1
method=$2
tl=$3
list=$4
cli=${CUOPT_CLI:-/tmp/lpp/build/cuopt_cli}
out=$here/results/$tag
full=/tmp/lpp/results/$tag
mkdir -p "$out/pslp" "$out/gpu" "$full/pslp" "$full/gpu"
rm -f "$out/done"
export CUDA_MODULE_LOADING=EAGER
keep="presolv|postsolv|^Status|Solved with|fold|parallel rows|forcing|Objective|[Ii]terations|[Tt]ime|rror|xception|what\(\)|nfeasible|nbounded|[Cc]onstraints|terminate|Abort|Segmentation|CUDA|memory"
while read -r name path; do
  for arm in pslp gpu; do
    log=$out/$arm/$name.log
    if grep -q "^wall " "$log" 2> /dev/null; then continue; fi
    pre=2
    [ "$arm" = gpu ] && pre=3
    s=$(date +%s.%N)
    "$cli" --relaxation --presolve $pre --method "$method" --time-limit "$tl" "$path" > "$full/$arm/$name.log" 2>&1
    rc=$?
    e=$(date +%s.%N)
    grep -E "$keep" "$full/$arm/$name.log" | grep -v -E "^ *[0-9]+ +[-+0-9.e]+ +[-+0-9.e]+ " | cut -c1-300 | tail -n 400 > "$log.tmp"
    echo "exit $rc" >> "$log.tmp"
    awk -v s="$s" -v e="$e" 'BEGIN{printf "wall %.3f\n", e-s}' >> "$log.tmp"
    mv "$log.tmp" "$log"
  done
  echo "$(date +%T) $name load $(cut -d" " -f1 /proc/loadavg)" >> "$out/progress"
done < "$list"
echo finished > "$out/done"
