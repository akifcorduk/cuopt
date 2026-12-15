#!/bin/bash
# usage: hpr.sh <tag> <time-limit> <list with "name path" lines> [arm name, default hpr]
# The GPU-Preprocessor arm: its command-line tool reduces the model (its own timer,
# preprocessing_seconds, without reading the file), the reduced LP is exported, turned into an
# MPS file and solved by cuopt_cli without any presolve, in the mode of the other arms.
# GPU-Preprocessor runs with its own settings (no eager module loading).
# The short log ends in a "Status:" line whose Time is preprocessing_seconds plus cuOpt's solve
# time on the reduced LP (no postsolve), and whose objective includes the reduced LP's constant,
# so that arms.sh table can read it next to the other arms.
# Needs an uncompressed MPS file. GPP_ARGS adds options to the preprocessor (e.g. "--folding false").
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tag=$1; tl=$2; list=$3; arm=${4:-hpr}
gp=${GPP_BIN:-/tmp/lpp/hpr/GPU-Preprocessor/build/bin}
cli=${CUOPT_CLI:-/tmp/lpp/build/cuopt_cli}
conv=${RED2MPS:-/tmp/lpp/hpr/red2mps}
out=$here/results/$tag/$arm
full=/tmp/lpp/results/$tag/$arm
work=/tmp/lpp/hpr/red_$tag
mkdir -p "$out" "$full" "$work"
# Eager module loading is the cuOpt benchmark's setting. It is given to cuopt_cli only: inside
# GPU-Preprocessor it would put library start-up into its timer.
unset CUDA_MODULE_LOADING
export LD_LIBRARY_PATH=/opt/conda/envs/cuopt_dev/lib:$LD_LIBRARY_PATH
while read -r name path; do
  log=$out/$name.log
  if grep -q "^wall " "$log" 2> /dev/null; then continue; fi
  s=$(date +%s.%N)
  "$gp/gpu_preprocessor_mps" "$path" $GPP_ARGS > "$full/$name.pre.log" 2>&1
  prc=$?
  {
    echo "gpp exit $prc"
    grep -E "^(status|original_[a-z]+|folding_applied|folded_[a-z]+|reduced_[a-z]+|iterations|iteration_limit_reached|parse_seconds|folding_seconds|presolve_seconds|preprocessing_seconds) " "$full/$name.pre.log" | sed "s/^/gpp /"
    grep -v -E "^[a-z_]+ " "$full/$name.pre.log" | head -5 | cut -c1-200 | sed "s/^/gpp! /"
  } > "$log.tmp"
  pre=$(grep -E "^preprocessing_seconds " "$full/$name.pre.log" | cut -d" " -f2)
  nnz=$(grep -E "^reduced_nnz " "$full/$name.pre.log" | cut -d" " -f2)
  st=$(grep -E "^status " "$full/$name.pre.log" | cut -d" " -f2)
  if [ "$st" = ok ] && [ "${nnz:-0}" -gt 0 ]; then
    rm -rf "$work/$name" "$work/$name.mps"
    "$gp/gpu_preprocessor_export_reduced" "$path" "$work/$name" $GPP_ARGS > "$full/$name.exp.log" 2>&1
    "$conv" "$work/$name" "$work/$name.mps" > "$full/$name.conv.log" 2>&1
    cat "$full/$name.conv.log" | cut -c1-200 >> "$log.tmp"
    CUDA_MODULE_LOADING=EAGER "$cli" --relaxation --presolve 0 --time-limit "$tl" "$work/$name.mps" > "$full/$name.solve.log" 2>&1
    echo "cuopt exit $?" >> "$log.tmp"
    grep -E "^Status|Solved with|rror|xception|nfeasible|nbounded|Solving a problem" "$full/$name.solve.log" | cut -c1-200 | sed "s/^Status/ReducedStatus/" >> "$log.tmp"
    line=$(grep -E "^Status:" "$full/$name.solve.log" | tail -1)
    rst=$(echo "$line" | sed -E "s/Status: ([A-Za-z ]+[a-z]) +Objective.*/\1/")
    rob=$(echo "$line" | sed -E "s/.*Objective: ([^ ]+).*/\1/")
    rit=$(echo "$line" | sed -E "s/.*Iterations: ([0-9]+).*/\1/")
    rtm=$(echo "$line" | sed -E "s/.*Time: ([0-9.]+)s.*/\1/")
    if [ -n "$line" ]; then
      awk -v st="$rst" -v ob="$rob" -v it="$rit" -v t="$rtm" -v p="${pre:-0}" 'BEGIN{printf "Status: %s   Objective: %.8e  Iterations: %s  Time: %.3fs\n", st, ob, it, t + p}' >> "$log.tmp"
    fi
    rm -rf "$work/$name" "$work/$name.mps"
  elif [ "$st" = ok ]; then
    awk -v p="${pre:-0}" 'BEGIN{printf "Solved with presolve\nStatus: Optimal   Objective: nan  Iterations: 0  Time: %.3fs\n", p}' >> "$log.tmp"
  fi
  e=$(date +%s.%N)
  awk -v s="$s" -v e="$e" 'BEGIN{printf "wall %.3f\n", e-s}' >> "$log.tmp"
  mv "$log.tmp" "$log"
  echo "$(date +%T) $name $arm load $(cut -d" " -f1 /proc/loadavg)" >> "$here/results/$tag/progress"
done < "$list"
echo finished > "$here/results/$tag/done_$arm"
