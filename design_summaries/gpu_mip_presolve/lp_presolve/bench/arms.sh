#!/bin/bash
# usage: arms.sh <tag> <time-limit> <list with "name path" lines> <arm>...
# Runs every model once per arm, the arms one after the other per model, in the mode of
# benchmark_lp_mittelmann.sh (default method, eager module loading). Arms:
#   pslp     --presolve 2
#   gpu      --presolve 3 as built
#   s<N>     --presolve 3 with N bound sweeps (needs the experiment block in solve.cu)
#   x_<sw>   --presolve 3 with CUOPT_LPP_EXP=<sw> (needs the experiment block in solve.cu)
# Full logs stay on the node's local disk (/tmp/lpp/results/<tag>); the lines a table needs go
# to scratch_bench/results/<tag>/<arm>/<name>.log. A finished model/arm is skipped at a restart.
# arms.sh table <tag> <list> <arm>...   prints the table from those short logs.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ "$1" = table ]; then
  tag=$2; list=$3; shift 3
  out=$here/results/$tag
  printf "%-22s" model
  for a in "$@"; do printf " | %8s %8s %-7s" "${a}_s" iters by; done
  printf "\n"
  tmp=$(mktemp)
  for n in $(cut -d" " -f1 "$list"); do
    line=$(printf "%-22s" "$n"); row=""; ok=1
    for a in "$@"; do
      l=$out/$a/$n.log
      [ -f "$l" ] || { ok=0; break; }
      t=$(grep -E "^Status:" "$l" | tail -1 | sed -E "s/.*Time: ([0-9.]+)s.*/\1/")
      it=$(grep -E "^Status:" "$l" | tail -1 | sed -E "s/.*Iterations: ([0-9]+).*/\1/")
      st=$(grep -E "^Status:" "$l" | tail -1 | sed -E "s/Status: ([A-Za-z ]+[a-z]) +Objective.*/\1/")
      w=$(grep -hoE "Solved with [a-zA-Z ]+" "$l" | head -1 | sed -E "s/Solved with //; s/dual simplex/simplex/")
      [ -z "$w" ] && w=pdlp
      [ "$st" != "Optimal" ] && w="$w!"
      line="$line$(printf " | %8s %8s %-7s" "${t:--}" "${it:--}" "$w")"
      row="$row ${t:-0}"
    done
    [ $ok = 1 ] || continue
    echo "$line"
    echo "$row" >> "$tmp"
  done
  awk -v names="$*" 'BEGIN{k=split(names,nm," ")} { c=1; for(i=1;i<=k;i++) if ($i<=0) c=0; if(!c) next; n++; for(i=1;i<=k;i++){ lg[i]+=log($i); ls[i]+=log($i+10); sm[i]+=$i; if (i>1) { if ($i<$1*0.95) w[i]++; else if ($1<$i*0.95) l[i]++ } } }
    END { if (!n) exit; for(i=1;i<=k;i++){ printf "%-6s %d models | sum %.2f s | geomean %.3f s | shifted geomean (10 s) %.3f s", nm[i], n, sm[i], exp(lg[i]/n), exp(ls[i]/n)-10; if (i>1) printf " | vs %s: %.2fx geomean, %.2fx shifted, faster >5%% on %d, slower on %d", nm[1], exp(lg[1]/n)/exp(lg[i]/n), (exp(ls[1]/n)-10)/(exp(ls[i]/n)-10), w[i], l[i]; printf "\n" } }' "$tmp"
  rm -f "$tmp"
  exit 0
fi
tag=$1; tl=$2; list=$3; shift 3
cli=${CUOPT_CLI:-/tmp/lpp/build/cuopt_cli}
out=$here/results/$tag
full=/tmp/lpp/results/$tag
rm -f "$out/done"
export CUDA_MODULE_LOADING=EAGER
keep="presolv|postsolv|^Status|Solved with|fold|parallel rows|forcing|tightened|Objective|[Ii]terations|[Tt]ime|rror|xception|what\(\)|nfeasible|nbounded|[Cc]onstraints|terminate|Abort|Segmentation|CUDA|memory"
while read -r name path; do
  for arm in "$@"; do
    mkdir -p "$out/$arm" "$full/$arm"
    log=$out/$arm/$name.log
    if grep -q "^wall " "$log" 2> /dev/null; then continue; fi
    pre=3
    unset CUOPT_GPU_PRESOLVE_SWEEPS CUOPT_LPP_EXP
    case "$arm" in
      pslp) pre=2 ;;
      s[0-9]*) export CUOPT_GPU_PRESOLVE_SWEEPS=${arm#s} ;;
      x_*) export CUOPT_LPP_EXP=${arm#x_} ;;
    esac
    s=$(date +%s.%N)
    "$cli" --relaxation --presolve $pre --time-limit "$tl" "$path" > "$full/$arm/$name.log" 2>&1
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
