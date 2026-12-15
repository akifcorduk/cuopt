#!/bin/bash
# usage: table.sh <tag> <list>   : per-model solve time (the solver's "Time", presolve and
# postsolve included) for PSLP and the GPU presolve, from scratch_bench/results/<tag>.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tag=$1
list=$2
tl=${3:-0}
out=$here/results/$tag
tmp=$(mktemp)
printf "%-22s %10s %10s %8s  %-9s %-9s %9s %9s  %s\n" model pslp_s gpu_s ratio pslp_by gpu_by pre_pslp pre_gpu objectives
for n in $(cut -d" " -f1 "$list"); do
  pl=$out/pslp/$n.log
  gl=$out/gpu/$n.log
  [ -f "$pl" ] && [ -f "$gl" ] || continue
  pt=$(grep -E "^Status:" "$pl" | tail -1 | sed -E "s/.*Time: ([0-9.]+)s.*/\1/")
  gt=$(grep -E "^Status:" "$gl" | tail -1 | sed -E "s/.*Time: ([0-9.]+)s.*/\1/")
  ps=$(grep -E "^Status:" "$pl" | tail -1 | sed -E "s/Status: ([A-Za-z ]+[a-z]) +Objective.*/\1/")
  gs=$(grep -E "^Status:" "$gl" | tail -1 | sed -E "s/Status: ([A-Za-z ]+[a-z]) +Objective.*/\1/")
  po=$(grep -E "^Status:" "$pl" | tail -1 | sed -E "s/.*Objective: ([^ ]+).*/\1/")
  go=$(grep -E "^Status:" "$gl" | tail -1 | sed -E "s/.*Objective: ([^ ]+).*/\1/")
  pw=$(grep -hoE "Solved with [a-zA-Z ]+" "$pl" | head -1 | sed -E "s/Solved with //; s/dual simplex/simplex/")
  gw=$(grep -hoE "Solved with [a-zA-Z ]+" "$gl" | head -1 | sed -E "s/Solved with //; s/dual simplex/simplex/")
  [ -z "$pw" ] && pw=pdlp
  [ -z "$gw" ] && gw=pdlp
  [ "$ps" != "Optimal" ] && pw="$pw!${ps:-none}"
  [ "$gs" != "Optimal" ] && gw="$gw!${gs:-none}"
  pp=$(grep -hoE "Presolve time: [0-9.]+|PSLP presolve time: [0-9.]+|Presolve.* ([0-9.]+)s" "$pl" | head -1 | grep -oE "[0-9.]+" | tail -1)
  gp=$(grep -hoE "GPU presolve call: [0-9.]+" "$gl" | head -1 | grep -oE "[0-9.]+$")
  r=$(awk -v a="$pt" -v b="$gt" 'BEGIN{ if (a>0 && b>0) printf "%.2f", a/b; else print "-"}')
  printf "%-22s %10s %10s %8s  %-9s %-9s %9s %9s  %s / %s\n" "$n" "${pt:--}" "${gt:--}" "$r" "$pw" "$gw" "${pp:--}" "${gp:--}" "$po" "$go"
  echo "${pt:-0} ${gt:-0} ${ps:-none} ${gs:-none} ${pp:-0} ${gp:-0}" | sed -E "s/Time Limit/TimeLimit/g" >> "$tmp"
done
awk -v tl="$tl" '{ a=$1; b=$2; if ($3!="Optimal" && tl>0) a=tl; if ($4!="Optimal" && tl>0) b=tl;
  if (a>0 && b>0) { n++; lp+=log(a); lg+=log(b); sp+=a; sg+=b; lps+=log(a+10); lgs+=log(b+10); l1p+=log(a+1); l1g+=log(b+1); if (b<a*0.95) w++; else if (a<b*0.95) l++; else t++ }
  pa=$5; pb=$6; if (pa<0.005) pa=0.005; if (pb<0.005) pb=0.005; m++; qp+=log(pa); qg+=log(pb); tp+=$5; tg+=$6; if ($6<$5) pw++ }
  END { if (n) { printf "solve time (presolve and postsolve included), %d models | sum pslp %.2f s, gpu %.2f s | geomean pslp %.3f s, gpu %.3f s (%.2fx) | shifted geomean (1 s) pslp %.3f, gpu %.3f (%.2fx) | shifted geomean (10 s) pslp %.3f, gpu %.3f (%.2fx) | gpu faster by >5%% on %d, slower by >5%% on %d, within 5%% on %d\n", n, sp, sg, exp(lp/n), exp(lg/n), exp(lp/n)/exp(lg/n), exp(l1p/n)-1, exp(l1g/n)-1, (exp(l1p/n)-1)/(exp(l1g/n)-1), exp(lps/n)-10, exp(lgs/n)-10, (exp(lps/n)-10)/(exp(lgs/n)-10), w, l, t;
    printf "presolve time alone, %d models | sum pslp %.2f s, gpu %.2f s | geomean pslp %.4f s, gpu %.4f s (%.2fx; times below 5 ms counted as 5 ms) | gpu faster on %d\n", m, tp, tg, exp(qp/m), exp(qg/m), exp(qp/m)/exp(qg/m), pw } }' "$tmp"
rm -f "$tmp"
