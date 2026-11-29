#!/usr/bin/env bash
# The catalogue (83 models) and the critics' models (46) of gpu_presolve/tools/numeric through the
# repository's exact judge: the tip engine (build/tip) and the triage's candidates on the tip
# (build/tip_hand, hand.diff applied to 033fca305), compared result by result with the tip.
V="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve
O=$V/out/catalogue
mkdir -p $O
cd $R
J="python3 -B tools/numeric/judge.py"
$J catalogue $V/build/tip/gprs_numeric $O/tip > /dev/null
$J catalogue $V/build/tip/gprs_numeric $O/tip.critics --critics > /dev/null
echo "tip build against the stored table results/numeric/s0/catalogue/tip.tsv: $($J compare $R/results/numeric/s0/catalogue/tip.tsv $O/tip.tsv | wc -l) lines of difference; critics: $($J compare $R/results/numeric/s0/catalogue/critics_tip.tsv $O/tip.critics.tsv | wc -l)"
echo "results: catalogue $(($(wc -l < $O/tip.tsv))) lines, critics $(($(wc -l < $O/tip.critics.tsv))) lines (with the header)"
verdicts() { cut -f"$2" "$1" | sort | uniq -c | tr '\n' ' '; }
head -1 $O/tip.tsv
for c in "none:X=1" "A:GPRS_SUB=1" "A2:GPRS_SUB=2" "B:GPRS_SUB=3" "C:GPRS_EXTRACT=1" "C2:GPRS_EXTRACT=2"; do
  n=${c%%:*}; e=${c#*:}
  env $e $J catalogue $V/build/tip_hand/gprs_numeric $O/hand.$n > /dev/null
  env $e $J catalogue $V/build/tip_hand/gprs_numeric $O/hand.$n.critics --critics > /dev/null
  $J compare $O/tip.tsv $O/hand.$n.tsv > $O/compare.$n.txt
  $J compare $O/tip.critics.tsv $O/hand.$n.critics.tsv > $O/compare.$n.critics.txt
  echo "== candidate $n ($e): catalogue compare output $(wc -l < $O/compare.$n.txt) lines, critics $(wc -l < $O/compare.$n.critics.txt) lines"
  head -40 $O/compare.$n.txt | cut -c1-260
  head -20 $O/compare.$n.critics.txt | cut -c1-260
done
