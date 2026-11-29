#!/usr/bin/env bash
# options_matrix.sh: which settings each m2c2 seed needs. One line per run: the edits, then the driver's
# --quiet line (status, oracle verdict, findings, size of the reduced model). One process at a time.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="$here/build/release/b10_driver"
FAM="row_rules propagation tightening doubleton parallel_rows dual_fixing simple_probing singleton_cols dual_cols parallel_cols"
run() { printf '%-92s | ' "$*"; "$D" run "$@" --quiet; }
common() {  # $1 seed, rest: generator flags
  S=$1; shift; G="--seed $S parallel_scale $*"
  echo "######## seed $S ($*)"
  echo "== the failing run, without the drawn value, at the defaults, defaults + the drawn value"
  run $G --draw $S
  run $G
  run $G --defaults
  run $G --defaults --draw $S
  echo "== the failing run with ONE family switched the other way"
  for f in $FAM; do run $G --draw $S --on $f; done
  for f in $FAM; do run $G --draw $S --off $f; done
  echo "== defaults with ONE family off"
  for f in $FAM; do run $G --defaults --off $f; done
  echo "== defaults, row rules off, ONE more family off"
  for f in $FAM; do [ $f = row_rules ] || run $G --defaults --off row_rules --off $f; done
  echo "== defaults + max_rounds 1 ; + max_rounds 1 and ONE family off ; defaults + max_rounds 2"
  run $G --defaults --max-rounds 1
  for f in $FAM; do run $G --defaults --max-rounds 1 --off $f; done
  run $G --defaults --max-rounds 2
  echo "== the failing run with more / fewer rounds"
  run $G --draw $S --max-rounds 1
  run $G --draw $S --max-rounds 2
  run $G --draw $S --max-rounds 20
}
common 7100015400985
G="--seed 7100015400985 parallel_scale"
echo "== 7100015400985: the other settings of variant 5 back at their defaults, one at a time"
run $G --draw 7100015400985 --sub-on free_singleton_dual
run $G --draw 7100015400985 --sub-on lock_alias
run $G --draw 7100015400985 --merge-integers 1
echo "== 7100015400985: defaults + ONE other setting of the failing run"
run $G --defaults --sub-off free_singleton_dual
run $G --defaults --sub-off lock_alias
run $G --defaults --merge-integers 2
run $G --defaults --pin zero_cost_whole_row
common 7100127812169 --singletons
G="--seed 7100127812169 parallel_scale --singletons"
echo "== 7100127812169: the other settings of variant 9, one at a time back at the default / alone on the defaults"
run $G --draw 7100127812169 --max-cascade-passes 100
run $G --draw 7100127812169 --bucket-limit 4
run $G --defaults --max-cascade-passes 1
run $G --defaults --bucket-limit 1
run $G --defaults --pin order_largest_pivot
run $G --defaults --max-rounds 1 --primal-only 1
common 7100541412075 --columns
G="--seed 7100541412075 parallel_scale --columns"
echo "== 7100541412075: the other settings of variant 5, one at a time back at the default / alone on the defaults"
run $G --draw 7100541412075 --primal-only 0
run $G --draw 7100541412075 --merge-integers 1
run $G --draw 7100541412075 --probing-balance 1
run $G --defaults --primal-only 1
run $G --defaults --merge-integers 2
run $G --defaults --probing-balance 2
run $G --defaults --pin interval_start_upper
common 7100548915655 --columns
G="--seed 7100548915655 parallel_scale --columns"
echo "== 7100548915655: the other settings of variant 5, one at a time back at the default / alone on the defaults"
run $G --draw 7100548915655 --sub-on free_singleton
run $G --draw 7100548915655 --sub-on free_singleton_dual
run $G --draw 7100548915655 --alias-scale-limit 1e6
run $G --draw 7100548915655 --early 0
run $G --defaults --sub-off free_singleton
run $G --defaults --sub-off free_singleton_dual
run $G --defaults --alias-scale-limit 1e8
run $G --defaults --early 1
