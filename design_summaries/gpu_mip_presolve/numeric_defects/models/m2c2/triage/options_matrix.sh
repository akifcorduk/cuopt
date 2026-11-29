#!/usr/bin/env bash
# options_matrix.sh <driver>: which setting of the failing run is needed (campaign m2c2, seed
# 7100182910335, profile parallel_scale, --singletons, variant 5, drawn switch
# growth_ratio_continuous). One line per run: the edits, then the driver's --quiet line.
D="$1"; S=7100182910335
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
G="--seed $S parallel_scale --singletons"
M="--model $here/models/min_3col.txt --row-scale 0 524288 --row-scale 1 999999"
F="row_rules propagation tightening doubleton parallel_rows dual_fixing simple_probing singleton_cols dual_cols parallel_cols"
run() { printf '%-92s | ' "$*"; "$D" run "$@" --quiet; }
echo "== the failing run and its parts"
run $G --draw $S
run $G
run $G --defaults
run $G --defaults --draw $S
run $G --defaults --pin growth_ratio_continuous
echo "== the model file of the seed with the same options (must equal the seed lines)"
run --model $here/models/base.txt --row-scale 0 524288 --row-scale 3 1000 --row-scale 6 999999 --variant $S --draw $S
run --model $here/models/base.txt --row-scale 0 524288 --row-scale 3 1000 --row-scale 6 999999 --defaults
echo "== the failing run with ONE family back on (variant 5 has row_rules, propagation, tightening, doubleton off)"
for f in row_rules propagation tightening doubleton; do run $G --draw $S --on $f; done
echo "== the failing run with the sub-rule zero_cost_singleton back on"
run $G --draw $S --sub-on zero_cost_singleton
echo "== the failing run with ONE more family off"
for f in parallel_rows dual_fixing simple_probing singleton_cols dual_cols parallel_cols; do run $G --draw $S --off $f; done
echo "== the failing run with one budget or limit changed"
run $G --draw $S --max-rounds 20
run $G --draw $S --max-rounds 1
run $G --draw $S --max-rounds 2
run $G --draw $S --max-cascade-passes 1
run $G --draw $S --bucket-limit 1
run $G --draw $S --pivot-growth-limit 1
run $G --draw $S --saved-row-factor 0
run $G --draw $S --early 1
run $G --draw $S --primal-only 1
echo "== defaults with ONE family off (seed model)"
for f in $F; do run $G --defaults --off $f; done
echo "== defaults with the four families of variant 5 off, then one of them back on"
run $G --defaults --off row_rules --off propagation --off tightening --off doubleton
run $G --defaults --off propagation --off tightening --off doubleton
run $G --defaults --off row_rules --off tightening --off doubleton
run $G --defaults --off row_rules --off propagation --off doubleton
run $G --defaults --off row_rules --off propagation --off tightening
echo "== defaults with TWO families off: row_rules and one more"
for f in propagation tightening doubleton dual_fixing simple_probing singleton_cols dual_cols parallel_cols; do run $G --defaults --off row_rules --off $f; done
echo "== defaults with max_rounds 1, 2 (seed model)"
run $G --defaults --max-rounds 1
run $G --defaults --max-rounds 2
echo "== the minimal model min_3col (2 rows, 3 columns; row factors 524288 and 999999)"
run $M --variant $S --draw $S
run $M --variant $S
run $M --defaults
run $M --defaults --max-rounds 1
run $M --defaults --max-rounds 2
for f in $F; do run $M --defaults --off $f; done
echo "== min_3col, defaults, TWO families off"
for f in propagation tightening doubleton; do run $M --defaults --off row_rules --off $f; done
run $M --defaults --off propagation --off doubleton
run $M --defaults --off propagation --off tightening
run $M --defaults --off doubleton --off tightening
run $M --defaults --off propagation --off tightening --off doubleton
run $M --defaults --off row_rules --off propagation --off doubleton
run $M --defaults --off row_rules --off propagation --off tightening --off doubleton
echo "== min_3col, defaults, only parallel_rows on"
run $M --defaults --off row_rules --off propagation --off tightening --off doubleton --off dual_fixing --off simple_probing --off singleton_cols --off dual_cols --off parallel_cols
