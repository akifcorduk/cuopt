#!/usr/bin/env bash
# options_matrix.sh <driver>: which setting of the failing run is needed (seed 7000268437029,
# profile parallel_scale, --probing --columns, variant 9, drawn switch singleton_cols_early).
# One line per run: the edits, then the driver's --quiet line.
D="$1"; S=7000268437029
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
G="--seed $S parallel_scale --probing --columns"
M="--model $here/models/base.txt --row-scale 0 262144 --row-scale 2 1000003 --row-scale 3 3"
run() { printf '%-78s | ' "$*"; "$D" run "$@" --quiet; }
echo "== the failing run and its parts"
run $G --draw $S
run $G
run $G --defaults
run $G --defaults --draw $S
echo "== the model file with the same options (must equal the seed lines)"
run $M --variant $S --draw $S
run $M --defaults
echo "== defaults plus ONE setting of the failing run"
run $G --defaults --max-rounds 1
run $G --defaults --max-cascade-passes 2
run $G --defaults --bucket-limit 1
run $G --defaults --pivot-growth-limit 1
run $G --defaults --saved-row-factor 0
run $G --defaults --early 1
echo "== the failing run with ONE setting back at its default"
run $G --draw $S --max-rounds 20
run $G --draw $S --max-rounds 2
run $G --draw $S --max-cascade-passes 100
run $G --draw $S --max-cascade-passes 1
run $G --draw $S --bucket-limit 4
run $G --draw $S --pivot-growth-limit 1000
run $G --draw $S --saved-row-factor 4
run $G --draw $S --early 0
echo "== the failing run with ONE family off"
for f in row_rules propagation tightening doubleton parallel_rows dual_fixing simple_probing singleton_cols dual_cols parallel_cols; do
  run $G --draw $S --off $f
done
echo "== defaults, max_rounds 1, ONE family off"
for f in row_rules propagation tightening doubleton parallel_rows dual_fixing simple_probing singleton_cols dual_cols parallel_cols; do
  run $G --defaults --max-rounds 1 --off $f
done
echo "== defaults (20 rounds) with ONE family off"
for f in row_rules propagation tightening doubleton parallel_rows dual_fixing simple_probing singleton_cols dual_cols parallel_cols; do
  run $G --defaults --off $f
done
echo "== primal-only"
run $G --draw $S --primal-only 1
run $G --defaults --primal-only 1
run $G --defaults --max-rounds 1 --primal-only 1
