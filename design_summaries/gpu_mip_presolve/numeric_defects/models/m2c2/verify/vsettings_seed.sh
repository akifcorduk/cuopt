#!/usr/bin/env bash
# Own settings matrix on the seed (vdrv; not the triage's options_matrix.sh).
D=${1:-./build/v/vdrv}
S="seed 7100182910335 parallel_scale --singletons"
run() { printf "%-58s " "$1"; shift; "$D" "$@" | cut -c1-118; }
run "seed options (variant + draw)" $S --draw 7100182910335
run "variant alone (no drawn switch)" $S
run "defaults" $S --defaults
run "defaults + pin growth_ratio_continuous" $S --defaults --pin growth_ratio_continuous
for f in parallel_rows dual_fixing simple_probing singleton_cols dual_cols parallel_cols; do run "seed options, $f off" $S --draw 7100182910335 --off $f; done
for f in row_rules propagation tightening doubleton; do run "seed options, $f back on" $S --draw 7100182910335 --on $f; done
run "seed options, zero_cost_singleton back on" $S --draw 7100182910335 --sub-on zero_cost_singleton
run "seed options, primal_only 1" $S --draw 7100182910335 --primal-only 1
run "seed options, row_rules+propagation on (tight off)" $S --draw 7100182910335 --on row_rules --on propagation
run "seed options, propagation+tightening on (rows off)" $S --draw 7100182910335 --on propagation --on tightening
run "seed options, propagation+doubleton on" $S --draw 7100182910335 --on propagation --on doubleton
for n in 1 2 3 20; do run "seed options, max_rounds $n" $S --draw 7100182910335 --max-rounds $n; done
run "seed options, max_passes 1" $S --draw 7100182910335 --max-passes 1
run "seed options, bucket_limit 1" $S --draw 7100182910335 --bucket-limit 1
for f in row_rules propagation tightening doubleton; do run "defaults, $f off" $S --defaults --off $f; done
run "defaults, row_rules+tightening off" $S --defaults --off row_rules --off tightening
run "defaults, row_rules+tightening+propagation off" $S --defaults --off row_rules --off tightening --off propagation
run "defaults, only parallel_rows" $S --defaults --only parallel_rows
run "defaults, only parallel_rows,dual_fixing" $S --defaults --only parallel_rows,dual_fixing
for n in 1 2 3; do run "defaults, max_rounds $n" $S --defaults --max-rounds $n; done
run "defaults, budget0 row_rules" $S --defaults --budget0 row_rules
run "defaults, budget0 row_rules,tightening" $S --defaults --budget0 row_rules --budget0 tightening
run "defaults, budget0 row_rules,tightening,propagation" $S --defaults --budget0 row_rules --budget0 tightening --budget0 propagation
run "defaults, budget0 tightening" $S --defaults --budget0 tightening
run "seed, no --singletons" seed 7100182910335 parallel_scale --draw 7100182910335
run "seed, --singletons --columns" $S --columns --draw 7100182910335
run "seed, --singletons --probing" $S --probing --draw 7100182910335
