#!/usr/bin/env bash
# default_trace.sh: what the DEFAULT options do with the residue of the subtraction: the trace
# build on min_3col and variants of its singleton column, for a residue of either sign
# (row factors 524288 / 999999: side -1.21e-9; 600000 / 4166666: side +1.32e-9; 2097152 / 4166666: -2.56e-9).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="$here/build/trace/tri_driver"
for m in d3_int_m1_0 d3_int_0_1 d3_int_m3_3_cost d3_int_wide; do
  for f in "524288 999999" "600000 4166666" "2097152 4166666"; do
    set -- $f
    echo "=== $m (x2: $(sed -n 6p "$here/models/$m.txt")), row factors $1 and $2, default options"
    GPRS_TRACE=1 "$D" run --model "$here/models/$m.txt" --row-scale 0 $1 --row-scale 1 $2 --defaults --quiet 2> "$here/out/default_trace.tmp" | cut -c1-70
    grep -E "CALL (parallel_rows|row_rules|tightening|propagation)|shift_row_sides r0|set_col_(lower|upper) x2|fix_col x2|delete_row r0|scale_row|set_row_(lower|upper) r0" "$here/out/default_trace.tmp" | sed -n '/shift_row_sides r0/,$p' | head -8
  done
done
rm -f "$here/out/default_trace.tmp"
