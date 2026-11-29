#!/usr/bin/env bash
# Own options matrix. matrix.sh <driver> <case args...> ; the failing seed's options are variant + draw.
drv="$1"; shift
base=("$@")
run() { printf -- '--- %s\n' "$*"; "$drv" "${base[@]}" "$@" --quiet | cut -c1-120,250-330; }
S=7000069906455
run --defaults
run --defaults --off row_rules
run --draw $S
run
run --draw $S --on row_rules
run --defaults --off dual_fixing
run --defaults --off singleton_cols
run --defaults --primal-only 1
run --defaults --draw $S
run --defaults --off row_rules --off dual_fixing --off singleton_cols --primal-only 1
for f in propagation tightening doubleton parallel_rows simple_probing dual_cols parallel_cols; do run --draw $S --off $f; done
for f in dual_fixing singleton_cols; do run --draw $S --on $f; done
run --draw $S --primal-only 0
run --draw $S --primal-only 0 --on dual_fixing --on singleton_cols
