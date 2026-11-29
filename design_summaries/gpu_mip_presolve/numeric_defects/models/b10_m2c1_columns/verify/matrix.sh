#!/bin/bash
# matrix.sh <vdriver> <model arguments...> : the verifier's option matrix; prints STATUS and ORACLE lines.
D=$1; shift
G=("$@")
S=7000268437029
run() { echo "## $*"; "$D" "${G[@]}" "$@" --quiet | grep -E "^(STATUS|ORACLE)"; }
FAMILIES="row_rules propagation tightening doubleton parallel_rows dual_fixing simple_probing singleton_cols dual_cols parallel_cols"
echo "#### defaults and one setting on the defaults"
run
run --set max_rounds=1
run --set max_rounds=2
run --set max_cascade_passes=2
run --set parallel_bucket_limit=1
run --set pivot_growth_limit=1
run --set saved_row_factor=0
run --set early=1
run --set primal_only=1
echo "#### failing options (variant + draw), one setting back"
run --variant $S --draw $S
run --variant $S
run --variant $S --draw $S --set max_rounds=2
run --variant $S --draw $S --set max_rounds=20
run --variant $S --draw $S --set max_cascade_passes=100
run --variant $S --draw $S --set max_cascade_passes=1
run --variant $S --draw $S --set parallel_bucket_limit=4
run --variant $S --draw $S --set pivot_growth_limit=1000
run --variant $S --draw $S --set saved_row_factor=4
run --variant $S --draw $S --set early=0
run --variant $S --draw $S --set primal_only=1
run --variant $S --draw $S --set rebuild=0
run --variant $S --draw $S --set rebuild=2
echo "#### families off under the failing options"
for f in $FAMILIES; do run --variant $S --draw $S --off $f; done
echo "#### families off under defaults + max_rounds 1"
for f in $FAMILIES; do run --set max_rounds=1 --off $f; done
echo "#### families off under defaults"
for f in $FAMILIES; do run --off $f; done
