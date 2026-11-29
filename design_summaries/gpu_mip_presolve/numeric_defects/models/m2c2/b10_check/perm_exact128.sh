#!/usr/bin/env bash
# perm_exact128.sh: every row order times every column order at the campaign options of each seed on the exact
# prototype with GPRS_EXACT=128 (high-precision alias maps). Two lanes (2 processes).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="$here/build/proto_exact/b10_driver"
one() { name=$1; shift; { echo "=== GPRS_EXACT=128 perm $*"; GPRS_EXACT=128 "$D" perm "$@" --both --show 6; echo "exit $?"; } > "$here/out/perm_both.$name.exact128.txt" 2>&1; }
( one 7100015400985.campaign --seed 7100015400985 parallel_scale --draw 7100015400985
  one 7100127812169.campaign --seed 7100127812169 parallel_scale --singletons --draw 7100127812169
  one 7100541412075.campaign --seed 7100541412075 parallel_scale --columns --draw 7100541412075 ) &
( one 7100548915655.campaign --seed 7100548915655 parallel_scale --columns --draw 7100548915655 ) &
wait
echo done > "$here/out/perm_exact128.done"
