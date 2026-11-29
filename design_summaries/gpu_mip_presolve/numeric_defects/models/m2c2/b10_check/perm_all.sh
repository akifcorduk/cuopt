#!/usr/bin/env bash
# perm_all.sh: every order of the rows times every order of the columns of each seed's case, at the default
# options and at the campaign options of the seed (--draw). Two lanes of serial runs (2 processes).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="$here/build/release/b10_driver"
one() { # name seed flags... -- options...
  name=$1; shift
  { echo "=== perm $*"; "$D" perm "$@" --both --show 8; echo "exit $?"; } > "$here/out/perm_both.$name.txt" 2>&1
}
lane1() {
  one 7100015400985.defaults --seed 7100015400985 parallel_scale --defaults
  one 7100015400985.campaign --seed 7100015400985 parallel_scale --draw 7100015400985
  one 7100127812169.defaults --seed 7100127812169 parallel_scale --singletons --defaults
  one 7100127812169.campaign --seed 7100127812169 parallel_scale --singletons --draw 7100127812169
  one 7100541412075.defaults --seed 7100541412075 parallel_scale --columns --defaults
}
lane2() {
  one 7100548915655.defaults --seed 7100548915655 parallel_scale --columns --defaults
  one 7100548915655.campaign --seed 7100548915655 parallel_scale --columns --draw 7100548915655
  one 7100541412075.campaign --seed 7100541412075 parallel_scale --columns --draw 7100541412075
}
lane1 & lane2 & wait
echo done > "$here/out/perm_both.done"
