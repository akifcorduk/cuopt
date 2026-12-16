#!/bin/bash
# The rule measurements of run q49: the lower-bound move off / only for positive bounds on the
# models it touches, and the fold off on the models it is applied on.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here" || exit 1
bash arms.sh q49 300 list_away.txt x_shiftnever
bash arms.sh q49 300 list_neg.txt x_shiftpos
bash arms.sh q49 300 list_fold.txt x_nofold
echo finished > results/q49/done_ab
