#!/bin/bash
# usage: solve_check.sh <kind> <presolve: 3 GPU, 1 PaPILO, 0 none> <seconds> [list]
# Solves every model of the list (lines "<name> <known optimal objective> ...") with cuopt_cli
# and prints one line per model: the solver's final objective next to the known one.
# Logs in /tmp/gmp/solve_<presolve>/<name>.log.
kind=$1
presolve=$2
limit=$3
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
list=${4:-$here/easy_optimal.txt}
cli=$(find /tmp/gmp/$kind -name cuopt_cli -type f | head -1)
[ -x "$cli" ] || { echo "no cuopt_cli in /tmp/gmp/$kind"; exit 1; }
data=/home/scratch.acoerduek_sw/cuopt_dev/datasets/mip/miplib2017
out=/tmp/gmp/solve_$presolve
mkdir -p $out
while read -r name known rest; do
  [ -n "$name" ] || continue
  "$cli" $data/$name.mps --time-limit $limit --presolve $presolve > $out/$name.log 2>&1
  rc=$?
  best=$(grep -E "^Best objective" $out/$name.log | tail -1 | sed -E 's/Best objective ([^,]+),.*/\1/')
  optimal=$(grep -c "Optimal solution found" $out/$name.log)
  warn=$(grep -c -E "not feasible after post solve|violates the variable bounds|feasibility does not match" $out/$name.log)
  reduced=$(grep -E "^Presolved problem" $out/$name.log | head -1 | sed -E 's/Presolved problem: //')
  echo "SOLVE name=$name presolve=$presolve rc=$rc known=$known best=${best:-none} optimal=$optimal warnings=$warn reduced=\"$reduced\""
done < "$list"
