#!/usr/bin/env bash
# run_seeds.sh <gprs_fuzz> < seeds.txt : failures of the oracle per seed
bin="$1"
while read -r cls id prof seed flags; do
  [ "$flags" = "-" ] && flags=""
  # shellcheck disable=SC2086
  all=$("$bin" "$seed" 1 $flags --profile "$prof" 2>&1)
  count=$(echo "$all" | grep -oE "failures [0-9]+" | head -1)
  kind=$(echo "$all" | grep -oE "^(FAIL|STRUCTURE|SECOND|SIDES|ACCEPTED)[^:]*" | head -1)
  echo "$cls $id $prof $seed [$flags]: $count $kind"
done
