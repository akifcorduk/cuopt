#!/usr/bin/env bash
# run_fuzz.sh <build dir with release/ and assert/> < seeds.txt
# gprs_fuzz on every seed of seeds.txt (class id profile seed flags) in both builds: the failure
# line of the oracle, joined when the point wraps, and the count of failures.
build="$1"
while read -r cls id prof seed flags; do
  [ "$flags" = "-" ] && flags=""
  for b in release assert; do
    # shellcheck disable=SC2086
    all=$("$build/$b/gprs_fuzz" "$seed" 1 $flags --profile "$prof" 2>&1)
    fail=$(echo "$all" | awk '/^(FAIL|STRUCTURE|SECOND|SIDES|ACCEPTED)/ {on = 1} /model_t base/ {on = 0} on {printf "%s ", $0}' | tr -s ' ')
    count=$(echo "$all" | grep -oE "failures [0-9]+" | head -1)
    echo "$cls $id $prof $seed [$flags] $b: $count | $fail"
  done
done
