#!/usr/bin/env bash
# The six sets of campaign.sh, the same seeds, with every switch on, two processes at a time.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bin="$here/build/release/gprs_fuzz"
first=4400000000; count=300000
run() { # run <index> <flags>
  local i="$1"; shift
  # shellcheck disable=SC2086
  GPRS_FUZZ_SHOW=2 GPRS_NUM=1023 "$bin" $((first + i * 1000000)) $count "$@" > "$here/out/camp2/set${i}_bits1023.txt" 2>&1
}
run 1 & run 2 --singletons & wait
run 3 --columns & run 4 --probing --singletons & wait
run 5 --columns --switches & run 6 --probing --switches & wait
echo done
