#!/usr/bin/env bash
# Random models of the 897 generator through the engine with the switches off and on, the same
# seeds, two processes at a time (one per position).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bin="$here/build/release/gprs_fuzz"
first=4400000000; count=300000
i=0
for flags in "" "--singletons" "--columns" "--probing --singletons" "--columns --switches" "--probing --switches"; do
  i=$((i + 1))
  # shellcheck disable=SC2086
  GPRS_NUM=0 "$bin" $((first + i * 1000000)) $count $flags > "$here/out/camp/set${i}_bits0.txt" 2>&1 &
  # shellcheck disable=SC2086
  GPRS_NUM=1023 "$bin" $((first + i * 1000000)) $count $flags > "$here/out/camp/set${i}_bits1023.txt" 2>&1 &
  wait
  echo "set $i [$flags] done"
done
