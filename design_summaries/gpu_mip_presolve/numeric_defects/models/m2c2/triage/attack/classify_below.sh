#!/usr/bin/env bash
# classify_below.sh <mode>: every default-option failure of the attack (attack/out/mode<mode>.engine.txt)
# in a model whose row factors are all below 5e8, run again: as it is (sizes of the model), with the
# parallel rows off, with the doubleton equations off, and with the image patch (GPRS_SUB=1).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A="$here/../build/hand/attack"; mode="$1"
for s in $(grep "^FAILSEED .* engine below" "$here/out/mode$mode.engine.txt" | awk '{print $2}'); do
  base=$("$A" $s 1 --mode $mode --show 0 | grep "^FAILSEED" | cut -c1-260)
  par=$(ATTACK_OFF=parallel_rows "$A" $s 1 --mode $mode --show 0 | grep -c "^FAILSEED .* engine")
  dbl=$(ATTACK_OFF=doubleton "$A" $s 1 --mode $mode --show 0 | grep -c "^FAILSEED .* engine")
  img=$(GPRS_SUB=1 "$A" $s 1 --mode $mode --show 0 | grep -c "^FAILSEED .* engine")
  echo "$base | fails with parallel_rows off: $par | with doubleton off: $dbl | with GPRS_SUB=1: $img"
done
