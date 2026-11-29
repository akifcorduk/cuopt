#!/bin/bash
cd /private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_design/critique-cost
B=../repro/build897/release/gprs_fuzz
LG=../design-ledger/proto/build/release/gprs_fuzz
EX=fuzz_exact/gprs_fuzz
UN=../design-units/build/release/gprs_fuzz
i=0
for flags in "" "--columns"; do
  i=$((i+1))
  $B 7200000 200000 $flags > out/fuzz/s${i}_base.txt 2>&1 &
  GPRS_LEDGER_REDUNDANT=1 $LG 7200000 200000 $flags > out/fuzz/s${i}_ledger.txt 2>&1 &
  wait
  GPRS_EXACT=1279 $EX 7200000 200000 $flags > out/fuzz/s${i}_exact1279.txt 2>&1 &
  GPRS_EXACT=1535 $EX 7200000 200000 $flags > out/fuzz/s${i}_exact1535.txt 2>&1 &
  wait
  GPRS_NUM=2047 $UN 7200000 200000 $flags > out/fuzz/s${i}_units.txt 2>&1 &
  GPRS_EXACT=255 $EX 7200000 200000 $flags > out/fuzz/s${i}_exact255.txt 2>&1 &
  wait
done
echo FUZZ_DONE > out/fuzz/done
