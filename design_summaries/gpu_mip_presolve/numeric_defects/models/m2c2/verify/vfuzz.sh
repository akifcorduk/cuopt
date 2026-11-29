#!/usr/bin/env bash
# gprs_fuzz of the candidates' build (build/hand, hand.diff on afffe2113), 15 profiles x 200,000 seeds from
# 9810000000000 (not the triage's seeds), flag sets "plain" and "--singletons"; two processes at a time.
first=9810000000000; count=200000
mkdir -p out/fuzz
run() {  # tag, flags..., env
  tag="$1"; flagset="$2"; envv="$3"
  flags=""; [ "$flagset" = singletons ] && flags="--singletons"
  env $envv ./build/hand/gprs_fuzz $first $count $flags > out/fuzz/$tag.$flagset.txt 2>&1
  echo "$tag $flagset exit $?" >> out/fuzz/exits.txt
}
: > out/fuzz/exits.txt
for flagset in plain singletons; do
  run engine $flagset X=1 & run A $flagset GPRS_SUB=1 & wait
  run A2 $flagset GPRS_SUB=2 & run B $flagset GPRS_SUB=3 & wait
  run C $flagset GPRS_EXTRACT=1 & run C2 $flagset GPRS_EXTRACT=2 & wait
done
echo finished >> out/fuzz/exits.txt
