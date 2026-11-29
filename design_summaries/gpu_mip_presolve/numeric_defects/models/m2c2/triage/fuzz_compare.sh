#!/usr/bin/env bash
# fuzz_compare.sh: gprs_fuzz of build/hand (the campaign tool of afffe2113 on the hand-patched
# engine) on the 15 profiles, 200,000 seeds each from 9700000000000, per generator flag set and
# per candidate (environment variable); 2 processes at a time. One file per run in out/fuzz.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
F="$here/build/hand/gprs_fuzz"
first=9700000000000; count=200000
mkdir -p "$here/out/fuzz/jobs"
n=0
for flags in "plain|" "singletons|--singletons" "singletons_switches|--singletons --switches"; do
  fname="${flags%%|*}"; fargs="${flags#*|}"
  for cand in "engine|GPRS_SUB_COUNT=1" "A_image|GPRS_SUB=1" "A2_factor_pair|GPRS_SUB=2" "B_zero_by_rounding|GPRS_SUB=3" "C_empty_at_extraction|GPRS_EXTRACT=1" "C2_empty_singleton_at_extraction|GPRS_EXTRACT=2"; do
    cname="${cand%%|*}"; cenv="${cand#*|}"
    n=$((n + 1))
    echo "env $cenv GPRS_FUZZ_LIST=1 $F $first $count $fargs > $here/out/fuzz/${fname}.${cname}.txt 2>&1" > "$here/out/fuzz/jobs/job_$(printf %02d $n).sh"
  done
done
ls "$here"/out/fuzz/jobs/job_*.sh | xargs -P 2 -n 1 bash
echo done
