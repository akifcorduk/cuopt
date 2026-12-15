#!/bin/bash
# The work queued for one node, in order. Summaries go to results/<tag>/ next to this script
# (synced), full logs stay in /tmp/lpp.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here" || exit 1
mkdir -p results/d49 results/d30s1
(bash unpack_addendum.sh addendum12_mps.txt > /tmp/lpp/unpack.out 2>&1 &)
/tmp/lpp/build/tests/internal/PRESOLVE_CORE_TEST --gtest_filter="presolve_core.*" 2>&1 | grep -E "^\[  (PASSED|FAILED)" > results/d49/unit.txt
bash check.sh d49 150 lpfeas49_paths.txt > /tmp/lpp/check_d49.out 2>&1
cp /tmp/lpp/check_d49.out results/d49/check.out
PRESOLVE_CORE_SWEEPS=1 bash check.sh d30s1 150 lpfeas30_paths.txt > /tmp/lpp/check_d30s1.out 2>&1
cp /tmp/lpp/check_d30s1.out results/d30s1/check.out
while ! grep -q "^finished" /tmp/lpp/addendum/unpack.log 2> /dev/null; do sleep 20; done
bash three.sh add2 1000 addendum12_mps.txt > /tmp/lpp/add2.out 2>&1
