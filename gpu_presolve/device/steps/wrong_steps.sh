#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The test of the comparison of step_bench (Stage 1 GPU plan, milestone M0): builds the host
# loop of the device steps once right and once per wrong variant (GPRS_STEPS_WRONG in
# steps_core.hpp) and runs each on the given step files. The right build must report no
# difference on any file; every wrong build must report a difference on at least one file.
# No CUDA is needed: the wrong step is the same source that the device compiles.
#
#   wrong_steps.sh <libgprs_host.a> <work dir> <file.step>...
#
# Prints one line per build: the number of files with a difference and the arrays that differ
# most often. Exit code 0 when the right build is equal everywhere and every wrong build is
# seen.

set -u -o pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lib=$1
work=$2
shift 2
mkdir -p "$work"
flags=(-std=c++17 -O2 -ffp-contract=off "-I$here/../../include" -DGPRS_STEPS_NO_DEVICE)
if [[ "$(uname -m)" == "x86_64" ]]; then
  flags+=(-mfma)
fi
failed=0
for wrong in 0 1 2 3 4 5; do
  c++ "${flags[@]}" "-DGPRS_STEPS_WRONG=$wrong" "$here/step_bench.cpp" "$lib" \
    -o "$work/step_bench_wrong_$wrong" || exit 2
  different=0
  : > "$work/wrong_$wrong.log"
  for step in "$@"; do
    "$work/step_bench_wrong_$wrong" "$step" --emulate --reps 1 --host-reps 1 --small-lines 0 \
      >> "$work/wrong_$wrong.log" 2>&1 || different=$((different + 1))
  done
  arrays=$(grep DIFF "$work/wrong_$wrong.log" | sed -E 's/^ +DIFF +//; s/ +[0-9]+ of [0-9]+$//' |
    sort | uniq -c | sort -rn | head -4 | sed -E 's/^ +//' | tr '\n' ';')
  echo "variant $wrong: $different of $# files with a difference; $arrays"
  if [[ "$wrong" == 0 && "$different" != 0 ]]; then failed=1; fi
  if [[ "$wrong" != 0 && "$different" == 0 ]]; then failed=1; fi
done
exit "$failed"
