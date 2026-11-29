#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_review.sh <tree (gpu_presolve dir)> <gprs_fuzz before the step> <new gprs_fuzz>
#                    <out dir> <first seed> <seeds per profile> <what> [gprs_fuzz flags]
# The review's oracle campaign of step M1c for one flag set, 3 processes or $PROCS
# (tools/run_campaign.sh, GPRS_FUZZ_LIST=1 so that every failing seed is listed). <what> is
#   old    a flag set that the tool before the step has: that tool, the new one with
#          --subtraction-shift factor (its output must be that of the tool before, byte for
#          byte) and the new one as it is (exact);
#   new    a flag set with --free-singletons, which only the new tool has: the new tool with
#          --subtraction-shift factor and as it is.
# The outputs are compared by campaign_table.py.
set -uo pipefail
tree="$1"
before="$2"
new="$3"
out="$4"
first="$5"
count="$6"
what="$7"
shift 7
mkdir -p "$out"
run() { # <name> <tool> [flags]
  local name="$1" tool="$2"
  shift 2
  GPRS_FUZZ_LIST=1 bash "$tree/tools/run_campaign.sh" "$tool" "$out/$name" "$first" "$count" \
    "${PROCS:-3}" "$@" > "$out/$name.txt" 2>&1
  echo "$name: exit $? | $(grep '^models ' "$out/$name.txt")"
}
if [[ "$what" == old ]]; then
  # BASE_FROM=<out dir of an earlier run of the same seeds and flags>: the outputs of the tool
  # before the step are taken from there (that tool does not change between two runs).
  if [[ -n "${BASE_FROM:-}" && -d "$BASE_FROM/base" ]]; then
    rm -rf "$out/base"
    cp -R "$BASE_FROM/base" "$out/base"
    echo "base: copied from $BASE_FROM"
  else
    run base "$before" "$@"
  fi
fi
run factor "$new" "$@" --subtraction-shift factor
run exact "$new" "$@"
if [[ "$what" == old ]]; then
  same=1
  for part in "$out"/base/part.*.txt; do
    cmp -s "$part" "$out/factor/$(basename "$part")" || same=0
  done
  echo "factor against the tool before, byte for byte: $([[ $same == 1 ]] && echo identical || echo DIFFERENT)"
fi
