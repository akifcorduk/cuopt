#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The old draws (task item 3 of the review): own seeds, the stored failure lines of the node
# campaigns, and the names of --pin.
#
#   old_draws.sh <tools dir of build_tools.sh> <out dir>
#
# Writes <out dir>/old_draws.txt.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
campaign="$(cd "$here/../.." && pwd)"
tools="$1"
out="$2"
mkdir -p "$out"
{
  echo "== draw_check names (--pin of every old name)"
  "$tools/draw_check" names
  echo "exit $?"
  echo
  echo "== draw_check ranges: 14,000,000 own seeds in six ranges (from 0; from 320,000,000,000;"
  echo "   from 2,000,000,000,000, the seeds of the node campaign with --switches; from"
  echo "   1,000,213,000,000, around the seed of the lost optimum; the last 2,000,000 seeds"
  echo "   below 2^64, wrapping to 0; from 987,654,321,987)"
  "$tools/draw_check" ranges 0 2000000 320000000000 3000000 2000000000000 3000000 \
    1000213000000 2000000 18446744073707551615 2000000 987654321987 2000000
  echo "exit $?"
  echo
  echo "== stored failure lines of s1c_m1sw_sw1 (node campaign with --switches, engine 5611b07df)"
  python3 "$here/stored_lines.py" switches "$campaign/s1c_m1sw_sw1" > "$out/stored_m1sw_sw1.txt"
  cat "$out/stored_m1sw_sw1.txt"
  "$tools/draw_check" stored "$out/stored_m1sw_sw1.txt"
  echo "exit $?"
  echo
  echo "== stored failure lines of s1c_m1_big1 (node campaign without --switches: no stored draw;"
  echo "   the draw of the old code against the new one)"
  python3 "$here/stored_lines.py" plain "$campaign/s1c_m1_big1" > "$out/stored_m1_big1.txt"
  cat "$out/stored_m1_big1.txt"
  "$tools/draw_check" stored "$out/stored_m1_big1.txt"
  echo "exit $?"
  echo
  echo "== the two seeds with --switches of results/stage1c/integrate_triage/part5/merge_seeds.txt"
  python3 "$here/stored_lines.py" switches "$campaign/../integrate_triage/part5/merge_seeds.txt" \
    > "$out/stored_merge_seeds.txt"
  cat "$out/stored_merge_seeds.txt"
  "$tools/draw_check" stored "$out/stored_merge_seeds.txt"
  echo "exit $?"
} > "$out/old_draws.txt" 2>&1
grep -c "^DIFFER" "$out/old_draws.txt"
grep "^exit\|^seeds\|^stored lines\|^names of" "$out/old_draws.txt"
