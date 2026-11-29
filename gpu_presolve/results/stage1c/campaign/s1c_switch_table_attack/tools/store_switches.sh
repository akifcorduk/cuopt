#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The tables of the step switches of run_attack.sh.
#
#   store_switches.sh <out dir of run_attack.sh>/switches <results dir>
#
# Writes <results dir>/switches/: log.txt, the totals of run_campaign.sh per run
# (<build>_<kind>.txt), switches.failures.txt with every failure line of every process (FAIL,
# LIST, MISSED, MISSED-RELAXED, STRUCTURE-ONLY, SECOND, SIDES, ACCEPTED), and
# switches.totals.txt: one line per run and, over the release and over the assertion runs, one
# line per value.
set -uo pipefail
runs="$1"
out="$2/switches"
mkdir -p "$out"
cp "$runs/log.txt" "$out/log.txt"
cp "$runs"/*_*.txt "$out/"
grep -hE "^(FAIL|LIST|MISSED|MISSED-RELAXED|STRUCTURE-ONLY|SECOND|SIDES|ACCEPTED) " \
  "$runs"/*/part.*.txt > "$out/switches.failures.txt"
{
  for f in "$runs"/*_*.txt; do
    name="$(basename "$f" .txt)"
    echo "$name: $(grep -m1 '^models ' "$f")"
    echo "$name: $(grep -m1 '^structure check' "$f" | cut -d' ' -f1-16)"
    echo "$name: $(grep -m1 '^crush test' "$f" | sed -E 's/.*\| //')"
    echo "$name: $(grep -m1 '^side points' "$f")"
    echo "$name: $(grep -m1 '^accepted points' "$f")"
    echo "$name: $(grep -m1 '^switches:' "$f")"
  done
  for build in release assert; do
    echo "== $build: per value, over the six runs: models with it alone, those of them whose" \
      "result it changed, models with it among several"
    cat "$runs"/"$build"_*.txt | grep "^  [a-z_0-9.]*: alone" |
      awk '{if (!($1 in a)) order[++n] = $1; a[$1] += $3; c[$1] += $5; s[$1] += $8}
           END {for (k = 1; k <= n; ++k) print "  " order[k], "alone", a[order[k]], "changed",
                c[order[k]], "among several", s[order[k]]}'
  done
} > "$out/switches.totals.txt"
wc -l "$out/switches.failures.txt"
grep -c . "$out/switches.totals.txt"
