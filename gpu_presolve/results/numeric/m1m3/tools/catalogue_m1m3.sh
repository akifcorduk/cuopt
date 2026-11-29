#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# catalogue_m1m3.sh <tree (gpu_presolve dir)> <gprs_numeric of the merged engine> <work dir>
# The catalogue (83 models, 873 results) and the models of the critics (46 models, 462
# results) under the exact judge (tools/numeric/judge.py catalogue) for the merged engine in
# four positions: as it is (m1m3), with its four new switches in today's position (today),
# with implied_band alone in today's position (m1_alone: the engine of M1) and with the three
# switches of M1 in today's position (m3_alone: the engine of M3). Writes
# results/numeric/m1m3/catalogue: the tables of the merged engine, every result that changes
# against S0 (judge.py compare), and summary.txt with the comparisons against the stored
# tables of S0, of M1 and of M3 and the four verdicts side by side (catalogue_four.py).
set -uo pipefail
tree="$1"; driver="$2"; work="$3"
here="$tree/results/numeric/m1m3"
out="$here/catalogue"
s0="$tree/results/numeric/s0/catalogue"
m1="$tree/results/numeric/m1/catalogue"
m3="$tree/results/numeric/m3/catalogue"
judge="$tree/tools/numeric/judge.py"
mkdir -p "$work" "$out"
before_m1="--singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term"
before_m3="--implied-band tolerance-share"
run() { # <name> <flags> [--critics]
  local name="$1" flags="$2"
  shift 2
  if [[ -n "$flags" ]]; then
    python3 "$judge" catalogue "$driver" "$work/$name" --flags "$flags" "$@" > "$work/$name.out" 2>&1
  else
    python3 "$judge" catalogue "$driver" "$work/$name" "$@" > "$work/$name.out" 2>&1
  fi
  echo "$name [$flags]: $(tail -1 "$work/$name.out")"
}
against() { # <title> <stored table> <table>
  echo "-- $1"
  python3 "$judge" compare "$2" "$3" | tail -1
}
{
  echo "The exact judge (tools/numeric/judge.py catalogue) on the merged engine of M1 and M3,"
  echo "release build. In brackets the flags of a run."
  echo
  echo "== the catalogue: 83 models, 873 results"
  run m1m3 ""
  run today "$before_m1 $before_m3"
  run m1_alone "$before_m3"
  run m3_alone "$before_m1"
  echo
  echo "== the models of the critics: 46 models, 462 results"
  run critics_m1m3 "" --critics
  run critics_today "$before_m1 $before_m3" --critics
  run critics_m1_alone "$before_m3" --critics
  run critics_m3_alone "$before_m1" --critics
  echo
  echo "== against the stored tables (results that differ in a compared field)"
  against "catalogue, today's position against S0 (s0/catalogue/tip.tsv)" "$s0/tip.tsv" "$work/today.tsv"
  against "catalogue, M1 alone against the table of M1 (m1/catalogue/m1.tsv)" "$m1/m1.tsv" "$work/m1_alone.tsv"
  against "catalogue, M3 alone against the table of M3 (m3/catalogue/tip.tsv)" "$m3/tip.tsv" "$work/m3_alone.tsv"
  against "critics, today's position against S0 (s0/catalogue/critics_tip.tsv)" "$s0/critics_tip.tsv" "$work/critics_today.tsv"
  against "critics, M1 alone against the table of M1 (m1/catalogue/critics_m1.tsv)" "$m1/critics_m1.tsv" "$work/critics_m1_alone.tsv"
  against "critics, M3 alone against the table of M3 (m3/catalogue/critics_tip.tsv)" "$m3/critics_tip.tsv" "$work/critics_m3_alone.tsv"
  against "catalogue, the merged engine against S0: every line in diff_s0_m1m3.txt" "$s0/tip.tsv" "$work/m1m3.tsv"
  against "critics, the merged engine against S0: every line in critics_diff_s0_m1m3.txt" "$s0/critics_tip.tsv" "$work/critics_m1m3.tsv"
  echo
  echo "== the catalogue: the base, M1 alone, M3 alone and the merged engine side by side"
  python3 "$here/tools/catalogue_four.py" "$s0/tip.tsv" "$m1/m1.tsv" "$m3/tip.tsv" "$work/m1m3.tsv"
  echo
  echo "== the models of the critics, the same"
  python3 "$here/tools/catalogue_four.py" "$s0/critics_tip.tsv" "$m1/critics_m1.tsv" \
    "$m3/critics_tip.tsv" "$work/critics_m1m3.tsv"
} > "$out/summary.txt"
python3 "$judge" compare "$s0/tip.tsv" "$work/m1m3.tsv" > "$out/diff_s0_m1m3.txt"
python3 "$judge" compare "$s0/critics_tip.tsv" "$work/critics_m1m3.tsv" > "$out/critics_diff_s0_m1m3.txt"
for name in m1m3 critics_m1m3; do
  cp "$work/$name.txt" "$work/$name.tsv" "$out/"
done
cat "$out/summary.txt"
