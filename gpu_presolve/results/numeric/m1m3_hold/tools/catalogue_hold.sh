#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# catalogue_hold.sh <tree (gpu_presolve dir)> <gprs_numeric of the tree> <work dir>
# The catalogue (83 models, 873 results) and the models of the critics (46 models, 462
# results) under the exact judge (tools/numeric/judge.py catalogue) for the tree with the
# default of implied_band held, in four positions: as it is (hold), with the three switches of
# M1 in today's position (today: the base), with --implied-band rounding (pin: the merged
# engine of 15ae1c320) and with both (m3_alone: the engine of M3). Writes
# results/numeric/m1m3_hold/catalogue: the tables of the tree as it is, every result that
# changes against S0 and against the table of M1 alone (judge.py compare), every result that
# goes from exact or tol to WRONG against S0, and summary.txt with the comparisons against the
# stored tables of S0, of M1, of M3 and of the merge, line by line and byte for byte (cmp).
set -uo pipefail
tree="$1"; driver="$2"; work="$3"
here="$tree/results/numeric/m1m3_hold"
out="$here/catalogue"
s0="$tree/results/numeric/s0/catalogue"
m1="$tree/results/numeric/m1/catalogue"
m3="$tree/results/numeric/m3/catalogue"
merged="$tree/results/numeric/m1m3/catalogue"
judge="$tree/tools/numeric/judge.py"
mkdir -p "$work" "$out"
before_m1="--singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term"
rounding="--implied-band rounding"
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
  if cmp -s "$2" "$3"; then
    echo "   cmp: the two files are equal byte for byte"
  else
    echo "   cmp: the two files differ"
  fi
}
{
  echo "The exact judge (tools/numeric/judge.py catalogue) on the tree with the default of"
  echo "implied_band held at the tolerance share, release build. In brackets the flags of a run."
  echo
  echo "== the catalogue: 83 models, 873 results"
  run hold ""
  run today "$before_m1"
  run pin "$rounding"
  run m3_alone "$before_m1 $rounding"
  echo
  echo "== the models of the critics: 46 models, 462 results"
  run critics_hold "" --critics
  run critics_today "$before_m1" --critics
  run critics_pin "$rounding" --critics
  run critics_m3_alone "$before_m1 $rounding" --critics
  echo
  echo "== against the stored tables (results that differ in a compared field; the files byte for byte)"
  against "catalogue, the tree as it is against the table of M1 alone (m1/catalogue/m1.tsv)" "$m1/m1.tsv" "$work/hold.tsv"
  against "critics, the tree as it is against the table of M1 alone (m1/catalogue/critics_m1.tsv)" "$m1/critics_m1.tsv" "$work/critics_hold.tsv"
  against "catalogue, today's position against S0 (s0/catalogue/tip.tsv)" "$s0/tip.tsv" "$work/today.tsv"
  against "critics, today's position against S0 (s0/catalogue/critics_tip.tsv)" "$s0/critics_tip.tsv" "$work/critics_today.tsv"
  against "catalogue, --implied-band rounding against the merged engine (m1m3/catalogue/m1m3.tsv)" "$merged/m1m3.tsv" "$work/pin.tsv"
  against "critics, --implied-band rounding against the merged engine (m1m3/catalogue/critics_m1m3.tsv)" "$merged/critics_m1m3.tsv" "$work/critics_pin.tsv"
  against "catalogue, M3 alone against the table of M3 (m3/catalogue/tip.tsv)" "$m3/tip.tsv" "$work/m3_alone.tsv"
  against "critics, M3 alone against the table of M3 (m3/catalogue/critics_tip.tsv)" "$m3/critics_tip.tsv" "$work/critics_m3_alone.tsv"
  against "catalogue, the tree as it is against S0: every line in diff_s0_hold.txt" "$s0/tip.tsv" "$work/hold.tsv"
  against "critics, the tree as it is against S0: every line in critics_diff_s0_hold.txt" "$s0/critics_tip.tsv" "$work/critics_hold.tsv"
  against "catalogue, the tree as it is against the merged engine: every line in diff_m1m3_hold.txt" "$merged/m1m3.tsv" "$work/hold.tsv"
  against "critics, the tree as it is against the merged engine: every line in critics_diff_m1m3_hold.txt" "$merged/critics_m1m3.tsv" "$work/critics_hold.tsv"
  for name in m1m3.txt critics_m1m3.txt; do
    table="pin.txt"
    if [[ "$name" == critics_* ]]; then table="critics_pin.txt"; fi
    if cmp -s "$merged/$name" "$work/$table"; then
      echo "-- $table of --implied-band rounding and m1m3/catalogue/$name: equal byte for byte"
    else
      echo "-- $table of --implied-band rounding and m1m3/catalogue/$name: differ"
    fi
  done
  echo
  echo "== the verdicts against S0 (a: s0/catalogue, the base; b: the tree as it is)"
  echo "-- catalogue"
  python3 "$here/tools/catalogue_moves.py" "$s0/tip.tsv" "$work/hold.tsv"
  echo "-- critics"
  python3 "$here/tools/catalogue_moves.py" "$s0/critics_tip.tsv" "$work/critics_hold.tsv"
  echo
  echo "== the verdicts against the table of M1 alone (a: m1/catalogue; b: the tree as it is)"
  echo "-- catalogue"
  python3 "$here/tools/catalogue_moves.py" "$m1/m1.tsv" "$work/hold.tsv"
  echo "-- critics"
  python3 "$here/tools/catalogue_moves.py" "$m1/critics_m1.tsv" "$work/critics_hold.tsv"
  echo
  echo "== the verdicts against the merged engine (a: m1m3/catalogue, the band at rounding; b: the tree as it is)"
  echo "-- catalogue"
  python3 "$here/tools/catalogue_moves.py" "$merged/m1m3.tsv" "$work/hold.tsv"
  echo "-- critics"
  python3 "$here/tools/catalogue_moves.py" "$merged/critics_m1m3.tsv" "$work/critics_hold.tsv"
} > "$out/summary.txt"
python3 "$judge" compare "$s0/tip.tsv" "$work/hold.tsv" > "$out/diff_s0_hold.txt"
python3 "$judge" compare "$s0/critics_tip.tsv" "$work/critics_hold.tsv" > "$out/critics_diff_s0_hold.txt"
python3 "$judge" compare "$m1/m1.tsv" "$work/hold.tsv" > "$out/diff_m1_hold.txt"
python3 "$judge" compare "$m1/critics_m1.tsv" "$work/critics_hold.tsv" > "$out/critics_diff_m1_hold.txt"
python3 "$judge" compare "$merged/m1m3.tsv" "$work/hold.tsv" > "$out/diff_m1m3_hold.txt"
python3 "$judge" compare "$merged/critics_m1m3.tsv" "$work/critics_hold.tsv" > "$out/critics_diff_m1m3_hold.txt"
for name in hold critics_hold; do
  cp "$work/$name.txt" "$work/$name.tsv" "$out/"
done
cat "$out/summary.txt"
