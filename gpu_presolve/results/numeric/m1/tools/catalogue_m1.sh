#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# catalogue_m1.sh <tree (gpu_presolve dir)> <gprs_numeric of the branch> <work dir>
# The catalogue (83 models, 873 results) and the models of the critics (46 models, 462
# results) under the exact judge at milestone M1: the branch as it is, with its three
# switches in today's position, with each switch alone in its new position and with each
# alone in today's. Writes results/numeric/m1/catalogue: the tables of the branch (m1.*,
# critics_m1.*), the comparison with the tables of S0 line by line (diff_*), and
# summary.txt with the verdicts of every run and what changes against S0.
set -uo pipefail
tree="$1"; driver="$2"; work="$3"
here="$tree/results/numeric/m1"
out="$here/catalogue"
s0="$tree/results/numeric/s0/catalogue"
judge="$tree/tools/numeric/judge.py"
mkdir -p "$work" "$out"
row="--singleton-rounding column"
cross="--column-crossing column-tolerance"
rest="--rest-error with-own-term"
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
{
  echo "The exact judge (tools/numeric/judge.py catalogue) at milestone M1, release build."
  echo "A run is named by the switches that are in their new position; in brackets the flags"
  echo "that put the others into today's position."
  echo
  echo "== the catalogue: 83 models, 873 results"
  run m1 ""
  run today "$row $cross $rest"
  run only_singleton_rounding "$cross $rest"
  run only_column_crossing "$row $rest"
  run only_rest_error "$row $cross"
  run without_singleton_rounding "$row"
  run without_column_crossing "$cross"
  run without_rest_error "$rest"
  echo
  echo "== the models of the critics: 46 models, 462 results"
  run critics_m1 "" --critics
  run critics_today "$row $cross $rest" --critics
  echo
  echo "== the catalogue, the switches in today's position against S0 (tip.tsv)"
  python3 "$judge" compare "$s0/tip.tsv" "$work/today.tsv" | tail -3
  echo
  echo "== the catalogue of the branch against S0 (tip.tsv): every result that changes is in"
  echo "== diff_s0_m1.txt"
  python3 "$here/tools/catalogue_changes.py" "$s0/tip.tsv" "$work/m1.tsv"
  echo
  echo "== the same at the default options alone"
  python3 "$here/tools/catalogue_changes.py" "$s0/tip.tsv" "$work/m1.tsv" --defaults
  echo
  echo "== the models of the critics of the branch against S0 (critics_tip.tsv): every result"
  echo "== that changes is in diff_s0_m1_critics.txt"
  python3 "$here/tools/catalogue_changes.py" "$s0/critics_tip.tsv" "$work/critics_m1.tsv"
} > "$out/summary.txt"
python3 "$judge" compare "$s0/tip.tsv" "$work/m1.tsv" > "$out/diff_s0_m1.txt"
python3 "$judge" compare "$s0/critics_tip.tsv" "$work/critics_m1.tsv" > "$out/diff_s0_m1_critics.txt"
cp "$work/m1.txt" "$work/m1.tsv" "$work/critics_m1.txt" "$work/critics_m1.tsv" "$out/"
cat "$out/summary.txt"
