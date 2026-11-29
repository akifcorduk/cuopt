#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# boundary_m1m3.sh <tree (gpu_presolve dir)> <gprs_numeric of the base> <gprs_numeric of the
#                  merged engine> <work dir>
# The boundary models that the two reviews stored, under the exact judge in the ten option
# sets, for the base and for the merged engine in three positions: with implied_band in
# today's position (M1 alone), with the three switches of M1 in today's position (M3 alone),
# and as it is. Model sets:
#   S H N C T   the 1,033 models of results/numeric/m1/review/tools/boundary_models.py
#   m1_review   the model files of results/numeric/m1/review/models
#   m3_review   the model files of results/numeric/m3_review/models
#   tests       the model files of tools/numeric/models/tests (hand models of the tests)
# Per set: the four tables side by side and what neither branch alone explains
# (catalogue_four.py). Three processes of the judge at a time.
set -uo pipefail
tree="$1"; base="$2"; new="$3"; work="$4"
here="$tree/results/numeric/m1m3/tools"
review="$tree/results/numeric/m1/review/tools"
before_m1="--singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term"
before_m3="--implied-band tolerance-share"
mkdir -p "$work/models"
python3 "$review/boundary_models.py" "$work/models" > "$work/models.log"
copy() { # <name> <dir>: the model files of a directory, without its tables
  mkdir -p "$work/models/$1"
  for f in "$2"/*.txt; do
    case "$(basename "$f")" in
      judged_*) ;;
      *) cp "$f" "$work/models/$1/" ;;
    esac
  done
}
copy m1_review "$tree/results/numeric/m1/review/models"
copy m3_review "$tree/results/numeric/m3_review/models"
copy tests "$tree/tools/numeric/models/tests"
for set in S H N C T m1_review m3_review tests; do
  python3 "$review/judge_dir.py" "$tree" "$base" "$work/models/$set" "$work/$set.base" > "$work/$set.base.out" 2>&1 &
  p1=$!
  python3 "$review/judge_dir.py" "$tree" "$new" "$work/models/$set" "$work/$set.m1" --flags "$before_m3" > "$work/$set.m1.out" 2>&1 &
  p2=$!
  python3 "$review/judge_dir.py" "$tree" "$new" "$work/models/$set" "$work/$set.m3" --flags "$before_m1" > "$work/$set.m3.out" 2>&1
  wait "$p1" "$p2"
  python3 "$review/judge_dir.py" "$tree" "$new" "$work/models/$set" "$work/$set.new" > "$work/$set.new.out" 2>&1
  echo "== $set: $(find "$work/models/$set" -name '*.txt' | wc -l | tr -d ' ') models"
  for side in base m1 m3 new; do
    echo "  $side: $(tail -1 "$work/$set.$side.out")"
  done
  python3 "$here/catalogue_four.py" "$work/$set.base.tsv" "$work/$set.m1.tsv" "$work/$set.m3.tsv" \
    "$work/$set.new.tsv" | sed 's/^/  /'
done
