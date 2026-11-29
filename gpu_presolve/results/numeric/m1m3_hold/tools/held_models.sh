#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# held_models.sh <tree (gpu_presolve dir)> <gprs_numeric of the tree> <gprs_numeric of the base>
# The two lost optima that the decision to hold the default of implied_band names, under the
# exact judge (tools/numeric/judge.py model, the set default): the model files
# tools/numeric/models/tests/A5_skew_huge_parallel_9200500011310.txt (seed 9200500011310 of
# gprs_fuzz --skew-singletons, profile huge_parallel) and A4_skew_columns_7701400149608.txt
# (seed 7701400149608 of gprs_fuzz --skew --columns), for the base, for the tree as it is
# and for the tree with --implied-band rounding.
set -uo pipefail
tree="$1"; driver="$2"; base="$3"
judge="$tree/tools/numeric/judge.py"
for model in A5_skew_huge_parallel_9200500011310 A4_skew_columns_7701400149608; do
  file="$tree/tools/numeric/models/tests/$model.txt"
  echo "== $model"
  echo "-- the base"
  python3 "$judge" model "$base" "$file" --sets default | sed -n '2,3p'
  echo "-- the tree as it is"
  python3 "$judge" model "$driver" "$file" --sets default | sed -n '3p'
  echo "-- the tree with --implied-band rounding"
  python3 "$judge" model "$driver" "$file" --sets default --flags "--implied-band rounding" | sed -n '3p'
done
