#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# judge_seed.sh <tree (gpu_presolve dir)> <gprs_numeric> <out dir> <profile> <seed> [generator flags]
# The model of a campaign seed (gprs_numeric gen) under the exact judge of tools/numeric: at the
# defaults, with each family off and at the options of the seed (variant), in both positions
# of subtraction_shift. Writes <out dir>/<profile>_<seed>.txt (the model) and prints the tables.
set -uo pipefail
tree="$1"
driver="$2"
out="$3"
profile="$4"
seed="$5"
shift 5
mkdir -p "$out"
model="$out/${profile}_$seed.txt"
"$driver" gen "${profile}_$seed" "$profile" "$seed" "$@" | grep -v "^# base" > "$model"
for position in exact factor; do
  echo "== subtraction_shift $position"
  python3 "$tree/tools/numeric/judge.py" model "$driver" "$model" --own "O seed variant $seed" \
    --flags "--subtraction-shift $position" | cut -c1-220
done
