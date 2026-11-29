#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# planted_show.sh <tree (gpu_presolve dir)> <gprs_numeric> <work dir> <sets> <knobs or ->
#                 <seed> <index> ...
# One planted model per (seed, index): the model, its verdicts in the option sets (a list of
# sets of judge.py, or "all" for its standard sets), and the same at the default options with
# the three switches of M1 in today's position.
set -uo pipefail
tree="$1"; driver="$2"; work="$3"; sets="$4"; knobs="$5"; shift 5
mkdir -p "$work"
set_args=()
if [[ "$sets" != all ]]; then set_args=(--sets "$sets"); fi
today="--singleton-rounding column --column-crossing column-tolerance --rest-error with-own-term"
while (($# >= 2)); do
  seed="$1"; index="$2"; shift 2
  file="$work/m_${seed}_$index.txt"
  if [[ "$knobs" == - ]]; then
    python3 "$tree/tools/numeric/campaign.py" show "$seed" "$index" > "$file"
  else
    python3 "$tree/tools/numeric/campaign.py" show "$seed" "$index" --knobs "$knobs" > "$file"
  fi
  echo "== seed $seed model $index"
  cat "$file"
  python3 "$tree/tools/numeric/judge.py" model "$driver" "$file" ${set_args[@]+"${set_args[@]}"} |
    sed -n '2,40p' | cut -c1-260
  echo "-- the switches of M1 in today's position, default options:"
  python3 "$tree/tools/numeric/judge.py" model "$driver" "$file" --sets default --flags "$today" |
    sed -n '3,5p' | cut -c1-260
done
