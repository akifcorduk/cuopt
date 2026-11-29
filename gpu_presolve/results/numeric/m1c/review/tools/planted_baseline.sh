#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# planted_baseline.sh <tree (gpu_presolve dir)> <gprs_numeric> <out dir>
# The 100,000 planted models of the baseline of every milestone (seeds 11, 12 with 10,000
# models, 21 to 24 with 20,000; default options) with the engine as it is and with
# --subtraction-shift factor, one process; each verdict file is compared with the stored one
# of results/numeric/s0/planted, byte for byte.
set -uo pipefail
tree="$1"
driver="$2"
out="$3"
mkdir -p "$out/exact" "$out/factor"
for pair in "11 10000" "12 10000" "21 20000" "22 20000" "23 20000" "24 20000"; do
  read -r seed count <<< "$pair"
  python3 "$tree/tools/numeric/campaign.py" run "$driver" "$seed" "$count" "$out/exact" \
    > /dev/null 2>&1
  python3 "$tree/tools/numeric/campaign.py" run "$driver" "$seed" "$count" "$out/factor" \
    --flags "--subtraction-shift factor" > /dev/null 2>&1
  for name in exact factor; do
    if cmp -s "$out/$name/seed_$seed.verdicts.txt" \
      "$tree/results/numeric/s0/planted/seed_$seed.verdicts.txt"; then
      echo "seed $seed, $count models, $name: the verdicts are the stored ones"
    else
      echo "seed $seed, $count models, $name: THE VERDICTS DIFFER"
    fi
  done
done
