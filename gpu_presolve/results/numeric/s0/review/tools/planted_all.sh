#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# planted_all.sh <tree (gpu_presolve dir)> <gprs_numeric> <out dir>
# The planted baseline of S0 again (seeds 11, 12 with 10,000 models, 21 to 24 with 20,000, no
# knob, default options) and the knob run (seed 41, 20,000 models, all knobs at 0.25), one
# process, each compared with the stored files.
set -uo pipefail
tree="$1"; driver="$2"; out="$3"
mkdir -p "$out/planted" "$out/knobs"
for item in "11 10000" "12 10000" "21 20000" "22 20000" "23 20000" "24 20000"; do
  read -r seed count <<< "$item"
  python3 "$tree/tools/numeric/campaign.py" run "$driver" "$seed" "$count" "$out/planted" > "$out/planted/log_$seed.txt" 2>&1
  for f in json wrong.tsv verdicts.txt; do
    if cmp -s "$out/planted/seed_$seed.$f" "$tree/results/numeric/s0/planted/seed_$seed.$f"; then
      echo "seed $seed $f: equal to the stored file"
    else
      echo "seed $seed $f: DIFFERS from the stored file"
    fi
  done
done
python3 "$tree/tools/numeric/campaign.py" run "$driver" 41 20000 "$out/knobs" \
  --knobs k1=0.25,k2=0.25,k3=0.25,k4=0.25,k5=0.25,k6=0.25,k7=0.25,k8=0.25 > "$out/knobs/log_41.txt" 2>&1
for f in json wrong.tsv verdicts.txt; do
  if cmp -s "$out/knobs/seed_41.$f" "$tree/results/numeric/s0/planted_knobs/seed_41.$f"; then
    echo "knobs seed 41 $f: equal to the stored file"
  else
    echo "knobs seed 41 $f: DIFFERS from the stored file"
  fi
done
echo "done"
