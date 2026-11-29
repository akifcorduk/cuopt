#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# planted_s0.sh <tree (gpu_presolve dir)> <gprs_numeric> <out dir>
# The stored baseline of the planted-class campaign (results/numeric/s0/planted: seeds 11 and
# 12 with 10,000 models, 21 to 24 with 20,000, default options; planted_knobs: seed 41 with
# 20,000 models and the eight knobs at 0.25) through one driver, one seed at a time, and the
# comparison with the stored verdicts model by model (planted_compare.py).
set -uo pipefail
tree="$1"; driver="$2"; out="$3"
tool="$tree/tools/numeric/campaign.py"
s0="$tree/results/numeric/s0"
mkdir -p "$out/planted" "$out/planted_knobs"
for pair in "11 10000" "12 10000" "21 20000" "22 20000" "23 20000" "24 20000"; do
  read -r seed count <<< "$pair"
  python3 "$tool" run "$driver" "$seed" "$count" "$out/planted" > /dev/null
done
python3 "$tool" total "$out/planted" > "$out/planted/totals.tsv"
knobs="k1=0.25,k2=0.25,k3=0.25,k4=0.25,k5=0.25,k6=0.25,k7=0.25,k8=0.25"
python3 "$tool" run "$driver" 41 20000 "$out/planted_knobs" --knobs "$knobs" > /dev/null
python3 "$tool" total "$out/planted_knobs" > "$out/planted_knobs/totals.tsv"
echo "== the six seeds without a knob against results/numeric/s0/planted"
python3 "$tree/results/numeric/m1/tools/planted_compare.py" "$s0/planted" "$out/planted" --list 20
echo "exit $?"
echo "== seed 41 with the eight knobs against results/numeric/s0/planted_knobs"
python3 "$tree/results/numeric/m1/tools/planted_compare.py" "$s0/planted_knobs" "$out/planted_knobs" --list 20
echo "exit $?"
