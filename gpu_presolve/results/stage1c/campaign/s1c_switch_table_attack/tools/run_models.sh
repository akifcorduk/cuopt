#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The models under the option values (task items 1 and 2 of the review): the models of the
# catalogue of numerical defects and the models of ../models, each at the defaults and with
# every value, judged exactly.
#
#   run_models.sh <tools dir of build_tools.sh> <numeric_defects/models directory> <out dir>
#
# Writes <out dir>/catalogue_appended.txt, catalogue_left_out.txt (the 78 model files of the
# catalogue under the nine appended values and under the twelve values for measurements),
# own_models.txt (the models of ../models under all of them, with all rules and with the
# parallel rows alone) and the lines that a value makes worse.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tools="$1"
catalogue="$2"
out="$3"
mkdir -p "$out"
appended="alias_scale_limit_1 alias_scale_limit_inf probing_balance_0 probing_slack_0
  parallel_drift_share_0 parallel_tolerance_share_0.5 parallel_tolerance_share_0.95
  parallel_side_share_0 parallel_skew_units_0"
measured="probing_slack_inf probing_slack_1e6 parallel_keep_smaller_index
  parallel_unequal_sides parallel_drift_share_inf parallel_drift_share_0.5
  parallel_tolerance_share_1 parallel_tolerance_share_inf parallel_side_share_inf
  parallel_side_share_0.5 parallel_skew_units_inf parallel_skew_units_4096"
bash "$here/collect_models.sh" "$catalogue" "$out/catalogue_models" > /dev/null
python3 "$here/make_models.py" "$out/own_models" > /dev/null
# shellcheck disable=SC2086
python3 "$here/models_matrix.py" "$tools/attack_dump" "$out/work_a" "$out/catalogue_models" \
  -- $appended > "$out/catalogue_appended.txt"
# shellcheck disable=SC2086
python3 "$here/models_matrix.py" "$tools/attack_dump" "$out/work_b" "$out/catalogue_models" \
  -- $measured > "$out/catalogue_left_out.txt"
# shellcheck disable=SC2086
python3 "$here/models_matrix.py" "$tools/attack_dump" "$out/work_c" "$out/own_models" \
  --more "--alone parallel_rows" --more "--only parallel_rows,singleton_cols" \
  -- $appended $measured > "$out/own_models.txt"
for f in catalogue_appended catalogue_left_out own_models; do
  echo "== $f: $(grep -c ' default: ' "$out/$f.txt") runs at the defaults," \
    "$(tail -n 1 "$out/$f.txt")"
  grep "WORSE" "$out/$f.txt" | cut -c1-260
done
