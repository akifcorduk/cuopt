#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Every probe mode of the report on the Mac: the release runs with their comparisons and
# strength notes (mac_probe.sh), then the runs of the build with assertions (assert_runs.sh).
# The scratch directory holds build (release), build_assert and gets runs.
#
#   mac_all.sh <scratch dir> [release|assert ...]     (default: both)
#
# Environment: BENCH (the 240 dumps), LOCAL (the 17 dumps), JOBS (default 3), ASSERT_MODES
# (label:mode ... of the assertion runs; default: all).

set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
scratch="$1"
shift
parts=("$@")
if ((${#parts[@]} == 0)); then parts=(release assert); fi

say() { echo "$(date +%T) $*"; }

for part in "${parts[@]}"; do
  if [[ "$part" == release ]]; then
    # label mode [base label, base mode]
    while read -r label mode base base_mode; do
      say "release $label (mode $mode) against ${base:-base}"
      bash "$here/mac_probe.sh" "$scratch" "$label" "$mode" ${base:+"$base" "$base_mode"} \
        > "$scratch/runs/log_${label}${base:+_vs_$base}.txt" 2>&1
    done << 'EOF'
p1_leaders 1
p1_leaders_rewrite 513
p1_keep_larger 16385
p2_alias 2
p2_alias_keeporder 258
p3_singleton 4
p4_tightening 8
p4_tightening_rowbudget 4104
all4 15
batch_rp 224
p5_c4 232
p5_fused 248
p5_fused 248 p5_c4 232
p5_fused_wide 2296 p5_c4 232
p5_fused_dual 8440 p5_c4 232
p5_fused_dual 8440 p5_fused 248
p2_alias 2 p2_alias_keeporder 258
all_batch 239
EOF
  else
    for entry in ${ASSERT_MODES:-p1_leaders:1 p1_keep_larger:16385 p2_alias:2 p3_singleton:4 \
      p4_tightening:8 all4:15 p5_c4:232 p5_fused:248 p5_fused_dual:8440 all_batch:239}; do
      say "assert ${entry%%:*}"
      bash "$here/assert_runs.sh" "$scratch" "${entry%%:*}" "${entry##*:}" \
        > "$scratch/runs/log_assert_${entry%%:*}.txt" 2>&1
    done
  fi
done
say "mac_all end"
