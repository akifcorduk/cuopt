#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# judge_models.sh <out file> <model file> ...
# Each model through the exact judge with the driver of the base, of the tip at its defaults
# (implied_band rounding) and of the tip with --implied-band tolerance-share; one process.
set -u
A="${ATTACK_DIR:?the scratch directory of the review}"
T="$A/export_tip/gpu_presolve/tools/numeric"
out="$1"
shift
: > "$out"
for m in "$@"; do
  {
    echo "=========== $(basename "$m" .txt)"
    echo "--- base"
    python3 "$A/export_base/gpu_presolve/tools/numeric/judge.py" model "$A/build_base/release/gprs_numeric" "$m" ${SETS:+--sets "$SETS"}
    echo "--- tip, implied_band rounding"
    python3 "$T/judge.py" model "$A/build_tip/release/gprs_numeric" "$m" ${SETS:+--sets "$SETS"}
    echo "--- tip, implied_band tolerance_share"
    python3 "$T/judge.py" model "$A/build_tip/release/gprs_numeric" "$m" ${SETS:+--sets "$SETS"} --flags "--implied-band tolerance-share"
  } >> "$out" 2>&1
done
