#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One probe mode on the Mac: the runs and comparisons of mac_runs.sh and the strength notes of
# every instance whose hash differs. The scratch directory holds the build (build_probe.sh) and
# gets the runs.
#
#   mac_probe.sh <scratch dir> <label> <mode> [base label] [base mode]
#
# Environment: BENCH (the 240 dumps), LOCAL (the 17 dumps), JOBS (default 3).

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
scratch="$1"
label="$2"
mode="$3"
base_label="${4:-base}"
base_mode="${5:-0}"
against=""
if [[ "$base_label" != base ]]; then against="_vs_${base_label}"; fi
bash "$here/mac_runs.sh" "$scratch/build" "$scratch/runs" "$label" "$mode" "$base_label" \
  "$base_mode" | grep -v "instances, 0 errors" || true
python3 "$here/strength_notes.py" --tool "$scratch/build/gprs_strength" --runs "$scratch/runs" \
  --label "$label" --mode "$mode" --bench "$BENCH" --local "$LOCAL" --base-label "$base_label" \
  --base-mode "$base_mode" --jobs "${JOBS:-3}" | tee "$scratch/runs/strength_${label}${against}.txt"
grep -h "counters new\|^== " "$scratch"/runs/cmp_*_"${label}"_vs_"${base_label}".txt
