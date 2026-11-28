#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The build with assertions (build_probe.sh with DEFINE=-DGPRS_ASSERT=1) in one probe mode on
# the 240 benchmark dumps and the 17 local dumps, default and primal-only: the consistency
# check of the state after every phase, the assertions of the records and of the reduced
# model. Prints one line per run; an instance that fails an assertion is an error.
#
#   assert_runs.sh <scratch dir> <label> <mode>
#
# Environment: BENCH, LOCAL, JOBS (default 3).

set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
scratch="$1"
label="$2"
mode="$3"
for set in b240 l17; do
  dumps="$BENCH"
  if [[ "$set" == l17 ]]; then dumps="$LOCAL"; fi
  python3 "$here/run_set.py" --tool "$scratch/build_assert/gprs_presolve" --dumps "$dumps" \
    --out "$scratch/runs/assert_${set}_default_${label}.jsonl" --mode "$mode" \
    --jobs "${JOBS:-3}" --kill-after 900 | tail -3
  python3 "$here/run_set.py" --tool "$scratch/build_assert/gprs_presolve" --dumps "$dumps" \
    --out "$scratch/runs/assert_${set}_primal_${label}.jsonl" --mode "$mode" --primal \
    --jobs "${JOBS:-3}" --kill-after 900 | tail -3
done
