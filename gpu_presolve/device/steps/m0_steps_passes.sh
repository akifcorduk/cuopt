#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Further passes of the device-step bench (Stage 1 GPU plan, milestone M0, task device-steps):
# the step files of the sets named and mid once more per pass, and the set large in pass 2, each
# pass into the directory pass<n> of the results (m0_steps_node.sh, PASS). The hand-over and
# the fixed-cost mocks are left out: the first pass has them.
#
#   m0_steps_passes.sh [first pass, default 2] [last pass, default 5]
#
# Restartable as the driver is: a step file with a result in its pass is skipped.

set -u -o pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
first=${1:-2}
last=${2:-5}
export HANDOVER_REPS=0 MOCK_REPS=0
for ((pass = first; pass <= last; ++pass)); do
  PASS=$pass bash "$here/m0_steps_node.sh" bench named
  PASS=$pass bash "$here/m0_steps_node.sh" bench mid
  echo "$(date -u +%FT%TZ) pass $pass of named and mid: end"
done
BENCH_ARGS="--host-reps 10" PASS=2 bash "$here/m0_steps_node.sh" bench large
echo "$(date -u +%FT%TZ) pass 2 of large: end"
echo PASSES-END
