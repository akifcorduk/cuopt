#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# fuzz_more.sh <scratch dir of the review>
# Three more runs of gprs_fuzz for the review of milestone M1, one after the other, 3 processes.
# The scratch directory holds tip_src/gpu_presolve (the export of the tip), base_build and
# tip_build (GPRS_BUILD_DIR of build_host_local.sh for the base and the tip) and
# noallow_tip_build/release/gprs_fuzz (the tool of build_no_allowance.sh):
#   noallow  the branch with the oracle's allowance slack_in_objective taken away
#            (results/numeric/m1/tools/build_no_allowance.sh), on the 20 flag sets and the seeds
#            of fuzz_list_a.txt, 3,000,000 models each
#   assert   the assertion build of the branch on the same flag sets, 1,000,000 models each
#   pin      the assertion build with one switch of the milestone in today's position on every
#            model (--pin), 1,000,000 models each
set -uo pipefail
a="$1"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$a/tip_src/gpu_presolve"
FUZZ_SIDES=new bash "$here/fuzz_sets.sh" "$tree" "$a/base_build" "$a/noallow_tip_build" \
  "$a/fuzz_noallow" 3 200000 "$here/fuzz_list_a.txt"
FUZZ_SIDES=new FUZZ_BUILD=assert bash "$here/fuzz_sets.sh" "$tree" "$a/base_build" \
  "$a/tip_build" "$a/fuzz_assert" 3 66667 "$here/fuzz_list_a.txt"
FUZZ_SIDES=new FUZZ_BUILD=assert bash "$here/fuzz_sets.sh" "$tree" "$a/base_build" \
  "$a/tip_build" "$a/fuzz_pin" 3 66667 "$here/fuzz_list_pin.txt"
