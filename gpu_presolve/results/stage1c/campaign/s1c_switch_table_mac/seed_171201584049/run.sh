#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The one oracle failure of the campaign: profile parallel_scale, seed 171201584049, --columns.
# Which options it needs, with the campaign tool, and the reduced model, with seed_model.cpp.
#
#   run.sh <new build dir> <old build dir> <scratch dir> > triage.txt
#
# <new build dir>, <old build dir>: builds of build_host_local.sh of the commit with the
# appended table and of commit 20f600536.

set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../../../../.." && pwd)"
new="$1"
old="$2"
scratch="$3"
seed="171201584049 1 --profile parallel_scale --columns"

# line <label> <command>...: the failure line and the totals of a run of the one model.
line() {
  local label="$1"
  shift
  echo "== $label"
  "$@" | grep "^FAIL\|^models " | cut -c1-330
}

# shellcheck disable=SC2086
{
  line "new tool, release, --switches (the run of the campaign)" "$new/release/gprs_fuzz" $seed --switches
  line "new tool, assertion build, --switches" "$new/assert/gprs_fuzz" $seed --switches
  line "new tool, without --switches: the options of the variant alone" "$new/release/gprs_fuzz" $seed
  line "new tool, --switches --table 17: the four first values alone" \
    "$new/release/gprs_fuzz" $seed --switches --table 17
  for value in probing_balance_0 probing_slack_0 parallel_side_share_0 primal_projections \
    growth_ratio_continuous growth_ratio_integer_exempt zero_cost_whole_row; do
    line "new tool, --pin $value" "$new/release/gprs_fuzz" $seed --pin "$value"
  done
  line "tool of commit 20f600536, without --switches" "$old/release/gprs_fuzz" $seed
  line "tool of commit 20f600536, assertion build, without --switches" "$old/assert/gprs_fuzz" $seed
  line "tool of commit 20f600536, --switches" "$old/release/gprs_fuzz" $seed --switches
  for family in row_rules propagation tightening doubleton parallel_rows dual_fixing \
    simple_probing singleton_cols; do
    line "new tool, without --switches, GPRS_FUZZ_OFF=$family" \
      env GPRS_FUZZ_OFF="$family" "$new/release/gprs_fuzz" $seed
  done
}

c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$project/include" "$here/seed_model.cpp" \
  "$new/release/obj/tests_oracle.o" "$new/release/libgprs_host.a" -o "$scratch/seed_model"
echo
echo "== seed_model: the options of the variant (max_rounds 1, max_cascade_passes 1)"
"$scratch/seed_model"
for arguments in "--rounds 2" "--passes 2" "--default" "--off doubleton" "--off propagation"; do
  echo
  echo "== seed_model $arguments"
  # shellcheck disable=SC2086
  "$scratch/seed_model" $arguments | sed -n '1,2p;/^reduced model/,$p'
done
