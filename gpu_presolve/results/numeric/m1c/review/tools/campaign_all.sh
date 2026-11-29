#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# campaign_all.sh <tree> <gprs_fuzz before the step> <new gprs_fuzz> <out dir> [seeds per profile]
# Every flag set of the review's oracle campaign, one after the other (campaign_review.sh, 3
# processes each or $PROCS; ONLY="name name" restricts the run to those sets): 200,001 seeds
# per profile, 3,000,015 models per run (with PROCS=2 and 200000: 3,000,000).
# BASE_ROOT=<out dir of an earlier run> takes the outputs of the tool before the step from
# there. First seeds
# 8100000000000 + k * 100000000 (none of them used by the implementation's runs, whose first
# seeds are 6200000000000 and 6300000000000 + k * 100000000). Then campaign_table.py per set.
set -uo pipefail
tree="$1"
before="$2"
new="$3"
out="$4"
count="${5:-200001}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sets=(
  "plain old"
  "columns old --columns"
  "singletons old --singletons"
  "singletons_switches old --singletons --switches"
  "probing_switches old --probing --switches"
  "skew old --skew"
  "skew_singletons old --skew-singletons"
  "skew_kept old --skew-kept"
  "probing_wide old --probing-wide"
  "columns_switches old --columns --switches"
  "skew_switches old --skew --switches"
  "probing old --probing"
  "free new --free-singletons"
  "free_switches new --free-singletons --switches"
  "free_singletons new --free-singletons --singletons"
  "free_columns new --free-singletons --columns"
  "free_skew_singletons new --free-singletons --skew-singletons"
  "free_probing_switches new --free-singletons --probing --switches"
)
k=0
for entry in "${sets[@]}"; do
  read -r name what flags <<< "$entry"
  first=$((8100000000000 + k * 100000000))
  k=$((k + 1))
  if [[ -n "${ONLY:-}" && " $ONLY " != *" $name "* ]]; then continue; fi
  echo "== $name: gprs_fuzz $first $count $flags"
  # shellcheck disable=SC2086
  BASE_FROM="${BASE_ROOT:+$BASE_ROOT/$name}" bash "$here/campaign_review.sh" "$tree" "$before" \
    "$new" "$out/$name" "$first" "$count" "$what" $flags
  python3 "$here/campaign_table.py" "$out/$name"
done
