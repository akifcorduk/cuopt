#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The hashes of the base runs (GPRS_PROBE 0) against the stored hashes of the project branch.
#
#   switch_off_check.sh <runs dir> mac     the 240 and the 17 local dumps
#   switch_off_check.sh <runs dir> node    the 35 dumps of csr_dumps_dev and the nine
#
# Prints one line per comparison.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
runs="$1"
machine="$2"

check() { # <run> <stored summary>
  if [[ ! -f "$runs/$1" ]]; then
    echo "$1: not run"
    return
  fi
  python3 "$here/compare_modes.py" "$runs/$1" "$runs/$1" --stored "$root/$2" | tail -1 |
    sed -e "s|^base hashes|$1|" -e "s|$root/||"
}

echo "Switch off (GPRS_PROBE unset or 0), build of this branch on the $machine, against the" \
  "stored hashes of the project branch:"
if [[ "$machine" == mac ]]; then
  check b240_default_base.jsonl results/bench240/s1c_m1_mac/default/summary.json
  check b240_primal_base.jsonl results/bench240/s1c_m1_mac/primal/summary.json
  check b240_default_base.jsonl results/bench240/s1c_m1sw/release_all/summary.json
  check l17_default_base.jsonl results/stage1/host/s1c_m1sw/release_dev/summary.json
  check l17_default_base.jsonl results/stage1/host/s1c_m1sw/assert_status/summary.json
else
  check dev35_default_base.jsonl results/stage1/host/s1c_m1sw/release_dev/summary.json
  check dev35_default_base.jsonl results/stage1/host/s1c_m1sw/assert_status/summary.json
  check large9_default_base.jsonl results/stage1/host/s1c_m1sw/release_large/summary.json
fi
