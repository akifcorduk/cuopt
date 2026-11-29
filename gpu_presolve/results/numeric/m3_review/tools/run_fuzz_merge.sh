#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# gprs_fuzz of the scratch merge of M1 and M3 on the seeds of the sets of the review where the
# tip adds failures: at its defaults (M1 and M3, directories <set>_m1m3) and with --pin
# implied_band_tolerance_share (M1 alone, directories <set>_m1). 200000 seeds per profile, two
# processes, the first seeds of run_fuzz_release.sh.
A="${ATTACK_DIR:?the scratch directory of the review}"
tree="$A/merge/gpu_presolve"
out="$A/merge_runs/fuzz"
mkdir -p "$out"
export GPRS_FUZZ_SHOW=5 GPRS_FUZZ_LIST=1
run() { # <name> <first seed> [flags]
  local name="$1" seed="$2"
  shift 2
  bash "$tree/tools/run_campaign.sh" "$A/build_merge/gprs_fuzz" "$out/$name" "$seed" 200000 2 "$@" \
    > "$out/$name.txt" 2>&1
  echo "$name: exit $?, $(head -1 "$out/$name.txt")"
}
run skew_columns_m1m3 7701400000000 --skew --columns
run skew_columns_m1 7701400000000 --skew --columns --pin implied_band_tolerance_share
run skew_kept_m1m3 7700600000000 --skew-kept
run skew_kept_m1 7700600000000 --skew-kept --pin implied_band_tolerance_share
run skew_singletons_m1m3 7700500000000 --skew-singletons
run skew_singletons_m1 7700500000000 --skew-singletons --pin implied_band_tolerance_share
run skew_m1m3 7700400000000 --skew
run skew_m1 7700400000000 --skew --pin implied_band_tolerance_share
run columns_m1m3 7700100000000 --columns
run plain_m1m3 7700000000000
