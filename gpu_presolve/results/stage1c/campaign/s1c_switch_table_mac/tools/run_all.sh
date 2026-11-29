#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The runs of results/stage1c/campaign/s1c_switch_table_mac, one step per call, at most three
# processes at a time (a shared Mac).
#
#   run_all.sh <step> <new build dir> <old build dir> <out dir>
#
# <new build dir>, <old build dir>: builds of build_host_local.sh (release/ and assert/) of the
# commit with the appended table and of commit 20f600536. <out dir>: where the outputs go.
# Steps:
#   identity   the old tool with --switches against the new tool with --switches --table 17, and
#              both without --switches, byte for byte: 32 pairs of runs, 3,000 seeds per profile
#              in the release build and 1,500 in the assertion build
#   stored     the 11 failure lines of the stored node campaign s1c_m1sw_sw1
#   switches   --switches with no profile option, --singletons, --columns, --probing,
#              --probing --columns and --probing --singletons, release and assertion build
#   pins       --pin of each value of the second group of the table: --probing over all
#              profiles, and the six profiles that draw parallel rows, release and assertion
#   pin_only   --pin of each value for measurements (pinned_only_values), release
#   repro      single seeds: the models that the header of tools/switch_values.hpp names
# GPRS_FUZZ_SHOW=5 in every run.

set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../../../../.." && pwd)"
step="$1"
new="$2"
old="$3"
out="$4"
export GPRS_FUZZ_SHOW=5
table_values="alias_scale_limit_1 alias_scale_limit_inf probing_balance_0 probing_slack_0
  parallel_drift_share_0 parallel_tolerance_share_0.5 parallel_tolerance_share_0.95
  parallel_side_share_0 parallel_skew_units_0"
measured_values="probing_slack_inf probing_slack_1e6 parallel_keep_smaller_index
  parallel_unequal_sides parallel_drift_share_inf parallel_drift_share_0.5
  parallel_tolerance_share_1 parallel_tolerance_share_inf parallel_side_share_inf
  parallel_side_share_0.5 parallel_skew_units_inf parallel_skew_units_4096"

case "$step" in
  identity)
    bash "$here/ident_old_new.sh" "$old" "$new" "$out/identity" 179000000000 3000
    ;;
  stored)
    bash "$here/stored_seeds.sh" "$old" "$new" "$out/stored"
    ;;
  switches)
    # Release: 2,001,000 seeds per profile (30,015,000 models) for the four kinds of the task,
    # 1,002,000 (15,030,000) for the two kinds with --probing and a second option. Assertion:
    # a third of that.
    mkdir -p "$out/switches"
    k=0
    for build in release assert; do
      for kind in "" "--singletons" "--columns" "--probing" "--probing --columns" \
        "--probing --singletons"; do
        name="${build}_$(echo "${kind:-plain}" | tr -d ' ' | sed 's/^--//; s/--/_/g')"
        count=2001000
        case "$kind" in "--probing "*) count=1002000 ;; esac
        [ "$build" = assert ] && count=$((count / 3))
        first=$((171000000000 + k * 100000000))
        k=$((k + 1))
        start=$(date +%s)
        # shellcheck disable=SC2086
        bash "$project/tools/run_campaign.sh" "$new/$build/gprs_fuzz" "$out/switches/$name" \
          "$first" "$count" 3 $kind --switches > "$out/switches/$name.txt" 2>&1
        code=$?
        echo "$(date '+%F %T') $name: exit $code in $(($(date +%s) - start)) s, first seed" \
          "$first, seeds per profile $count, options: $kind --switches," \
          "$(grep -m1 '^models ' "$out/switches/$name.txt" | cut -d' ' -f1-2)" \
          | tee -a "$out/switches/log.txt"
      done
    done
    ;;
  pins)
    # Release: 300,000 seeds per profile with --probing (4,500,000 models) and 450,000 seeds
    # for each of ten runs of one profile (4,500,000) per value. Assertion: a third.
    mkdir -p "$out/pins"
    # shellcheck disable=SC2086
    python3 "$here/make_pin_jobs.py" "$new/release/gprs_fuzz" "$out/pins/release" 175000000000 \
      300000 450000 $table_values > "$out/pins/jobs.txt"
    # shellcheck disable=SC2086
    python3 "$here/make_pin_jobs.py" "$new/assert/gprs_fuzz" "$out/pins/assert" 176000000000 \
      100000 150000 $table_values >> "$out/pins/jobs.txt"
    bash "$here/pool.sh" "$out/pins/jobs.txt" 3
    ;;
  pin_only)
    # Release: 100,000 seeds per profile with --probing (1,500,000 models) and 150,000 seeds
    # for each of ten runs of one profile (1,500,000) per value.
    mkdir -p "$out/pin_only"
    # shellcheck disable=SC2086
    python3 "$here/make_pin_jobs.py" "$new/release/gprs_fuzz" "$out/pin_only/release" \
      177000000000 100000 150000 $measured_values > "$out/pin_only/jobs.txt"
    bash "$here/pool.sh" "$out/pin_only/jobs.txt" 3
    ;;
  repro)
    mkdir -p "$out/repro"
    fuzz="$new/release/gprs_fuzz"
    {
      echo "== parallel_keep_smaller_index: profile scale_pair, seed 8213200040"
      "$fuzz" 8213200040 1 --profile scale_pair --pin parallel_keep_smaller_index
      echo "== the same seed at the defaults"
      "$fuzz" 8213200040 1 --profile scale_pair
      echo "== parallel_keep_smaller_index: profile scale_chain, seed 8213200000"
      "$fuzz" 8213200000 1 --profile scale_chain --pin parallel_keep_smaller_index
      echo "== the same seed at the defaults"
      "$fuzz" 8213200000 1 --profile scale_chain
      echo "== parallel_unequal_sides: profile scale_chain, seed 8214300025"
      "$fuzz" 8214300025 1 --profile scale_chain --pin parallel_unequal_sides
      echo "== the same seed at the defaults"
      "$fuzz" 8214300025 1 --profile scale_chain
      echo "== parallel_skew_units_inf: profile huge_parallel, seed 1000213883241, --columns"
      "$fuzz" 1000213883241 1 --profile huge_parallel --columns --pin parallel_skew_units_inf
      echo "== the same seed at the defaults"
      "$fuzz" 1000213883241 1 --profile huge_parallel --columns
    } > "$out/repro/repro.txt" 2>&1
    grep -c "^SIDES\|^ACCEPTED\|^FAIL" "$out/repro/repro.txt"
    ;;
  *)
    echo "run_all.sh: no step $step" >&2
    exit 2
    ;;
esac
