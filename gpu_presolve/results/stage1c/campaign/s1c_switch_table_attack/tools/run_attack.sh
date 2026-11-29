#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The campaign runs of results/stage1c/campaign/s1c_switch_table_attack, one step per call.
#
#   run_attack.sh <step> <build dir> <out dir> [processes]
#
# <build dir>: a build of build_host_local.sh (release/ and assert/). <out dir>: where the
# outputs go. Own seeds, from 320,000,000,000 on. GPRS_FUZZ_SHOW=5 and, in the steps that
# compare failure lines, GPRS_FUZZ_LIST=1.
# Steps:
#   skew       six option sets with skewed rows, 150,000 seeds per profile, release: at the
#              defaults and with each of the nine appended values pinned, on the same seeds
#   wide       --probing-wide (three sets), 300,000 seeds per profile, release: the same
#   skew_out   three of the skew sets, 50,000 seeds per profile, release: at the defaults and
#              with each of the twelve values for measurements of commit 5f4d7f7a5 pinned
#   switches   --switches with six profile options, release (600,000 seeds per profile) and
#              assertion build (200,000)
#   pins_assert  the skew and wide sets in the assertion build, 20,000 seeds per profile: at
#              the defaults and with each of the nine values pinned
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd "$here/../../../../.." && pwd)"
step="$1"
build="$2"
out="$3"
procs="${4:-2}"
export GPRS_FUZZ_SHOW=5
table_values="alias_scale_limit_1 alias_scale_limit_inf probing_balance_0 probing_slack_0
  parallel_drift_share_0 parallel_tolerance_share_0.5 parallel_tolerance_share_0.95
  parallel_side_share_0 parallel_skew_units_0"
measured_values="probing_slack_inf probing_slack_1e6 parallel_keep_smaller_index
  parallel_unequal_sides parallel_drift_share_inf parallel_drift_share_0.5
  parallel_tolerance_share_1 parallel_tolerance_share_inf parallel_side_share_inf
  parallel_side_share_0.5 parallel_skew_units_inf parallel_skew_units_4096"
skew_sets=("skew:--skew" "skew_singletons:--skew-singletons" "skew_kept:--skew-kept"
  "skew_columns:--skew --columns" "skew_kept_columns:--skew-kept --columns"
  "skew_singletons_probing:--skew-singletons --probing")
wide_sets=("wide:--probing-wide" "wide_columns:--probing-wide --columns"
  "wide_singletons:--probing-wide --singletons")

case "$step" in
  skew)
    mkdir -p "$out/skew"
    # shellcheck disable=SC2086
    python3 "$here/make_skew_jobs.py" "$build/release/gprs_fuzz" "$out/skew/release" \
      320000000000 150000 "${skew_sets[@]}" -- $table_values > "$out/skew/jobs.txt"
    bash "$here/pool.sh" "$out/skew/jobs.txt" "$procs"
    ;;
  wide)
    mkdir -p "$out/wide"
    # shellcheck disable=SC2086
    python3 "$here/make_skew_jobs.py" "$build/release/gprs_fuzz" "$out/wide/release" \
      330000000000 300000 "${wide_sets[@]}" -- $table_values > "$out/wide/jobs.txt"
    bash "$here/pool.sh" "$out/wide/jobs.txt" "$procs"
    ;;
  skew_out)
    mkdir -p "$out/skew_out"
    # shellcheck disable=SC2086
    python3 "$here/make_skew_jobs.py" "$build/release/gprs_fuzz" "$out/skew_out/release" \
      370000000000 50000 "skew_singletons:--skew-singletons" \
      "skew_kept_columns:--skew-kept --columns" \
      "skew_singletons_probing:--skew-singletons --probing" -- $measured_values \
      > "$out/skew_out/jobs.txt"
    bash "$here/pool.sh" "$out/skew_out/jobs.txt" "$procs"
    ;;
  pins_assert)
    mkdir -p "$out/pins_assert"
    # shellcheck disable=SC2086
    python3 "$here/make_skew_jobs.py" "$build/assert/gprs_fuzz" "$out/pins_assert/assert" \
      340000000000 20000 "${skew_sets[@]}" "${wide_sets[@]}" -- $table_values \
      > "$out/pins_assert/jobs.txt"
    bash "$here/pool.sh" "$out/pins_assert/jobs.txt" "$procs"
    ;;
  switches)
    mkdir -p "$out/switches"
    k=0
    for b in release assert; do
      for kind in "" "--singletons" "--columns" "--probing" "--probing --columns" \
        "--probing --singletons"; do
        name="${b}_$(echo "${kind:-plain}" | tr -d ' ' | sed 's/^--//; s/--/_/g')"
        count=600000
        [ "$b" = assert ] && count=200000
        first=$((350000000000 + k * 1000000000))
        k=$((k + 1))
        if [ -f "$out/switches/$name.txt" ]; then continue; fi
        start=$(date +%s)
        # shellcheck disable=SC2086
        GPRS_FUZZ_LIST=1 bash "$project/tools/run_campaign.sh" "$build/$b/gprs_fuzz" \
          "$out/switches/$name" "$first" "$count" "$procs" $kind --switches \
          > "$out/switches/$name.tmp" 2>&1
        code=$?
        mv "$out/switches/$name.tmp" "$out/switches/$name.txt"
        echo "$(date '+%F %T') $name: exit $code in $(($(date +%s) - start)) s, first seed" \
          "$first, seeds per profile $count, options: $kind --switches," \
          "$(grep -m1 '^models ' "$out/switches/$name.txt" | cut -d' ' -f1-2)" |
          tee -a "$out/switches/log.txt"
      done
    done
    ;;
  *)
    echo "run_attack.sh: no step $step" >&2
    exit 2
    ;;
esac
