#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# M0 probe "state without history": the checks beside the instance runs, one process at a
# time.
#
#   mac_checks.sh <build dir of build_host_local.sh> <probe_bits binary> <out dir> <what>...
#
# what:
#   bits    probe_bits on six seeds, 2,000 operations each, in four settings of the switches
#   tests   gprs_tests of the release build under every switch: the number of tests that fail
#   fuzz    gprs_fuzz (the exact oracle, the second presolve, the structure check) under every
#           switch: 100,000 seeds per profile without a profile option, with --singletons and
#           with --columns
# Environment: FUZZ_SEEDS (default 100000).

set -u -o pipefail

build="${1:?usage: mac_checks.sh <build dir> <probe_bits> <out dir> <what>...}"
bits="${2:?}"
out="${3:?}"
shift 3
mkdir -p "$out"
seeds="${FUZZ_SEEDS:-100000}"

modes=(
  "base"
  "act_lazy GPRS_PROBE_ACT=lazy"
  "act_lazyrow GPRS_PROBE_ACT=lazyrow"
  "lists_scan GPRS_PROBE_LISTS=scan"
  "lists_sort GPRS_PROBE_LISTS=sort"
  "rowsums GPRS_PROBE_ROWSUMS=lanes"
  "storage GPRS_PROBE_STORAGE=sorted"
  "all GPRS_PROBE_ACT=lazy GPRS_PROBE_LISTS=scan GPRS_PROBE_ROWSUMS=lanes GPRS_PROBE_STORAGE=sorted"
)

for what in "$@"; do
  case "$what" in
    bits)
      for setting in "GPRS_PROBE_ACT=lazy GPRS_PROBE_ROWSUMS=lanes GPRS_PROBE_STORAGE=sorted" \
        "GPRS_PROBE_ACT=lazyrow GPRS_PROBE_ROWSUMS=lanes" "GPRS_PROBE_ACT=lazy" \
        "GPRS_PROBE_STORAGE=sorted"; do
        for seed in 1 2 3 4 5 6; do
          # shellcheck disable=SC2086
          echo "== $setting, seed $seed: $(env $setting "$bits" "$seed" 2000 2>&1 | tr '\n' ' ')"
        done
      done > "$out/bits.txt"
      grep -c "ok, 0 failures" "$out/bits.txt"
      ;;
    tests)
      for mode in "${modes[@]}"; do
        name="${mode%% *}"
        setting="${mode#"$name"}"
        # shellcheck disable=SC2086
        env $setting "$build/release/gprs_tests" > "$out/tests.$name.txt" 2>&1
        echo "$name: $(tail -1 "$out/tests.$name.txt"); failed: $(grep -c '^FAIL' "$out/tests.$name.txt")"
      done > "$out/tests.txt"
      cat "$out/tests.txt"
      ;;
    fuzz)
      for mode in "${modes[@]}"; do
        name="${mode%% *}"
        setting="${mode#"$name"}"
        for variant in "" "--singletons" "--columns"; do
          # shellcheck disable=SC2086
          env $setting "$build/release/gprs_fuzz" 1 "$seeds" $variant \
            > "$out/fuzz.$name.${variant#--}.txt" 2>&1
          echo "$name ${variant:-plain}: exit $?, $(grep '^models' "$out/fuzz.$name.${variant#--}.txt" | cut -d'|' -f1)"
        done
      done > "$out/fuzz.txt"
      cat "$out/fuzz.txt"
      ;;
  esac
done
