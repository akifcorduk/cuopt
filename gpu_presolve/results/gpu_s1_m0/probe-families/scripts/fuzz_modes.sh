#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The exact oracle of tools/gprs_fuzz.cpp on random models under the probe modes: for each
# mode the same seeds in three generator settings (plain, --singletons, --columns), one
# process each. Mode 0 is the engine of the project branch and has to be silent; a failure of
# another mode on the same seeds is then a failure of its probe.
#
#   fuzz_modes.sh <build dir> <out dir> <first seed> <seeds per profile> <label:mode> ...
#
# The build directory holds gprs_fuzz (build_probe.sh with FUZZ=1). Writes
# <out dir>/fuzz_<label>_<setting>.txt and prints the lines "models" and "crush" of each and
# the first lines that report a failure.

set -uo pipefail

build="$1"
out="$2"
first="$3"
count="$4"
shift 4
mkdir -p "$out"
for entry in "$@"; do
  label="${entry%%:*}"
  mode="${entry##*:}"
  pids=()
  for setting in plain singletons columns; do
    option=()
    if [[ "$setting" != plain ]]; then option=("--$setting"); fi
    GPRS_PROBE="$mode" "$build/gprs_fuzz" "$first" "$count" ${option[@]+"${option[@]}"} \
      > "$out/fuzz_${label}_${setting}.txt" 2>&1 &
    pids+=("$!")
  done
  codes=""
  for pid in "${pids[@]}"; do
    wait "$pid"
    codes="$codes $?"
  done
  echo "== $label (mode $mode), seeds $first + $count per profile: exit codes$codes"
  for setting in plain singletons columns; do
    grep -h "^models \|^crush " "$out/fuzz_${label}_${setting}.txt" | sed "s/^/   $setting: /"
    grep -h -i "fail\|assert\|abort" "$out/fuzz_${label}_${setting}.txt" |
      grep -v "^models \|^structure \|^crush " | head -5 | sed "s/^/   $setting ! /"
  done
done
