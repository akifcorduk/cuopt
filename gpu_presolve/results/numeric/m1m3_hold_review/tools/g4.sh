#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# g4.sh: gate G4 on the seeds of the check (first seed 5500000000000 + k * 100000000 for flag
# set k), 200,001 seeds per profile (3,000,015 models), 3 processes: the base and the hold tip
# as it is, release build, eleven flag sets; then the hold tip with --pin implied_band_rounding
# and the merged engine as it is on --skew --columns and --skew-singletons; then the hold tip
# in the assertion build on every set with 66,669 seeds per profile (1,000,035 models).
set -uo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
out="$V/fuzz"
mkdir -p "$out"
log="$V/logs/g4.log"
sets=("plain:" "columns:--columns" "singletons:--singletons" "probing_switches:--probing --switches"
  "skew:--skew" "skew_singletons:--skew-singletons" "skew_kept:--skew-kept"
  "probing_wide:--probing-wide" "skew_columns:--skew --columns"
  "skew_columns_singletons:--skew --columns --singletons" "skew_kept_columns:--skew-kept --columns")
first=5500000000000
one() { # <tag> <binary> <seed> <count> [flags]
  local tag="$1" bin="$2" seed="$3" count="$4"
  shift 4
  if [[ -s "$out/$tag/run.json" ]]; then return; fi
  local t0=$SECONDS
  echo "$(date +%H:%M:%S) $(python3 "$V/scripts/vfuzz.py" run "$bin" "$out/$tag" "$seed" "$count" 3 "$@") in $((SECONDS - t0)) s, first seed $seed, flags '$*'" >> "$log"
}
echo "$(date +%H:%M:%S) start release" >> "$log"
k=0
for set in "${sets[@]}"; do
  name="${set%%:*}"
  read -r -a flags <<< "${set#*:}"
  seed=$((first + k * 100000000))
  k=$((k + 1))
  one "base_$name" "$V/build_base/release/gprs_fuzz" "$seed" 200001 ${flags[@]+"${flags[@]}"}
  one "hold_$name" "$V/build_hold/release/gprs_fuzz" "$seed" 200001 ${flags[@]+"${flags[@]}"}
done
echo "$(date +%H:%M:%S) start pin" >> "$log"
k=0
for set in "${sets[@]}"; do
  name="${set%%:*}"
  read -r -a flags <<< "${set#*:}"
  seed=$((first + k * 100000000))
  k=$((k + 1))
  if [[ "$name" != skew_columns && "$name" != skew_singletons ]]; then continue; fi
  one "merged_$name" "$V/build_merged/release/gprs_fuzz" "$seed" 200001 ${flags[@]+"${flags[@]}"}
  one "holdpin_$name" "$V/build_hold/release/gprs_fuzz" "$seed" 200001 ${flags[@]+"${flags[@]}"} --pin implied_band_rounding
  one "m1_$name" "$V/build_m1/release/gprs_fuzz" "$seed" 200001 ${flags[@]+"${flags[@]}"}
done
echo "$(date +%H:%M:%S) start assert" >> "$log"
k=0
for set in "${sets[@]}"; do
  name="${set%%:*}"
  read -r -a flags <<< "${set#*:}"
  seed=$((first + k * 100000000))
  k=$((k + 1))
  one "holdassert_$name" "$V/build_hold/assert/gprs_fuzz" "$seed" 66669 ${flags[@]+"${flags[@]}"}
done
echo "$(date +%H:%M:%S) end" >> "$log"
