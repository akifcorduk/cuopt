#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The assertion build of the final export on the eight flag sets that the implementer left out,
# the seeds of run_fuzz_release.sh (sets 8 to 15), 200000 seeds per profile, two processes.
A="${ATTACK_DIR:?the scratch directory of the review}"
PROCS=2 bash "$A/fuzz_sets.sh" "$A/export_final/gpu_presolve" "" \
  "$A/build_final/assert/gprs_fuzz" "$A/g4_assert" 200000 7700800000000 \
  "columns_switches:--columns --switches" "singletons_switches:--singletons --switches" \
  "probing:--probing" "columns_probing_switches:--columns --probing --switches" \
  "singletons_columns:--singletons --columns" "skew_singletons_switches:--skew-singletons --switches" \
  "skew_columns:--skew --columns" "probing_wide_switches:--probing-wide --switches" \
  > "$A/g4_assert.out" 2>&1
for name in columns_switches singletons_switches probing columns_probing_switches \
  singletons_columns skew_singletons_switches skew_columns probing_wide_switches; do
  grep -h "^LIST " "$A/g4_assert/${name}_new"/part.*.txt | awk '{print $2, $3}' | sort > "$A/g4_assert/$name.list"
  grep -h "^LIST " "$A/g4_release/${name}_new"/part.*.txt | awk '{print $2, $3}' | sort > "$A/g4_assert/$name.release.list"
  if cmp -s "$A/g4_assert/$name.list" "$A/g4_assert/$name.release.list"; then same="the same seeds"; else same="DIFFER"; fi
  echo "$name: failures $(wc -l < "$A/g4_assert/$name.list") assert, $(wc -l < "$A/g4_assert/$name.release.list") release, $same; $(grep -c -i "assert" "$A/g4_assert/${name}_new.txt") lines with 'assert'; $(grep "^crush test" "$A/g4_assert/${name}_new.txt" | sed 's/.*| //')"
done
