#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# My G4: the eight sets of the gate and eight more that the implementer left out, on my seeds.
A="${ATTACK_DIR:?the scratch directory of the review}"
bash "$A/fuzz_sets.sh" "$A/export_tip/gpu_presolve" "$A/build_base/release/gprs_fuzz" \
  "$A/build_tip/release/gprs_fuzz" "$A/g4_release" 200000 7700000000000 \
  "plain:" "columns:--columns" "singletons:--singletons" "probing_switches:--probing --switches" \
  "skew:--skew" "skew_singletons:--skew-singletons" "skew_kept:--skew-kept" \
  "probing_wide:--probing-wide" \
  "columns_switches:--columns --switches" "singletons_switches:--singletons --switches" \
  "probing:--probing" "columns_probing_switches:--columns --probing --switches" \
  "singletons_columns:--singletons --columns" "skew_singletons_switches:--skew-singletons --switches" \
  "skew_columns:--skew --columns" "probing_wide_switches:--probing-wide --switches" \
  > "$A/g4_release.out" 2>&1
