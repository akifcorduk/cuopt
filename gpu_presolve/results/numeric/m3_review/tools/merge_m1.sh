#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# A scratch merge of the engines of M1 (numeric-m1, 2413a9851) and M3 (numeric-m3 tip) over the
# base, file by file with git merge-file (no repository is touched): attack/merge/gpu_presolve
# is the export of M1 with the files that M3 changes merged in. Prints the conflicts per file.
set -u
A="${ATTACK_DIR:?the scratch directory of the review}"
rm -rf "$A/merge/gpu_presolve"
mkdir -p "$A/merge"
cp -R "$A/export_m1/gpu_presolve" "$A/merge/gpu_presolve"
for f in include/gprs/presolve.hpp include/gprs/rules.hpp src/implied.hpp src/presolve.cpp \
  src/rules_singleton_cols.cpp tools/option_flags.hpp tools/gprs_numeric.cpp tools/gprs_fuzz.cpp \
  tools/gprs_ident.cpp tools/switch_values.hpp tools/run_campaign.sh; do
  cp "$A/export_tip/gpu_presolve/$f" "$A/merge/mine.tmp"
  git merge-file -L m3 -L base -L m1 "$A/merge/mine.tmp" "$A/export_base/gpu_presolve/$f" \
    "$A/export_m1/gpu_presolve/$f"
  code=$?
  cp "$A/merge/mine.tmp" "$A/merge/gpu_presolve/$f"
  echo "$f: conflicts $code"
done
rm -f "$A/merge/mine.tmp"
