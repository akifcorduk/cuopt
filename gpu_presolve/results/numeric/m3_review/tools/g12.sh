#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# g12.sh <build kind of the new engine: release|assert> <out name>
# G1 and G2 on the 240 and the 17: base release against the tip export in both positions.
set -u
A="${ATTACK_DIR:?the scratch directory of the review}"
bash "$A/export_tip/gpu_presolve/results/numeric/m3/tools/identity_m3.sh" \
  "$A/export_tip/gpu_presolve" "$A/build_base/release/gprs_presolve" \
  "$A/build_tip/$1/gprs_presolve" "$A/$2" > "$A/$2.out" 2>&1
echo "exit $?" >> "$A/$2.out"
