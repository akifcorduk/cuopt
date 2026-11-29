#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# export.sh <commit> <name>: git archive of gpu_presolve at the commit into attack/export_<name>
set -eu
A="${ATTACK_DIR:?the scratch directory of the review}"
W="${GPRS_REPO:?the repository (its worktree)}"
rm -rf "$A/export_$2"
mkdir -p "$A/export_$2"
git -C "$W" archive "$1" gpu_presolve | tar -x -C "$A/export_$2"
ls "$A/export_$2/gpu_presolve" | head -30
