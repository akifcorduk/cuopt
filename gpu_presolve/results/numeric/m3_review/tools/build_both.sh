#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Builds the exports named on the command line, one after the other, 3 compile jobs.
set -u
A="${ATTACK_DIR:?the scratch directory of the review}"
for which in "$@"; do
  JOBS=3 GPRS_BUILD_DIR=$A/build_$which bash $A/export_$which/gpu_presolve/build_host_local.sh > $A/build_$which.log 2>&1
  echo "$which exit $?" >> $A/build_both.done
done
