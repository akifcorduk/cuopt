#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The M0 time model from its inputs, in order. Plain Python 3, no packages, a few seconds.
# Writes gpu_presolve/results/gpu_s1_m0/model/*.txt, *.json and *.csv.
set -euo pipefail
cd "$(dirname "$0")"
for script in fit_inputs model thresholds gates criteria check_model inventory; do
  python3 "${script}.py" > /dev/null
  echo "done: ${script}.py"
done
