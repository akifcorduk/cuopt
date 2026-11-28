#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Part 1: build of the clean export of 6cfddea0e, both builds, all tests.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
cd "$S/export/gpu_presolve" || exit 1
GPRS_BUILD_DIR="$S/build" JOBS=3 ./build_host_local.sh > "$S/build.log" 2>&1
echo "exit $?" >> "$S/build.log"
