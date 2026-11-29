#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# build_all.sh <name>...: build_host_local.sh of each export (assertion and release build, 3 jobs),
# tests of both builds run by the build script; one export after the other.
set -uo pipefail
V=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/numeric_hold/verify
for name in "$@"; do
  t0=$SECONDS
  JOBS=3 GPRS_BUILD_DIR="$V/build_$name" bash "$V/export_$name/gpu_presolve/build_host_local.sh" \
    > "$V/logs/build_$name.log" 2>&1
  echo "build $name: exit $? in $((SECONDS - t0)) s" >> "$V/logs/build_all.log"
done
echo "all builds done" >> "$V/logs/build_all.log"
