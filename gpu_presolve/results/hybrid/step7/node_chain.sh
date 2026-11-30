#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds one commit of the fork as m2_hy7 with every CTest (tools/m2_build.sh of that commit;
# skipped when the same commit was built and tested so before) and then runs the steps of
# node_runs.sh. Inside the dev container.
# Usage: node_chain.sh <node tag> <commit> [<step> ...]
set -u -o pipefail
TAG=${1:?usage: node_chain.sh <node tag> <commit> [<step> ...]}
H=${2:?usage: node_chain.sh <node tag> <commit> [<step> ...]}
shift 2
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step7
echo "$(date -u +%FT%TZ) CHAIN_START $H: $*"
git -C "$DEPS/src/v4" fetch -q origin "$H" || exit 1
git -C "$DEPS/src/v4" show "$H:gpu_presolve/tools/m2_build.sh" > "$R/m2_build.sh" || exit 1
rm -f "$R/m2_hy7.ended"
M2_OUT=$R bash "$R/m2_build.sh" hy7 "$H" release device > "$R/build_hy7.log" 2>&1
if grep -q '[^[:space:]]' "$R/m2_hy7.ended"; then
  echo "$(date -u +%FT%TZ) BUILD_FAILED: $(cat "$R/m2_hy7.ended")"
  exit 1
fi
echo "$(date -u +%FT%TZ) build ended: $(tail -2 "$R/build_hy7.log" | head -1 | cut -c1-200)"
bash "$R/node_runs.sh" "$TAG" "$@"
