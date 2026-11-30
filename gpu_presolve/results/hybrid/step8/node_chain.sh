#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds one commit of the fork as m2_hy8 (tools/m2_build.sh of that commit, parts release and
# device with the host tests and the device CTest; skipped when the same commit was built and
# tested so before) and then runs the steps of node_runs.sh. Inside the dev container.
# Usage: node_chain.sh <node tag> <commit> [<step> ...]
set -u -o pipefail
TAG=${1:?usage: node_chain.sh <node tag> <commit> [<step> ...]}
H=${2:?usage: node_chain.sh <node tag> <commit> [<step> ...]}
shift 2
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
mkdir -p "$R"
echo "$(date -u +%FT%TZ) CHAIN_START $H: $* on $(hostname), scratch $(df -h --output=avail "$DEPS" | tail -1)"
git -C "$DEPS/src/v4" fetch -q origin "$H" || exit 1
git -C "$DEPS/src/v4" show "$H:gpu_presolve/tools/m2_build.sh" > "$R/m2_build.sh" || exit 1
rm -f "$R/m2_hy8.ended"
M2_JOBS=${M2_JOBS:-12} M2_OUT=$R bash "$R/m2_build.sh" hy8 "$H" release device \
  > "$R/build_hy8.log" 2>&1
if [ ! -f "$R/m2_hy8.ended" ] || grep -q '[^[:space:]]' "$R/m2_hy8.ended"; then
  echo "$(date -u +%FT%TZ) BUILD_FAILED: $(cat "$R/m2_hy8.ended" 2> /dev/null)"
  exit 1
fi
echo "$(date -u +%FT%TZ) build ended: $(tail -2 "$R/build_hy8.log" | head -1 | cut -c1-200)"
[ $# -eq 0 ] && exit 0
bash "$R/node_runs.sh" "$TAG" "$@"
