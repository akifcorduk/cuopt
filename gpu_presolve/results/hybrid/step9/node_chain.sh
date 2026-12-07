#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Hybrid step 9 (the implied side of a ranged row, options_t::implied_sides) on one node,
# inside the dev container. Builds one commit of the fork as m2_hy13 (tools/m2_build.sh of that
# commit: parts release and device with the host tests and the device CTest) and runs the
# steps of node_runs.sh of that commit.
# Usage: node_chain.sh <node tag> <commit> [<step> ...]
set -u -o pipefail
TAG=${1:?usage: node_chain.sh <node tag> <commit> [<step> ...]}
H=${2:?usage: node_chain.sh <node tag> <commit> [<step> ...]}
shift 2
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step9
mkdir -p "$R"
say() { echo "$(date -u +%FT%TZ) $*"; }
say "CHAIN_START $H: $* on $(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg), scratch $(df -h --output=avail "$DEPS" | tail -1)"
git -C "$DEPS/src/v4" fetch -q origin "$H" || {
  say "CHAIN_FAILED fetch"
  exit 1
}
for f in tools/m2_build.sh results/hybrid/step9/node_runs.sh results/hybrid/step9/step9_equal.py \
  results/hybrid/step9/step9_sizes.py results/hybrid/step9/step9_table.py; do
  git -C "$DEPS/src/v4" show "$H:gpu_presolve/$f" > "$R/$(basename "$f")" || {
    say "CHAIN_FAILED show $f"
    exit 1
  }
done
rm -f "$R/m2_hy13.ended"
M2_JOBS=${M2_JOBS:-12} M2_OUT=$R bash "$R/m2_build.sh" hy13 "$H" release device \
  > "$R/build_hy13.log" 2>&1
if [ ! -f "$R/m2_hy13.ended" ] || grep -q '[^[:space:]]' "$R/m2_hy13.ended"; then
  say "CHAIN_FAILED build: $(cat "$R/m2_hy13.ended" 2> /dev/null)"
  grep -a "FAILED\|error" "$R/build_hy13.log" | head -20
  exit 1
fi
grep -a "^20.*m2_hy13 \(release\|device\):" "$R/build_hy13.log" | cut -c1-220
say "MILESTONE build"
[ $# -eq 0 ] && exit 0
bash "$R/node_runs.sh" "$TAG" "$@"
