#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Restartable driver of the second node pass. Three parts, each skipped when it is done:
# 1. the strength notes of the first pass (node_runs.sh without a tag, engine sources of commit
#    9e2c503f3, its build in build/m0_probe-families), one locked command per comparison;
# 2. the modes whose code changed after the first pass and the base, from the checked-out
#    commit, into results/.../probe-families/final (node_runs.sh with RUN_TAG=final);
# 3. the comparisons and strength notes of that pass.
# Every locked command takes a few minutes at most.
#
#   node_final.sh

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_probe-families/gpu_presolve
BUILD=$DEPS/build/m0_probe-families
OUT=$DEPS/results/gpu_s1_m0/probe-families
LOCK=/home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
scripts=$SRC/results/gpu_s1_m0/probe-families/scripts

say() { echo "$(date -u +%FT%TZ) $*"; }

# post <results dir> <build dir> <pair> ...
post() {
  local results="$1" build="$2" pair
  shift 2
  mkdir -p "$results/post_done"
  for pair in "$@"; do
    if [[ -f "$results/post_done/$pair" ]]; then continue; fi
    say "post $results $pair"
    if bash "$LOCK" probe-families env PAIRS="$pair" bash "$scripts/node_post.sh" "$results" \
      "$build" >> "$results/post.log" 2>&1; then
      touch "$results/post_done/$pair"
    else
      say "post $pair failed"
    fi
  done
}

say "node_final start: $(hostname), $(nproc) cpus, commit $(git -C "$SRC" rev-parse HEAD)"
post "$OUT" "$BUILD" p1_leaders:1 p2_alias:2 p3_singleton:4 p4_tightening:8 all4:15 p5_c4:232 \
  p5_fused:248 p5_fused:248:p5_c4:232

RUN_TAG=final \
  MODES="base:0 p1_leaders:1 p1_keep_larger:16385 all4:15 p5_c4:232 p5_fused:248 p5_fused_dual:8440" \
  bash "$scripts/node_runs.sh"

post "$OUT/final" "$BUILD/final" p1_leaders:1 p1_keep_larger:16385 all4:15 p5_c4:232 \
  p5_fused:248 p5_fused_dual:8440:p5_fused:248
say "node_final end"
