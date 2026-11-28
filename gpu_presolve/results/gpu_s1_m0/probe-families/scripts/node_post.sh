#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# After node_runs.sh: splits the runs of the 35 dumps of csr_dumps_dev into the 31 testbed
# instances below 1e7 nonzeros (dev31) and the status instances (status4), compares every
# mode with its base on dev31, status4 and the nine (large9) for the kinds that were run, and
# writes the strength notes of the instances whose hash differs (gprs_strength of the node
# build, two presolves per instance). Run it under the node lock: the strength notes of the
# nine take engine time.
#
#   node_post.sh <results dir of node_runs.sh> <build dir>
#
# Environment: STRENGTH (0: the comparisons alone, which need no dumps and run anywhere on the
# fetched runs), PAIRS (the comparisons to make, as label:mode[:base label:base mode] ...;
# default: all).
#
# Writes <results dir>/post: the split runs, cmp_*.json and .txt, strength_*.jsonl.

set -u -o pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
results="$1"
build="$2"
post="$results/post"
mkdir -p "$post"

python3 "$here/split_sets.py" "$results" "$post" "$root/testbed/testbed.json"
cp "$results"/large9_*.jsonl "$post"/ 2> /dev/null

# label:mode[:base label:base mode]
pairs="p1_leaders:1 p1_keep_larger:16385 p2_alias:2 p3_singleton:4 p4_tightening:8 all4:15"
pairs="$pairs p5_c4:232 p5_fused:248 p5_fused:248:p5_c4:232 p5_fused_dual:8440:p5_fused:248"
pairs="${PAIRS:-$pairs}"
for pair in $pairs; do
  IFS=':' read -r label mode base base_mode <<< "$pair"
  base="${base:-base}"
  base_mode="${base_mode:-0}"
  for set in dev31 status4 large9; do
    compared=0
    for kind in default primal; do
      a="$post/${set}_${kind}_${base}.jsonl"
      b="$post/${set}_${kind}_${label}.jsonl"
      if [[ ! -f "$a" || ! -f "$b" ]]; then continue; fi
      python3 "$here/compare_modes.py" "$a" "$b" \
        --label "$label (mode $mode) against $base, $set, $kind, node" \
        --json "$post/cmp_${set}_${kind}_${label}_vs_${base}.json" \
        > "$post/cmp_${set}_${kind}_${label}_vs_${base}.txt"
      compared=1
    done
    if ((compared == 0)) || [[ "${STRENGTH:-1}" == 0 ]]; then continue; fi
    dumps="$DEPS/csr_dumps_dev"
    if [[ "$set" == large9 ]]; then dumps="$DEPS/csr_dumps"; fi
    python3 "$here/strength_notes.py" --tool "$build/gprs_strength" --runs "$post" \
      --label "$label" --mode "$mode" --base-label "$base" --base-mode "$base_mode" \
      --sets "$set" --dumps-of "$set=$dumps" --jobs 3 | cut -c1-600
  done
done
