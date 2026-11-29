#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Prints the logs of the node checks of gpu-m2/a as one text. node_collect.sh [<result dir> ...]
D=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$D/results/gpu_s1_m2/a
short() { sed -e "s#$D/##g" "$@"; }
echo "The merged M2 branch gpu-m2/a on the node viking-prod-218, slot a (container $(hostname), $(nproc) CPUs,"
echo "$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader)), 2026-11-29, times in UTC. No node lock."
echo "Paths are below $D."
echo
echo "== tools/m2_build.sh a <commit>: the lines of every start"
for f in $R/build1.log $R/build2.log $R/node_final.log $R/node_final2.log; do
  [[ -f $f ]] || continue
  echo "-- $(basename $f)"
  short $f | grep -v "^CMakeFiles\|^: &&\|^FAILED\|x86_64-conda-linux-gnu-c++" | cut -c1-400
done
echo
echo "== the report of the builds (m2_a.txt) without checksums and compile lines"
short $R/m2_a.txt | grep -v "^  sha256 \|^  compile "
for dir in "$@"; do
  [[ -d $dir ]] || continue
  echo
  echo "==== results in $(short <<< "$dir")"
  # shellcheck disable=SC2043
  for f in node_checks.log; do [[ -f $dir/$f ]] && { echo "-- $f"; short $dir/$f; }; done
  echo "-- fold_test --dumps, 3 launches of every variant per instance (run_kernel_dumps.sh): totals"
  for f in $dir/dumps/*.totals.txt; do
    [[ -f $f ]] || continue
    echo "$(basename $f .totals.txt):"
    short $f
  done
  for f in memory bench tools ident attack big baseh dryrun hashes asan; do
    [[ -f $dir/$f.log ]] || continue
    echo "-- $f.log"
    case $f in
      bench) short $dir/$f.log | grep "^bench\|^fault\|runs equal\|nonzeros$\|^host (" | cut -c1-200 ;;
      attack) short $dir/$f.log | grep -v "^compile:\|^link:" | cut -c1-300 | tail -40 ;;
      dryrun) short $dir/$f.log | grep "^\$ \|^-- exit\|steps," | cut -c1-260 ;;
      tools) short $dir/$f.log | cut -c1-260 ;;
      *) short $dir/$f.log | cut -c1-400 ;;
    esac
  done
  for f in $dir/state_build_test.*.txt; do
    [[ -f $f ]] && echo "$(basename $f): $(tail -1 $f)"
  done
  for f in $dir/attack_models.txt $dir/attack_dumps.*.txt; do
    [[ -f $f ]] && echo "$(basename $f): $(tail -2 $f | cut -c1-400 | tr '\n' ' ')"
  done
done
