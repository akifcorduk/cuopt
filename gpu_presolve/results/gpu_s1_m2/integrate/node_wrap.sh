#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Waits for the end of node_final2.sh and of node_cxx20.sh (at most 17 minutes), prints the
# logs of all passes as one text, then removes the run records of run_engine.py (the summaries
# and the logs stay) and prints what is left on the scratch.
D=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$D/results/gpu_s1_m2/a
n=0
until { grep -q "second part: exit" $R/node_final2.log && grep -q " end, exit" $R/node_cxx20.log; } ||
  [ $n -ge 204 ]; do
  sleep 5
  n=$((n + 1))
done
echo "#### waited $((n * 5)) s, now $(date -u +%FT%TZ)"
bash $R/node_collect.sh $R $R/a583f98dd $R/6d45e6c59
echo
echo "==== node_cxx20.sh at 6d45e6c59"
cat $R/node_cxx20.log
echo
echo "==== the scratch"
du -sh $R $D/build/m2_a $D/src/m2_a
find $R \( -path "*/ident/*" -o -path "*/hashes/*" -o -path "*/dry_run/*" \) \
  \( -name "*.rep*.json" -o -name "*.rep*.log" \) -delete
rm -rf $D/build/m2_a/attack/*.o $D/build/m2_a/baseh/gpu_presolve
echo "after the run records of run_engine.py are removed:"
du -sh $R $D/build/m2_a $D/src/m2_a
df -h $D | tail -1
ps -u "$(id -u)" -o pid,etime,args | grep "node_\|m2_build\|fold_test\|gprs_" | grep -v grep | cut -c1-120
echo "#### end $(date -u +%FT%TZ)"
