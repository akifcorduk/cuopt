#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# HiGHS Stage 1 reference (build diag2, variant stage1c_large) on the nine, one pass each:
# plain, then with glibc.malloc.hugetlb=1. Usage: highs_nine.sh <node tag>
set -u -o pipefail
TAG=${1:?}
D=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$D/src/m2_hy6/gpu_presolve
R=$D/results/hybrid/combined/highs_$TAG
NEW=simple_probing,dual_fixing_substitution,implied_equations,implied_integer_conversion
OFF=probing,enumeration,clique_substitutions,clique_merging,implied_integers,aggregator,sparsify,fourier_motzkin,strengthen_inequalities,dominated_columns,parallel_columns,$NEW
ref() {
  python3 "$SRC/baseline/run_baseline.py" --tool "$D/build/baseline_diag2/baseline_tool" --jobs 1 \
    --skip-done --env "HIGHS_DIAG_OFF=$OFF" --presolve-rule-off 9175456 \
    --testbed "$SRC/testbed/testbed.json" --set large --variant stage1c_large --time-limit 3600 "$@"
}
mkdir -p "$R"
echo "$(date '+%F %T') STARTED on $(hostname) load $(cut -d' ' -f1-3 /proc/loadavg)"
ref --out "$R/nine_plain"
echo "$(date '+%F %T') plain ended rc=$? load $(cut -d' ' -f1-3 /proc/loadavg)"
ref --env GLIBC_TUNABLES=glibc.malloc.hugetlb=1 --out "$R/nine_tunable"
echo "$(date '+%F %T') tunable ended rc=$? load $(cut -d' ' -f1-3 /proc/loadavg)"
echo ALL_ENDED
