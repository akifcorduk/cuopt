#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# HiGHS Stage 1 reference on the 210 instances of the 240 below 1e6 nonzeros (the 30 above are
# stored), with glibc.malloc.hugetlb=1 and plain, one pass each, one job.
set -u -o pipefail
TAG=${1:?usage: highs240.sh <node tag>}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/combined
SRC=$DEPS/src/m2_hy56
DIAG2=$DEPS/build/baseline_diag2/baseline_tool
NEW=simple_probing,dual_fixing_substitution,implied_equations,implied_integer_conversion
OFF=probing,enumeration,clique_substitutions,clique_merging,implied_integers,aggregator,sparsify,fourier_motzkin,strengthen_inequalities,dominated_columns,parallel_columns,$NEW
say() { echo "$(date -u +%FT%TZ) $*"; }
reference() {
  python3 "$SRC/gpu_presolve/baseline/run_baseline.py" --tool "$DIAG2" --jobs 1 --skip-done \
    --env "HIGHS_DIAG_OFF=$OFF" --presolve-rule-off 9175456 "$@"
}
names=$(python3 -c "
import json, sys
t = json.load(open(sys.argv[1]))
print(','.join(e['name'] for e in t['main'] + t['status'] if e.get('nnz', 0) < 1000000))
" "$SRC/gpu_presolve/testbed/benchmark240.json")
say "HIGHS240_START on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), $(echo "$names" | tr ',' '\n' | wc -l) instances"
reference --env GLIBC_TUNABLES=glibc.malloc.hugetlb=1 \
  --testbed "$SRC/gpu_presolve/testbed/benchmark240.json" --set all --variant stage1c \
  --time-limit 900 --only "$names" --out "$R/highs_$TAG/bench_small_tunable"
say "tunable: exit $?"
reference --testbed "$SRC/gpu_presolve/testbed/benchmark240.json" --set all --variant stage1c \
  --time-limit 900 --only "$names" --out "$R/highs_$TAG/bench_small_plain"
say "plain: exit $?"
say "HIGHS240_ENDED"
