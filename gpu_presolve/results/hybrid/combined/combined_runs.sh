#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Combined run of hybrid steps 5 and 6 (merged build m2_hy56) on one node, inside the dev
# container. Steps: equal (results of the merged build against step 5's stored results),
# time (three passes, five sides, no hash), highs30 (HiGHS Stage 1 reference on the 30 of the
# 240 from 1e6 nonzeros, plain and with glibc.malloc.hugetlb=1), tables.
# Usage: combined_runs.sh <node tag> [<step> ...]
set -u -o pipefail
TAG=${1:?usage: combined_runs.sh <node tag> [<step> ...]}
shift
STEPS=${*:-equal time highs30 tables}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/combined
B=$DEPS/build/m2_hy56
SRC=$DEPS/src/m2_hy56
HOST=$B/release/gprs_presolve
DEVICE=$B/device/gprs_presolve_device
HYBRID=$DEVICE,--state-build,device,--start-filters
ROUNDS=$HYBRID,--device-rounds
ROUNDS4=$ROUNDS,--no-device-doubleton,--no-device-singleton-cols,--device-continuous-min-entries,8
SETS="nine=$DEPS/csr_dumps dev=$DEPS/csr_dumps_dev bench=$DEPS/csr_dumps_bench"
DIAG2=$DEPS/build/baseline_diag2/baseline_tool
NEW=simple_probing,dual_fixing_substitution,implied_equations,implied_integer_conversion
OFF=probing,enumeration,clique_substitutions,clique_merging,implied_integers,aggregator,sparsify,fourier_motzkin,strengthen_inequalities,dominated_columns,parallel_columns,$NEW

say() { echo "$(date -u +%FT%TZ) $*"; }
run() { python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" "$@"; }
reference() {
  python3 "$SRC/gpu_presolve/baseline/run_baseline.py" --tool "$DIAG2" --jobs 1 --skip-done \
    --env "HIGHS_DIAG_OFF=$OFF" --presolve-rule-off 9175456 "$@"
}
step() {
  local name=$1 code
  shift
  if [ -f "$R/$TAG.$name.done" ]; then say "$name: done before"; return 0; fi
  say "$name: start on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  "$@"
  code=$?
  [ "$code" -eq 0 ] && touch "$R/$TAG.$name.done"
  say "$name: end, exit $code"
}
equal() {
  # shellcheck disable=SC2086
  run --out "$R/equal_$TAG" --passes 1 --jobs 4 --side "rounds=$ROUNDS" $SETS || return 1
  python3 - "$R/equal_$TAG" "$DEPS/results/hybrid/step5/det_f1" <<'PY' | tee "$R/equal_$TAG.txt"
import json, pathlib, sys
new, old = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
def key(r):
    return (r.get("status"), json.dumps(r.get("reduced"), sort_keys=True), r.get("hash"), r.get("exit_code"))
n = same = 0
for f in sorted(new.glob("pass1/*/*.rounds.json")):
    g = old / "pass1" / f.parent.name / f.name
    n += 1
    if not g.is_file():
        print("DIFF", f.parent.name, f.name, "no stored result")
        continue
    a, b = json.load(open(f)), json.load(open(g))
    if key(a) == key(b):
        same += 1
    else:
        print("DIFF", f.parent.name, f.name, key(a), key(b))
print("EQUAL %d of %d (status, reduced sizes, hash, exit code; merged build against step 5)" % (same, n))
PY
}
timed() {
  # shellcheck disable=SC2086
  run --out "$R/time_$TAG" --passes 3 --jobs 1 --side "cpu=$HOST,--no-hash" \
    --side "cpu_huge=$HOST,--huge-pages,--no-hash" --side "hybrid=$HYBRID,--no-hash" \
    --side "rounds4=$ROUNDS4,--no-hash" --side "rounds=$ROUNDS,--no-hash" $SETS
}
highs30() {
  local names
  names=$(python3 -c "
import json, sys
t = json.load(open(sys.argv[1]))
print(','.join(e['name'] for e in t['main'] + t['status'] if e.get('nnz', 0) >= 1000000))
" "$SRC/gpu_presolve/testbed/benchmark240.json")
  reference --testbed "$SRC/gpu_presolve/testbed/benchmark240.json" --set all --variant stage1c \
    --time-limit 900 --only "$names" --out "$R/highs_$TAG/bench_large_plain" || return 1
  reference --env GLIBC_TUNABLES=glibc.malloc.hugetlb=1 \
    --testbed "$SRC/gpu_presolve/testbed/benchmark240.json" --set all --variant stage1c \
    --time-limit 900 --only "$names" --out "$R/highs_$TAG/bench_large_tunable"
}
tables() {
  python3 "$SRC/gpu_presolve/tools/hybrid_step5_table.py" "$R/time_$TAG" "$R/final_$TAG" \
    --highs "nine=$R/highs_$TAG/nine_tunable/summary.csv" \
    --highs "bench=$R/highs_$TAG/bench_large_tunable/summary.csv" > /dev/null
}

mkdir -p "$R"
say "waiting for the build m2_hy56"
until [ -f "$R/m2_hy56.ended" ]; do sleep 20; done
if grep -q '[^[:space:]]' "$R/m2_hy56.ended"; then say "build failed: $(cat "$R/m2_hy56.ended")"; exit 1; fi
say "build ended: $(grep -E 'tests|passed' "$R/m2_hy56.txt" | head -6 | tr '\n' ';' | cut -c1-300)"
for name in $STEPS; do
  case "$name" in
    equal) step equal equal ;;
    time) step time timed ;;
    highs30) step highs30 highs30 ;;
    tables) step tables tables ;;
    *) say "unknown step $name" ;;
  esac
done
say "ALL_STEPS_ENDED"
