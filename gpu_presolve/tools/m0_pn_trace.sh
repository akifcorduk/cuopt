#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype-node", on the GPU node: the instrumented
# engine (compile flag GPRS_TRACE, today's order, GPRS_BATCH unset) on the 31 testbed instances
# below 1e7 nonzeros and on the nine above, and the tables of the measurement step for both
# (analysis/gpu_s1_measure): width, depth, share of the first call, sizes of the lists.
#
#   m0_pn_trace.sh              (inside the container; called by m0_pn_node.sh)
#
# Level 1 gives the seconds (three repetitions on the 31, one on the nine; one process at a
# time) and runs under the node lock, one hold per set. Level 2 gives the footprints of the
# findings: counts only, so it runs without the lock at the lowest priority. A run that was
# cut continues (run_engine.py --skip-done).
# Output: $OUT/trace/<dev31|large9>_{calls,generations,parts,instances}.csv, _tables.txt,
# _extra_tables.txt and _compare.txt (the level 2 run against the stored run of the project
# branch: the trace must not change a result).

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype-node
TOOLS=$SRC/gpu_presolve/tools
MEASURE=$SRC/gpu_presolve/analysis/gpu_s1_measure
OUT=$DEPS/results/gpu_s1_m0/prototype-node/trace
TRACE=$DEPS/build/m0_prototype-node/trace/gprs_presolve
TESTBED=$SRC/gpu_presolve/testbed/testbed.json
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  prototype-node)
mkdir -p "$OUT/work"

say() { echo "$(date -u +%FT%TZ) $*"; }

# run <label> <set> <dumps> <level> <reps> [only]
run() {
  local label=$1 set_name=$2 dumps=$3 level=$4 reps=$5 only=${6:-}
  "${LOCK[@]}" env -u GPRS_BATCH GPRS_TRACE="$level" python3 "$TOOLS/run_engine.py" \
    --tool "$TRACE" --jobs 1 --dumps "$dumps" --testbed "$TESTBED" --set "$set_name" \
    --reps "$reps" --skip-done ${only:+--only "$only"} --out "$OUT/work/$label/l$level" \
    >> "$OUT/work/$label.l$level.log" 2>&1
  local code=$?
  say "$label level $level $only: exit code $code, $(tail -1 "$OUT/work/$label.l$level.log")"
  sleep 20
  return "$code"
}

# tables <label> <stored summary> <heading> <repetitions of level 1>
tables() {
  local label=$1 stored=$2 heading=$3 reps=$4
  (cd "$OUT" && python3 "$MEASURE/parse_traces.py" "work/$label/l1" "work/$label/l2" "${label}_" &&
    python3 "$MEASURE/analyse.py" "work/$label/l1" "work/$label/l2" "$heading" "${label}_" &&
    python3 "$MEASURE/extra_tables.py" "${label}_" > "${label}_extra_tables.txt") \
    > "$OUT/work/$label.tables.log" 2>&1 || return 1
  # analyse.py names the machine of the measurement step in its heading.
  sed -i "s|^Seconds are of this machine (Apple M3 Pro.*|Seconds are of the node ($host), \
release build with the trace compiled in, one process at a time, the smallest of $reps \
repetitions per record (call, list, part).|" "$OUT/${label}_tables.txt"
  python3 "$TOOLS/m0_proto_compare.py" "$stored" "$OUT/work/$label/l2/summary.json" \
    --only-common > "$OUT/${label}_compare.txt"
  local code=$?
  say "$label: $(sed -n 2p "$OUT/${label}_compare.txt")"
  return "$code"
}

failed=0
host="$(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
HELD=("${LOCK[@]}")
FREE=(nice -n 19)
# The 31: stored once both summaries exist (the runs of an earlier start are kept whatever the
# tools directory has become since).
if [[ ! -f "$OUT/work/dev31/l1/summary.json" || ! -f "$OUT/work/dev31/l2/summary.json" ]]; then
  LOCK=("${HELD[@]}")
  run dev31 dev "$DEPS/csr_dumps_dev" 1 3 || failed=1
  LOCK=("${FREE[@]}")
  run dev31 dev "$DEPS/csr_dumps_dev" 2 1 || failed=1
fi
tables dev31 "$SRC/gpu_presolve/results/stage1/host/s1c_m1sw/release_dev/summary.json" \
  "the 31 testbed instances below 1e7 nonzeros, node $host" 3 || failed=1
# The nine. Level 1, the seconds: one hold of the lock for all nine (about three minutes).
# Level 2, counts only: without the lock at the lowest priority.
LOCK=("${HELD[@]}")
run large9 large "$DEPS/csr_dumps" 1 1 || failed=1
LOCK=("${FREE[@]}")
run large9 large "$DEPS/csr_dumps" 2 1 || failed=1
tables large9 "$SRC/gpu_presolve/results/stage1/host/s1c_m1sw/release_large/summary.json" \
  "the nine testbed instances above 1e7 nonzeros, node $host" 1 || failed=1
exit "$failed"
