#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype-node", on the GPU node: the steps of the
# batch run (GPRS_BATCH=7) of every instance of the 240, the 31 and the nine, as one file per set
# that the time model can read (tools/m0_pn_steps.py: one line per step).
#
#   m0_pn_steps.sh              (inside the container; called by m0_pn_node.sh)
#
# Two runs of the trace build per set, one process at a time, each one hold of the node lock
# (the nine: both runs of one instance per hold; a hold that was cut continues): trace level 1 for the
# seconds and level 2 for the live sizes
# of the lists. Both also write the index of the batch steps of the row rules and of propagation
# (GPRS_STEP_DUMP with GPRS_STEP_SELECT=none: no step file, the index only).
# Output: $OUT/steps/steps_<bench240|dev31|large9>.csv and steps_<set>_summary.txt.

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype-node
TOOLS=$SRC/gpu_presolve/tools
OUT=$DEPS/results/gpu_s1_m0/prototype-node/steps
TRACE=$DEPS/build/m0_prototype-node/trace/gprs_presolve
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  prototype-node)
MODE="${MODE:-7}"
mkdir -p "$OUT/work"

say() { echo "$(date -u +%FT%TZ) $*"; }

# run <label> <testbed> <set> <dumps> <level> [only]
run() {
  local label=$1 testbed=$2 set_name=$3 dumps=$4 level=$5 only=${6:-}
  mkdir -p "$OUT/work/$label/index$level"
  "${LOCK[@]}" env GPRS_BATCH="$MODE" GPRS_TRACE="$level" \
    GPRS_STEP_DUMP="$OUT/work/$label/index$level" GPRS_STEP_SELECT=none \
    python3 "$TOOLS/run_engine.py" --tool "$TRACE" --jobs 1 --dumps "$dumps" \
    --testbed "$SRC/gpu_presolve/testbed/$testbed" --set "$set_name" --reps 1 --skip-done \
    ${only:+--only "$only"} --out "$OUT/work/$label/l$level" >> "$OUT/work/$label.l$level.log" 2>&1
  local code=$?
  say "$label level $level $only: exit code $code, $(tail -1 "$OUT/work/$label.l$level.log")"
  sleep 20
  return "$code"
}

failed=0
host="$(hostname), $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg)"
for spec in "bench240 benchmark240.json all csr_dumps_bench" "dev31 testbed.json dev csr_dumps_dev" \
  "large9 testbed.json large csr_dumps"; do
  read -r label testbed set_name dumps <<< "$spec"
  if [[ "$label" == large9 ]]; then
    # Both levels of one instance in one hold of the lock; the two calls below then only write
    # the summaries.
    for name in usafa a2864-99blp neos-3740487-motru square47 t11nonreg neos-4332810-sesia dlr2 \
      hawaiiv10-130 neos-4535459-waipa; do
      script=""
      for level in 1 2; do
        mkdir -p "$OUT/work/$label/index$level"
        script+="GPRS_TRACE=$level GPRS_STEP_DUMP=$OUT/work/$label/index$level \
python3 $TOOLS/run_engine.py --tool $TRACE --jobs 1 --dumps $DEPS/$dumps \
--testbed $SRC/gpu_presolve/testbed/$testbed --set $set_name --reps 1 --skip-done --only $name \
--out $OUT/work/$label/l$level >> $OUT/work/$label.l$level.log 2>&1; "
      done
      "${LOCK[@]}" env GPRS_BATCH="$MODE" GPRS_STEP_SELECT=none bash -c "$script"
      say "$label $name: $(tail -1 "$OUT/work/$label.l1.log"); $(tail -1 "$OUT/work/$label.l2.log")"
      sleep 20
    done
  fi
  run "$label" "$testbed" "$set_name" "$DEPS/$dumps" 1 || failed=1
  run "$label" "$testbed" "$set_name" "$DEPS/$dumps" 2 || failed=1
  python3 "$TOOLS/m0_pn_steps.py" "$OUT/work/$label" "$OUT/steps_$label.csv" \
    --note "GPRS_BATCH=$MODE, node $host" > "$OUT/steps_${label}_summary.txt" || failed=1
  say "$label: $(head -1 "$OUT/steps_${label}_summary.txt")"
done
exit "$failed"
