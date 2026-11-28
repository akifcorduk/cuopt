#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype-node", on the GPU node: the assertion
# build of the prototype branch with every switch off (GPRS_BATCH unset) on the 240, the 31, the
# four status instances and the nine, compared with the stored runs of the project branch
# (tools/m0_proto_compare.py: status, hash, sizes and every count).
#
#   m0_pn_asserts.sh [nine|light]   (inside the container; called by m0_pn_node.sh)
#
# One process at a time, one hold of the node lock per set; a hold that was cut continues
# (run_engine.py --skip-done). With the argument "nine": the nine instances above 1e7
# nonzeros, without the lock and at the lowest priority (see below). The project branch has no
# stored run of the assertion build on the nine: there the comparison is with its release run.
# Output: $OUT/asserts/<set>_compare.txt and <set>/summary.json.

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype-node
TOOLS=$SRC/gpu_presolve/tools
OUT=$DEPS/results/gpu_s1_m0/prototype-node/asserts
TOOL=$DEPS/build/m0_prototype-node/assert/gprs_presolve
RESULTS=$SRC/gpu_presolve/results
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  prototype-node)
mkdir -p "$OUT"

say() { echo "$(date -u +%FT%TZ) $*"; }

# run <label> <testbed> <set> <dumps> <stored summary> [only]
run() {
  local label=$1 testbed=$2 set_name=$3 dumps=$4 stored=$5 only=${6:-}
  "${LOCK[@]}" env -u GPRS_BATCH python3 "$TOOLS/run_engine.py" --tool "$TOOL" --jobs 1 \
    --dumps "$dumps" --testbed "$SRC/gpu_presolve/testbed/$testbed" --set "$set_name" --reps 1 \
    --kill-after 1800 --skip-done ${only:+--only "$only"} --out "$OUT/$label" \
    >> "$OUT/$label.log" 2>&1
  local code=$?
  sleep 20
  if [[ -n "$only" ]]; then return "$code"; fi
  python3 "$TOOLS/m0_proto_compare.py" "$stored" "$OUT/$label/summary.json" --only-common \
    > "$OUT/${label}_compare.txt" || code=1
  say "$label: exit code $code, $(sed -n 2p "$OUT/${label}_compare.txt")"
  return "$code"
}

failed=0
if [[ "${1:-}" == light ]]; then
  # The small sets without the lock at the lowest priority (nothing is timed).
  LOCK=(nice -n 19)
fi
if [[ "${1:-}" != nine ]]; then
  run dev31 testbed.json dev "$DEPS/csr_dumps_dev" \
    "$RESULTS/stage1/host/s1c_m1sw/assert_dev/summary.json" || failed=1
  run status4 testbed.json status "$DEPS/csr_dumps_dev" \
    "$RESULTS/stage1/host/s1c_m1sw/assert_status/summary.json" || failed=1
  run bench240 benchmark240.json all "$DEPS/csr_dumps_bench" \
    "$RESULTS/bench240/s1c_m1sw/assert_all/summary.json" || failed=1
  exit "$failed"
fi
# The nine: how long the assertion build takes there is not known, so these runs do not take
# the lock (nothing is timed or built): one process at a time at the lowest priority, each
# killed after 30 minutes.
LOCK=(nice -n 19)
for name in usafa a2864-99blp neos-3740487-motru square47 t11nonreg neos-4332810-sesia dlr2 \
  hawaiiv10-130 neos-4535459-waipa; do
  run large9 testbed.json large "$DEPS/csr_dumps" none "$name" || failed=1
done
run large9 testbed.json large "$DEPS/csr_dumps" \
  "$RESULTS/stage1/host/s1c_m1sw/release_large/summary.json" || failed=1
exit "$failed"
