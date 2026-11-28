#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Milestone M0 of the Stage 1 GPU plan, task "prototype-node", on the GPU node: the strength note
# of the batch form (tools/gprs_strength.cpp: the reduced model of today's order against the
# one of GPRS_BATCH=7, through the original indices) on every instance of the 240, the 31 and
# the nine, and of GPRS_BATCH=7 against 31 (amendments AM-1 and AM-2) on the 31 and the nine.
#
#   m0_pn_strength.sh [light]   (inside the container; called by m0_pn_node.sh)
#
# One JSON file per instance and pair in $OUT/strength/<set>/<instance>.<a>_<b>.json; an
# instance whose file exists is skipped. Nothing is timed. The runs of the 31 and the 240 go
# through the node lock (or, with "light", run without it at the lowest priority); those of the
# nine run without the lock at the lowest priority.

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_prototype-node
OUT=$DEPS/results/gpu_s1_m0/prototype-node/strength
TOOL=$DEPS/build/m0_prototype-node/release/gprs_strength
LOCK=(bash /home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
  prototype-node)

say() { echo "$(date -u +%FT%TZ) $*"; }

# names <testbed> <set>
names() {
  python3 - "$SRC/gpu_presolve/testbed/$1" "$2" << 'EOF'
import json
import sys

testbed = json.load(open(sys.argv[1]))
main = testbed["main"]
sets = {
    "all": main + testbed["status"],
    "dev": [e for e in main if e["where"] == "dev"],
    "large": [e for e in main if e["where"] == "dev-large"],
}
print(" ".join(e["name"] for e in sets[sys.argv[2]]))
EOF
}

# pair <label> <dumps> <a> <b> <instances per hold> <name>...
pair() {
  local label=$1 dumps=$2 a=$3 b=$4 per_hold=$5
  shift 5
  mkdir -p "$OUT/$label"
  local batch=() name
  flush() {
    if ((${#batch[@]} == 0)); then return; fi
    local script=""
    for name in "${batch[@]}"; do
      script+="$TOOL $dumps/$name.csr --a $a --b $b --json $OUT/$label/$name.${a}_$b.json > /dev/null; "
    done
    "${LOCK[@]}" env -u GPRS_BATCH bash -c "$script"
    batch=()
    sleep 20
  }
  for name in "$@"; do
    if [[ -f "$OUT/$label/$name.${a}_$b.json" ]]; then continue; fi
    batch+=("$name")
    if ((${#batch[@]} >= per_hold)); then flush; fi
  done
  flush
  say "$label $a against $b: $(find "$OUT/$label" -name "*.${a}_$b.json" | wc -l) of $# files"
}

read -r -a all240 <<< "$(names benchmark240.json all)"
read -r -a dev31 <<< "$(names testbed.json dev)"
read -r -a large9 <<< "$(names testbed.json large)"
if [[ "${1:-}" == light ]]; then
  # The 31 and the 240 only, without the lock at the lowest priority: nothing is timed, and
  # these runs are small. The files that exist are skipped by a later call.
  LOCK=(nice -n 19)
  pair dev31 "$DEPS/csr_dumps_dev" 0 7 31 "${dev31[@]}"
  pair dev31 "$DEPS/csr_dumps_dev" 7 31 31 "${dev31[@]}"
  pair bench240 "$DEPS/csr_dumps_bench" 0 7 120 "${all240[@]}"
  exit 0
fi
pair dev31 "$DEPS/csr_dumps_dev" 0 7 31 "${dev31[@]}"
pair dev31 "$DEPS/csr_dumps_dev" 7 31 31 "${dev31[@]}"
# The nine: nothing is timed, so these runs do not take the lock: one process at a time at
# the lowest priority.
HELD=("${LOCK[@]}")
LOCK=(nice -n 19)
mkdir -p "$OUT/large9"
for name in "${large9[@]}"; do
  script=""
  for ab in "0 7" "7 31"; do
    read -r a b <<< "$ab"
    if [[ ! -f "$OUT/large9/$name.${a}_$b.json" ]]; then
      script+="$TOOL $DEPS/csr_dumps/$name.csr --a $a --b $b \
--json $OUT/large9/$name.${a}_$b.json > /dev/null; "
    fi
  done
  if [[ -n "$script" ]]; then
    "${LOCK[@]}" env -u GPRS_BATCH bash -c "$script"
    sleep 20
  fi
done
say "large9: $(find "$OUT/large9" -name "*.json" | wc -l) of $((2 * ${#large9[@]})) files"
LOCK=("${HELD[@]}")
pair bench240 "$DEPS/csr_dumps_bench" 0 7 120 "${all240[@]}"
exit 0
