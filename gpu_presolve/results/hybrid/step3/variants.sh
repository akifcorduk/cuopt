#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The other paths of the device start filters on a few dumps (on the node, inside the dev
# container; results only): per dump and variant one line with who built the state, who gave
# the filters, the comparison of the masks and keys with the host's (--check-filters) and
# whether the reduced model is that of the CPU tool with the same rule flags and
# --start-filters.
#   default      the hybrid as timed
#   fallback     --byte-budget 1: the device refuses the build, the host builds and filters
#   host-source  --filter-source host
#   managed      --memory-path managed
#   plain-memory --no-huge-pages --host-arrays zero_filled
#   exact        --exact-parallel-rows (the keys over all free entries)
#   no-keys      --off parallel_rows (no key, no sort)
#   primal       --primal-only (no filter of dual fixing)
# Usage: variants.sh <dump name> ...

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
B=$DEPS/build/m2_hy3
T=$DEPS/results/hybrid/step3/variants
mkdir -p "$T"

one() {
  local name=$1 variant=$2 dump=$3
  shift 3
  local rule_flags=() device_flags=()
  for flag in "$@"; do
    case "$flag" in
      --exact-parallel-rows | --primal-only | --off | parallel_rows) rule_flags+=("$flag") ;;
    esac
    device_flags+=("$flag")
  done
  "$B/release/gprs_presolve" "$dump" --start-filters "${rule_flags[@]}" \
    --json "$T/$name.$variant.cpu.json" > /dev/null 2>&1
  "$B/device/gprs_presolve_device" "$dump" --state-build device --start-filters --check-filters \
    "${device_flags[@]}" --json "$T/$name.$variant.dev.json" > /dev/null 2>&1
  python3 - "$T/$name.$variant.cpu.json" "$T/$name.$variant.dev.json" "$name" "$variant" << 'EOF'
import json
import sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
check = b["filters"]["check"]
same = (a["status"], a["reduced"], a["hash"]) == (b["status"], b["reduced"], b["hash"])
print("%-22s %-12s built by %-17s (%s) filters %-6s masks and keys %-9s result equal to the CPU tool: %s"
      % (sys.argv[3], sys.argv[4], b["state_build"]["built_by"], b["state_build"]["fallback"],
         b["filters"]["source"], "no check" if check is None else ("equal" if check["equal"] else "DIFFER"),
         same))
EOF
}

for name in "$@"; do
  dump=$(ls "$DEPS/csr_dumps/$name.csr" "$DEPS/csr_dumps_bench/$name.csr" \
    "$DEPS/csr_dumps_dev/$name.csr" 2> /dev/null | head -1)
  one "$name" default "$dump"
  one "$name" fallback "$dump" --byte-budget 1
  one "$name" host-source "$dump" --filter-source host
  one "$name" managed "$dump" --memory-path managed
  one "$name" plain-memory "$dump" --no-huge-pages --host-arrays zero_filled
  one "$name" exact "$dump" --exact-parallel-rows
  one "$name" no-keys "$dump" --off parallel_rows
  one "$name" primal "$dump" --primal-only
done
