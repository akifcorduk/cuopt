#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The runs of hybrid step 3 on the node (inside the dev container), in this order; each step is
# skipped when its marker exists.
#   check   one pass, four instances side by side (results only): the CPU tool with
#           --start-filters, and the device tool with the device state build, the device start
#           filters and --check-filters (the host filters are computed as well and compared)
#   time    three passes, one process at a time, the sides in turn per dump: the CPU tool at its
#           defaults, the CPU tool with --huge-pages, the hybrid (device tool: device state
#           build, device start filters; huge pages and untouched host arrays are its defaults)
#   nohash  two passes of the same three sides with --no-hash on the nine
#   ctest   the tests of the device project without those that need the GPU alone
# The sets: nine = $DEPS/csr_dumps, dev = $DEPS/csr_dumps_dev (35), bench = $DEPS/csr_dumps_bench
# (the 240). Usage: node_runs.sh <tag> [<step> ...]   (default: every step)

set -u -o pipefail

TAG=${1:?usage: node_runs.sh <tag> [<step> ...]}
shift
STEPS=${*:-check time nohash ctest}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step3
B=$DEPS/build/m2_hy3
HOST=$B/release/gprs_presolve
DEVICE=$B/device/gprs_presolve_device
HYBRID=$DEVICE,--state-build,device,--start-filters
SETS="nine=$DEPS/csr_dumps dev=$DEPS/csr_dumps_dev bench=$DEPS/csr_dumps_bench"

say() { echo "$(date -u +%FT%TZ) $*"; }

step() {
  local name=$1 code
  shift
  if [ -f "$R/$TAG.$name.done" ]; then
    say "$name: done before"
    return 0
  fi
  say "$name: start, load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  "$@"
  code=$?
  [ "$code" -eq 0 ] && touch "$R/$TAG.$name.done"
  say "$name: end, exit $code"
}

run() { python3 "$R/hybrid_step3_run.py" "$@"; }

for name in $STEPS; do
  case "$name" in
    check)
      # shellcheck disable=SC2086
      step check run --out "$R/check_$TAG" --passes 1 --jobs 4 \
        --side "cpu_filters=$HOST,--start-filters" \
        --side "hybrid_check=$HYBRID,--check-filters" $SETS
      ;;
    time)
      # shellcheck disable=SC2086
      step time run --out "$R/time_$TAG" --passes 3 --jobs 1 --side "cpu=$HOST" \
        --side "cpu_huge=$HOST,--huge-pages" --side "hybrid=$HYBRID" $SETS
      ;;
    nohash)
      step nohash run --out "$R/nohash_$TAG" --passes 2 --jobs 1 --side "cpu=$HOST,--no-hash" \
        --side "cpu_huge=$HOST,--huge-pages,--no-hash" --side "hybrid=$HYBRID,--no-hash" \
        "nine=$DEPS/csr_dumps"
      ;;
    ctest)
      step ctest ctest --test-dir "$B/device" --output-on-failure -LE device_alone
      ;;
    *) say "unknown step $name" ;;
  esac
done
say "all steps ended"
