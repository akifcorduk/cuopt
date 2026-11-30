#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Hybrid step 7 (the transfer layer) on one node, inside the dev container. The base is the
# build of steps 5 and 6 (m2_hy56), the new build is m2_hy7. Steps:
#   ctest   the device CTest of the new build on this node (the build itself ran it on the
#           node that built; the binaries on the scratch serve every node)
#   rates   the three programs of transfers/ on this node: what its link and its host memory
#           give (prep.cu, pages.cpp, lock.cu; outputs transfers/*_<node tag>.txt)
#   equal   status, sizes and hash against the base on all 284 dumps: full hybrid and hybrid
#           without the device phase, each staged and locked, and locked without huge pages
#   time    three alternating passes, seven sides, no hash, one process at a time
#   parts   the nine: the parts of the locked mode one by one, and the helper threads
#   tables  step7_table.py on the timed passes
# Usage: node_runs.sh <node tag> [<step> ...]   (a step that ended is skipped at a restart;
# the timed passes continue behind the runs that exist, so a node that went away in the middle
# of a step is the same node tag again only when it is the same node)
set -u -o pipefail
TAG=${1:?usage: node_runs.sh <node tag> [<step> ...]}
shift
STEPS=${*:-equal time parts tables}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step7
BASE=$DEPS/build/m2_hy56
NEW=$DEPS/build/m2_hy7
SRC=$DEPS/src/m2_hy7
FULL=--state-build,device,--start-filters,--device-rounds
PART=--state-build,device,--start-filters
OLD=$BASE/device/gprs_presolve_device
DEV=$NEW/device/gprs_presolve_device
CPU=$NEW/release/gprs_presolve
SETS="nine=$DEPS/csr_dumps dev=$DEPS/csr_dumps_dev bench=$DEPS/csr_dumps_bench"

say() { echo "$(date -u +%FT%TZ) $*"; }
run() { python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" "$@"; }
step() {
  local name=$1 code
  shift
  if [ -f "$R/$TAG.$name.done" ]; then say "$name: done before"; return 0; fi
  say "$name: start on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  "$@"
  code=$?
  [ "$code" -eq 0 ] && touch "$R/$TAG.$name.done"
  say "$name: end, exit $code, load $(cut -d' ' -f1-3 /proc/loadavg)"
}
device_ctest() {
  ctest --test-dir "$NEW/device" > "$R/ctest_$TAG.log" 2>&1
  local code=$?
  grep -E "tests passed|tests failed|Skipped|Failed" "$R/ctest_$TAG.log" | tail -6
  return $code
}
rates() {
  local t=$R/transfers
  nvcc -O2 -std=c++17 -Wno-deprecated-gpu-targets -o "$t/prep" "$t/prep.cu" -lpthread || return 1
  nvcc -O2 -std=c++17 -Wno-deprecated-gpu-targets -o "$t/lock" "$t/lock.cu" -lpthread || return 1
  g++ -O2 -std=c++17 -o "$t/pages" "$t/pages.cpp" -lpthread || return 1
  "$t/prep" 4 > "$t/prep_$TAG.txt" 2>&1 || return 1
  "$t/pages" 4 > "$t/pages_$TAG.txt" 2>&1 || return 1
  "$t/lock" 4 > "$t/lock_$TAG.txt" 2>&1 || return 1
  rm -f "$t/prep" "$t/lock" "$t/pages"
}
equal() {
  # shellcheck disable=SC2086
  run --out "$R/equal_$TAG" --passes 1 --jobs 4 \
    --side "base_full=$OLD,$FULL,--no-malloc-huge-pages" \
    --side "base_part=$OLD,$PART,--no-malloc-huge-pages" \
    --side "staged_full=$DEV,$FULL,--transfer,staged" \
    --side "locked_full=$DEV,$FULL,--transfer,locked" \
    --side "staged_part=$DEV,$PART,--transfer,staged" \
    --side "locked_part=$DEV,$PART,--transfer,locked" \
    --side "locked_full_small_pages=$DEV,$FULL,--transfer,locked,--no-huge-pages" \
    --side "locked_full_1_thread=$DEV,$FULL,--transfer,locked,--transfer-threads,1" \
    $SETS || return 1
  python3 "$R/step7_equal.py" "$R/equal_$TAG" | tee "$R/equal_$TAG.txt"
}
timed() {
  # shellcheck disable=SC2086
  run --out "$R/time_$TAG" --passes 3 --jobs 1 \
    --side "a=$CPU,--no-hash" \
    --side "a2=$CPU,--huge-pages,--no-hash" \
    --side "e0=$OLD,$FULL,--no-malloc-huge-pages,--no-hash" \
    --side "e0t=$OLD,$FULL,--no-hash" \
    --side "e1=$DEV,$FULL,--transfer,staged,--no-hash" \
    --side "e2=$DEV,$FULL,--transfer,locked,--no-hash" \
    --side "e3=$DEV,$FULL,--transfer,locked,--no-huge-pages,--no-hash" \
    $SETS
}
parts() {
  local side="$DEV,$FULL,--no-hash,--transfer,locked"
  run --out "$R/parts_$TAG" --passes 3 --jobs 1 \
    --side "staged=$DEV,$FULL,--no-hash,--transfer,staged" \
    --side "ring=$side,--transfer-parts,1" \
    --side "expect=$side,--transfer-parts,2" \
    --side "early=$side,--transfer-parts,4" \
    --side "block=$side,--transfer-parts,16" \
    --side "expect_stream=$side,--transfer-parts,10" \
    --side "no_ring=$side,--transfer-parts,30" \
    --side "no_stream=$side,--transfer-parts,23" \
    --side "no_early=$side,--transfer-parts,27" \
    --side "no_block=$side,--transfer-parts,15" \
    --side "all=$side" \
    --side "all_4=$side,--transfer-threads,4" \
    --side "all_16=$side,--transfer-threads,16" \
    --side "c_staged=$DEV,$PART,--no-hash,--transfer,staged" \
    --side "c_locked=$DEV,$PART,--no-hash,--transfer,locked" \
    "nine=$DEPS/csr_dumps"
}
tables() {
  # The HiGHS reference of step7_table.py was run on 2u2g-spr-0417.
  local highs=""
  case "$TAG" in spr0417*) highs=1 ;; esac
  STEP7_HIGHS=$highs python3 "$R/step7_table.py" "$R/time_$TAG" "$R/parts_$TAG" \
    > "$R/tables_$TAG.txt" || return 1
  python3 "$R/step7_classes.py" "$R/time_$TAG" bench dev nine > "$R/classes_$TAG.txt"
}

mkdir -p "$R"
say "node_runs: $STEPS; new build from $(git -C "$SRC" rev-parse HEAD); $(lscpu | grep "Model name" | sed "s/  */ /g"), $(nproc) CPUs, $(nvidia-smi --query-gpu=name --format=csv,noheader)"
for name in $STEPS; do
  case "$name" in
    ctest) step ctest device_ctest ;;
    rates) step rates rates ;;
    equal) step equal equal ;;
    time) step time timed ;;
    parts) step parts parts ;;
    tables) step tables tables ;;
    *) say "unknown step $name" ;;
  esac
done
say "ALL_STEPS_ENDED"
