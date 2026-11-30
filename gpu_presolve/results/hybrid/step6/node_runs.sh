#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The runs of hybrid step 6 on the node (inside the dev container); each step is skipped when
# its marker exists.
#   equal   one pass with the hash, four instances side by side (results only): the new build
#           as CPU tool at its defaults, CPU tool with --huge-pages, hybrid, hybrid with the
#           device phase, on the nine, the 35 and the 240; then status, sizes and hash against
#           the three timed passes of step 4 (the base)
#   time    three passes without the hash, one process at a time, the sides in turn per dump:
#           base and new build of b (CPU tool --huge-pages), c (hybrid), d (hybrid with the
#           device phase); the nine first, then the 35, then the 240
#   cpu     one pass without the hash: the CPU tool at its defaults, base and new build
#   parts   three passes without the hash on the nine and on the dumps of the 240 from 1e6
#           nonzeros, side d: the base, the base with glibc.malloc.hugetlb=1, the new build
#           without that tunable, the new build, the new build with the copies of the input
#           from the device (GPRS_HOST_PART=copies)
#   parts_b the same for side b (without the copies, which it has not)
#   ctest   the tests of the device project without those that need the GPU alone
#   paths   one pass with the hash, four instances side by side (results only), the other
#           paths of the new build against the base: the hybrid with the device phase without
#           the malloc tunable, with the copies of the input from the device and with the whole
#           host part from the device; the hybrid on plain memory; the CPU tool with
#           --huge-pages without the tunable; the CPU tool with --start-filters (against the
#           hybrid of the base, whose results it had in step 4)
#   tables  the tables of the timed runs into $R/final_<tag>
# Usage: node_runs.sh <tag> <source tree with the scripts> [<step> ...]

set -u -o pipefail

TAG=${1:?usage: node_runs.sh <tag> <source tree> [<step> ...]}
SRC=${2:?usage: node_runs.sh <tag> <source tree> [<step> ...]}
shift 2
STEPS=${*:-equal time cpu parts}
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step6
REF=$DEPS/results/hybrid/step4/time_f3
OLD=$DEPS/build/${BASE_BUILD:-m2_hy4}
NEW=$DEPS/build/m2_hy6
HYBRID=--state-build,device,--start-filters
TUNABLE=env:GLIBC_TUNABLES=glibc.malloc.hugetlb=1
NINE="nine=$DEPS/csr_dumps"
DEV="dev=$DEPS/csr_dumps_dev"
BENCH="bench=$DEPS/csr_dumps_bench"

say() { echo "$(date -u +%FT%TZ) $*"; }

step() {
  local name=$1 code
  shift
  if [ -f "$R/$TAG.$name.done" ]; then
    say "$name: done before"
    return 0
  fi
  say "$name: start on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg), GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  "$@"
  code=$?
  [ "$code" -eq 0 ] && touch "$R/$TAG.$name.done"
  say "$name: end, exit $code"
}

run() { python3 "$SRC/gpu_presolve/tools/hybrid_step6_run.py" "$@"; }
table() { python3 "$SRC/gpu_presolve/tools/hybrid_step6_table.py" "$@"; }

equal() {
  run --out "$R/equal_$TAG" --passes 1 --jobs 4 --side "cpu=$NEW/release/gprs_presolve" \
    --side "cpu_huge=$NEW/release/gprs_presolve,--huge-pages" \
    --side "hybrid=$NEW/device/gprs_presolve_device,$HYBRID" \
    --side "rounds=$NEW/device/gprs_presolve_device,$HYBRID,--device-rounds" \
    "$NINE" "$DEV" "$BENCH" || return 1
  table equal "$REF" "$R/equal_$TAG" cpu=cpu cpu_huge=cpu_huge hybrid=hybrid rounds=rounds |
    tee "$R/equal_$TAG.txt"
}

timed() {
  local set
  for set in "$NINE" "$DEV" "$BENCH"; do
    run --out "$R/time_$TAG" --passes 3 --jobs 1 \
      --side "base_b=$OLD/release/gprs_presolve,--huge-pages,--no-hash" \
      --side "new_b=$NEW/release/gprs_presolve,--huge-pages,--no-hash" \
      --side "base_c=$OLD/device/gprs_presolve_device,$HYBRID,--no-hash" \
      --side "new_c=$NEW/device/gprs_presolve_device,$HYBRID,--no-hash" \
      --side "base_d=$OLD/device/gprs_presolve_device,$HYBRID,--device-rounds,--no-hash" \
      --side "new_d=$NEW/device/gprs_presolve_device,$HYBRID,--device-rounds,--no-hash" \
      "$set" || return 1
  done
}

cpu() {
  run --out "$R/cpu_$TAG" --passes 1 --jobs 1 \
    --side "base_a=$OLD/release/gprs_presolve,--no-hash" \
    --side "new_a=$NEW/release/gprs_presolve,--no-hash" "$NINE" "$DEV" "$BENCH"
}

parts() {
  local d=device/gprs_presolve_device,$HYBRID,--device-rounds,--no-hash
  run --out "$R/parts_$TAG" --passes 3 --jobs 1 --min-nnz 1000000 \
    --side "d1_base=$OLD/$d" --side "d2_base_tunable=$OLD/$d,$TUNABLE" \
    --side "d3_new_no_tunable=$NEW/$d,--no-malloc-huge-pages" \
    --side "d4_new=$NEW/$d,env:GPRS_HOST_PART=host" \
    --side "d5_new_device_copies=$NEW/$d,env:GPRS_HOST_PART=copies" \
    "$NINE" "$BENCH"
}

parts_b() {
  local b=release/gprs_presolve,--huge-pages,--no-hash
  run --out "$R/parts_b_$TAG" --passes 3 --jobs 1 --min-nnz 1000000 \
    --side "b1_base=$OLD/$b" --side "b2_base_tunable=$OLD/$b,$TUNABLE" \
    --side "b3_new_no_tunable=$NEW/$b,--no-malloc-huge-pages" --side "b5_new=$NEW/$b" \
    "$NINE" "$BENCH"
}

paths() {
  local d=$NEW/device/gprs_presolve_device,$HYBRID
  run --out "$R/paths_$TAG" --passes 1 --jobs 4 \
    --side "rounds_no_tunable=$d,--device-rounds,--no-malloc-huge-pages" \
    --side "rounds_device_copies=$d,--device-rounds,env:GPRS_HOST_PART=copies" \
    --side "rounds_device_part=$d,--device-rounds,env:GPRS_HOST_PART=device" \
    --side "hybrid_plain=$d,--no-huge-pages,--host-arrays,zero_filled" \
    --side "cpu_huge_no_tunable=$NEW/release/gprs_presolve,--huge-pages,--no-malloc-huge-pages" \
    --side "cpu_filters=$NEW/release/gprs_presolve,--start-filters" \
    "$NINE" "$DEV" "$BENCH" || return 1
  table equal "$REF" "$R/paths_$TAG" rounds=rounds_no_tunable rounds=rounds_device_copies \
    rounds=rounds_device_part hybrid=hybrid_plain cpu_huge=cpu_huge_no_tunable \
    hybrid=cpu_filters | tee "$R/paths_$TAG.txt"
}

tables() {
  local out=$R/final_$TAG name
  mkdir -p "$out"
  for name in time cpu parts parts_b; do
    [ -d "$R/${name}_$TAG" ] && table time "$R/${name}_$TAG" "$out/$name" > /dev/null
  done
  cp "$R"/equal_"$TAG".txt "$R"/paths_"$TAG".txt "$R"/m2_hy6.txt "$out"/ 2> /dev/null
  grep -h ": end, exit\|: start\|pass [0-9] done\|dumps, \|all steps\|tests passed" \
    "$R"/runs_"$TAG"*.log > "$out/node_runs_log.txt"
  ls "$out"
}

mkdir -p "$R"
for name in $STEPS; do
  case "$name" in
    equal) step equal equal ;;
    time) step time timed ;;
    cpu) step cpu cpu ;;
    parts) step parts parts ;;
    parts_b) step parts_b parts_b ;;
    ctest) step ctest ctest --test-dir "$NEW/device" --output-on-failure -LE device_alone ;;
    paths) step paths paths ;;
    tables) tables ;;
    *) say "unknown step $name" ;;
  esac
done
say "all steps ended"
