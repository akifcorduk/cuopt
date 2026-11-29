#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# A dry run of every command of the gate of milestone M2 of the GPU plan (the device state
# build) on three instances: does each tool start, does each script read what the tool writes,
# and does each check fail on a planted fault. No figure of it is a result: nothing is timed
# under the node lock, and three instances are no set.
#
#   m2_dry_run.sh <out dir> [host|all]
#
# all (default): the builds of tools/m2_build.sh below $DEPS/build (M2 spec, section 6.1).
# host: what runs without the device tools: the hand-made models, the hash clause between the
#   base engine with the flag and a host tool, the time series with host tools on every side
#   and without arguments, the gate on them, the overhead table. For the time before task T8
#   of the spec, and for a machine without a GPU.
#
# Environment (defaults: the builds of section 6.1):
#   M2_DEPS      the scratch (default /home/scratch.acoerduek_sw/gpu_presolve_deps)
#   M2_DUMPS     the dumps of the instances (default $M2_DEPS/csr_dumps_dev)
#   M2_ONLY      the three instances, of the testbed set dev (default wachplan, ns1830653 and
#                splice1k1: two below and one above the default threshold of 1.3e6 nonzeros)
#   M2_BASE      gprs_presolve of the base engine          M2_BASEH   the same with --phase-hashes
#   M2_HOST      gprs_presolve of M2                       M2_DEVICE  gprs_presolve_device
#   M2_COMPARE   gprs_state_compare                        M2_UNIT    state_build_test
#   M2_IDENT     gprs_ident of the base engine             M2_IDENT_DEVICE  gprs_ident_device
#   M2_FAULTS    the planted faults that the array and the hash check must see
#   M2_SEEDS     the seeds of the identity tools (default 1:20)
#   M2_SKIP_HASHES  1: host mode without the hash clause (tools that have no --phase-hashes)
#
# Every step prints its command and its exit code; a step that ends with another exit code
# than the one it must end with is counted. Exit code 0 when no step is counted.

set -u -o pipefail

OUT=${1:-}
MODE=${2:-all}
if [[ -z "$OUT" || ("$MODE" != host && "$MODE" != all) ]]; then
  sed -n '5,31p' "$0" >&2
  exit 2
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(dirname "$here")"
DEPS=${M2_DEPS:-/home/scratch.acoerduek_sw/gpu_presolve_deps}
export M2_DEPS=$DEPS
DUMPS=${M2_DUMPS:-$DEPS/csr_dumps_dev}
ONLY=${M2_ONLY:-wachplan,ns1830653,splice1k1}
BASE=${M2_BASE:-$DEPS/build/m2_base/release/gprs_presolve}
BASEH=${M2_BASEH:-$DEPS/build/m2_baseh/release/gprs_presolve}
HOST=${M2_HOST:-$DEPS/build/m2/release/gprs_presolve}
DEVICE=${M2_DEVICE:-$DEPS/build/m2/device/gprs_presolve_device}
COMPARE=${M2_COMPARE:-$DEPS/build/m2/device/gprs_state_compare}
UNIT=${M2_UNIT:-$DEPS/build/m2/device/state_build_test}
IDENT=${M2_IDENT:-$DEPS/build/m2_base/release/gprs_ident}
IDENT_DEVICE=${M2_IDENT_DEVICE:-$DEPS/build/m2/device/gprs_ident_device}
SEEDS=${M2_SEEDS:-1:20}
read -r -a FAULTS <<< "${M2_FAULTS:-reverse_column drop_lock singleton_plus_one fold_merge_order fill_wrong_constant}"
mkdir -p "$OUT"
bad=0
steps=0

# step <exit code it must end with> <command>...
step() {
  local want=$1 code
  shift
  steps=$((steps + 1))
  echo
  echo "\$ $*"
  "$@"
  code=$?
  if [[ "$code" == "$want" ]]; then
    echo "-- exit $code"
  else
    echo "-- exit $code, MUST BE $want"
    bad=$((bad + 1))
  fi
}

# engine <name> <tool> <repetitions> <tool arguments>...
engine() {
  local name=$1 tool=$2 reps=$3 a args=()
  shift 3
  for a in "$@"; do args+=("--tool-arg=$a"); done
  step 0 python3 "$here/run_engine.py" --tool "$tool" --dumps "$DUMPS" --set dev --only "$ONLY" \
    --reps "$reps" --jobs 2 --out "$OUT/hashes/$name" ${args[@]+"${args[@]}"}
}

echo "m2_dry_run.sh $MODE on $(hostname), $(date -u +%FT%TZ), instances $ONLY, out $OUT"

# The lists against the dumps of the node: every instance has its dump, with the sizes of the list.
if [[ -z "${M2_DUMPS:-}" ]]; then step 0 python3 "$here/m2_common.py" dumps; fi

sides=(--dumps "$DUMPS")
min_nnz=()
if [[ "$MODE" == host ]]; then
  step 0 python3 "$here/m2_handmade.py" --out "$OUT/handmade_dumps" --list "$OUT/handmade_m2.json" \
    --check-tool "$BASE"
  if [[ "${M2_SKIP_HASHES:-0}" != 1 ]]; then
    engine base "$BASEH" 1 --phase-hashes
    engine host "$HOST" 2 --phase-hashes
    step 0 python3 "$here/m2_hashes.py" "$OUT/hashes/base" "$OUT/hashes/host"
    step 0 python3 "$here/compare_runs.py" "$OUT/hashes/base" "$OUT/hashes/host"
  fi
  sides+=(--tool "base=$BASE" --tool "pre15=$BASE" --tool "host=$HOST" --tool "device=$HOST")
  for side in P H G B C D DM BH DH D0; do sides+=(--args "$side="); done
  min_nnz=(--min-nnz 1300000)
else
  step 0 python3 "$here/m2_handmade.py" --out "$OUT/handmade_dumps" --list "$OUT/handmade_m2.json" \
    --unit-test-tool "$UNIT" --check-tool "$BASE"
  arrays=(python3 "$here/m2_arrays.py" --tool "$COMPARE" --dumps "$DUMPS" --set dev --only "$ONLY"
    --paths "pinned,managed" --runs 3 --jobs 2)
  step 0 "${arrays[@]}" --out "$OUT/arrays/equal"
  step 0 python3 "$here/m2_arrays.py" --tool "$COMPARE" --dumps "$OUT/handmade_dumps" \
    --testbed "$OUT/handmade_m2.json" --set status --paths pinned,managed --runs 1 --jobs 4 \
    --out "$OUT/arrays/handmade"
  forced=(--state-build device --memory-path pinned --phase-hashes)
  engine base "$BASEH" 1 --phase-hashes
  engine host "$HOST" 1 --phase-hashes
  engine pinned "$DEVICE" 3 "${forced[@]}"
  engine managed "$DEVICE" 3 --state-build device --memory-path managed --phase-hashes
  engine huge "$DEVICE" 1 --state-build device --huge-pages --phase-hashes
  engine locked "$DEVICE" 1 --state-build device --host-arrays locked --phase-hashes
  step 0 python3 "$here/m2_hashes.py" "$OUT/hashes/base" "$OUT/hashes/host" "$OUT/hashes/pinned" \
    "$OUT/hashes/managed"
  # The runs that the spec asks once: a forced device run with one repetition needs --reps 1.
  step 0 python3 "$here/m2_hashes.py" --reps 1 "$OUT/hashes/base" "$OUT/hashes/huge" \
    "$OUT/hashes/locked"
  step 0 python3 "$here/compare_runs.py" "$OUT/hashes/base" "$OUT/hashes/pinned"
  # A check counts only after it failed on its wrong engine: every planted fault. --reps 1, so
  # that the exit code 1 is the fault's and not that of a run with one repetition.
  for fault in "${FAULTS[@]}"; do
    step 1 "${arrays[@]}" --out "$OUT/arrays/fault_$fault" --tool-arg=--fault "--tool-arg=$fault"
    engine "fault_$fault" "$DEVICE" 1 "${forced[@]}" --fault "$fault"
    step 1 python3 "$here/m2_hashes.py" --reps 1 "$OUT/hashes/base" "$OUT/hashes/fault_$fault"
  done
  step 0 python3 "$here/m2_seeds.py" --base "$IDENT" --device "$IDENT_DEVICE" --seeds "$SEEDS" \
    --paths pinned,managed --runs 3 --out "$OUT/seeds"
fi

for series in off on extra; do
  step 0 python3 "$here/m2_time.py" drive --series "$series" --set dev31 --only "$ONLY" \
    --out "$OUT/time_$series" --no-lock "${sides[@]}"
  step 0 python3 "$here/m2_time.py" summary "$OUT/time_$series"
  step 0 python3 "$here/m2_time.py" compact "$OUT/time_$series"
done
step 0 python3 "$here/m2_time.py" order --series on
# Three instances are no set: the gate refuses each series after it has printed its tables.
step 1 python3 "$here/m2_gate.py" off "$OUT/time_off"
step 1 python3 "$here/m2_gate.py" crossover "$OUT/time_on"
step 1 python3 "$here/m2_gate.py" default "$OUT/time_on" ${min_nnz[@]+"${min_nnz[@]}"}
step 0 python3 "$here/m2_time.py" confirm "$OUT/time_on" --out "$OUT/confirm" --no-lock --runs 2 \
  --dumps "$DUMPS"
step 1 python3 "$here/m2_gate.py" default "$OUT/time_on" --confirm "$OUT/confirm" --runs 2 \
  --verdict confirmed ${min_nnz[@]+"${min_nnz[@]}"}
step 0 python3 "$here/m2_gate.py" extra "$OUT/time_extra"
step 0 python3 "$project/analysis/overheads.py" --track "$OUT/overheads.csv" \
  --dir "m2 dry run, side C" "$OUT/time_on/summary/dev31_C"

echo
echo "$steps steps, $bad with another exit code than they must have"
exit $((bad > 0))
