#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The instrumented engine (compile flag GPRS_TRACE, include/gprs/trace.hpp) on a set of dumps,
# as the measurement step of the design round ran it (milestone M0 of the Stage 1 GPU plan;
# analysis/gpu_s1_measure/README.md): trace level 1 for the seconds, level 2 for the footprints
# of the findings, then the tables.
#
#   m0_trace_check.sh <trace build gprs_presolve> <dumps dir> <testbed json> <work dir>
#                     <out dir> <prefix> [<stored summary.json> [<reference dir>]]
#
# Writes <out dir>/<prefix>calls.csv, generations.csv, parts.csv, instances.csv and tables.txt.
# With a stored summary the level 2 run is compared with it (status, hash, sizes and every
# count: the trace must not change a result). With a reference directory that holds files of
# the same names, every cell but the seconds is compared (tools/m0_csv_compare.py); the
# reference of the 240 is results/gpu_s1_m0/prototype/mac.
# Environment: JOBS (default 3), REPS (repetitions of level 1, default 1; the measurement step
# used 3), SET (default all), LABEL (the heading of the tables).
# Exit code 1 when a run fails or a comparison finds a difference.

set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tool="$1"
dumps="$2"
testbed="$3"
work="$4"
out="$(mkdir -p "$5" && cd "$5" && pwd)"
prefix="$6"
stored="${7:-}"
reference="${8:-}"
jobs="${JOBS:-3}"
reps="${REPS:-1}"
set_name="${SET:-all}"
label="${LABEL:-$prefix}"
measure="$here/../analysis/gpu_s1_measure"
failed=0

mkdir -p "$work"
work="$(cd "$work" && pwd)"
rm -rf "$work/l1" "$work/l2"
GPRS_TRACE=1 python3 "$here/run_engine.py" --tool "$tool" --jobs "$jobs" --dumps "$dumps" \
  --testbed "$testbed" --set "$set_name" --reps "$reps" --out "$work/l1" > "$work/l1.log" 2>&1 ||
  failed=1
tail -1 "$work/l1.log"
GPRS_TRACE=2 python3 "$here/run_engine.py" --tool "$tool" --jobs "$jobs" --dumps "$dumps" \
  --testbed "$testbed" --set "$set_name" --reps 1 --out "$work/l2" > "$work/l2.log" 2>&1 ||
  failed=1
tail -1 "$work/l2.log"

(cd "$out" && python3 "$measure/parse_traces.py" "$work/l1" "$work/l2" "$prefix" &&
  python3 "$measure/analyse.py" "$work/l1" "$work/l2" "$label" "$prefix") > "$work/tables.log" 2>&1 ||
  failed=1

if [[ -n "$stored" ]]; then
  echo "level 2 run against $stored:"
  python3 "$here/m0_proto_compare.py" "$stored" "$work/l2/summary.json" --only-common |
    sed -n 2p
  python3 "$here/m0_proto_compare.py" "$stored" "$work/l2/summary.json" --only-common \
    > /dev/null || failed=1
fi
if [[ -n "$reference" ]]; then
  echo "tables against $reference:"
  for name in calls generations parts; do
    [[ -f "$reference/${prefix}$name.csv" ]] || continue
    python3 "$here/m0_csv_compare.py" "$out/${prefix}$name.csv" "$reference/${prefix}$name.csv" ||
      failed=1
  done
  if [[ -f "$reference/${prefix}instances.csv" ]]; then
    python3 "$here/m0_csv_compare.py" "$out/${prefix}instances.csv" \
      "$reference/${prefix}instances.csv" --skip plain_ || failed=1
  fi
fi
exit "$failed"
