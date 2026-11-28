#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The checks of the batch prototype on a set of dumps (milestone M0 of the Stage 1 GPU plan;
# include/gprs/batch_proto.hpp): the engine in the positions of GPRS_BATCH, compared with a
# stored run of the project branch and with each other.
#
#   m0_proto_check.sh <gprs_presolve> <dumps dir> <out dir> <label> [stored summary.json]...
#
# Runs the positions off (GPRS_BATCH unset), 0, 7, 15, 23, 31 and 39 on every dump of the
# directory (JOBS at a time, default 3) and writes <out dir>/<label>_<position>.csv (the table
# of m0_proto_run.py) and <out dir>/<label>_compare.txt: off against each stored summary (the
# instances both hold), 0 against off, 7 against 0, and 15, 23 and 31 against 7.
# Exit code 1 when off differs from a stored run or from 0, or a run fails.

set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tool="$1"
dumps="$2"
out="$3"
label="$4"
shift 4
jobs="${JOBS:-3}"
mkdir -p "$out"
work="${WORK:-$out/reports}"
failed=0

run() {
  local name="$1"
  shift
  python3 "$here/m0_proto_run.py" --tool "$tool" --dumps "$dumps" --jobs "$jobs" \
    --out "$work/${label}_$name" --table "$out/${label}_$name.csv" "$@" || failed=1
}

run off
for mode in 0 7 15 23 31 39; do
  run "$mode" --mode "$mode"
done

report="$out/${label}_compare.txt"
: > "$report"
compare() {
  echo "== $1" >> "$report"
  shift
  python3 "$here/m0_proto_compare.py" "$@" >> "$report"
}
for stored in "$@"; do
  compare "stored run $stored against the position off" "$stored" "$out/${label}_off.csv" \
    --only-common || failed=1
done
compare "off against 0 (the variable set to 0)" "$out/${label}_off.csv" "$out/${label}_0.csv" ||
  failed=1
compare "0 against 7 (the batch rounds as the design round measured them)" \
  "$out/${label}_0.csv" "$out/${label}_7.csv"
compare "7 against 15 (AM-1)" "$out/${label}_7.csv" "$out/${label}_15.csv"
compare "7 against 23 (AM-2)" "$out/${label}_7.csv" "$out/${label}_23.csv"
compare "7 against 31 (AM-1 and AM-2)" "$out/${label}_7.csv" "$out/${label}_31.csv"
compare "7 against 39 (without the repair of the crossing rule)" "$out/${label}_7.csv" \
  "$out/${label}_39.csv"
grep -A2 "^== " "$report" | grep -v "^--\|^base "
exit "$failed"
