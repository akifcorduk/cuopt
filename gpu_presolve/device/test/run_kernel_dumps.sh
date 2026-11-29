#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The three kernels of M2 (singleton counts, fold, fills) against the host state on instance
# dumps, on plain device pointers: `fold_test --dumps` on every dump of a directory, one process
# per set, and one line of totals per set. For the check of the kernels before the device build
# delivers them; the gate has its own tool (gprs_state_compare).
#
#   run_kernel_dumps.sh <build dir of the device project> <out dir> <tag> <set> ...
#
# A set is "<name>=<directory of *.csr dumps>". Per set: <out>/<tag>.<name>.log with one line per
# instance, and its last line, the totals, also in <out>/<tag>.totals.txt.
# Environment: REPEAT (launches of every variant per instance, default 3), INFINITE_TERM (the
# limit of an infinite term, default that of the tolerances).

set -u -o pipefail

BUILD=${1:-}
OUT=${2:-}
TAG=${3:-}
if [[ -z "$BUILD" || -z "$OUT" || -z "$TAG" || $# -lt 4 ]]; then
  echo "usage: run_kernel_dumps.sh <build dir> <out dir> <tag> <name>=<dump dir> ..." >&2
  exit 2
fi
shift 3
REPEAT=${REPEAT:-3}
limit=()
[[ -n "${INFINITE_TERM:-}" ]] && limit=(--infinite-term "$INFINITE_TERM")
mkdir -p "$OUT"
: > "$OUT/$TAG.totals.txt"
failed=0
for set in "$@"; do
  name=${set%%=*}
  dir=${set#*=}
  log=$OUT/$TAG.$name.log
  echo "$(date -u +%FT%TZ) $name: $(ls "$dir"/*.csr | wc -l) dumps of $dir, $REPEAT launches each"
  "$BUILD/fold_test" --dumps --repeat "$REPEAT" ${limit[@]+"${limit[@]}"} "$dir"/*.csr > "$log" 2>&1
  code=$?
  echo "$name (exit $code): $(grep '^dumps: ' "$log" | tail -1)" | tee -a "$OUT/$TAG.totals.txt"
  ((code != 0)) && failed=1
done
echo "$(date -u +%FT%TZ) end, failed: $failed"
exit "$failed"
