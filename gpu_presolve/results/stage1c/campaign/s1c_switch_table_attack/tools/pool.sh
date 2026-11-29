#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs the jobs of a file, at most <processes> at a time. One job per line:
#   <output file>|<command>
# The output file gets stdout and stderr of the command and a last line "exit <code>". A job
# whose output file ends with such a line already is not run again.
#   pool.sh <jobs file> <processes>
set -uo pipefail
jobs_file="$1"
procs="${2:-2}"
export GPRS_FUZZ_SHOW="${GPRS_FUZZ_SHOW:-5}"
run_one() {
  local line="$1"
  local out="${line%%|*}"
  local cmd="${line#*|}"
  if [[ -f "$out" ]] && tail -n 1 "$out" | grep -q '^exit '; then return; fi
  mkdir -p "$(dirname "$out")"
  bash -c "$cmd" > "$out" 2>&1
  echo "exit $?" >> "$out"
}
export -f run_one
grep -v '^#' "$jobs_file" | grep -v '^$' | tr '\n' '\0' |
  xargs -0 -n 1 -P "$procs" bash -c 'run_one "$0"'
echo "pool done: $(grep -c . "$jobs_file") jobs"
