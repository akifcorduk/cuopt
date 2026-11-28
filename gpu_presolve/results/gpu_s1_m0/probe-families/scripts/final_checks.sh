#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The checks of the sources as they are committed, on the Mac, with the builds of
# build_host_local.sh (GPRS_BUILD_DIR=<host build>): the base runs (GPRS_PROBE 0) on the 240
# and the 17 local dumps against the stored hashes of the project branch, and the unit tests
# of the engine under each probe mode (the tests that fail assert today's order).
#
#   final_checks.sh <host build dir> <scratch runs dir>
#
# Environment: BENCH (the 240 dumps), LOCAL (the 17 dumps).
# Writes mac/switch_off.txt and mac/unit_tests_under_probes.txt.

set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
host="$1"
runs="$2"
out="$here/../mac"
tool="$host/release/gprs_presolve"
mkdir -p "$runs" "$out"
python3 "$here/run_set.py" --tool "$tool" --dumps "$BENCH" --out "$runs/b240_default_base.jsonl" \
  --mode 0 > /dev/null
python3 "$here/run_set.py" --tool "$tool" --dumps "$BENCH" --out "$runs/b240_primal_base.jsonl" \
  --mode 0 --primal > /dev/null
python3 "$here/run_set.py" --tool "$tool" --dumps "$LOCAL" --out "$runs/l17_default_base.jsonl" \
  --mode 0 > /dev/null
{
  bash "$here/switch_off_check.sh" "$runs" mac
  echo "Build: build_host_local.sh on the sources of this branch (release build). Its tests" \
    "with GPRS_PROBE unset: $(env -u GPRS_PROBE "$host/release/gprs_tests" 2>&1 | tail -1)" \
    "(release), $(env -u GPRS_PROBE "$host/assert/gprs_tests" 2>&1 | tail -1) (assertions)."
} > "$out/switch_off.txt"
{
  echo "Unit tests of the engine (gprs_tests, release build, Mac) under a probe mode: the" \
    "tests that fail. They assert today's order of application or today's statistics; none" \
    "was examined one by one."
  for mode in 1 16385 2 4 8 15 232 248; do
    echo "== GPRS_PROBE=$mode: $(GPRS_PROBE=$mode "$host/release/gprs_tests" 2>&1 | tail -1)"
    GPRS_PROBE=$mode "$host/release/gprs_tests" 2>&1 | grep -i "^fail" | cut -c1-140 |
      sed 's/^/   /'
  done
} > "$out/unit_tests_under_probes.txt"
cat "$out/switch_off.txt"
grep "^==" "$out/unit_tests_under_probes.txt"
