#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# pending_demo.sh <tests dir> <work dir>: the pending mechanism of the harness, shown.
set -uo pipefail
tests="$1"; work="$2"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$work"
run() { # <title> <defines> [filter]
  local title="$1" defines="$2"
  shift 2
  c++ -std=c++17 -Wall -Wextra -Werror $defines "-I$tests" "$here/pending_demo.cpp" -o "$work/demo" || exit 1
  echo "== $title"
  "$work/demo" "$@" 2>&1
  echo "exit code $?"
}
run "a test that passes and a pending test that fails: the run passes" ""
run "the same run with a filter: the report of the pending test is printed" "" demo_pending
run "a pending test that passes fails the run" "-DPASSING"
run "a test that fails next to a pending one" "-DFAILING"
run "a pending test whose milestone is mistyped or empty fails the run" "-DMISTYPED"
run "a pending test that fails at a requirement fails the run; the counts per milestone" "-DREQUIREMENT"
