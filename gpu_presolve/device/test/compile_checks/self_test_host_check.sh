#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# What the self-test of src/arithmetic_self_test.hpp returns in a host library that was built
# with other options than the engine's (Stage 1 GPU plan, AM-17): one program that calls it,
# compiled with the option lists of the engine's build and of cuOpt's build, with and without
# -ffp-contract=off. Host only. One JSON line per build; `failed` is the mask of
# self_test_case_t, 0 when every stored bit is met.
#
#   self_test_host_check.sh <work directory> <result file (JSON lines)>

set -u -o pipefail

WORK=${1:?usage: self_test_host_check.sh <work directory> <result file>}
OUT=${2:?usage: self_test_host_check.sh <work directory> <result file>}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
G=$HERE/../../..
CXX=${CXX:-g++}
mkdir -p "$WORK"
: > "$OUT"

cat > "$WORK/self_test_probe.cpp" << 'EOF'
#include "arithmetic_self_test.hpp"

#include <cstdio>

int main()
{
  std::printf("%u", gprs::run_arithmetic_self_test());
  return 0;
}
EOF

# build <label> <options...>
build() {
  local label=$1 failed=-1 built=true
  shift
  if "$CXX" "$@" "-I$G/include" "-I$G/src" "$WORK/self_test_probe.cpp" -o "$WORK/self_test_probe" \
    2> "$WORK/self_test_probe.err"; then
    failed=$("$WORK/self_test_probe")
  else
    built=false
  fi
  printf '{"check": "self_test_host", "compiler": "%s", "label": "%s", "options": "%s", "built": %s, "failed": %s}\n' \
    "$("$CXX" --version | head -1)" "$label" "$*" "$built" "$failed" >> "$OUT"
}

# Never empty: an old bash refuses an empty array under set -u.
x86=(-O3)
fma=(-O2)
if [ "$(uname -m)" = x86_64 ]; then
  x86=(-march=x86-64-v3)
  fma=(-mfma)
fi
build "engine build" -std=c++17 -O2 "${fma[@]}" -ffp-contract=off
build "engine build without its option" -std=c++17 -O2 "${fma[@]}"
build "cuOpt, an engine source" -std=gnu++20 -O3 "${x86[@]}" -fno-math-errno -fno-trapping-math \
  -ffp-contract=off
build "cuOpt, an engine source without the option" -std=gnu++20 -O3 "${x86[@]}" -fno-math-errno \
  -fno-trapping-math
build "cuOpt options with -ffast-math" -std=gnu++20 -O3 "${x86[@]}" -ffast-math
cat "$OUT"
