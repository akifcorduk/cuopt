#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# odr_check.cpp as the engine is compiled and as cuOpt compiles a source of its own (no
# -ffp-contract=off), linked in both orders. One JSON line per link order.
#
#   odr_check.sh <work directory> <result file (JSON lines)>

set -eu -o pipefail

WORK=${1:?usage: odr_check.sh <work directory> <result file>}
OUT=${2:?usage: odr_check.sh <work directory> <result file>}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INCLUDE=$HERE/../../../include
CXX=${CXX:-g++}
mkdir -p "$WORK"

engine=(-std=c++17 -O2 -ffp-contract=off)
other=(-std=gnu++20 -O3 -fno-math-errno -fno-trapping-math)
if [ "$(uname -m)" = x86_64 ]; then
  engine+=(-mfma)
  other+=(-march=x86-64-v3)
fi
"$CXX" "${engine[@]}" -DODR_ENGINE "-I$INCLUDE" -c "$HERE/odr_check.cpp" -o "$WORK/engine.o"
"$CXX" "${other[@]}" "-I$INCLUDE" -c "$HERE/odr_check.cpp" -o "$WORK/other.o"
"$CXX" "$WORK/engine.o" "$WORK/other.o" -o "$WORK/engine_first"
"$CXX" "$WORK/other.o" "$WORK/engine.o" -o "$WORK/other_first"
: > "$OUT"
for order in engine_first other_first; do
  printf '{"check": "odr", "compiler": "%s", "engine_options": "%s", "other_options": "%s", "link_order": "%s", %s}\n' \
    "$("$CXX" --version | head -1)" "${engine[*]}" "${other[*]}" "$order" "$("$WORK/$order")" >> "$OUT"
done
cat "$OUT"
