#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# hand_empty_rows.sh <tree (gpu_presolve dir)> <out dir> <jobs>
# A hand repair for a measurement, in a scratch copy: the empty-row rule at extraction
# whatever the switches are (what milestone M6 of the repair design builds). Does it close the
# two results that M1 turns from exact to WRONG (A6 lost_head and lost_head_b with the row
# rules off)? Builds the release library and gprs_numeric in <out dir>.
set -euo pipefail
tree="$1"; out="$2"; jobs="$3"
rm -rf "$out"; mkdir -p "$out/obj"
cp -R "$tree/src" "$tree/include" "$tree/tests" "$tree/tools" "$tree/check" "$out/"
python3 - "$out/src/presolve.cpp" << 'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """    if (opt.enabled[rule::row_rules]) {
      if (result.fixed_point) {
        gprs_assert(no_empty_row());
      } else {"""
new = """    {
      if (result.fixed_point && opt.enabled[rule::row_rules]) {
        gprs_assert(no_empty_row());
      } else {"""
if text.count(old) != 1:
    sys.exit("hand_empty_rows.sh: the extraction step is not as expected")
open(path, "w").write(text.replace(old, new))
EOF
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$out/include")
pids=()
for src in "$out"/src/*.cpp "$out/tests/oracle.cpp" "$out/tools/gprs_numeric.cpp"; do
  c++ "${flags[@]}" -c "$src" -o "$out/obj/$(basename "$src" .cpp).o" &
  pids+=("$!")
  if ((${#pids[@]} >= jobs)); then
    for p in "${pids[@]}"; do wait "$p"; done
    pids=()
  fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
lib=()
for src in "$out"/src/*.cpp; do lib+=("$out/obj/$(basename "$src" .cpp).o"); done
c++ "${flags[@]}" "$out/obj/gprs_numeric.o" "$out/obj/oracle.o" "${lib[@]}" -o "$out/gprs_numeric"
echo "$out"
