#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# hand_refresh.sh <tree (gpu_presolve dir)> <out dir> <jobs>
# A hand repair for a measurement, in a scratch copy: what closes the C1 seed that milestone
# M1 leaves (bounded_continuous 1000427998608 --singletons, variant 8)? There the error bound
# of an activity counts a term that has left the sum. In the copy bound propagation sums the
# activities of a row from scratch before it reads them, when one is not fresh and its error
# bound is above tol.zero * tol.feasibility (refresh_activity, which the row rules and row
# tightening call), with rest_error at rest_only. Builds the release library and gprs_presolve,
# gprs_numeric and gprs_fuzz with and without the oracle's allowance in <out dir>.
set -euo pipefail
tree="$1"; out="$2"; jobs="$3"
rm -rf "$out"; mkdir -p "$out/obj"
cp -R "$tree/src" "$tree/include" "$tree/tests" "$tree/tools" "$tree/check" "$out/"
python3 - "$out/src/rules_propagation.cpp" << 'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """      if (!st.row_alive[row]) { continue; }
      budget.spend(line_visit_work);
      for (bool upper_side : {true, false}) {
        result.outcome = propagate_side(c, row, upper_side);"""
new = """      if (!st.row_alive[row]) { continue; }
      budget.spend(line_visit_work);
      if (opt.rest_error == rest_error_t::rest_only && refresh_activity(st, row)) {
        budget.spend(st.csr.used[row]);
        ++result.numeric.rest_sums;
      }
      for (bool upper_side : {true, false}) {
        result.outcome = propagate_side(c, row, upper_side);"""
if text.count(old) != 1:
    sys.exit("hand_refresh.sh: the visit of bound propagation is not as expected")
open(path, "w").write(text.replace(old, new))
EOF
sed 's|  double slack = slack_in_objective(c.model, options.tol);|  double slack = 0. * slack_in_objective(c.model, options.tol);|' \
  "$tree/tests/oracle.cpp" > "$out/tests/oracle_no_allowance.cpp"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$out/include")
pids=()
for src in "$out"/src/*.cpp "$out/tests/oracle.cpp" "$out/tests/oracle_no_allowance.cpp" \
  "$out/tools/gprs_presolve.cpp" "$out/tools/gprs_numeric.cpp" "$out/tools/gprs_fuzz.cpp"; do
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
c++ "${flags[@]}" "$out/obj/gprs_presolve.o" "${lib[@]}" -o "$out/gprs_presolve"
c++ "${flags[@]}" "$out/obj/gprs_numeric.o" "$out/obj/oracle.o" "${lib[@]}" -o "$out/gprs_numeric"
c++ "${flags[@]}" "$out/obj/gprs_fuzz.o" "$out/obj/oracle.o" "${lib[@]}" -o "$out/gprs_fuzz"
c++ "${flags[@]}" "$out/obj/gprs_fuzz.o" "$out/obj/oracle_no_allowance.o" "${lib[@]}" \
  -o "$out/gprs_fuzz_no_allowance"
echo "$out"
