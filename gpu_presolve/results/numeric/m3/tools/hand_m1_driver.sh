#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# hand_m1_driver.sh <tree (gpu_presolve dir)> <work dir> <jobs>
# A driver gprs_numeric of the tree with the hand repair "m1_singleton" of
# results/numeric/s0/review/tools/hand_repair.py in src/rules_rows.cpp: the integer bound of a
# singleton row is rounded with a slack in the units of the row, min(feas, feas / |a|), and the
# row stays when 4 rounding units of its term are more than a tenth of the tolerance. A
# stand-in for the switch singleton_rounding of milestone M1, to see which of the points that
# milestone M3 newly leaves off are of class B2. Release flags; <work dir>/gprs_numeric.
set -euo pipefail
tree="$1"; work="$2"; jobs="$3"
rm -rf "$work"; mkdir -p "$work/obj"
cp -R "$tree/include" "$tree/src" "$tree/tests" "$tree/check" "$tree/tools" "$work/"
python3 - "$work/src/rules_rows.cpp" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = (
    "  if (st.is_integer(col)) {\n"
    "    if (std::isfinite(lower)) { lower -= bound_rounding_units * rounding_unit * std::fabs(lower); }\n"
    "    if (std::isfinite(upper)) { upper += bound_rounding_units * rounding_unit * std::fabs(upper); }\n"
    "  }\n"
)
new = (
    "  if (st.is_integer(col)) {\n"
    "    double row_slack = std::min(c.tol.feasibility, c.tol.feasibility / std::fabs(a));\n"
    "    for (double* b : {&lower, &upper}) {\n"
    "      if (!std::isfinite(*b)) { continue; }\n"
    "      double own = bound_rounding_units * rounding_unit * std::fabs(*b);\n"
    "      if (std::fabs(a) * own > 0.1 * c.tol.feasibility) { return rule_outcome_t::ok; }\n"
    "      *b = b == &lower ? std::ceil(*b - own - row_slack) : std::floor(*b + own + row_slack);\n"
    "    }\n"
    "  }\n"
)
if text.count(old) != 1:
    sys.exit("the text of the singleton row is found %d times" % text.count(old))
open(path, "w").write(text.replace(old, new))
EOF
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$work/include")
pids=()
for src in "$work"/src/*.cpp "$work/tests/oracle.cpp" "$work/tools/gprs_numeric.cpp"; do
  c++ "${flags[@]}" -c "$src" -o "$work/obj/$(basename "$src" .cpp).o" &
  pids+=("$!")
  if ((${#pids[@]} >= jobs)); then
    for p in "${pids[@]}"; do wait "$p"; done
    pids=()
  fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
c++ "${flags[@]}" "$work"/obj/*.o -o "$work/gprs_numeric"
echo "built $work/gprs_numeric"
