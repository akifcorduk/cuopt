#!/usr/bin/env python3
"""hand_patch.py <engine tree (a copy of gpu_presolve of afffe2113)>

Hand patches for the triage of campaign seed 7100182910335 (m2c2): candidates for the side
residue that the subtraction of an equation leaves (rules_parallel_rows.cpp, subtract). Each is
selected at run time by an environment variable; without them the engine is as it is.

  GPRS_SUB=1  "image": the shift of the target's sides is rhs * target.first / equation.first with
              the product first and the quotient with its remainder (the arithmetic of image_of
              for a merge), as a pair of doubles; one rounding in the new side. Exact wherever
              the shift is a double.
  GPRS_SUB=2  "factor pair": the factor as a pair (hi = target.first / equation.first, lo from the
              fma remainder), the shift hi * rhs + lo * rhs carried as a pair.
  GPRS_SUB=3  "zero by rounding": today's shift, then a new side that is within 2^-53 times the
              summed sizes of what entered it (|old side| + |factor * rhs|) becomes 0 (rule F8 of
              REPAIR_DESIGN.md, written for coefficients, applied to the side).
  GPRS_EXTRACT=1  the empty-row rule before the extraction whatever the switches are (as the
              sketch of the earlier triage: today's remove_empty_rows also with the row rules off).
  GPRS_EXTRACT=2  the same with the singleton-row rule: rows with no or one free entry go
              through today's empty_row / singleton_row until a pass finds none.
"""
import sys, pathlib

tree = pathlib.Path(sys.argv[1])


def patch(rel, pairs):
    p = tree / rel
    s = p.read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            raise SystemExit(f"{rel}: anchor found {s.count(old)} times:\n{old}")
        s = s.replace(old, new)
    p.write_text(s)


patch("include/gprs/numerics.hpp", [(
    "#include <limits>\n",
    "#include <limits>\n#include <cstdlib>\n\n"
    "namespace gprs {\n"
    "// HAND PATCH (triage of seed 7100182910335): candidates by environment variable.\n"
    "inline int hand_sub()\n{\n  static int v = std::getenv(\"GPRS_SUB\") ? std::atoi(std::getenv(\"GPRS_SUB\")) : 0;\n  return v;\n}\n"
    "inline int hand_extract()\n{\n  static int v = std::getenv(\"GPRS_EXTRACT\") ? std::atoi(std::getenv(\"GPRS_EXTRACT\")) : 0;\n  return v;\n}\n"
    "}  // namespace gprs\n",
)])

patch("include/gprs/state.hpp", [(
    "  void shift_row_sides(int32_t row, double a, double b);\n",
    "  void shift_row_sides(int32_t row, double a, double b);\n"
    "  // HAND PATCH: the same with the shift given as a pair.\n"
    "  void shift_row_sides_by(int32_t row, dd_t shift);\n",
)])

patch("src/state_ops.cpp", [(
    "void state_t::scale_row(int32_t row, double factor, bool integral)\n",
    "void state_t::shift_row_sides_by(int32_t row, dd_t shift)\n{\n"
    "  gprs_assert(row_alive[row]);\n"
    "  bool ordered = row_lower[row] <= row_upper[row];\n"
    "  if (row_lower[row] > -inf) {\n    row_lower[row] = dd_residual(row_lower[row], shift);\n    ++side_changes;\n  }\n"
    "  if (row_upper[row] < inf) {\n    row_upper[row] = dd_residual(row_upper[row], shift);\n    ++side_changes;\n  }\n"
    "  gprs_assert(!ordered || row_lower[row] <= row_upper[row]);\n  (void)ordered;\n"
    "  ++row_version[row];\n  row_frontier.push(row_event::side, row);\n}\n\n"
    "void state_t::scale_row(int32_t row, double factor, bool integral)\n",
)])

patch("src/rules_parallel_rows.cpp", [
    ("#include <algorithm>\n", "#include <algorithm>\n#include <cstdio>\n"),
    ("// What the removed row can differ by from its multiple of the kept row, in its own units, over\n",
     "// HAND PATCH: rhs * numerator / denominator as a pair. The product is read without rounding and\n"
     "// the quotient carries its remainder: the value is exact wherever it is a double.\n"
     "inline dd_t exact_shift(double rhs, double numerator, double denominator)\n{\n"
     "  parts_t n = parts_of(numerator), d = parts_of(denominator);\n"
     "  double product_error;\n"
     "  double product   = two_prod(rhs, n.mantissa, product_error);\n"
     "  double quotient  = product / d.mantissa;\n"
     "  double remainder = std::fma(-quotient, d.mantissa, product) + product_error;\n"
     "  int exponent     = n.exponent - d.exponent;\n"
     "  return dd_t{std::ldexp(quotient, exponent), std::ldexp(remainder / d.mantissa, exponent)};\n}\n\n"
     "// HAND PATCH, GPRS_SUB_COUNT=1: counts the subtractions whose side shift differs between today's\n"
     "// arithmetic (rounded factor) and the image form, and the sizes of the difference; printed to\n"
     "// stderr at exit.\n"
     "struct hand_counts_t {\n"
     "  long long made = 0, differ = 0, above_1e9 = 0, above_1e8 = 0, zero_exact = 0, zero_differ = 0;\n"
     "  double worst = 0.;\n"
     "  bool on = std::getenv(\"GPRS_SUB_COUNT\") != nullptr;\n"
     "  ~hand_counts_t()\n  {\n"
     "    if (on) {\n"
     "      std::fprintf(stderr, \"SUBCOUNT subtractions with a side shift %lld | side differs from the image form %lld | \"\n"
     "                   \"by more than 1e-9: %lld | by more than 1e-8: %lld | largest difference %.6g | \"\n"
     "                   \"image side exactly 0: %lld, of them today's side not 0: %lld\\n\",\n"
     "                   made, differ, above_1e9, above_1e8, worst, zero_exact, zero_differ);\n"
     "    }\n  }\n};\n"
     "inline void hand_count(double side, double factor, double rhs, dd_t shift)\n{\n"
     "  static hand_counts_t counts;\n"
     "  if (!counts.on) { return; }\n"
     "  dd_t product;\n  product.hi = two_prod(factor, rhs, product.lo);\n"
     "  double today = dd_residual(side, product), image = dd_residual(side, shift);\n"
     "  double difference = std::fabs(today - image);\n"
     "  ++counts.made;\n"
     "  counts.differ += difference != 0.;\n"
     "  counts.above_1e9 += difference > 1e-9;\n"
     "  counts.above_1e8 += difference > 1e-8;\n"
     "  counts.worst = std::fmax(counts.worst, difference);\n"
     "  counts.zero_exact += image == 0.;\n"
     "  counts.zero_differ += image == 0. && today != 0.;\n"
     "}\n\n"
     "// What the removed row can differ by from its multiple of the kept row, in its own units, over\n"),
    ("  if (factor * rhs != 0. && (lower > -inf || upper < inf)) {\n    st.shift_row_sides(target.row, factor, rhs);\n  }\n",
     "  if (factor * rhs != 0. && (lower > -inf || upper < inf)) {\n"
     "    hand_count(lower > -inf ? lower : upper, factor, rhs, exact_shift(rhs, target.first, equation.first));\n"
     "    int hand = hand_sub();\n"
     "    if (hand == 1) {\n"
     "      st.shift_row_sides_by(target.row, exact_shift(rhs, target.first, equation.first));\n"
     "    } else if (hand == 2) {\n"
     "      double factor_low = std::fma(-factor, equation.first, target.first) / equation.first;\n"
     "      dd_t shift;\n"
     "      shift.hi = two_prod(factor, rhs, shift.lo);\n"
     "      shift.lo += factor_low * rhs;\n"
     "      st.shift_row_sides_by(target.row, shift);\n"
     "    } else {\n"
     "      st.shift_row_sides(target.row, factor, rhs);\n"
     "      if (hand == 3) {\n"
     "        double moved = std::fabs(factor * rhs);\n"
     "        double new_lower = st.row_lower[target.row], new_upper = st.row_upper[target.row];\n"
     "        if (lower > -inf && std::fabs(new_lower) <= rounding_unit * (std::fabs(lower) + moved)) {\n"
     "          new_lower = 0.;\n        }\n"
     "        if (upper < inf && std::fabs(new_upper) <= rounding_unit * (std::fabs(upper) + moved)) {\n"
     "          new_upper = 0.;\n        }\n"
     "        if (new_lower <= new_upper) {\n"
     "          st.row_lower[target.row] = new_lower;\n          st.row_upper[target.row] = new_upper;\n        }\n"
     "      }\n"
     "    }\n"
     "  }\n"),
])

patch("src/rules_rows.cpp", [(
    "  for (int32_t row = 0; row < st.nrows; ++row) {\n"
    "    if (!st.row_alive[row] || st.row_free_size[row] != 0) { continue; }\n"
    "    result.outcome = empty_row(c, row);\n"
    "    if (result.outcome != rule_outcome_t::ok) { return result; }\n"
    "  }\n  return result;\n",
    "  if (hand_extract() == 2) {\n"
    "    // HAND PATCH: empty and singleton rows, until a pass finds none.\n"
    "    for (bool found = true; found;) {\n"
    "      found = false;\n"
    "      for (int32_t row = 0; row < st.nrows; ++row) {\n"
    "        if (!st.row_alive[row] || st.row_free_size[row] > 1) { continue; }\n"
    "        result.outcome = st.row_free_size[row] == 0 ? empty_row(c, row) : singleton_row(c, row);\n"
    "        if (result.outcome != rule_outcome_t::ok) { return result; }\n"
    "        found = true;\n"
    "      }\n"
    "    }\n"
    "    return result;\n"
    "  }\n"
    "  for (int32_t row = 0; row < st.nrows; ++row) {\n"
    "    if (!st.row_alive[row] || st.row_free_size[row] != 0) { continue; }\n"
    "    result.outcome = empty_row(c, row);\n"
    "    if (result.outcome != rule_outcome_t::ok) { return result; }\n"
    "  }\n  return result;\n",
)])

patch("src/presolve.cpp", [(
    "    if (opt.enabled[rule::row_rules]) {\n      if (result.fixed_point) {\n        gprs_assert(no_empty_row());\n",
    "    // HAND PATCH: GPRS_EXTRACT runs the pass whatever the switches are.\n"
    "    if (opt.enabled[rule::row_rules] || hand_extract() != 0) {\n"
    "      if (opt.enabled[rule::row_rules] && result.fixed_point && hand_extract() != 2) {\n        gprs_assert(no_empty_row());\n",
)])
print("hand patches applied to", tree)
