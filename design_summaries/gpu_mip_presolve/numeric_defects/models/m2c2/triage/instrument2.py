#!/usr/bin/env python3
"""instrument2.py <engine tree that instrument.py has patched>

More trace prints for the triage of campaign seed 7100182910335 (m2c2): the tests of the
parallel rows that decide a subtraction (compare, core_drift, subtract of
src/rules_parallel_rows.cpp) and the parts of the side shift (shifted_side of
src/state_ops.cpp). Prints only, behind GPRS_TRACE.
"""
import sys, pathlib

tree = pathlib.Path(sys.argv[1])
D = "%.17g (%a)"


def patch(rel, pairs):
    p = tree / rel
    s = p.read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            raise SystemExit(f"{rel}: anchor found {s.count(old)} times:\n{old}")
        s = s.replace(old, new)
    p.write_text(s)


patch("src/rules_parallel_rows.cpp", [
    # compare: the ratio and what each core entry is off it by
    ("    double off = std::fabs(b - result.ratio * a);\n",
     "    double off = std::fabs(b - result.ratio * a);\n"
     f"    TRI(\"      compare r%d with r%d, x%d: b {D} - ratio {D} * a {D}: off {D}, limit tol.zero * |b| = {D}\\n\","
     " s.self.row, other, csr.index[e], b, b, result.ratio, result.ratio, a, a, off, off, tol.zero * std::fabs(b), tol.zero * std::fabs(b));\n"),
    ("  result.parallel  = true;\n  result.identical = identical;\n",
     "  result.parallel  = true;\n  result.identical = identical;\n"
     f"  TRI(\"      compare r%d with r%d: parallel, ratio {D}, identical %d\\n\", s.self.row, other, result.ratio, result.ratio, (int)identical);\n"),
    # core_drift: the exact cross products
    ("    if (difference == 0.) { continue; }\n    double size = std::ldexp(difference / af.mantissa, a.exponent + bf.exponent - af.exponent);\n",
     f"    TRI(\"      core_drift r%d x%d: removed {D} * kept_first {D} - kept {D} * removed_first {D}: difference of the mantissa products %a\\n\","
     " other, col, std::ldexp(b.mantissa, b.exponent), std::ldexp(b.mantissa, b.exponent), kept_first, kept_first,"
     " std::ldexp(a.mantissa, a.exponent), std::ldexp(a.mantissa, a.exponent), removed_first, removed_first, difference);\n"
     "    if (difference == 0.) { continue; }\n    double size = std::ldexp(difference / af.mantissa, a.exponent + bf.exponent - af.exponent);\n"),
    # subtract: the factor, the growths, the right-hand side, the size tests
    ("  double value = equation.singles == 1 ? -factor * equation.single_value : 0.;\n",
     f"  TRI(\"      subtract: target r%d -= factor * equation r%d; factor = target.first {D} / equation.first {D} = {D}\\n\","
     " target.row, equation.row, target.first, target.first, equation.first, equation.first, factor, factor);\n"
     f"  TRI(\"      subtract: singles equation %d target %d, target.single_min {D}, grow_equation {D}, grow_target {D}\\n\","
     " equation.singles, target.singles, target.single_min, target.single_min, grow_equation, grow_equation, grow_target, grow_target);\n"
     f"  TRI(\"      subtract: rhs = side of the equation {D} less its fixed terms (hi {D} lo {D}) = {D}; factor * rhs = {D}; sides of the target [{D}, {D}], fixed terms of the target hi {D} lo {D}\\n\","
     " st.row_upper[equation.row], st.row_upper[equation.row], equation.fixed_terms.hi, equation.fixed_terms.hi, equation.fixed_terms.lo, equation.fixed_terms.lo,"
     " rhs, rhs, factor * rhs, factor * rhs, lower, lower, upper, upper, target.fixed_terms.hi, target.fixed_terms.hi, target.fixed_terms.lo, target.fixed_terms.lo);\n"
     f"  TRI(\"      subtract: size limit tol.feasibility / tol.side_error = %.17g; cores identical %d\\n\", tol.feasibility / tol.side_error, (int)cores.identical);\n"
     "  double value = equation.singles == 1 ? -factor * equation.single_value : 0.;\n"),
    ("    if (!(drift <= drift_limit)) { return subtraction_t::left_to_the_bounds; }\n    if (!(behind.owed + drift <= limit.owed) ||",
     f"    TRI(\"      subtract: core_drift {D} (limit {D}), skew {D}\\n\", drift, drift, drift_limit, drift_limit, skew, skew);\n"
     "    if (!(drift <= drift_limit)) { return subtraction_t::left_to_the_bounds; }\n    if (!(behind.owed + drift <= limit.owed) ||"),
])

patch("src/state_ops.cpp", [
    ("  product.hi = two_prod(a, b, product.lo);\n  return dd_residual(side, product);\n",
     "  product.hi = two_prod(a, b, product.lo);\n"
     "  {\n    double tri_error;\n    double tri_d = two_sum(side, -product.hi, tri_error);\n"
     f"    TRI(\"      shifted_side: side {D} - a {D} * b {D}: product hi {D} lo {D}; two_sum(side, -hi) = {D} error {D}; result {D}\\n\","
     " side, side, a, a, b, b, product.hi, product.hi, product.lo, product.lo, tri_d, tri_d, tri_error, tri_error,"
     " tri_d + (tri_error - product.lo), tri_d + (tri_error - product.lo));\n  }\n"
     "  return dd_residual(side, product);\n"),
])
print("instrumented (2)", tree)
