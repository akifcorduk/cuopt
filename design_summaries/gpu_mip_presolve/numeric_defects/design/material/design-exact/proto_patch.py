"""proto_patch.py <tree/gpu_presolve>

Applies the prototype of the design "take nothing" to a git archive copy of the engine at
897d43eb0. Every change is behind a bit of GPRS_EXACT (src/exact_mode.hpp); with GPRS_EXACT
unset the engine is unchanged (checked by the hashes of the 240 and the 17).
Each replacement must match exactly once.
"""

import sys
from pathlib import Path

ROOT = Path(sys.argv[1])


def patch(name, pairs):
    path = ROOT / name
    text = path.read_text()
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit("%s: %d matches for:\n%s" % (name, text.count(old), old))
        text = text.replace(old, new)
    path.write_text(text)


# ---- state: what the sides of a row are known to be off by ----
patch(
    "include/gprs/state.hpp",
    [
        (
            "  std::vector<uint32_t> row_version;\n",
            "  std::vector<uint32_t> row_version;\n"
            "  // PROTOTYPE: bound of what the rounding of shifts, scalings and absorbed terms has\n"
            "  // moved the sides of the row by, in its units.\n"
            "  std::vector<double> row_side_err;\n",
        )
    ],
)
patch(
    "src/state_build.cpp",
    [
        (
            "  row_version.assign(nrows, 0);\n",
            "  row_version.assign(nrows, 0);\n  row_side_err.assign(nrows, 0.);\n",
        )
    ],
)
patch(
    "src/state_ops.cpp",
    [
        (
            "  bool ordered = row_lower[row] <= row_upper[row];\n  if (row_lower[row] > -inf) {\n"
            "    row_lower[row] = shifted_side(row_lower[row], a, b);",
            "  bool ordered = row_lower[row] <= row_upper[row];\n"
            "  {\n"
            "    double size = std::fabs(a * b);\n"
            "    if (row_lower[row] > -inf) { size = std::fmax(size, std::fabs(row_lower[row])); }\n"
            "    if (row_upper[row] < inf) { size = std::fmax(size, std::fabs(row_upper[row])); }\n"
            "    row_side_err[row] += 2. * rounding_unit * size;\n"
            "  }\n"
            "  if (row_lower[row] > -inf) {\n"
            "    row_lower[row] = shifted_side(row_lower[row], a, b);",
        ),
        (
            "  if (row_lower[row] > -inf) {\n    row_lower[row] *= factor;",
            "  {\n"
            "    double size = 0.;\n"
            "    if (row_lower[row] > -inf) { size = std::fabs(row_lower[row]); }\n"
            "    if (row_upper[row] < inf) { size = std::fmax(size, std::fabs(row_upper[row])); }\n"
            "    row_side_err[row] = (row_side_err[row] + rounding_unit * size) * factor;\n"
            "  }\n"
            "  if (row_lower[row] > -inf) {\n    row_lower[row] *= factor;",
        ),
    ],
)
patch(
    "src/state_storage.cpp",
    [
        (
            "    double moved = dd_residual(*side, fixed_terms);\n"
            "    gprs_assert(std::isfinite(moved));\n",
            "    double moved = dd_residual(*side, fixed_terms);\n"
            "    gprs_assert(std::isfinite(moved));\n"
            "    if (error != 0. || fixed_terms.lo != 0.) {\n"
            "      st.row_side_err[row] += 2. * rounding_unit * std::fmax(std::fabs(*side), fixed_size);\n"
            "    }\n",
        )
    ],
)

# ---- bounds: crossings ----
patch(
    "src/rules_bounds.cpp",
    [
        ("#include <gprs/rules.hpp>\n", '#include <gprs/rules.hpp>\n\n#include "exact_mode.hpp"\n'),
        (
            "  double upper = st.col_upper[col];\n"
            "  if (lower == inf || lower - upper > st.tol.feasibility) {\n"
            "    return {rule_outcome_t::infeasible, false};\n"
            "  }\n",
            "  double upper = st.col_upper[col];\n"
            "  if (lower == inf || lower - upper > st.tol.feasibility) {\n"
            "    return {rule_outcome_t::infeasible, false};\n"
            "  }\n"
            "  if (exact::on(exact::crossing) && !exact::tolerant_now() &&\n"
            "      lower - upper > 4. * rounding_unit * std::fmax(std::fabs(lower), std::fabs(upper))) {\n"
            "    exact::bump(exact::count::cross_cut);\n"
            "    return {};\n"
            "  }\n",
        ),
        (
            "  double lower = st.col_lower[col];\n"
            "  if (upper == -inf || lower - upper > st.tol.feasibility) {\n"
            "    return {rule_outcome_t::infeasible, false};\n"
            "  }\n",
            "  double lower = st.col_lower[col];\n"
            "  if (upper == -inf || lower - upper > st.tol.feasibility) {\n"
            "    return {rule_outcome_t::infeasible, false};\n"
            "  }\n"
            "  if (exact::on(exact::crossing) && !exact::tolerant_now() &&\n"
            "      lower - upper > 4. * rounding_unit * std::fmax(std::fabs(lower), std::fabs(upper))) {\n"
            "    exact::bump(exact::count::cross_cut);\n"
            "    return {};\n"
            "  }\n",
        ),
    ],
)

# ---- row rules ----
patch(
    "src/rules_rows.cpp",
    [
        ('#include "forcing.hpp"\n', '#include "exact_mode.hpp"\n#include "forcing.hpp"\n'),
        # singleton row: integer rounding in the units of the row, crossings left
        (
            "  // The row passed the infeasibility test in its own units. With |a| < 1 the same violation is\n"
            "  // larger in the units of the column, where tighten_lower / tighten_upper would reject it.\n"
            "  double magnitude = std::fabs(a);\n"
            "  if (lower > st.col_upper[col] && magnitude * (lower - st.col_upper[col]) <= c.tol.feasibility) {\n"
            "    lower = st.col_upper[col];\n"
            "  }\n"
            "  if (upper < st.col_lower[col] && magnitude * (st.col_lower[col] - upper) <= c.tol.feasibility) {\n"
            "    upper = st.col_lower[col];\n"
            "  }\n",
            "  double magnitude = std::fabs(a);\n"
            "  bool strict      = !exact::tolerant_now();\n"
            "  // PROTOTYPE: an integer bound is rounded from a value within the rounding of the row,\n"
            "  // divided by |a|; in the final pass within what is left of the tolerance of the row.\n"
            "  if (exact::on(exact::int_round) && st.is_integer(col)) {\n"
            "    double take = exact::row_rounding(st, row);\n"
            "    if (!strict) { take = std::fmax(take, std::fmin(c.tol.feasibility, c.tol.feasibility * magnitude)); }\n"
            "    double slack = take / magnitude;\n"
            "    double old_lower = round_lower_integer(lower, c.tol), old_upper = round_upper_integer(upper, c.tol);\n"
            "    double new_lower = std::isfinite(lower) ? std::ceil(lower - slack) : lower;\n"
            "    double new_upper = std::isfinite(upper) ? std::floor(upper + slack) : upper;\n"
            "    if (new_lower > new_upper && !(old_lower > old_upper)) {\n"
            "      exact::bump(exact::count::sing_left);\n"
            "      return rule_outcome_t::ok;\n"
            "    }\n"
            "    if (new_lower != old_lower) { exact::bump(new_lower > old_lower ? exact::count::int_tighter : exact::count::int_looser); }\n"
            "    if (new_upper != old_upper) { exact::bump(new_upper < old_upper ? exact::count::int_tighter : exact::count::int_looser); }\n"
            "    lower = new_lower;\n"
            "    upper = new_upper;\n"
            "  }\n"
            "  // The row passed the infeasibility test in its own units. With |a| < 1 the same violation is\n"
            "  // larger in the units of the column, where tighten_lower / tighten_upper would reject it.\n"
            "  double closing = c.tol.feasibility;\n"
            "  if (exact::on(exact::crossing) && strict) { closing = exact::row_rounding(st, row); }\n"
            "  if (lower > st.col_upper[col] && magnitude * (lower - st.col_upper[col]) <= closing) {\n"
            "    lower = st.col_upper[col];\n"
            "  }\n"
            "  if (upper < st.col_lower[col] && magnitude * (st.col_lower[col] - upper) <= closing) {\n"
            "    upper = st.col_lower[col];\n"
            "  }\n"
            "  if (exact::on(exact::crossing) && strict &&\n"
            "      (lower > st.col_upper[col] || upper < st.col_lower[col]) &&\n"
            "      !(lower - st.col_upper[col] > c.tol.feasibility) &&\n"
            "      !(st.col_lower[col] - upper > c.tol.feasibility)) {\n"
            "    // A crossing inside the tolerance and beyond rounding: the row stays.\n"
            "    exact::bump(exact::count::sing_left);\n"
            "    return rule_outcome_t::ok;\n"
            "  }\n",
        ),
        # forcing row
        (
            "  if (!forcing(c.tol, entries, gap, error, at_minimum)) { return false; }\n\n"
            "  st.delete_row(row);",
            "  if (!forcing(c.tol, entries, gap, error, at_minimum)) { return false; }\n"
            "  if (exact::on(exact::forcing_gap) && !exact::tolerant_now() &&\n"
            "      !(std::fabs(gap) + error <= exact::row_rounding(st, row))) {\n"
            "    exact::bump(exact::count::forcing_refused);\n"
            "    return false;\n"
            "  }\n\n"
            "  st.delete_row(row);",
        ),
        # redundant row
        (
            "  bool upper_redundant =\n"
            "    upper == inf || (max_finite && dd_residual(upper, max_sum) >= max_error - feas);\n"
            "  bool lower_redundant =\n"
            "    lower == -inf || (min_finite && dd_residual(lower, min_sum) <= feas - min_error);\n"
            "  if (upper_redundant && lower_redundant) {\n",
            "  bool upper_redundant =\n"
            "    upper == inf || (max_finite && dd_residual(upper, max_sum) >= max_error - feas);\n"
            "  bool lower_redundant =\n"
            "    lower == -inf || (min_finite && dd_residual(lower, min_sum) <= feas - min_error);\n"
            "  if (exact::on(exact::redundant) && !exact::tolerant_now() && upper_redundant &&\n"
            "      lower_redundant) {\n"
            "    double take = exact::on(exact::red_zero) ? 0. : exact::row_rounding(st, row);\n"
            "    bool up  = upper == inf || dd_residual(upper, max_sum) >= max_error - take;\n"
            "    bool low = lower == -inf || dd_residual(lower, min_sum) <= take - min_error;\n"
            "    if (!(up && low)) {\n"
            "      exact::bump(exact::count::red_refused);\n"
            "      upper_redundant = false;\n"
            "    } else if ((upper != inf && dd_residual(upper, max_sum) < 0.) ||\n"
            "               (lower != -inf && dd_residual(lower, min_sum) > 0.)) {\n"
            "      exact::bump(exact::count::red_rounding);\n"
            "    }\n"
            "  }\n"
            "  if (upper_redundant && lower_redundant) {\n"
            "    if (exact::tolerant_now()) { exact::bump(exact::count::final_rows); }\n",
        ),
    ],
)

# ---- propagation: integer rounding in the units of the row ----
patch(
    "src/rules_propagation.cpp",
    [
        ('#include "implied.hpp"\n', '#include "exact_mode.hpp"\n#include "implied.hpp"\n'),
        (
            "  double rounding       = st.is_integer(col) ? bound_rounding(bound) : 0.;\n"
            "  bound_change_t change = is_upper ? tighten_upper(st, c.ps, col, bound + rounding)\n"
            "                                   : tighten_lower(st, c.ps, col, bound - rounding);\n",
            "  double rounding       = st.is_integer(col) ? bound_rounding(bound) : 0.;\n"
            "  if (exact::on(exact::int_round) && st.is_integer(col)) {\n"
            "    double slack = rounding + exact::row_rounding(st, row) / std::fabs(k.a);\n"
            "    double today = is_upper ? round_upper_integer(bound + rounding, c.tol)\n"
            "                            : round_lower_integer(bound - rounding, c.tol);\n"
            "    double strict = is_upper ? std::floor(bound + slack) : std::ceil(bound - slack);\n"
            "    if (strict != today) {\n"
            "      bool better = is_upper ? strict < st.col_upper[col] : strict > st.col_lower[col];\n"
            "      bool tighter = is_upper ? strict < today : strict > today;\n"
            "      if (better || !tighter) { exact::bump(tighter ? exact::count::int_tighter : exact::count::int_looser); }\n"
            "    }\n"
            "    bound    = strict;\n"
            "    rounding = 0.;\n"
            "  }\n"
            "  bound_change_t change = is_upper ? tighten_upper(st, c.ps, col, bound + rounding)\n"
            "                                   : tighten_lower(st, c.ps, col, bound - rounding);\n",
        ),
    ],
)

# ---- forcing test shared with simple probing: nothing changed there; probing below ----
patch(
    "src/rules_simple_probing.cpp",
    [
        ('#include "forcing.hpp"\n', '#include "exact_mode.hpp"\n#include "forcing.hpp"\n'),
        (
            "  if (!forcing(c.tol, at_min, g.low, g.low_error, true) ||\n"
            "      !forcing(c.tol, at_max, -g.high, g.high_error, false)) {\n"
            "    return probe_t::no;\n"
            "  }\n",
            "  if (!forcing(c.tol, at_min, g.low, g.low_error, true) ||\n"
            "      !forcing(c.tol, at_max, -g.high, g.high_error, false)) {\n"
            "    return probe_t::no;\n"
            "  }\n"
            "  if (exact::on(exact::forcing_gap)) {\n"
            "    double take = exact::row_rounding(st, row);\n"
            "    if (!(std::fabs(g.low) + g.low_error <= take) || !(std::fabs(g.high) + g.high_error <= take)) {\n"
            "      exact::bump(exact::count::probe_refused);\n"
            "      return probe_t::no;\n"
            "    }\n"
            "  }\n",
        ),
    ],
)

# ---- implied-bound band ----
patch(
    "src/implied.hpp",
    [
        ("#include <gprs/state.hpp>\n", '#include <gprs/state.hpp>\n\n#include "exact_mode.hpp"\n'),
        (
            "  return 2. * (bound_rounding(bound) + tol.activity_error_share * tol.feasibility);\n",
            "  if (exact::on(exact::band)) { return 2. * bound_rounding(bound); }\n"
            "  return 2. * (bound_rounding(bound) + tol.activity_error_share * tol.feasibility);\n",
        ),
    ],
)
patch(
    "src/rules_singleton_cols.cpp",
    [
        (
            "  if (!implied_free(c, row, s, side)) {\n",
            "  if (exact::on(exact::band) && !implied_free(c, row, s, side)) {\n"
            "    // Would the band of today have passed?\n"
            "    candidate_t k;\n"
            "    bool wide = true;\n"
            "    double lower = st.col_lower[s.col], upper = st.col_upper[s.col];\n"
            "    double share = 2. * c.tol.activity_error_share * c.tol.feasibility;\n"
            "    if (upper < inf) {\n"
            "      wide = range_end(c, row, s.slot, side, s.a > 0, k) &&\n"
            "             k.bound + candidate_slack(k) <= upper + implied_tolerance(c.tol, upper) + share;\n"
            "    }\n"
            "    if (wide && lower > -inf) {\n"
            "      wide = range_end(c, row, s.slot, side, s.a < 0, k) &&\n"
            "             k.bound - candidate_slack(k) >= lower - implied_tolerance(c.tol, lower) - share;\n"
            "    }\n"
            "    if (wide) { exact::bump(exact::count::band_refused); }\n"
            "  }\n"
            "  if (!implied_free(c, row, s, side)) {\n",
        ),
    ],
)

# ---- row tightening ----
patch(
    "src/rules_tightening.cpp",
    [
        ("#include <gprs/rules.hpp>\n", '#include <gprs/rules.hpp>\n\n#include "exact_mode.hpp"\n'),
        (
            "    double scaled = x * q;\n"
            "    if (std::fabs(scaled - std::round(scaled)) <= eps) { return q; }\n",
            "    double scaled = x * q;\n"
            "    double allowed = eps < 0. ? 4. * rounding_unit * std::fabs(scaled) : eps;\n"
            "    if (std::fabs(scaled - std::round(scaled)) <= allowed) { return q; }\n",
        ),
        (
            "      integral_denominator(std::fabs(st.csr.value[e]) * product, c.tol.zero, max_integral_scale);\n",
            "      integral_denominator(std::fabs(st.csr.value[e]) * product,\n"
            "                           exact::on(exact::tightening) ? -1. : c.tol.zero,\n"
            "                           max_integral_scale);\n"
            "    if (q == 0 && exact::on(exact::tightening) &&\n"
            "        integral_denominator(std::fabs(st.csr.value[e]) * product, c.tol.zero, max_integral_scale) != 0) {\n"
            "      exact::bump(exact::count::coef_refused);\n"
            "    }\n",
        ),
        (
            "    double delta   = std::fabs(scaled - nearest);\n"
            "    if (delta > c.tol.zero || nearest == 0. || std::fabs(nearest) > max_integral_coefficient) {\n"
            "      return false;\n"
            "    }\n",
            "    double delta   = std::fabs(scaled - nearest);\n"
            "    if (exact::on(exact::tightening)) {\n"
            "      // The product without rounding: a * scale = scaled + low.\n"
            "      double low;\n"
            "      two_prod(st.csr.value[e], scale, low);\n"
            "      delta = std::fabs((scaled - nearest) + low);\n"
            "      if (delta > 4. * rounding_unit * std::fabs(nearest)) {\n"
            "        if (delta <= c.tol.zero) { exact::bump(exact::count::coef_refused); }\n"
            "        return false;\n"
            "      }\n"
            "    }\n"
            "    if (delta > c.tol.zero || nearest == 0. || std::fabs(nearest) > max_integral_coefficient) {\n"
            "      return false;\n"
            "    }\n",
        ),
        (
            "  double integral = is_lower ? std::ceil(scaled - feas) : std::floor(scaled + feas);\n",
            "  double integral = is_lower ? std::ceil(scaled - feas) : std::floor(scaled + feas);\n"
            "  if (exact::on(exact::tightening)) {\n"
            "    double fixed  = std::fabs(dd_value(fixed_terms));\n"
            "    double take   = 4. * rounding_unit * (std::fabs(side) + fixed) * scale;\n"
            "    double strict = is_lower ? std::ceil(scaled - take) : std::floor(scaled + take);\n"
            "    if (strict != integral) { exact::bump(exact::count::side_tighter); }\n"
            "    integral = strict;\n"
            "    feas     = std::fmax(take, 0.);\n"
            "  }\n",
        ),
    ],
)
patch(
    "src/integral.hpp",
    [
        ("#include <gprs/state.hpp>\n", '#include <gprs/state.hpp>\n\n#include "exact_mode.hpp"\n'),
        (
            "  if (!(delta <= tol.zero) || !(std::fabs(a * nearest - b) <= tol.zero)) {\n"
            "    f.integral = false;\n"
            "    return;\n"
            "  }\n",
            "  if (!(delta <= tol.zero) || !(std::fabs(a * nearest - b) <= tol.zero)) {\n"
            "    f.integral = false;\n"
            "    return;\n"
            "  }\n"
            "  if (exact::on(exact::tightening)) {\n"
            "    double low;\n"
            "    double product = two_prod(a, nearest, low);\n"
            "    double off     = std::fabs((product - b) + low);\n"
            "    if (off > 4. * rounding_unit * std::fabs(b)) {\n"
            "      exact::bump(exact::count::alias_refused);\n"
            "      f.integral = false;\n"
            "      return;\n"
            "    }\n"
            "    delta = off / std::fabs(a);\n"
            "  }\n",
        ),
        (
            "  if (!(std::fabs(ratio - nearest) <= tol.zero) || !(f.side_error <= tol.feasibility)) {\n"
            "    f.integral = false;\n"
            "  }\n",
            "  if (!(std::fabs(ratio - nearest) <= tol.zero) || !(f.side_error <= tol.feasibility)) {\n"
            "    f.integral = false;\n"
            "  }\n"
            "  if (f.integral && exact::on(exact::tightening)) {\n"
            "    double low;\n"
            "    double product = two_prod(a, nearest, low);\n"
            "    f.side_error   = std::fabs((product - side) + low);\n"
            "    if (f.side_error > 8. * rounding_unit * std::fmax(std::fabs(side), std::fabs(a))) {\n"
            "      exact::bump(exact::count::alias_refused);\n"
            "      f.integral = false;\n"
            "    }\n"
            "  }\n",
        ),
    ],
)

# ---- parallel rows ----
patch(
    "src/rules_parallel_rows.cpp",
    [
        ("#include <gprs/rules.hpp>\n", '#include <gprs/rules.hpp>\n\n#include "exact_mode.hpp"\n'),
        (
            "    if (!(off <= tol.zero * std::fabs(b))) { return result; }\n",
            "    if (!(off <= tol.zero * std::fabs(b))) { return result; }\n"
            "    if (exact::on(exact::parallel) && off > 4. * rounding_unit * std::fabs(b)) {\n"
            "      exact::bump(exact::count::par_refused);\n"
            "      return result;\n"
            "    }\n",
        ),
        (
            "  double beyond = tol.feasibility + std::fmax(0., tol.feasibility - limit.owed);\n",
            "  double beyond = tol.feasibility + std::fmax(0., tol.feasibility - limit.owed);\n"
            "  if (exact::on(exact::parallel)) { beyond = tol.feasibility + limit.owed; }\n",
        ),
        (
            "    if (!(off <= tol.feasibility)) { return merge_t::left_for_now; }\n",
            "    if (!(off <= tol.feasibility)) { return merge_t::left_for_now; }\n"
            "    if (exact::on(exact::parallel) &&\n"
            "        !(off <= 8. * rounding_unit * scale *\n"
            "                   std::fmax(std::fabs(kept_lower), std::fabs(kept_upper)) + drift)) {\n"
            "      exact::bump(exact::count::par_refused);\n"
            "      return merge_t::left;\n"
            "    }\n",
        ),
    ],
)

# ---- aliases: double-double maps, zero by rounding, cut maps stay ----
patch(
    "include/gprs/postsolve.hpp",
    [
        (
            "struct alias_map_t {\n  int32_t col;\n  int32_t root;\n  int32_t row;\n  double scale;\n  double offset;\n};\n",
            "struct alias_map_t {\n  int32_t col;\n  int32_t root;\n  int32_t row;\n  double scale;\n  double offset;\n"
            "  // PROTOTYPE: scale + scale_low and offset + offset_low are the map without rounding.\n"
            "  double scale_low  = 0.;\n  double offset_low = 0.;\n};\n",
        )
    ],
)
patch(
    "src/alias_forest.cpp",
    [
        ("#include <utility>\n", '#include <utility>\n\n#include "exact_mode.hpp"\n'),
        (
            "struct edge_map_t {\n  bool admissible;\n  double scale;\n  double offset;\n};\n",
            "struct edge_map_t {\n  bool admissible;\n  double scale;\n  double offset;\n"
            "  double scale_low  = 0.;\n  double offset_low = 0.;\n};\n\n"
            "// numerator / denominator as a double-double: quotient + low.\n"
            "inline double quotient_dd(double numerator, double denominator, double& low)\n"
            "{\n"
            "  double q = numerator / denominator;\n"
            "  low      = std::isfinite(q) ? std::fma(-q, denominator, numerator) / denominator : 0.;\n"
            "  return q;\n"
            "}\n\n"
            "// (a + a_low) * (b + b_low) as a double-double.\n"
            "inline double product_dd(double a, double a_low, double b, double b_low, double& low)\n"
            "{\n"
            "  double error;\n"
            "  double p = two_prod(a, b, error);\n"
            "  low      = error + (a * b_low + a_low * b);\n"
            "  return p;\n"
            "}\n",
        ),
        (
            "  map.scale  = -parent_coef / child_coef;\n  map.offset = edge.rhs / child_coef;\n",
            "  map.scale  = -parent_coef / child_coef;\n  map.offset = edge.rhs / child_coef;\n"
            "  if (exact::on(exact::cancel) && !st.is_integer(child)) {\n"
            "    map.scale  = quotient_dd(-parent_coef, child_coef, map.scale_low);\n"
            "    map.offset = quotient_dd(edge.rhs, child_coef, map.offset_low);\n"
            "  }\n",
        ),
        (
            "  std::vector<double> scale(n), offset(n);\n",
            "  std::vector<double> scale(n), offset(n);\n"
            "  std::vector<double> scale_low(n, 0.), offset_low(n, 0.);\n",
        ),
        (
            "          scale[v]                 = map.scale * scale[u];\n"
            "          offset[v]                = map.scale * offset[u] + map.offset;\n",
            "          scale[v]                 = map.scale * scale[u];\n"
            "          offset[v]                = map.scale * offset[u] + map.offset;\n"
            "          if (exact::on(exact::cancel)) {\n"
            "            double low, product_low, sum_error;\n"
            "            double s = product_dd(map.scale, map.scale_low, scale[u], scale_low[u], low);\n"
            "            scale[v]     = s + low;\n"
            "            scale_low[v] = std::isfinite(scale[v]) ? (s - scale[v]) + low : 0.;\n"
            "            double p = product_dd(map.scale, map.scale_low, offset[u], offset_low[u], product_low);\n"
            "            double o = two_sum(p, map.offset, sum_error);\n"
            "            double tail = sum_error + product_low + map.offset_low;\n"
            "            offset[v]     = o + tail;\n"
            "            offset_low[v] = std::isfinite(offset[v]) ? (o - offset[v]) + tail : 0.;\n"
            "          }\n",
        ),
        (
            "          maps.push_back(alias_map_t{touched[v], touched[root], edge.row, scale[v], offset[v]});\n",
            "          maps.push_back(alias_map_t{touched[v], touched[root], edge.row, scale[v], offset[v],\n"
            "                                     scale_low[v], offset_low[v]});\n",
        ),
    ],
)
patch(
    "src/alias_apply.hpp",
    [
        ("#include <gprs/state.hpp>\n", '#include <gprs/state.hpp>\n\n#include "exact_mode.hpp"\n'),
        # integer root: transfer rounding within rounding only
        (
            "    double slack = tol.feasibility / std::fmax(1., std::fabs(map.scale));\n",
            "    double slack = tol.feasibility / std::fmax(1., std::fabs(map.scale));\n"
            "    if (exact::on(exact::int_round)) {\n"
            "      slack = 4. * rounding_unit * std::fabs(map.offset / map.scale);\n"
            "    }\n",
        ),
        # substitution arithmetic
        (
            "    double moved = a * map.scale;\n"
            "    if (map.offset != 0.) { st.shift_row_sides(row, a, map.offset); }\n",
            "    double moved = a * map.scale;\n"
            "    double moved_low = 0.;\n"
            "    if (exact::on(exact::cancel)) {\n"
            "      double error;\n"
            "      moved     = two_prod(a, map.scale, error);\n"
            "      moved_low = error + a * map.scale_low;\n"
            "    }\n"
            "    if (map.offset != 0.) {\n"
            "      st.shift_row_sides(row, a, map.offset);\n"
            "      if (exact::on(exact::cancel) && map.offset_low != 0.) {\n"
            "        // The low part of the offset: below a rounding unit of a * offset.\n"
            "        double low = a * map.offset_low;\n"
            "        if (st.row_lower[row] > -inf && st.row_lower[row] - low != st.row_lower[row]) {\n"
            "          st.row_lower[row] -= low;\n"
            "        }\n"
            "        if (st.row_upper[row] < inf && st.row_upper[row] - low != st.row_upper[row]) {\n"
            "          st.row_upper[row] -= low;\n"
            "        }\n"
            "        // A side that is rounding of what entered it is zero.\n"
            "        double noise = 2. * rounding_unit * std::fabs(a * map.offset);\n"
            "        if (st.row_lower[row] > -inf && std::fabs(st.row_lower[row]) <= noise) { st.row_lower[row] = 0.; }\n"
            "        if (st.row_upper[row] < inf && std::fabs(st.row_upper[row]) <= noise) { st.row_upper[row] = 0.; }\n"
            "      }\n"
            "    }\n",
        ),
        (
            "    double old = st.csr.value[at];\n"
            "    double sum = old + moved;\n"
            "    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) {\n",
            "    double old = st.csr.value[at];\n"
            "    double sum = old + moved;\n"
            "    bool zero  = std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved));\n"
            "    if (exact::on(exact::cancel)) {\n"
            "      double error;\n"
            "      double high = two_sum(old, moved, error);\n"
            "      double exact_sum = high + (error + moved_low);\n"
            "      if (exact_sum != sum) { exact::bump(exact::count::sum_changed); }\n"
            "      sum  = exact_sum;\n"
            "      // Zero when it is zero, or the rounding of the two terms as they were given.\n"
            "      zero = std::fabs(sum) <= rounding_unit * (std::fabs(old) + std::fabs(moved));\n"
            "      if (zero && sum != 0.) { exact::bump(exact::count::noise_dropped); }\n"
            "    }\n"
            "    if (zero) {\n",
        ),
    ],
)
print("patched")

# ---- second part: parallel shares, cut maps, final pass, counters ----
patch(
    "src/rules_parallel_rows.cpp",
    [
        (
            "  const carried_t limit{opt.parallel_tolerance_share * tol.feasibility,\n"
            "                        opt.parallel_side_share * tol.feasibility};\n",
            "  const bool strict_rows = exact::on(exact::parallel);\n"
            "  const carried_t limit{(strict_rows ? 1e-3 : opt.parallel_tolerance_share) * tol.feasibility,\n"
            "                        (strict_rows ? 1e-4 : opt.parallel_side_share) * tol.feasibility};\n",
        ),
        (
            "          if (!(drift <= opt.parallel_drift_share * tol.feasibility)) {\n",
            "          if (!(drift <= (strict_rows ? 1e-4 : opt.parallel_drift_share) * tol.feasibility)) {\n",
        ),
        (
            "                                    opt.parallel_drift_share * tol.feasibility,\n",
            "                                    (strict_rows ? 1e-4 : opt.parallel_drift_share) * tol.feasibility,\n",
        ),
    ],
)
patch(
    "src/alias_apply.hpp",
    [
        (
            "inline rule_outcome_t transfer_bounds(state_t& st,\n"
            "                                      postsolve_t& ps,\n"
            "                                      const tolerances_t& tol,\n"
            "                                      const alias_map_t& map)\n"
            "{\n"
            "  int32_t root = map.root;\n"
            "  gprs_assert(st.col_status[root] != col_status_t::removed);\n"
            "  double lower = (st.col_lower[map.col] - map.offset) / map.scale;\n"
            "  double upper = (st.col_upper[map.col] - map.offset) / map.scale;\n"
            "  if (map.scale < 0) { std::swap(lower, upper); }\n"
            "  if (st.is_integer(root)) {\n",
            "// The bounds of map.col as bounds of the root, rounded for an integer root.\n"
            "inline void transferred_bounds(const state_t& st,\n"
            "                               const tolerances_t& tol,\n"
            "                               const alias_map_t& map,\n"
            "                               double& lower,\n"
            "                               double& upper)\n"
            "{\n"
            "  int32_t root = map.root;\n"
            "  lower = (st.col_lower[map.col] - map.offset) / map.scale;\n"
            "  upper = (st.col_upper[map.col] - map.offset) / map.scale;\n"
            "  if (map.scale < 0) { std::swap(lower, upper); }\n"
            "  if (st.is_integer(root)) {\n"
            "    double slack = tol.feasibility / std::fmax(1., std::fabs(map.scale));\n"
            "    if (exact::on(exact::int_round)) {\n"
            "      slack = 4. * rounding_unit * std::fabs(map.offset / map.scale);\n"
            "    }\n"
            "    double error = 4. * rounding_unit;\n"
            "    if (std::isfinite(lower)) { lower = std::ceil(lower - slack - error * std::fabs(lower)); }\n"
            "    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }\n"
            "  }\n"
            "}\n\n"
            "// PROTOTYPE: marks the maps whose transferred bounds cross the bounds that the root has\n"
            "// when their turn comes by more than rounding. Such a map is not applied: its row and its\n"
            "// column stay, and the row rules read the row in its own units.\n"
            "inline void mark_cut_maps(const state_t& st,\n"
            "                          const tolerances_t& tol,\n"
            "                          const std::vector<alias_map_t>& maps,\n"
            "                          std::vector<uint8_t>& refused)\n"
            "{\n"
            "  refused.assign(maps.size(), 0);\n"
            "  if (!exact::on(exact::crossing)) { return; }\n"
            "  auto beyond = [](double low, double up) {\n"
            "    return low - up > 4. * rounding_unit * std::fmax(std::fabs(low), std::fabs(up));\n"
            "  };\n"
            "  size_t k = 0;\n"
            "  while (k < maps.size()) {\n"
            "    int32_t root = maps[k].root;\n"
            "    double low = st.col_lower[root], up = st.col_upper[root];\n"
            "    for (; k < maps.size() && maps[k].root == root; ++k) {\n"
            "      double lower, upper;\n"
            "      transferred_bounds(st, tol, maps[k], lower, upper);\n"
            "      if (std::isnan(lower) || std::isnan(upper) || beyond(lower, up) || beyond(low, upper)) {\n"
            "        refused[k] = 1;\n"
            "        exact::bump(exact::count::map_refused);\n"
            "        continue;\n"
            "      }\n"
            "      // As tighten_lower and tighten_upper: a crossing of rounding size fixes the root at\n"
            "      // the bound it has.\n"
            "      if (lower > low) { low = lower >= up ? up : lower; }\n"
            "      if (upper < up) { up = upper <= low ? low : upper; }\n"
            "    }\n"
            "  }\n"
            "}\n\n"
            "inline rule_outcome_t transfer_bounds(state_t& st,\n"
            "                                      postsolve_t& ps,\n"
            "                                      const tolerances_t& tol,\n"
            "                                      const alias_map_t& map)\n"
            "{\n"
            "  int32_t root = map.root;\n"
            "  gprs_assert(st.col_status[root] != col_status_t::removed);\n"
            "  double lower = (st.col_lower[map.col] - map.offset) / map.scale;\n"
            "  double upper = (st.col_upper[map.col] - map.offset) / map.scale;\n"
            "  if (map.scale < 0) { std::swap(lower, upper); }\n"
            "  if (st.is_integer(root)) {\n",
        ),
        (
            "  batch.forest.freeze(st, batch.maps);\n"
            "  for (const alias_map_t& map : batch.maps) {\n"
            "    gprs_assert(batch.open_edges[map.row] > 0);\n"
            "    if (--batch.open_edges[map.row] == 0) { st.delete_row(map.row); }\n"
            "  }\n",
            "  batch.forest.freeze(st, batch.maps);\n"
            "  std::vector<uint8_t> refused;\n"
            "  mark_cut_maps(st, tol, batch.maps, refused);\n"
            "  for (size_t m = 0; m < batch.maps.size(); ++m) {\n"
            "    const alias_map_t& map = batch.maps[m];\n"
            "    gprs_assert(batch.open_edges[map.row] > 0);\n"
            "    if (refused[m]) { continue; }\n"
            "    if (--batch.open_edges[map.row] == 0) { st.delete_row(map.row); }\n"
            "  }\n",
        ),
        (
            "      const alias_map_t& map = batch.maps[k];\n"
            "      gprs_assert(st.is_live(map.col));\n",
            "      const alias_map_t& map = batch.maps[k];\n"
            "      if (refused[k]) { continue; }\n"
            "      gprs_assert(st.is_live(map.col));\n",
        ),
    ],
)
patch(
    "src/rules_rows.cpp",
    [
        (
            "  double magnitude = std::fabs(a);\n"
            "  bool strict      = !exact::tolerant_now();\n",
            "  double magnitude = std::fabs(a);\n"
            "  bool strict      = !exact::tolerant_now();\n"
            "  const double given_lower = lower, given_upper = upper;\n",
        ),
        (
            "  if (exact::on(exact::crossing) && strict &&\n"
            "      (lower > st.col_upper[col] || upper < st.col_lower[col]) &&\n"
            "      !(lower - st.col_upper[col] > c.tol.feasibility) &&\n"
            "      !(st.col_lower[col] - upper > c.tol.feasibility)) {\n"
            "    // A crossing inside the tolerance and beyond rounding: the row stays.\n"
            "    exact::bump(exact::count::sing_left);\n"
            "    return rule_outcome_t::ok;\n"
            "  }\n",
            "  if ((exact::on(exact::crossing) || exact::on(exact::int_round)) && strict &&\n"
            "      (lower > upper || lower > st.col_upper[col] || upper < st.col_lower[col])) {\n"
            "    // Bounds that cross beyond rounding. Where the reading of today finds a value, the row\n"
            "    // stays as it is; where it finds none, the row is infeasible as today.\n"
            "    double feas = c.tol.feasibility;\n"
            "    double tl = given_lower, tu = given_upper;\n"
            "    if (tl > st.col_upper[col] && magnitude * (tl - st.col_upper[col]) <= feas) { tl = st.col_upper[col]; }\n"
            "    if (tu < st.col_lower[col] && magnitude * (st.col_lower[col] - tu) <= feas) { tu = st.col_lower[col]; }\n"
            "    if (st.is_integer(col)) {\n"
            "      tl = round_lower_integer(tl, c.tol);\n"
            "      tu = round_upper_integer(tu, c.tol);\n"
            "    }\n"
            "    bool none = tl > tu || tl - st.col_upper[col] > feas || st.col_lower[col] - tu > feas;\n"
            "    if (!none) {\n"
            "      exact::bump(exact::count::sing_left);\n"
            "      return rule_outcome_t::ok;\n"
            "    }\n"
            "    return rule_outcome_t::infeasible;\n"
            "  }\n",
        ),
    ],
)
patch(
    "src/presolve.cpp",
    [
        ("#include <gprs/presolve.hpp>\n", '#include <gprs/presolve.hpp>\n\n#include "exact_mode.hpp"\n'),
        (
            "    result.seconds_explicit = seconds_since(explicit_begin);\n",
            "    // PROTOTYPE: the one place with a tolerance. One call of the row rules on every live row\n"
            "    // takes the tolerance (redundant rows, forcing rows, integer bounds of singleton rows in\n"
            "    // the units of the row); the rounds that follow take nothing.\n"
            "    if (exact::on(exact::final_pass) && !out_of_time && opt.enabled[rule::row_rules]) {\n"
            "      for (int32_t row = 0; row < st.nrows; ++row) {\n"
            "        if (st.row_alive[row]) { st.row_frontier.push(list_bit(row_list::row_rules), row); }\n"
            "      }\n"
            "      int64_t before         = result.stats[rule::row_rules].findings;\n"
            "      exact::tolerant_now()  = true;\n"
            "      bool went              = call(rule::row_rules, row_rules);\n"
            "      exact::tolerant_now()  = false;\n"
            "      if (!went && outcome != rule_outcome_t::ok) { return ended_status(outcome); }\n"
            "      if (went && result.stats[rule::row_rules].findings > before) {\n"
            "        exact::bump(exact::count::final_bounds, result.stats[rule::row_rules].findings - before);\n"
            "        rounds();\n"
            "        if (outcome != rule_outcome_t::ok) { return ended_status(outcome); }\n"
            "      }\n"
            "    }\n"
            "    result.seconds_explicit = seconds_since(explicit_begin);\n",
        ),
    ],
)
print("patched part two")

patch(
    "tools/gprs_presolve.cpp",
    [
        ('#include "option_flags.hpp"\n', '#include "option_flags.hpp"\n\n#include "../src/exact_mode.hpp"\n'),
        (
            "  gprs::result_t result = gprs::presolve(model, options);\n",
            "  gprs::result_t result = gprs::presolve(model, options);\n"
            "  // PROTOTYPE: the counters of the switches, before any second presolve.\n"
            "  std::fprintf(stderr, \"EXACT mask %u\", gprs::exact::mask());\n"
            "  for (int k = 0; k < gprs::exact::count::n; ++k) {\n"
            "    std::fprintf(stderr, \" %s %lld\", gprs::exact::count_name(k), (long long)gprs::exact::counters()[k]);\n"
            "  }\n"
            "  std::fprintf(stderr, \"\\n\");\n",
        ),
    ],
)
print("patched tool")
