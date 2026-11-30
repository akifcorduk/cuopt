/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The decisions of the start step, of the row rules, of row tightening and of dual fixing that
// read one row or one column and change nothing, as GPRS_HD functions: the one source of the
// host rules (src/presolve.cpp, rules_rows.cpp, rules_tightening.cpp, rules_dual_fixing.cpp)
// and of the device phase (device/src/rounds.cu), which applies the same reductions in bulk.
// `st` is a state_t or a view of its arrays with the same names (filter_view_t,
// src/filter_tests.hpp), which a device kernel passes.
// bulk_bounds is the one function here that no host rule calls: it merges the candidates that
// one sub-step of the device phase collected for a column, as tighten_lower followed by
// tighten_upper would apply the best of them.

#include "tightening_parts.hpp"

#include <gprs/numerics.hpp>

#include <cmath>
#include <cstdint>

namespace gprs {
namespace bulk {

// The bounds of a column after the start step of presolve(): those of an integer column
// rounded, bounds that cross within the feasibility tolerance closed onto the upper one.
struct start_bounds_t {
  double lower;
  double upper;
  bool infeasible;
};

GPRS_HD inline start_bounds_t start_bounds(double lower,
                                           double upper,
                                           bool integer,
                                           const tolerances_t& tol)
{
  start_bounds_t b{lower, upper, false};
  if (integer) {
    b.lower = round_lower_integer(lower, tol);
    b.upper = round_upper_integer(upper, tol);
  }
  if (b.lower > b.upper) {
    if (b.lower - b.upper > tol.feasibility) {
      b.infeasible = true;
      return b;
    }
    b.lower = b.upper;
  }
  return b;
}

// What the row rules read of a row with a free entry before they read an entry: the two gaps
// (upper side - minimum activity, lower side - maximum activity; infinite where the side or
// the activity is), the error bounds of the two activities, and the two tests on them.
struct row_gaps_t {
  double upper_gap;
  double lower_gap;
  double min_error;
  double max_error;
  bool infeasible;
  bool redundant;
};

template <typename state_like_t>
GPRS_HD inline row_gaps_t row_gaps(const state_like_t& st, const tolerances_t& tol, int32_t row)
{
  row_gaps_t g;
  double lower    = st.row_lower[row];
  double upper    = st.row_upper[row];
  double feas     = tol.feasibility;
  bool min_finite = st.min_act.inf_count[row] == 0;
  bool max_finite = st.max_act.inf_count[row] == 0;
  dd_t min_sum{st.min_act.hi[row], st.min_act.lo[row]};
  dd_t max_sum{st.max_act.hi[row], st.max_act.lo[row]};
  g.min_error  = st.min_activity_error(row);
  g.max_error  = st.max_activity_error(row);
  g.upper_gap  = upper < inf && min_finite ? dd_residual(upper, min_sum) : inf;
  g.lower_gap  = lower > -inf && max_finite ? dd_residual(lower, max_sum) : -inf;
  g.infeasible = g.upper_gap < -(feas + g.min_error) || g.lower_gap > feas + g.max_error;
  bool upper_redundant =
    upper == inf || (max_finite && dd_residual(upper, max_sum) >= g.max_error - feas);
  bool lower_redundant =
    lower == -inf || (min_finite && dd_residual(lower, min_sum) <= feas - g.min_error);
  g.redundant = upper_redundant && lower_redundant;
  return g;
}

// A bound from a singleton row is rounded twice, in the side less the fixed terms and in the
// division, by up to this many rounding units of its size in all. The integer rounding allows
// for the feasibility tolerance only, which is less than that from about 1e10 on.
constexpr double singleton_rounding_units = 4.;

// The bounds that a singleton row gives the column of its free entry, with the coefficient a:
// fixed_terms is the sum of the terms of its fixed columns, col_lower and col_upper the bounds
// of the column. infeasible: the row leaves an integer column no integer.
struct singleton_bounds_t {
  double lower;
  double upper;
  bool infeasible;
};

GPRS_HD inline singleton_bounds_t singleton_bounds(double row_lower,
                                                   double row_upper,
                                                   dd_t fixed_terms,
                                                   double a,
                                                   bool integer,
                                                   double col_lower,
                                                   double col_upper,
                                                   const tolerances_t& tol)
{
  double lower = -inf, upper = inf;
  if (row_lower > -inf) { (a > 0 ? lower : upper) = dd_residual(row_lower, fixed_terms) / a; }
  if (row_upper < inf) { (a > 0 ? upper : lower) = dd_residual(row_upper, fixed_terms) / a; }
  // An integer bound is moved outward by its own rounding error, or an integer point that meets
  // the row exactly would be cut off.
  if (integer) {
    if (std::isfinite(lower)) {
      lower -= singleton_rounding_units * rounding_unit * std::fabs(lower);
    }
    if (std::isfinite(upper)) {
      upper += singleton_rounding_units * rounding_unit * std::fabs(upper);
    }
  }
  // The row passed the infeasibility test in its own units. With |a| < 1 the same violation is
  // larger in the units of the column, where tighten_lower / tighten_upper would reject it.
  double magnitude = std::fabs(a);
  if (lower > col_upper && magnitude * (lower - col_upper) <= tol.feasibility) {
    lower = col_upper;
  }
  if (upper < col_lower && magnitude * (col_lower - upper) <= tol.feasibility) {
    upper = col_lower;
  }
  // tighten_lower can fix the column at its upper bound, after which the upper bound from the
  // row cannot be applied: a row that leaves no integer between its bounds is caught here.
  bool infeasible = integer && round_lower_integer(lower, tol) > round_upper_integer(upper, tol);
  return {lower, upper, infeasible};
}

// Coefficient strengthening of a row with exactly one finite side b, on its stored activity:
// with d = M - b for the maximum activity M of a <= row (b - m for the minimum activity m of a
// >= row), an integer column with |a| > threshold gets the coefficient sign(a) * magnitude.
// possible is false for a row with two or no finite sides, with an infinite term in that
// activity, or with a d that is not above the tolerance.
struct strengthening_t {
  bool possible;
  bool upper_side;
  double side;
  double magnitude;
  double threshold;
};

template <typename state_like_t>
GPRS_HD inline strengthening_t strengthening(const state_like_t& st,
                                             const tolerances_t& tol,
                                             int32_t row)
{
  strengthening_t s{false, false, 0., 0., 0.};
  s.upper_side = st.row_upper[row] < inf;
  if (s.upper_side == (st.row_lower[row] > -inf)) { return s; }
  const auto& act = s.upper_side ? st.max_act : st.min_act;
  if (act.inf_count[row] != 0) { return s; }
  s.side       = s.upper_side ? st.row_upper[row] : st.row_lower[row];
  double error = activity_error(act.updates[row], act.max_term[row]);
  double d     = dd_residual(s.side, dd_t{act.hi[row], act.lo[row]});
  if (s.upper_side) { d = -d; }
  if (!(d - error > tol.feasibility)) { return s; }
  // A coefficient below the true d would cut feasible points off, one above it does not.
  s.magnitude = d + error;
  s.threshold = s.magnitude + tol.feasibility;
  s.possible  = true;
  return s;
}

// The entry at slot e is one that the strengthening reduces.
template <typename state_like_t>
GPRS_HD inline bool strengthens_entry(const state_like_t& st, int64_t e, double threshold)
{
  if (!st.csr.live(e)) { return false; }
  int32_t col = st.csr.index[e];
  return st.is_live(col) && st.is_integer(col) && std::fabs(st.csr.value[e]) > threshold;
}

// The side of the row after the strengthening `s`: it moves by the change of the terms of the
// strengthened entries in the activity that s read, which leaves d as it is. False when no
// entry is strengthened, or when the new side is too large to be stored within the tolerance:
// the row is then left as it is.
template <typename state_like_t>
GPRS_HD inline bool strengthened_side(const state_like_t& st,
                                      const tolerances_t& tol,
                                      int32_t row,
                                      const strengthening_t& s,
                                      double& value)
{
  dd_t new_side{s.side, 0.};
  bool changed = false;
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!strengthens_entry(st, e, s.threshold)) { continue; }
    int32_t col  = st.csr.index[e];
    double a     = st.csr.value[e];
    double bound = s.upper_side ? max_activity_bound(a, st.col_lower[col], st.col_upper[col])
                                : min_activity_bound(a, st.col_lower[col], st.col_upper[col]);
    dd_sub_product(new_side, a, bound);
    dd_add_product(new_side, a > 0 ? s.magnitude : -s.magnitude, bound);
    changed = true;
  }
  if (!changed) { return false; }
  value = dd_value(new_side);
  return tighten_parts::holds_tolerance(std::fabs(value), tol);
}

// Dual fixing of a live column: fix it at `value`, leave it, or report the model unbounded or
// infeasible (a cost that pushes the column towards a bound it does not have).
enum class dual_fix_t : uint8_t { none, fix, unbounded };

GPRS_HD inline dual_fix_t dual_fix(
  double cost, int32_t down_locks, int32_t up_locks, double lower, double upper, double& value)
{
  bool to_lower = cost >= 0 && down_locks == 0;
  bool to_upper = cost <= 0 && up_locks == 0;
  if (!to_lower && !to_upper) { return dual_fix_t::none; }
  if (to_lower && to_upper) {
    value = lower > -inf ? lower : upper < inf ? upper : 0.;
    return dual_fix_t::fix;
  }
  value = to_lower ? lower : upper;
  if (value == -inf || value == inf) {
    return cost != 0 ? dual_fix_t::unbounded : dual_fix_t::none;
  }
  return dual_fix_t::fix;
}

// The bounds [lower, upper] of a live column after the best candidates of one sub-step,
// cand_lower (the largest lower candidate, -inf for none) and cand_upper (the smallest upper
// candidate, inf for none): what tighten_lower(cand_lower) followed by tighten_upper(cand_upper)
// leave (src/rules_bounds.cpp). The candidates of an integer column are rounded as there.
// infeasible: the bounds would cross by more than the feasibility tolerance, or a candidate is
// the infinity of the wrong sign. fixed: the bounds meet, and the column takes `value`.
// One case is stricter than the two calls: a lower candidate that fixes the column at its
// upper bound leaves tighten_upper without a call, while here an upper candidate below that
// value by more than the tolerance is infeasible, since both candidates hold for every point.
struct bulk_bounds_t {
  double lower;
  double upper;
  bool changed_lower;
  bool changed_upper;
  bool infeasible;
  bool fixed;
  double value;
};

GPRS_HD inline bulk_bounds_t bulk_bounds(double lower,
                                         double upper,
                                         double cand_lower,
                                         double cand_upper,
                                         bool integer,
                                         const tolerances_t& tol)
{
  bulk_bounds_t b{lower, upper, false, false, false, false, 0.};
  if (integer) {
    cand_lower = round_lower_integer(cand_lower, tol);
    cand_upper = round_upper_integer(cand_upper, tol);
  }
  b.changed_lower = cand_lower > lower;
  b.changed_upper = cand_upper < upper;
  if (!b.changed_lower && !b.changed_upper) { return b; }
  double l = b.changed_lower ? cand_lower : lower;
  double u = b.changed_upper ? cand_upper : upper;
  if (l == inf || u == -inf || l - u > tol.feasibility) {
    b.infeasible = true;
    return b;
  }
  if (l >= u) {
    // tighten_lower fixes at the upper bound of the column when its bound reaches it;
    // otherwise the lower bound is in place when tighten_upper meets it and fixes there.
    b.fixed = true;
    b.value = b.changed_lower && l >= upper ? upper : l;
    b.lower = b.value;
    b.upper = b.value;
    return b;
  }
  b.lower = l;
  b.upper = u;
  return b;
}

}  // namespace bulk
}  // namespace gprs
