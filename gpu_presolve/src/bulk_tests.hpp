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
// The decisions of the doubleton equations are here as well (edge_map, better_root,
// transferred_bounds, merged_entry), read by the alias forest and the alias batch of the host
// (src/alias_forest.cpp, alias_apply.hpp) and by the doubleton sub-step of the device phase.

#include "integral.hpp"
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
// the activity is), the error bounds of the two activities, and the tests on them.
// upper_implied / lower_implied: the row has two finite sides that are not equal, and the
// redundancy test holds for this side and not for the other one. (Of an equation such a side
// is the forcing test's, which keeps the equation where it declines.)
struct row_gaps_t {
  double upper_gap;
  double lower_gap;
  double min_error;
  double max_error;
  bool infeasible;
  bool redundant;
  bool upper_implied;
  bool lower_implied;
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
  g.redundant     = upper_redundant && lower_redundant;
  bool ranged     = lower > -inf && upper < inf && lower < upper;
  g.upper_implied = ranged && upper_redundant && !lower_redundant;
  g.lower_implied = ranged && lower_redundant && !upper_redundant;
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

// ---- Doubleton equations ----

// A scale and an offset that an alias can carry.
GPRS_HD inline bool map_usable(double scale, double offset)
{
  return std::isfinite(scale) && scale != 0. && std::isfinite(offset);
}

// The equation child_coef * x[child] + parent_coef * x[parent] = rhs read as
// x[child] = scale * x[parent] + offset. Admissible: the child is continuous, or child and
// parent are integer and scale and offset are integers within tol.zero, also in the units of
// the row and over the bounds of the parent (alias_forest_t::freeze has the contract); scale
// and offset are then rounded.
struct edge_map_t {
  bool admissible;
  double scale;
  double offset;
};

GPRS_HD inline edge_map_t edge_map(const tolerances_t& tol,
                                   bool child_integer,
                                   bool parent_integer,
                                   double child_coef,
                                   double parent_coef,
                                   double rhs,
                                   double parent_lower,
                                   double parent_upper)
{
  edge_map_t map;
  map.scale  = -parent_coef / child_coef;
  map.offset = rhs / child_coef;
  if (child_integer) {
    double scale = std::round(map.scale), offset = std::round(map.offset);
    // The rounded map leaves (child_coef * scale + parent_coef) * x[parent] =
    // rhs - child_coef * offset of the row, which has to be 0 = 0 in the units of the row too: a
    // large child_coef turns a deviation below tol.zero into a violated row, and so does a
    // parent that reaches far (the drift). The child leaves the model, so the units of the row
    // are enough.
    integral_form_t form;
    integral_term(tol, child_coef, parent_coef, parent_lower, parent_upper, form);
    integral_side(tol, child_coef, rhs, form);
    map.admissible =
      parent_integer && map_usable(scale, offset) && form.integral &&
      drift_within(tol, tol.integral_drift_share, child_coef, form, drift_units_t::row);
    map.scale  = scale;
    map.offset = offset;
  } else {
    map.admissible = map_usable(map.scale, map.offset);
  }
  return map;
}

// The order in which freeze() takes a column as the root of its tree: a column of the higher
// type (integer above continuous), then the one that makes more edges of the tree admissible
// (score), then the one with more live entries, then the smaller index. True when the column
// comes before `best`.
GPRS_HD inline bool better_root(bool integer,
                                int32_t score,
                                int32_t size,
                                int32_t col,
                                bool best_integer,
                                int32_t best_score,
                                int32_t best_size,
                                int32_t best_col)
{
  if (integer != best_integer) { return integer; }
  if (score != best_score) { return score > best_score; }
  if (size != best_size) { return size > best_size; }
  return col < best_col;
}

// A transferred bound is a difference divided by the scale, two rounded operations. Twice
// their error is allowed for when the bound of an integer root is rounded.
constexpr double transfer_error_units = 4.;

// The bounds [lower, upper] of a column with x[col] = scale * x[root] + offset as bounds of
// the root. Those of an integer root are rounded here with the tolerance in the units of the
// column: a value of the root that the rounding of tighten_lower / tighten_upper would let
// through moves the column by |scale| times the distance to its bound.
struct transferred_bounds_t {
  double lower;
  double upper;
};

GPRS_HD inline transferred_bounds_t transferred_bounds(double lower,
                                                       double upper,
                                                       double scale,
                                                       double offset,
                                                       bool root_integer,
                                                       const tolerances_t& tol)
{
  transferred_bounds_t b{(lower - offset) / scale, (upper - offset) / scale};
  if (scale < 0) {
    double swap = b.lower;
    b.lower     = b.upper;
    b.upper     = swap;
  }
  if (root_integer) {
    double slack = tol.feasibility / std::fmax(1., std::fabs(scale));
    double error = transfer_error_units * rounding_unit;
    if (std::isfinite(b.lower)) {
      b.lower = std::ceil(b.lower - slack - error * std::fabs(b.lower));
    }
    if (std::isfinite(b.upper)) {
      b.upper = std::floor(b.upper + slack + error * std::fabs(b.upper));
    }
  }
  return b;
}

// An entry (or a cost) `old` takes the moved one: false when the two cancel, and the entry
// leaves its row (the cost is zero); else `sum` is the new value.
GPRS_HD inline bool merged_entry(const tolerances_t& tol, double old, double moved, double& sum)
{
  sum = old + moved;
  return !(std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved)));
}

// ---- Singleton columns ----

// A side of the free part of a row that a reduction may read: of a size whose rounding stays
// below the tolerance, as side_readable asks of the stored side.
GPRS_HD inline bool free_side_readable(const tolerances_t& tol, double side)
{
  return std::fabs(side) * tol.side_error <= tol.feasibility;
}

// The cost of a free singleton column over its coefficient, which moves onto the other columns
// of its row. False when it is not finite, underflows to zero (the cost would stay where it
// is) or gives no finite offset.
GPRS_HD inline bool pivot_cost(double cost, double a, double free_side, double& q)
{
  q = cost / a;
  return std::isfinite(q) && (q == 0.) == (cost == 0.) && std::isfinite(q * free_side);
}

// The growth tests of a free singleton column: largest_other is the largest coefficient of the
// other entries of its row, history what earlier substitutions gave the column, limit
// options_t::pivot_growth_limit. 0: it passes, and `growth` is the factor it hands on; 1: the
// row alone refuses a column with a bound; 2: the history refuses.
GPRS_HD inline int pivot_growth(
  double largest_other, double a, bool bounded, double history, double limit, double& growth)
{
  double ratio = largest_other / std::fabs(a);
  if (bounded && ratio > limit) { return 1; }
  growth = std::fmax(history, bounded ? 1. : 0.);
  return growth * ratio > limit ? 2 : 0;
}

// A zero-cost singleton column with coefficient a can leave its row: no bound whose term is
// beyond the size that a side holds within the tolerance.
GPRS_HD inline bool interval_term_readable(const tolerances_t& tol,
                                           double a,
                                           double lower,
                                           double upper)
{
  return !((lower > -inf && !free_side_readable(tol, a * lower)) ||
           (upper < inf && !free_side_readable(tol, a * upper)));
}

// The value at which the undo of an interval record starts a column with these bounds
// (interval_start_t::lower), and what a defined or forcing record names as prefer.
GPRS_HD inline double preferred_value(double lower, double upper)
{
  return lower > -inf ? lower : upper < inf ? upper : 0.;
}

}  // namespace bulk
}  // namespace gprs
