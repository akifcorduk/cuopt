/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/assert.hpp>
#include <gprs/presolve.hpp>
#include <gprs/rules.hpp>

#include "tightening_parts.hpp"

#include <cmath>
#include <numeric>
#include <vector>

namespace gprs {

using namespace tighten_parts;

struct row_tightening_t::work_t {
  std::vector<int32_t> rows;
};

row_tightening_t::row_tightening_t() : work(new work_t) {}

row_tightening_t::~row_tightening_t() = default;

namespace {

struct context_t {
  state_t& st;
  work_budget_t& budget;
  const tolerances_t& tol;
  rule_result_t& result;

  void finding()
  {
    ++result.findings;
    budget.found();
  }
};

struct row_scan_t {
  int32_t free_entries = 0;
  bool all_integer     = true;
  bool has_fixed       = false;
  dd_t fixed_terms;
  double fixed_size = 0.;  // sum of |a * value| over the fixed entries
};

row_scan_t scan_row(const state_t& st, int32_t row)
{
  row_scan_t scan;
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!st.csr.live(e)) { continue; }
    int32_t col = st.csr.index[e];
    if (st.is_live(col)) {
      ++scan.free_entries;
      if (!st.is_integer(col)) { scan.all_integer = false; }
    } else {
      scan.has_fixed = true;
      dd_add_product(scan.fixed_terms, st.csr.value[e], st.col_lower[col]);
      scan.fixed_size += std::fabs(st.csr.value[e] * st.col_lower[col]);
    }
  }
  return scan;
}

// Integral scaling and side rounding of a row whose free columns are all integer.
rule_outcome_t integer_row(context_t& c, int32_t row, row_scan_t scan)
{
  state_t& st = c.st;
  double scale;
  int64_t divisor;
  bool rounding;
  c.budget.spend(2 * (int64_t)st.csr.used[row]);
  if (!integral_factor(c.st, c.tol, row, scale, divisor, rounding)) { return rule_outcome_t::ok; }

  bool has_lower = st.row_lower[row] > -inf;
  bool has_upper = st.row_upper[row] < inf;
  // With fixed terms the edited row keeps its sides and those terms as doubles, and the side of
  // the free part is their difference. When they are too large for that difference to hold the
  // tolerance, the next visit reads another integer side than this one wrote and rounds again,
  // one unit further each time.
  if (scan.has_fixed) {
    double size = scan.fixed_size;
    if (has_lower) { size = std::fmax(size, std::fabs(st.row_lower[row])); }
    if (has_upper) { size = std::fmax(size, std::fabs(st.row_upper[row])); }
    if (!holds_tolerance(size * (scale / divisor), c.tol)) { return rule_outcome_t::ok; }
  }
  rounded_side_t low, up;
  if (has_lower) {
    low = round_side(st.row_lower[row], scan.fixed_terms, scale, divisor, true, c.tol.feasibility);
  }
  if (has_upper) {
    up = round_side(st.row_upper[row], scan.fixed_terms, scale, divisor, false, c.tol.feasibility);
  }
  bool round_sides = low.exact && up.exact;
  if (round_sides && has_lower && has_upper && low.value > up.value) {
    return rule_outcome_t::infeasible;
  }

  if (scale != 1. || divisor != 1 || rounding) {
    c.budget.spend(st.csr.used[row]);
    st.scale_row(row, scale / divisor, true);
    c.finding();
    if (scan.has_fixed) {
      c.budget.spend(st.csr.used[row]);
      scan = scan_row(st, row);
    }
  }
  if (!round_sides) { return rule_outcome_t::ok; }

  // Without fixed terms the sides become the integers. With them a side is rewritten only when
  // one of the two moved by more than the tolerance, and then both are, as
  // fl(integer + fixed terms) with one double for the fixed terms: that sum is monotone, so the
  // new sides do not cross.
  double lower     = st.row_lower[row];
  double upper     = st.row_upper[row];
  double new_lower = lower, new_upper = upper;
  if (!scan.has_fixed) {
    if (has_lower) { new_lower = low.value; }
    if (has_upper) { new_upper = up.value; }
  } else if (low.moved || up.moved) {
    double fixed = dd_value(scan.fixed_terms);
    if (has_lower) { new_lower = low.value + fixed; }
    if (has_upper) { new_upper = up.value + fixed; }
    gprs_assert(!has_lower || std::fabs(dd_residual(new_lower, scan.fixed_terms) - low.value) <=
                                c.tol.feasibility);
    gprs_assert(!has_upper || std::fabs(dd_residual(new_upper, scan.fixed_terms) - up.value) <=
                                c.tol.feasibility);
  }
  gprs_assert(new_lower <= new_upper);
  // The order keeps lower <= upper between the two calls.
  if (new_upper >= upper) {
    if (new_upper != upper) {
      st.set_row_upper(row, new_upper);
      c.finding();
    }
    if (new_lower != lower) {
      st.set_row_lower(row, new_lower);
      c.finding();
    }
  } else {
    if (new_lower != lower) {
      st.set_row_lower(row, new_lower);
      c.finding();
    }
    st.set_row_upper(row, new_upper);
    c.finding();
  }
  return rule_outcome_t::ok;
}

// Coefficient strengthening of a row with exactly one finite side b: with d = M - b for the
// maximum activity M of a <= row (b - m for the minimum activity m of a >= row), an integer
// column with |a| > d gets the coefficient sign(a) * d and the side moves by the change of the
// column's term in that activity, which leaves d as it is. The new side is computed first: one
// that is too large to be stored within the tolerance would change d by its rounding, and the
// row would cut feasible points off or be strengthened again at every visit.
void strengthen_row(context_t& c, int32_t row)
{
  state_t& st     = c.st;
  bool upper_side = st.row_upper[row] < inf;
  if (upper_side == (st.row_lower[row] > -inf)) { return; }
  if (refresh_activity(st, row)) { c.budget.spend(st.csr.used[row]); }
  const activity_t& act = upper_side ? st.max_act : st.min_act;
  if (act.inf_count[row] != 0) { return; }
  double side  = upper_side ? st.row_upper[row] : st.row_lower[row];
  double error = activity_error(act.updates[row], act.max_term[row]);
  double d     = dd_residual(side, dd_t{act.hi[row], act.lo[row]});
  if (upper_side) { d = -d; }
  if (!(d - error > c.tol.feasibility)) { return; }
  // A coefficient below the true d would cut feasible points off, one above it does not.
  double magnitude = d + error;
  double threshold = magnitude + c.tol.feasibility;

  auto strengthened = [&](int64_t e) {
    if (!st.csr.live(e)) { return false; }
    int32_t col = st.csr.index[e];
    return st.is_live(col) && st.is_integer(col) && std::fabs(st.csr.value[e]) > threshold;
  };
  dd_t new_side{side, 0.};
  bool changed = false;
  c.budget.spend(st.csr.used[row]);
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!strengthened(e)) { continue; }
    int32_t col  = st.csr.index[e];
    double a     = st.csr.value[e];
    double bound = upper_side ? max_activity_bound(a, st.col_lower[col], st.col_upper[col])
                              : min_activity_bound(a, st.col_lower[col], st.col_upper[col]);
    dd_sub_product(new_side, a, bound);
    dd_add_product(new_side, a > 0 ? magnitude : -magnitude, bound);
    changed = true;
  }
  if (!changed) { return; }
  double value = dd_value(new_side);
  if (!holds_tolerance(std::fabs(value), c.tol)) { return; }

  c.budget.spend(st.csr.used[row]);
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!strengthened(e)) { continue; }
    st.set_coefficient(e, st.csr.value[e] > 0 ? magnitude : -magnitude);
    c.finding();
  }
  if (value == side) { return; }
  if (upper_side) {
    st.set_row_upper(row, value);
  } else {
    st.set_row_lower(row, value);
  }
  c.finding();
}

}  // namespace

rule_result_t row_tightening_t::run(state_t& st,
                                    work_budget_t& budget,
                                    postsolve_t&,
                                    const options_t& opt)
{
  rule_result_t result;
  context_t c{st, budget, opt.tol, result};
  std::vector<int32_t>& rows = work->rows;
  // An edit puts its row on the list again: the call runs until the list stays empty or the
  // budget stops it.
  while (!st.row_frontier.empty(row_list::tightening)) {
    st.row_frontier.take(row_list::tightening, rows);
    for (size_t k = 0; k < rows.size(); ++k) {
      if (budget.stop()) {
        for (; k < rows.size(); ++k) {
          if (st.row_alive[rows[k]]) {
            st.row_frontier.push(list_bit(row_list::tightening), rows[k]);
          }
        }
        result.stopped = true;
        return result;
      }
      int32_t row = rows[k];
      if (!st.row_alive[row]) { continue; }
      budget.spend(line_visit_work + st.csr.used[row]);
      row_scan_t scan = scan_row(st, row);
      if (scan.free_entries == 0) { continue; }
      if (scan.all_integer) {
        result.outcome = integer_row(c, row, scan);
        if (result.outcome != rule_outcome_t::ok) { return result; }
      }
      strengthen_row(c, row);
    }
  }
  return result;
}

}  // namespace gprs
