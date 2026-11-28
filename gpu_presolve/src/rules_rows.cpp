/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/assert.hpp>
#include <gprs/presolve.hpp>
#include <gprs/probe.hpp>
#include <gprs/rules.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace gprs {

struct row_rules_t::work_t {
  std::vector<int32_t> rows;
  // Free columns of a forcing row and the value each is fixed at.
  std::vector<int32_t> cols;
  std::vector<double> values;
  // Probe (probe.hpp, rows_batch): the rows that a round deletes, the rows that give a bound
  // and their bounds, and the tightest bounds per column.
  struct bound_t {
    int32_t col;
    double lower;
    double upper;
    int32_t row;
  };
  std::vector<int32_t> deleted;
  std::vector<int32_t> givers;
  std::vector<bound_t> bounds;
  std::vector<double> best_lower, best_upper;
  std::vector<uint8_t> seen;
  std::vector<int32_t> touched;
};

row_rules_t::row_rules_t() : work(new work_t) {}

row_rules_t::~row_rules_t() = default;

namespace {

// A bound from a singleton row is rounded twice, in the side less the fixed terms and in the
// division, by up to this many rounding units of its size in all. The integer rounding allows
// for the feasibility tolerance only, which is less than that from about 1e10 on.
constexpr double bound_rounding_units = 4.;

// A bound of a continuous column lies up to 4 rounding units of its size outside the value that
// its row gives (bound propagation), so the activity of a row that is forcing in exact terms
// misses its side by up to that many units of the sum of its terms; twice that is allowed.
constexpr double forcing_rounding_units = 8.;

struct context_t {
  state_t& st;
  work_budget_t& budget;
  postsolve_t& ps;
  const tolerances_t& tol;
  row_rules_t::work_t& work;
  rule_result_t& result;

  void finding()
  {
    ++result.findings;
    budget.found();
  }
};

// A row without a free entry is the constant sum of its fixed terms.
rule_outcome_t empty_row(context_t& c, int32_t row)
{
  state_t& st = c.st;
  dd_t constant;
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!st.csr.live(e)) { continue; }
    dd_add_product(constant, st.csr.value[e], st.col_lower[st.csr.index[e]]);
  }
  c.budget.spend(st.csr.used[row]);
  double value = dd_value(constant);
  if (value > st.row_upper[row] + c.tol.feasibility ||
      value < st.row_lower[row] - c.tol.feasibility) {
    return rule_outcome_t::infeasible;
  }
  st.delete_row(row);
  c.finding();
  return rule_outcome_t::ok;
}

rule_outcome_t singleton_row(context_t& c, int32_t row)
{
  state_t& st = c.st;
  dd_t fixed_terms;
  int64_t free_slot = -1;
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!st.csr.live(e)) { continue; }
    int32_t j = st.csr.index[e];
    if (st.is_live(j)) {
      free_slot = e;
    } else {
      dd_add_product(fixed_terms, st.csr.value[e], st.col_lower[j]);
    }
  }
  c.budget.spend(st.csr.used[row]);
  gprs_assert(free_slot >= 0);
  int32_t col = st.csr.index[free_slot];
  double a    = st.csr.value[free_slot];

  double lower = -inf, upper = inf;
  if (st.row_lower[row] > -inf) {
    (a > 0 ? lower : upper) = dd_residual(st.row_lower[row], fixed_terms) / a;
  }
  if (st.row_upper[row] < inf) {
    (a > 0 ? upper : lower) = dd_residual(st.row_upper[row], fixed_terms) / a;
  }
  // An integer bound is moved outward by its own rounding error, or an integer point that meets
  // the row exactly would be cut off.
  if (st.is_integer(col)) {
    if (std::isfinite(lower)) { lower -= bound_rounding_units * rounding_unit * std::fabs(lower); }
    if (std::isfinite(upper)) { upper += bound_rounding_units * rounding_unit * std::fabs(upper); }
  }
  // The row passed the infeasibility test in its own units. With |a| < 1 the same violation is
  // larger in the units of the column, where tighten_lower / tighten_upper would reject it.
  double magnitude = std::fabs(a);
  if (lower > st.col_upper[col] && magnitude * (lower - st.col_upper[col]) <= c.tol.feasibility) {
    lower = st.col_upper[col];
  }
  if (upper < st.col_lower[col] && magnitude * (st.col_lower[col] - upper) <= c.tol.feasibility) {
    upper = st.col_lower[col];
  }
  // tighten_lower can fix the column at its upper bound, after which the upper bound from the
  // row cannot be applied: a row that leaves no integer between its bounds is caught here.
  if (st.is_integer(col) && round_lower_integer(lower, c.tol) > round_upper_integer(upper, c.tol)) {
    return rule_outcome_t::infeasible;
  }

  st.delete_row(row);
  c.finding();
  bound_change_t change = tighten_lower(st, c.ps, col, lower);
  if (change.outcome != rule_outcome_t::ok) { return change.outcome; }
  if (change.changed) {
    c.budget.spend(st.csc.used[col]);
    c.finding();
  }
  if (!st.is_live(col)) { return rule_outcome_t::ok; }
  change = tighten_upper(st, c.ps, col, upper);
  if (change.outcome != rule_outcome_t::ok) { return change.outcome; }
  if (change.changed) {
    c.budget.spend(st.csc.used[col]);
    c.finding();
  }
  return rule_outcome_t::ok;
}

// gap is side - activity, error the error bound of the activity, and the activity is the minimum
// (at_minimum) or the maximum one. The row is forcing when the gap is zero within
// feasibility / dynamism. That alone keeps a feasible point within feasibility / max|a| of the
// fixed one, which is above the tolerance when every coefficient is below 1, so the tolerance
// is feasibility * min|a| / max(1, max|a|).
// An integer column has no point between its bound and that distance. A continuous column has:
// the points of the row lie up to slack / |a| off the bound, where the slack is what the
// activity can still move towards the side, and fixing the column moves them all onto the
// bound. Another row that holds the column with a larger coefficient is then violated by more
// than the slack; with bounds that propagation left a step short of their limit that makes a
// feasible model infeasible. So a row with a free continuous column is forcing only when its
// slack is rounding: the error bound of the activity and forcing_rounding_units of its terms.
bool forcing_row(context_t& c, int32_t row, double gap, double error, bool at_minimum)
{
  state_t& st = c.st;
  if (!(std::fabs(gap) + error <= c.tol.feasibility)) { return false; }
  double smallest = inf, largest = 0., size = 0.;
  bool continuous = false;
  c.work.cols.clear();
  c.work.values.clear();
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!st.csr.live(e)) { continue; }
    int32_t col = st.csr.index[e];
    if (!st.is_live(col)) { continue; }
    double a         = st.csr.value[e];
    double magnitude = std::fabs(a);
    if (magnitude < smallest) { smallest = magnitude; }
    if (magnitude > largest) { largest = magnitude; }
    c.work.cols.push_back(col);
    c.work.values.push_back(at_minimum
                              ? min_activity_bound(a, st.col_lower[col], st.col_upper[col])
                              : max_activity_bound(a, st.col_lower[col], st.col_upper[col]));
    size += std::fabs(a * c.work.values.back());
    continuous = continuous || !st.is_integer(col);
  }
  c.budget.spend(st.csr.used[row]);
  double tolerance = c.tol.feasibility * smallest / (largest > 1. ? largest : 1.);
  if (!(std::fabs(gap) + error <= tolerance)) { return false; }
  double slack = at_minimum ? gap : -gap;
  if (continuous && slack > error + forcing_rounding_units * rounding_unit * size) { return false; }

  st.delete_row(row);
  c.finding();
  for (size_t k = 0; k < c.work.cols.size(); ++k) {
    int32_t col = c.work.cols[k];
    c.budget.spend(st.csc.used[col]);
    fix_column(st, c.ps, col, c.work.values[k]);
    c.finding();
  }
  return true;
}

rule_outcome_t visit_row(context_t& c, int32_t row)
{
  state_t& st = c.st;
  c.budget.spend(line_visit_work);
  if (st.row_free_size[row] == 0) { return empty_row(c, row); }
  if (refresh_activity(st, row)) { c.budget.spend(st.csr.used[row]); }

  double lower    = st.row_lower[row];
  double upper    = st.row_upper[row];
  double feas     = c.tol.feasibility;
  bool min_finite = st.min_act.inf_count[row] == 0;
  bool max_finite = st.max_act.inf_count[row] == 0;
  dd_t min_sum{st.min_act.hi[row], st.min_act.lo[row]};
  dd_t max_sum{st.max_act.hi[row], st.max_act.lo[row]};
  double min_error = st.min_activity_error(row);
  double max_error = st.max_activity_error(row);
  // upper - minimum activity and lower - maximum activity, where both are finite.
  double upper_gap = upper < inf && min_finite ? dd_residual(upper, min_sum) : inf;
  double lower_gap = lower > -inf && max_finite ? dd_residual(lower, max_sum) : -inf;

  if (upper_gap < -(feas + min_error) || lower_gap > feas + max_error) {
    return rule_outcome_t::infeasible;
  }

  bool upper_redundant =
    upper == inf || (max_finite && dd_residual(upper, max_sum) >= max_error - feas);
  bool lower_redundant =
    lower == -inf || (min_finite && dd_residual(lower, min_sum) <= feas - min_error);
  if (upper_redundant && lower_redundant) {
    st.delete_row(row);
    c.finding();
    return rule_outcome_t::ok;
  }

  if (st.row_free_size[row] == 1) { return singleton_row(c, row); }

  if (upper_gap < inf && forcing_row(c, row, upper_gap, min_error, true)) {
    return rule_outcome_t::ok;
  }
  if (lower_gap > -inf) { forcing_row(c, row, lower_gap, max_error, false); }
  return rule_outcome_t::ok;
}


// ---- Probe (probe.hpp, rows_batch and fused_cascade): the batch form of the prototype of
// the design round (batch_prototype.patch) with the crossing rule of the validity critic.
// Every listed row is tested on the state as the round found it; the rows to delete and the
// bounds they give are collected, then applied together: rows deleted in ascending index,
// bounds per column by maximum and minimum in ascending column index. A row that gave a
// bound is deleted only when the bounds written to its columns are at least as tight as what
// it asked for; otherwise it is listed again.

rule_outcome_t decide_row(context_t& c, int32_t row)
{
  state_t& st            = c.st;
  row_rules_t::work_t& w = c.work;
  c.budget.spend(line_visit_work);
  if (st.row_free_size[row] == 0) {
    dd_t constant;
    for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
      if (!st.csr.live(e)) { continue; }
      dd_add_product(constant, st.csr.value[e], st.col_lower[st.csr.index[e]]);
    }
    c.budget.spend(st.csr.used[row]);
    double value = dd_value(constant);
    if (value > st.row_upper[row] + c.tol.feasibility ||
        value < st.row_lower[row] - c.tol.feasibility) {
      return rule_outcome_t::infeasible;
    }
    w.deleted.push_back(row);
    return rule_outcome_t::ok;
  }
  if (refresh_activity(st, row)) { c.budget.spend(st.csr.used[row]); }

  double lower    = st.row_lower[row];
  double upper    = st.row_upper[row];
  double feas     = c.tol.feasibility;
  bool min_finite = st.min_act.inf_count[row] == 0;
  bool max_finite = st.max_act.inf_count[row] == 0;
  dd_t min_sum{st.min_act.hi[row], st.min_act.lo[row]};
  dd_t max_sum{st.max_act.hi[row], st.max_act.lo[row]};
  double min_error = st.min_activity_error(row);
  double max_error = st.max_activity_error(row);
  double upper_gap = upper < inf && min_finite ? dd_residual(upper, min_sum) : inf;
  double lower_gap = lower > -inf && max_finite ? dd_residual(lower, max_sum) : -inf;
  if (upper_gap < -(feas + min_error) || lower_gap > feas + max_error) {
    return rule_outcome_t::infeasible;
  }
  bool upper_redundant =
    upper == inf || (max_finite && dd_residual(upper, max_sum) >= max_error - feas);
  bool lower_redundant =
    lower == -inf || (min_finite && dd_residual(lower, min_sum) <= feas - min_error);
  if (upper_redundant && lower_redundant) {
    w.deleted.push_back(row);
    return rule_outcome_t::ok;
  }

  if (st.row_free_size[row] == 1) {
    dd_t fixed_terms;
    int64_t free_slot = -1;
    for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
      if (!st.csr.live(e)) { continue; }
      int32_t j = st.csr.index[e];
      if (st.is_live(j)) {
        free_slot = e;
      } else {
        dd_add_product(fixed_terms, st.csr.value[e], st.col_lower[j]);
      }
    }
    c.budget.spend(st.csr.used[row]);
    int32_t col = st.csr.index[free_slot];
    double a    = st.csr.value[free_slot];
    double lo = -inf, up = inf;
    if (st.row_lower[row] > -inf) {
      (a > 0 ? lo : up) = dd_residual(st.row_lower[row], fixed_terms) / a;
    }
    if (st.row_upper[row] < inf) {
      (a > 0 ? up : lo) = dd_residual(st.row_upper[row], fixed_terms) / a;
    }
    if (st.is_integer(col)) {
      if (std::isfinite(lo)) { lo -= bound_rounding_units * rounding_unit * std::fabs(lo); }
      if (std::isfinite(up)) { up += bound_rounding_units * rounding_unit * std::fabs(up); }
    }
    double magnitude = std::fabs(a);
    if (lo > st.col_upper[col] && magnitude * (lo - st.col_upper[col]) <= c.tol.feasibility) {
      lo = st.col_upper[col];
    }
    if (up < st.col_lower[col] && magnitude * (st.col_lower[col] - up) <= c.tol.feasibility) {
      up = st.col_lower[col];
    }
    if (st.is_integer(col) && round_lower_integer(lo, c.tol) > round_upper_integer(up, c.tol)) {
      return rule_outcome_t::infeasible;
    }
    if (lo == inf || up == -inf || lo - st.col_upper[col] > c.tol.feasibility ||
        st.col_lower[col] - up > c.tol.feasibility) {
      return rule_outcome_t::infeasible;
    }
    w.givers.push_back(row);
    w.bounds.push_back({col, lo, up, row});
    return rule_outcome_t::ok;
  }

  for (int32_t pass = 0; pass < 2; ++pass) {
    bool at_minimum = pass == 0;
    double gap      = at_minimum ? upper_gap : lower_gap;
    double error    = at_minimum ? min_error : max_error;
    if (at_minimum ? !(upper_gap < inf) : !(lower_gap > -inf)) { continue; }
    if (!(std::fabs(gap) + error <= c.tol.feasibility)) { continue; }
    double smallest = inf, largest = 0., size = 0.;
    bool continuous = false;
    w.cols.clear();
    w.values.clear();
    for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
      if (!st.csr.live(e)) { continue; }
      int32_t col = st.csr.index[e];
      if (!st.is_live(col)) { continue; }
      double a         = st.csr.value[e];
      double magnitude = std::fabs(a);
      if (magnitude < smallest) { smallest = magnitude; }
      if (magnitude > largest) { largest = magnitude; }
      w.cols.push_back(col);
      w.values.push_back(at_minimum ? min_activity_bound(a, st.col_lower[col], st.col_upper[col])
                                    : max_activity_bound(a, st.col_lower[col], st.col_upper[col]));
      size += std::fabs(a * w.values.back());
      continuous = continuous || !st.is_integer(col);
    }
    c.budget.spend(st.csr.used[row]);
    double tolerance = c.tol.feasibility * smallest / (largest > 1. ? largest : 1.);
    if (!(std::fabs(gap) + error <= tolerance)) { continue; }
    double slack = at_minimum ? gap : -gap;
    if (continuous && slack > error + forcing_rounding_units * rounding_unit * size) { continue; }
    w.givers.push_back(row);
    for (size_t k = 0; k < w.cols.size(); ++k) {
      w.bounds.push_back({w.cols[k], w.values[k], w.values[k], row});
    }
    return rule_outcome_t::ok;
  }
  return rule_outcome_t::ok;
}

// The rows of w.rows, in ascending index, on the state as it is. `gone`, when given, gets a
// mark for every row that the round deletes or that gave a bound.
rule_outcome_t batch_find(context_t& c, std::vector<uint8_t>* gone)
{
  state_t& st            = c.st;
  row_rules_t::work_t& w = c.work;
  if (!std::is_sorted(w.rows.begin(), w.rows.end())) { std::sort(w.rows.begin(), w.rows.end()); }
  w.deleted.clear();
  w.givers.clear();
  w.bounds.clear();
  static int64_t& visits = probe::counter("rows_batch_visits");
  for (int32_t row : w.rows) {
    if (!st.row_alive[row]) { continue; }
    ++visits;
    rule_outcome_t outcome = decide_row(c, row);
    if (outcome != rule_outcome_t::ok) { return outcome; }
  }
  if (gone) {
    for (int32_t row : w.deleted) {
      (*gone)[row] = 1;
    }
    for (int32_t row : w.givers) {
      (*gone)[row] = 1;
    }
  }
  return rule_outcome_t::ok;
}

rule_outcome_t batch_apply(context_t& c)
{
  state_t& st            = c.st;
  row_rules_t::work_t& w = c.work;
  if (w.seen.empty()) {
    w.seen.assign(st.ncols, 0);
    w.best_lower.assign(st.ncols, -inf);
    w.best_upper.assign(st.ncols, inf);
  }
  for (int32_t row : w.deleted) {
    st.delete_row(row);
    c.finding();
  }
  w.touched.clear();
  for (const row_rules_t::work_t::bound_t& b : w.bounds) {
    if (!w.seen[b.col]) {
      w.seen[b.col]       = 1;
      w.best_lower[b.col] = -inf;
      w.best_upper[b.col] = inf;
      w.touched.push_back(b.col);
    }
    if (b.lower > w.best_lower[b.col]) { w.best_lower[b.col] = b.lower; }
    if (b.upper < w.best_upper[b.col]) { w.best_upper[b.col] = b.upper; }
  }
  std::sort(w.touched.begin(), w.touched.end());
  for (int32_t col : w.touched) {
    w.seen[col] = 0;
  }
  for (int32_t col : w.touched) {
    double lo = w.best_lower[col];
    double up = w.best_upper[col];
    if (st.is_integer(col)) {
      lo = round_lower_integer(lo, c.tol);
      up = round_upper_integer(up, c.tol);
    }
    if (lo - up > c.tol.feasibility) { return rule_outcome_t::infeasible; }
    if (lo > up) { lo = up; }
    if (lo > -inf && st.is_live(col)) {
      bound_change_t change = tighten_lower(st, c.ps, col, lo);
      if (change.outcome != rule_outcome_t::ok) { return change.outcome; }
      if (change.changed) {
        c.budget.spend(st.csc.used[col]);
        c.finding();
      }
    }
    if (up < inf && st.is_live(col)) {
      bound_change_t change = tighten_upper(st, c.ps, col, up);
      if (change.outcome != rule_outcome_t::ok) { return change.outcome; }
      if (change.changed) {
        c.budget.spend(st.csc.used[col]);
        c.finding();
      }
    }
  }
  // A row whose candidate was cut (bounds that cross within the tolerance) stays and is
  // listed again; the next round tests it on the new bounds in its own units.
  size_t at = 0;
  for (int32_t row : w.givers) {
    bool honoured = true;
    for (; at < w.bounds.size() && w.bounds[at].row == row; ++at) {
      const row_rules_t::work_t::bound_t& b = w.bounds[at];
      double lo = b.lower, up = b.upper;
      if (st.is_integer(b.col)) {
        lo = round_lower_integer(lo, c.tol);
        up = round_upper_integer(up, c.tol);
      }
      honoured = honoured && lo <= st.col_lower[b.col] && up >= st.col_upper[b.col];
    }
    if (honoured) {
      st.delete_row(row);
      c.finding();
    } else {
      probe::count("rows_batch_kept_givers");
      // In a fused wave the other cascade families left the row to this one.
      list_mask_t lists = list_bit(row_list::row_rules);
      if (probe::on(probe::fused_cascade)) {
        lists |= list_bit(row_list::propagation) | list_bit(row_list::tightening);
      }
      st.row_frontier.push(lists, row);
    }
  }
  return rule_outcome_t::ok;
}

rule_result_t run_batch(context_t& c)
{
  state_t& st           = c.st;
  rule_result_t& result = c.result;
  static int64_t& rounds = probe::counter("rows_batch_rounds");
  while (!st.row_frontier.empty(row_list::row_rules)) {
    if (c.budget.stop()) {
      result.stopped = true;
      break;
    }
    st.row_frontier.take(row_list::row_rules, c.work.rows);
    ++rounds;
    result.outcome = batch_find(c, nullptr);
    if (result.outcome != rule_outcome_t::ok) { return result; }
    result.outcome = batch_apply(c);
    if (result.outcome != rule_outcome_t::ok) { return result; }
  }
  return result;
}

}  // namespace

void row_rules_t::wave_find(state_t& st,
                            work_budget_t& budget,
                            postsolve_t& ps,
                            const options_t& opt,
                            rule_result_t& result,
                            std::vector<uint8_t>& gone)
{
  context_t c{st, budget, ps, opt.tol, *work, result};
  st.row_frontier.take(row_list::row_rules, work->rows);
  result.outcome = batch_find(c, &gone);
}

void row_rules_t::wave_apply(state_t& st,
                             work_budget_t& budget,
                             postsolve_t& ps,
                             const options_t& opt,
                             rule_result_t& result,
                             std::vector<uint8_t>& gone)
{
  context_t c{st, budget, ps, opt.tol, *work, result};
  for (int32_t row : work->deleted) {
    gone[row] = 0;
  }
  for (int32_t row : work->givers) {
    gone[row] = 0;
  }
  result.outcome = batch_apply(c);
}

rule_result_t row_rules_t::run(state_t& st,
                               work_budget_t& budget,
                               postsolve_t& ps,
                               const options_t& opt)
{
  rule_result_t result;
  context_t c{st, budget, ps, opt.tol, *work, result};
  if (probe::on(probe::rows_batch) || probe::on(probe::fused_cascade)) { return run_batch(c); }
  std::vector<int32_t>& rows = work->rows;
  // A reduction puts the rows it changes on the list again: the call runs until the list stays
  // empty or the budget stops it.
  while (!st.row_frontier.empty(row_list::row_rules)) {
    st.row_frontier.take(row_list::row_rules, rows);
    for (size_t k = 0; k < rows.size(); ++k) {
      if (budget.stop()) {
        for (; k < rows.size(); ++k) {
          if (st.row_alive[rows[k]]) {
            st.row_frontier.push(list_bit(row_list::row_rules), rows[k]);
          }
        }
        result.stopped = true;
        return result;
      }
      if (!st.row_alive[rows[k]]) { continue; }
      result.outcome = visit_row(c, rows[k]);
      if (result.outcome != rule_outcome_t::ok) { return result; }
    }
  }
  return result;
}

rule_result_t row_rules_t::remove_empty_rows(state_t& st, postsolve_t& ps, const options_t& opt)
{
  rule_result_t result;
  work_budget_t budget;
  context_t c{st, budget, ps, opt.tol, *work, result};
  for (int32_t row = 0; row < st.nrows; ++row) {
    if (!st.row_alive[row] || st.row_free_size[row] != 0) { continue; }
    result.outcome = empty_row(c, row);
    if (result.outcome != rule_outcome_t::ok) { return result; }
  }
  return result;
}

}  // namespace gprs
