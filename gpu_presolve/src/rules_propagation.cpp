/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "implied.hpp"

#include <gprs/assert.hpp>
#include <gprs/presolve.hpp>
#include <gprs/rules.hpp>

#include <gprs/probe.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace gprs {

struct bound_propagation_t::work_t {
  std::vector<int32_t> rows;
  // Marks of the continuous columns, cleared by make_explicit; empty until the first mark.
  // lower_pending / upper_pending: a row gave a candidate that is better than the explicit bound
  // by more than the step. lower_stale / upper_stale: a visit found the record of the column
  // void, so a candidate that was not recorded because the lost record was as good can be better
  // than the record of now.
  std::vector<uint8_t> pending;
  bool explicit_bounds = false;
  // After make_explicit: how often run() tightened the lower (2 * col) and the upper
  // (2 * col + 1) bound of a continuous column.
  std::vector<uint32_t> steps;
  // Probe (probe.hpp, propagation_batch): the tightest candidate of a round per column and
  // side, with the row that gave it and the version that row had.
  std::vector<double> best_lower, best_upper;
  std::vector<int32_t> best_lower_row, best_upper_row;
  std::vector<uint32_t> best_lower_version, best_upper_version;
  std::vector<uint8_t> seen;
  std::vector<int32_t> touched;
};

bound_propagation_t::bound_propagation_t() : work(new work_t) {}

bound_propagation_t::~bound_propagation_t() = default;

namespace {

constexpr uint8_t lower_pending = 1;
constexpr uint8_t upper_pending = 2;
constexpr uint8_t lower_stale   = 4;
constexpr uint8_t upper_stale   = 8;

// Tightenings of one explicit bound of a continuous column by run(). Bounds that depend on each
// other through coefficients below 1 (a decay, an average of neighbours) improve in ever
// smaller steps, thousands of them before a step falls below the tolerance; the local testbed
// needs 3. A bound that has had its steps stays where it is, and the call reports limited.
// Scratch switch (probe.hpp, step_cap): 16 unless GPRS_STEP_CAP says otherwise.
inline uint32_t max_explicit_steps() { return probe::step_cap(); }

// What a bound of a continuous column must improve on to count: implied_bound_step feasibility
// tolerances, or as many times what a bound of its size loses when it is stored, and never less
// than two candidates of one bound can differ by (implied_tolerance).
inline double improvement_step(const tolerances_t& tol, double bound)
{
  double step =
    tol.implied_bound_step * std::fmax(tol.feasibility, tol.side_error * std::fabs(bound));
  return std::fmax(step, implied_tolerance(tol, bound));
}

struct context_t {
  state_t& st;
  work_budget_t& budget;
  postsolve_t& ps;
  const tolerances_t& tol;
  bound_propagation_t::work_t& work;
  rule_result_t& result;
  // The error guard dropped a candidate of the side that is being visited.
  bool guarded = false;

  void finding()
  {
    ++result.findings;
    budget.found();
  }

  void record()
  {
    ++result.records;
    budget.found();
  }
};

// The activity that the side reads has no infinite term, or its only one at e.
rule_outcome_t propagate_entry(context_t& c, int32_t row, int64_t e, bool upper_side)
{
  state_t& st = c.st;
  candidate_t k;
  if (!candidate_of_finite_rest(st, c.tol, row, e, upper_side, k, c.guarded)) {
    return rule_outcome_t::ok;
  }
  int32_t col   = st.csr.index[e];
  bool is_upper = (st.csr.value[e] > 0) == upper_side;
  bool pending  = false;
  double bound  = k.bound;
  if (st.is_integer(col)) {
    pending = true;
  } else {
    double slack = candidate_slack(k);
    bound        = is_upper ? bound + slack : bound - slack;
    double step  = improvement_step(c.tol, bound);
    bool lost    = false;
    if (is_upper) {
      bool valid    = st.implied_upper_valid(col);
      double record = valid ? st.implied_upper[col] : inf;
      lost          = !valid && st.implied_upper_row[col] >= 0;
      if (bound < record - step) {
        st.record_implied_upper(col, bound, row);
        c.record();
      }
      pending = bound < st.col_upper[col] - step;
    } else {
      bool valid    = st.implied_lower_valid(col);
      double record = valid ? st.implied_lower[col] : -inf;
      lost          = !valid && st.implied_lower_row[col] >= 0;
      if (bound > record + step) {
        st.record_implied_lower(col, bound, row);
        c.record();
      }
      pending = bound > st.col_lower[col] + step;
    }
    if (!c.work.explicit_bounds) {
      if (pending || lost) {
        if (c.work.pending.empty()) { c.work.pending.assign(st.ncols, 0); }
        uint8_t marks = 0;
        if (pending) { marks |= is_upper ? upper_pending : lower_pending; }
        if (lost) { marks |= is_upper ? upper_stale : lower_stale; }
        c.work.pending[col] |= marks;
      }
      pending = false;
    } else if (pending) {
      int64_t at     = col;
      uint32_t& steps = c.work.steps[2 * at + is_upper];
      if (steps >= max_explicit_steps()) {
        c.result.limited = true;
        pending          = false;
      } else {
        ++steps;
      }
    }
  }
  if (!pending) { return rule_outcome_t::ok; }
  // The integer rounding allows for the feasibility tolerance only, which is less than the
  // rounding of the candidate from about 1e10 on.
  double rounding       = st.is_integer(col) ? bound_rounding(bound) : 0.;
  bound_change_t change = is_upper ? tighten_upper(st, c.ps, col, bound + rounding)
                                   : tighten_lower(st, c.ps, col, bound - rounding);
  if (change.changed) {
    c.budget.spend(st.csc.used[col]);
    c.finding();
  }
  return change.outcome;
}

rule_outcome_t propagate_side(context_t& c, int32_t row, bool upper_side)
{
  state_t& st = c.st;
  double side = upper_side ? st.row_upper[row] : st.row_lower[row];
  if (std::isinf(side) || std::fabs(side) * c.tol.side_error > c.tol.feasibility) {
    return rule_outcome_t::ok;
  }
  const activity_t& act = upper_side ? st.min_act : st.max_act;
  // A second time when the error guard dropped a candidate and the activity was not fresh: its
  // error bound then counted a term that the sum no longer holds.
  for (int32_t attempt = 0; attempt < 2; ++attempt) {
    c.guarded = false;
    if (act.inf_count[row] > 1) { return rule_outcome_t::ok; }
    if (act.inf_count[row] == 1) {
      int64_t e = act.inf_slot[row];
      gprs_assert(st.csr.begin(row) <= e && e < st.csr.end(row) && st.csr.live(e));
      c.budget.spend(1);
      if (!st.is_live(st.csr.index[e])) { return rule_outcome_t::ok; }
      rule_outcome_t outcome = propagate_entry(c, row, e, upper_side);
      if (outcome != rule_outcome_t::ok) { return outcome; }
    } else {
      c.budget.spend(st.csr.used[row]);
      for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
        if (!st.csr.live(e) || !st.is_live(st.csr.index[e])) { continue; }
        rule_outcome_t outcome = propagate_entry(c, row, e, upper_side);
        if (outcome != rule_outcome_t::ok) { return outcome; }
      }
    }
    if (!c.guarded || activity_fresh(st, act, row)) { break; }
    c.budget.spend(st.csr.used[row]);
    st.recompute_row_activity(row);
  }
  return rule_outcome_t::ok;
}


// ---- Probe (probe.hpp, propagation_batch and fused_cascade): the batch form of the prototype
// of the design round (batch_prototype.patch). The candidates of all listed rows on the state
// as the round found it, the tightest per column and side, applied in ascending column index.

void collect_entry(context_t& c, int32_t row, int64_t e, bool upper_side)
{
  state_t& st = c.st;
  candidate_t k;
  if (!candidate_of_finite_rest(st, c.tol, row, e, upper_side, k, c.guarded)) { return; }
  int32_t col   = st.csr.index[e];
  bool is_upper = (st.csr.value[e] > 0) == upper_side;
  double bound  = k.bound;
  if (st.is_integer(col)) {
    double rounding = bound_rounding(bound);
    bound           = is_upper ? bound + rounding : bound - rounding;
  } else {
    double slack = candidate_slack(k);
    bound        = is_upper ? bound + slack : bound - slack;
  }
  bound_propagation_t::work_t& w = c.work;
  if (!w.seen[col]) {
    w.seen[col]           = 1;
    w.best_lower_row[col] = -1;
    w.best_upper_row[col] = -1;
    w.touched.push_back(col);
  }
  if (is_upper) {
    if (w.best_upper_row[col] < 0 || bound < w.best_upper[col]) {
      w.best_upper[col]         = bound;
      w.best_upper_row[col]     = row;
      w.best_upper_version[col] = st.row_version[row];
    }
  } else {
    if (w.best_lower_row[col] < 0 || bound > w.best_lower[col]) {
      w.best_lower[col]         = bound;
      w.best_lower_row[col]     = row;
      w.best_lower_version[col] = st.row_version[row];
    }
  }
}

void collect_side(context_t& c, int32_t row, bool upper_side)
{
  state_t& st = c.st;
  double side = upper_side ? st.row_upper[row] : st.row_lower[row];
  if (std::isinf(side) || std::fabs(side) * c.tol.side_error > c.tol.feasibility) { return; }
  const activity_t& act = upper_side ? st.min_act : st.max_act;
  for (int32_t attempt = 0; attempt < 2; ++attempt) {
    c.guarded = false;
    if (act.inf_count[row] > 1) { return; }
    if (act.inf_count[row] == 1) {
      int64_t e = act.inf_slot[row];
      c.budget.spend(1);
      if (!st.is_live(st.csr.index[e])) { return; }
      collect_entry(c, row, e, upper_side);
    } else {
      c.budget.spend(st.csr.used[row]);
      for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
        if (!st.csr.live(e) || !st.is_live(st.csr.index[e])) { continue; }
        collect_entry(c, row, e, upper_side);
      }
    }
    if (!c.guarded || activity_fresh(st, act, row)) { break; }
    c.budget.spend(st.csr.used[row]);
    st.recompute_row_activity(row);
  }
}

// `version` is the version the row had when it gave the candidate: a row that another family
// of a fused wave has changed since gives no record.
rule_outcome_t apply_best(
  context_t& c, int32_t col, bool is_upper, double bound, int32_t row, uint32_t version)
{
  state_t& st  = c.st;
  bool pending = false;
  bool same    = st.row_alive[row] && st.row_version[row] == version;
  if (!same) { probe::count("propagation_batch_changed_source"); }
  if (st.is_integer(col)) {
    pending = true;
  } else {
    double step = improvement_step(c.tol, bound);
    bool lost   = false;
    if (is_upper) {
      bool valid    = st.implied_upper_valid(col);
      double record = valid ? st.implied_upper[col] : inf;
      lost          = !valid && st.implied_upper_row[col] >= 0;
      if (same && bound < record - step) {
        st.record_implied_upper(col, bound, row);
        c.record();
      }
      pending = bound < st.col_upper[col] - step;
    } else {
      bool valid    = st.implied_lower_valid(col);
      double record = valid ? st.implied_lower[col] : -inf;
      lost          = !valid && st.implied_lower_row[col] >= 0;
      if (same && bound > record + step) {
        st.record_implied_lower(col, bound, row);
        c.record();
      }
      pending = bound > st.col_lower[col] + step;
    }
    if (!c.work.explicit_bounds) {
      if (pending || lost) {
        if (c.work.pending.empty()) { c.work.pending.assign(st.ncols, 0); }
        uint8_t marks = 0;
        if (pending) { marks |= is_upper ? upper_pending : lower_pending; }
        if (lost) { marks |= is_upper ? upper_stale : lower_stale; }
        c.work.pending[col] |= marks;
      }
      pending = false;
    } else if (pending) {
      int64_t at     = col;
      uint32_t& steps = c.work.steps[2 * at + is_upper];
      if (steps >= max_explicit_steps()) {
        c.result.limited = true;
        pending          = false;
      } else {
        ++steps;
      }
    }
  }
  if (!pending) { return rule_outcome_t::ok; }
  bound_change_t change =
    is_upper ? tighten_upper(st, c.ps, col, bound) : tighten_lower(st, c.ps, col, bound);
  if (change.changed) {
    c.budget.spend(st.csc.used[col]);
    c.finding();
  }
  return change.outcome;
}

// The rows of w.rows in ascending index; a row with a mark in `gone` is left out.
void batch_find(context_t& c, const std::vector<uint8_t>* gone)
{
  state_t& st                    = c.st;
  bound_propagation_t::work_t& w = c.work;
  std::vector<int32_t>& rows     = w.rows;
  if (w.seen.empty()) {
    w.seen.assign(st.ncols, 0);
    w.best_lower.assign(st.ncols, -inf);
    w.best_upper.assign(st.ncols, inf);
    w.best_lower_row.assign(st.ncols, -1);
    w.best_upper_row.assign(st.ncols, -1);
    w.best_lower_version.assign(st.ncols, 0);
    w.best_upper_version.assign(st.ncols, 0);
  }
  if (!std::is_sorted(rows.begin(), rows.end())) { std::sort(rows.begin(), rows.end()); }
  static int64_t& visits = probe::counter("propagation_batch_visits");
  w.touched.clear();
  for (int32_t row : rows) {
    if (!st.row_alive[row] || (gone && (*gone)[row])) { continue; }
    ++visits;
    c.budget.spend(line_visit_work);
    collect_side(c, row, true);
    collect_side(c, row, false);
  }
  std::sort(w.touched.begin(), w.touched.end());
  for (int32_t col : w.touched) {
    w.seen[col] = 0;
  }
}

rule_outcome_t batch_apply(context_t& c)
{
  state_t& st                    = c.st;
  bound_propagation_t::work_t& w = c.work;
  for (int32_t col : w.touched) {
    // Both candidates hold for every feasible point: when they cross, no point is feasible.
    if (w.best_lower_row[col] >= 0 && w.best_upper_row[col] >= 0 && st.is_live(col) &&
        (st.is_integer(col) || w.explicit_bounds)) {
      double lo = w.best_lower[col];
      double up = w.best_upper[col];
      if (st.is_integer(col)) {
        lo = round_lower_integer(lo, c.tol);
        up = round_upper_integer(up, c.tol);
      }
      if (lo - up > c.tol.feasibility) { return rule_outcome_t::infeasible; }
    }
    if (w.best_lower_row[col] >= 0 && st.is_live(col)) {
      rule_outcome_t outcome = apply_best(
        c, col, false, w.best_lower[col], w.best_lower_row[col], w.best_lower_version[col]);
      if (outcome != rule_outcome_t::ok) { return outcome; }
    }
    if (w.best_upper_row[col] >= 0 && st.is_live(col)) {
      rule_outcome_t outcome = apply_best(
        c, col, true, w.best_upper[col], w.best_upper_row[col], w.best_upper_version[col]);
      if (outcome != rule_outcome_t::ok) { return outcome; }
    }
  }
  w.touched.clear();
  return rule_outcome_t::ok;
}

rule_result_t run_batch(context_t& c)
{
  state_t& st            = c.st;
  rule_result_t& result  = c.result;
  static int64_t& rounds = probe::counter("propagation_batch_rounds");
  while (!st.row_frontier.empty(row_list::propagation)) {
    if (c.budget.stop()) {
      result.stopped = true;
      break;
    }
    st.row_frontier.take(row_list::propagation, c.work.rows);
    ++rounds;
    batch_find(c, nullptr);
    result.outcome = batch_apply(c);
    if (result.outcome != rule_outcome_t::ok) { return result; }
  }
  return result;
}

}  // namespace

void bound_propagation_t::wave_find(state_t& st,
                                    work_budget_t& budget,
                                    postsolve_t& ps,
                                    const options_t& opt,
                                    rule_result_t& result,
                                    const std::vector<uint8_t>& gone)
{
  context_t c{st, budget, ps, opt.tol, *work, result};
  st.row_frontier.take(row_list::propagation, work->rows);
  batch_find(c, &gone);
}

void bound_propagation_t::wave_apply(state_t& st,
                                     work_budget_t& budget,
                                     postsolve_t& ps,
                                     const options_t& opt,
                                     rule_result_t& result)
{
  context_t c{st, budget, ps, opt.tol, *work, result};
  result.outcome = batch_apply(c);
}

rule_result_t bound_propagation_t::run(state_t& st,
                                       work_budget_t& budget,
                                       postsolve_t& ps,
                                       const options_t& opt)
{
  rule_result_t result;
  context_t c{st, budget, ps, opt.tol, *work, result};
  if (probe::on(probe::propagation_batch) || probe::on(probe::fused_cascade)) {
    return run_batch(c);
  }
  std::vector<int32_t>& rows = work->rows;
  // A tightened bound puts the rows of its column on the list again: the call runs until the
  // list stays empty or the budget stops it.
  while (!st.row_frontier.empty(row_list::propagation)) {
    st.row_frontier.take(row_list::propagation, rows);
    for (size_t k = 0; k < rows.size(); ++k) {
      if (budget.stop()) {
        for (; k < rows.size(); ++k) {
          if (st.row_alive[rows[k]]) {
            st.row_frontier.push(list_bit(row_list::propagation), rows[k]);
          }
        }
        result.stopped = true;
        return result;
      }
      int32_t row = rows[k];
      if (!st.row_alive[row]) { continue; }
      budget.spend(line_visit_work);
      for (bool upper_side : {true, false}) {
        result.outcome = propagate_side(c, row, upper_side);
        if (result.outcome != rule_outcome_t::ok) { return result; }
      }
    }
  }
  return result;
}

rule_result_t bound_propagation_t::make_explicit(state_t& st, postsolve_t& ps, const options_t& opt)
{
  rule_result_t result;
  work->explicit_bounds = true;
  int64_t bounds        = st.ncols;
  work->steps.assign(2 * bounds, 0);
  std::vector<uint8_t>& pending = work->pending;
  if (pending.empty()) { return result; }
  const tolerances_t& tol = opt.tol;
  const line_store_t& csc = st.csc;
  for (int32_t col = 0; col < st.ncols; ++col) {
    uint8_t marks = pending[col];
    pending[col]  = 0;
    if (!(marks & (lower_pending | upper_pending)) || !st.is_live(col)) { continue; }
    // The record is the best candidate that a row gave. When no record of the column was lost,
    // every candidate that was not recorded is within the step of it, so no row has more to
    // give for this column and only the rows that the new bound reaches are visited again
    // (state_t::set_col_upper). Otherwise all rows of the column are.
    bool covered = true;
    if (marks & lower_pending) {
      bool taken = false;
      if (st.implied_lower_valid(col)) {
        double bound = st.implied_lower[col];
        if (bound > st.col_lower[col] + improvement_step(tol, bound)) {
          bound_change_t change = tighten_lower(st, ps, col, bound);
          result.outcome        = change.outcome;
          if (result.outcome != rule_outcome_t::ok) { return result; }
          result.findings += change.changed;
          taken = true;
        }
      }
      covered = covered && taken && !(marks & lower_stale);
    }
    if ((marks & upper_pending) && st.is_live(col)) {
      bool taken = false;
      if (st.implied_upper_valid(col)) {
        double bound = st.implied_upper[col];
        if (bound < st.col_upper[col] - improvement_step(tol, bound)) {
          bound_change_t change = tighten_upper(st, ps, col, bound);
          result.outcome        = change.outcome;
          if (result.outcome != rule_outcome_t::ok) { return result; }
          result.findings += change.changed;
          taken = true;
        }
      }
      covered = covered && taken && !(marks & upper_stale);
    }
    if (covered || !st.is_live(col)) { continue; }
    for (int64_t p = csc.begin(col); p < csc.end(col); ++p) {
      if (csc.live(p)) { st.row_frontier.push(list_bit(row_list::propagation), csc.index[p]); }
    }
  }
  return result;
}

}  // namespace gprs
