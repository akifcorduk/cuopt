/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "implied.hpp"

#include <gprs/assert.hpp>
#include <gprs/batch_proto.hpp>
#include <gprs/presolve.hpp>
#include <gprs/rules.hpp>
#include <gprs/step_dump.hpp>
#ifdef GPRS_TRACE
#include <gprs/trace.hpp>
#endif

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
  std::vector<uint8_t> steps;
  // Batch form (prototype, gprs/batch_proto.hpp): per column the tightest candidate of the
  // round on each side with its row (-1 without one), and the columns with a candidate.
  std::vector<double> best_lower, best_upper;
  std::vector<int32_t> best_lower_row, best_upper_row;
  std::vector<uint8_t> seen;
  std::vector<int32_t> touched;
  int64_t candidates = 0;
  // FIND summed the activities of the row it is visiting from scratch.
  bool refreshed = false;
  // Second look at a side, after that sum.
  uint8_t attempt = 0;
  // For a step file (gprs/step_dump.hpp): the candidates in the order of the reduction.
  bool recording = false;
  std::vector<int32_t> rec_row, rec_col;
  std::vector<int64_t> rec_slot;
  std::vector<uint8_t> rec_is_upper, rec_attempt;
  std::vector<double> rec_raw, rec_bound;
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
constexpr uint8_t max_explicit_steps = 16;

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
      uint8_t& steps = c.work.steps[2 * at + is_upper];
      if (steps == max_explicit_steps) {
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

// ---- Batch form (prototype, gprs/batch_proto.hpp bit 1). A round has three parts. FIND: the
// candidates of every listed row on the state as the round found it; a row whose error guard
// dropped a candidate has its activities summed from scratch and is read again, as today.
// SELECT: per column and side the tightest candidate, the first of equal ones in the order of
// the rows. APPLY: in ascending column index, with the tests of propagate_entry.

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
    // AM-2: the candidate is rounded before the reduction.
    if (proto::mode() & proto::am2_round_first) {
      bound = is_upper ? round_upper_integer(bound, c.tol) : round_lower_integer(bound, c.tol);
    }
  } else {
    double slack = candidate_slack(k);
    bound        = is_upper ? bound + slack : bound - slack;
  }
  bound_propagation_t::work_t& w = c.work;
  ++w.candidates;
  if (w.recording) {
    w.rec_row.push_back(row);
    w.rec_slot.push_back(e);
    w.rec_col.push_back(col);
    w.rec_is_upper.push_back(is_upper);
    w.rec_attempt.push_back(w.attempt);
    w.rec_raw.push_back(k.bound);
    w.rec_bound.push_back(bound);
  }
  if (!w.seen[col]) {
    w.seen[col]           = 1;
    w.best_lower_row[col] = -1;
    w.best_upper_row[col] = -1;
    w.touched.push_back(col);
  }
  if (is_upper) {
    if (w.best_upper_row[col] < 0 || bound < w.best_upper[col]) {
      w.best_upper[col]     = bound;
      w.best_upper_row[col] = row;
    }
  } else {
    if (w.best_lower_row[col] < 0 || bound > w.best_lower[col]) {
      w.best_lower[col]     = bound;
      w.best_lower_row[col] = row;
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
    c.guarded      = false;
    c.work.attempt = attempt;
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
    c.work.refreshed = true;
  }
}

rule_outcome_t apply_best(context_t& c, int32_t col, bool is_upper, double bound, int32_t row)
{
  state_t& st  = c.st;
  bool pending = false;
  if (st.is_integer(col)) {
    pending = true;
  } else {
    double step = improvement_step(c.tol, bound);
    bool lost   = false;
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
      uint8_t& steps = c.work.steps[2 * at + is_upper];
      if (steps == max_explicit_steps) {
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

// One round on the sorted list c.work.rows.
rule_outcome_t batch_step(context_t& c, step_dump::scope_t& scope)
{
  state_t& st                    = c.st;
  bound_propagation_t::work_t& w = c.work;
  w.recording                    = scope.recording();
  std::vector<int32_t> visited;
  std::vector<uint8_t> refreshes;
  if (w.recording) {
    step_dump::writer_t& f = scope.file();
    f.scalar("before/prop/explicit_bounds", (int32_t)w.explicit_bounds);
    f.array("before/prop/pending", w.pending);
    f.array("before/prop/steps", w.steps);
    w.rec_row.clear();
    w.rec_slot.clear();
    w.rec_col.clear();
    w.rec_is_upper.clear();
    w.rec_attempt.clear();
    w.rec_raw.clear();
    w.rec_bound.clear();
  }

  // FIND and the reduction of SELECT, candidate by candidate.
  w.touched.clear();
  w.candidates = 0;
  scope.start();
  for (int32_t row : w.rows) {
    if (!st.row_alive[row]) { continue; }
    ++proto::counters().visits[1];
    c.budget.spend(line_visit_work);
    w.refreshed = false;
    collect_side(c, row, true);
    collect_side(c, row, false);
    if (w.recording) {
      visited.push_back(row);
      refreshes.push_back(w.refreshed);
    }
  }
  scope.found(st);
  scope.candidates = w.candidates;
  if (w.recording) {
    step_dump::writer_t& f = scope.file();
    f.array("find/row", visited);
    f.array("find/refreshed", refreshes);
    f.array("find/cand/row", w.rec_row);
    f.array("find/cand/slot", w.rec_slot);
    f.array("find/cand/col", w.rec_col);
    f.array("find/cand/is_upper", w.rec_is_upper);
    f.array("find/cand/attempt", w.rec_attempt);
    f.array("find/cand/raw", w.rec_raw);
    f.array("find/cand/bound", w.rec_bound);
  }

  // APPLY
  scope.start();
  std::sort(w.touched.begin(), w.touched.end());
  for (int32_t col : w.touched) {
    w.seen[col] = 0;
  }
  scope.touched          = w.touched.size();
  rule_outcome_t outcome = rule_outcome_t::ok;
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
      if (lo - up > c.tol.feasibility) {
        outcome = rule_outcome_t::infeasible;
        break;
      }
    }
    if (w.best_lower_row[col] >= 0 && st.is_live(col)) {
      outcome = apply_best(c, col, false, w.best_lower[col], w.best_lower_row[col]);
      if (outcome != rule_outcome_t::ok) { break; }
    }
    if (w.best_upper_row[col] >= 0 && st.is_live(col)) {
      outcome = apply_best(c, col, true, w.best_upper[col], w.best_upper_row[col]);
      if (outcome != rule_outcome_t::ok) { break; }
    }
  }
  scope.applied();
  if (w.recording) {
    step_dump::writer_t& f = scope.file();
    std::vector<double> lower, upper;
    std::vector<int32_t> lower_row, upper_row;
    for (int32_t col : w.touched) {
      lower_row.push_back(w.best_lower_row[col]);
      upper_row.push_back(w.best_upper_row[col]);
      lower.push_back(w.best_lower_row[col] >= 0 ? w.best_lower[col] : -inf);
      upper.push_back(w.best_upper_row[col] >= 0 ? w.best_upper[col] : inf);
    }
    f.array("reduce/col", w.touched);
    f.array("reduce/lower", lower);
    f.array("reduce/lower_row", lower_row);
    f.array("reduce/upper", upper);
    f.array("reduce/upper_row", upper_row);
    f.scalar("after/prop/explicit_bounds", (int32_t)w.explicit_bounds);
    f.array("after/prop/pending", w.pending);
    f.array("after/prop/steps", w.steps);
    w.recording = false;
  }
  return outcome;
}

rule_result_t run_batch(context_t& c)
{
  state_t& st                    = c.st;
  rule_result_t& result          = c.result;
  bound_propagation_t::work_t& w = c.work;
  std::vector<int32_t>& rows     = w.rows;
  int64_t rounds                 = 0;
  if (w.seen.empty()) {
    w.seen.assign(st.ncols, 0);
    w.best_lower.assign(st.ncols, -inf);
    w.best_upper.assign(st.ncols, inf);
    w.best_lower_row.assign(st.ncols, -1);
    w.best_upper_row.assign(st.ncols, -1);
  }
  while (!st.row_frontier.empty(row_list::propagation)) {
    if (c.budget.stop()) {
      result.stopped = true;
      break;
    }
    st.row_frontier.take(row_list::propagation, rows);
    std::sort(rows.begin(), rows.end());
    ++rounds;
    if (rows.size() < 1000) { ++proto::counters().rounds_small[1]; }
    step_dump::scope_t scope(1, rounds - 1, st, rows, result, c.budget);
    result.outcome = batch_step(c, scope);
    scope.finish(st, result, c.budget);
    if (result.outcome != rule_outcome_t::ok) { return result; }
    if (step_dump::step_limit() != 0 && rounds >= step_dump::step_limit()) { break; }
  }
  proto::note_call(1, rounds);
  return result;
}

}  // namespace

rule_result_t bound_propagation_t::run(state_t& st,
                                       work_budget_t& budget,
                                       postsolve_t& ps,
                                       const options_t& opt)
{
  rule_result_t result;
  context_t c{st, budget, ps, opt.tol, *work, result};
  if (proto::mode() & proto::batch_propagation) { return run_batch(c); }
  std::vector<int32_t>& rows = work->rows;
  int64_t proto_rounds       = 0;
  // A tightened bound puts the rows of its column on the list again: the call runs until the
  // list stays empty or the budget stops it.
  while (!st.row_frontier.empty(row_list::propagation)) {
    st.row_frontier.take(row_list::propagation, rows);
#ifdef GPRS_TRACE
    if (trace::on()) {
      int64_t live = 0, live_nnz = 0;
      if (trace::units()) {
        for (int32_t listed_row : rows) {
          if (!st.row_alive[listed_row]) { continue; }
          ++live;
          live_nnz += st.csr.size[listed_row];
        }
      }
      trace::g.listed += rows.size();
      trace::generation(rows.size(), live, live_nnz, result.findings, budget.used);
    }
#endif
    ++proto_rounds;
    if (rows.size() < 1000) { ++proto::counters().rounds_small[1]; }
    for (size_t k = 0; k < rows.size(); ++k) {
      if (budget.stop()) {
        for (; k < rows.size(); ++k) {
          if (st.row_alive[rows[k]]) {
            st.row_frontier.push(list_bit(row_list::propagation), rows[k]);
          }
        }
        result.stopped = true;
        proto::note_call(1, proto_rounds);
        return result;
      }
      int32_t row = rows[k];
      if (!st.row_alive[row]) { continue; }
      ++proto::counters().visits[1];
      budget.spend(line_visit_work);
#ifdef GPRS_TRACE
      ++trace::g.items;
      int64_t found_before = result.findings;
      int64_t work_before  = budget.used - line_visit_work;
      trace::unit_begin();
#endif
      for (bool upper_side : {true, false}) {
        result.outcome = propagate_side(c, row, upper_side);
        if (result.outcome != rule_outcome_t::ok) { return result; }
      }
#ifdef GPRS_TRACE
      if (trace::g.unit_open && trace::g.unit_writes > 0) {
        // A visit that tightens one column reads the bounds of the others; its own bound only
        // decides whether the candidate is an improvement.
        trace::g.skip_col = trace::single_written_col();
        trace::read_row_bounds(st, row);
      }
      trace::unit_end(result.findings - found_before, budget.used - work_before);
#endif
    }
  }
  proto::note_call(1, proto_rounds);
  return result;
}

// For a step file and its replay (gprs/step_dump.hpp).
void proto::export_propagation_work(const bound_propagation_t& family,
                                    bool& explicit_bounds,
                                    std::vector<uint8_t>& pending,
                                    std::vector<uint8_t>& steps)
{
  explicit_bounds = family.work->explicit_bounds;
  pending         = family.work->pending;
  steps           = family.work->steps;
}

void proto::import_propagation_work(bound_propagation_t& family,
                                    bool explicit_bounds,
                                    const std::vector<uint8_t>& pending,
                                    const std::vector<uint8_t>& steps)
{
  family.work->explicit_bounds = explicit_bounds;
  family.work->pending         = pending;
  family.work->steps           = steps;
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
