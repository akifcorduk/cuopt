/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Scratch code of milestone M0 of the Stage 1 GPU plan (gprs/batch_proto.hpp, bit 1): bound
// propagation as batch rounds. It is a file of its own so that rules_propagation.cpp compiles
// to the code of the project branch: with the rounds in that file candidate_of_finite_rest had
// two callers and the compiler stopped inlining it into propagate_entry (bound propagation was
// 20% slower with the switch off, 240 benchmark dumps, node).

#include "batch_rounds.hpp"
#include "implied.hpp"

#include <gprs/assert.hpp>
#include <gprs/batch_proto.hpp>
#include <gprs/presolve.hpp>
#include <gprs/rules.hpp>
#include <gprs/step_dump.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace gprs {

namespace {

// Copies of what rules_propagation.cpp keeps to itself: the marks of work_t::pending, the
// limit of the explicit steps and the step that a bound of a continuous column must improve by.
constexpr uint8_t lower_pending      = 1;
constexpr uint8_t upper_pending      = 2;
constexpr uint8_t lower_stale        = 4;
constexpr uint8_t upper_stale        = 8;
constexpr uint8_t max_explicit_steps = 16;

inline double improvement_step(const tolerances_t& tol, double bound)
{
  double step =
    tol.implied_bound_step * std::fmax(tol.feasibility, tol.side_error * std::fabs(bound));
  return std::fmax(step, implied_tolerance(tol, bound));
}

struct work_t {
  std::vector<int32_t> rows;
  // Per column the tightest candidate of the round on each side with its row (-1 without one),
  // and the columns with a candidate.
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

struct context_t {
  state_t& st;
  work_budget_t& budget;
  postsolve_t& ps;
  const tolerances_t& tol;
  work_t& work;
  rule_result_t& result;
  // What the family keeps between calls (bound_propagation_t::work_t).
  bool explicit_bounds;
  std::vector<uint8_t>& pending;
  std::vector<uint8_t>& steps;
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

// A round has three parts. FIND: the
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
  work_t& w = c.work;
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
    if (!c.explicit_bounds) {
      if (pending || lost) {
        if (c.pending.empty()) { c.pending.assign(st.ncols, 0); }
        uint8_t marks = 0;
        if (pending) { marks |= is_upper ? upper_pending : lower_pending; }
        if (lost) { marks |= is_upper ? upper_stale : lower_stale; }
        c.pending[col] |= marks;
      }
      pending = false;
    } else if (pending) {
      int64_t at     = col;
      uint8_t& steps = c.steps[2 * at + is_upper];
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
  state_t& st = c.st;
  work_t& w   = c.work;
  w.recording = scope.recording();
  std::vector<int32_t> visited;
  std::vector<uint8_t> refreshes;
  if (w.recording) {
    step_dump::writer_t& f = scope.file();
    f.scalar("before/prop/explicit_bounds", (int32_t)c.explicit_bounds);
    f.array("before/prop/pending", c.pending);
    f.array("before/prop/steps", c.steps);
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
        (st.is_integer(col) || c.explicit_bounds)) {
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
    f.scalar("after/prop/explicit_bounds", (int32_t)c.explicit_bounds);
    f.array("after/prop/pending", c.pending);
    f.array("after/prop/steps", c.steps);
    w.recording = false;
  }
  return outcome;
}

}  // namespace

rule_result_t proto::run_propagation_batch(state_t& st,
                                           work_budget_t& budget,
                                           postsolve_t& ps,
                                           const tolerances_t& tol,
                                           bool explicit_bounds,
                                           std::vector<uint8_t>& pending,
                                           std::vector<uint8_t>& steps)
{
  // Scratch of the rounds; nothing in it outlives a round but the sizes.
  static thread_local work_t w;
  rule_result_t result;
  context_t c{st, budget, ps, tol, w, result, explicit_bounds, pending, steps};
  std::vector<int32_t>& rows = w.rows;
  int64_t rounds             = 0;
  if (w.seen.size() != (size_t)st.ncols) {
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

}  // namespace gprs
