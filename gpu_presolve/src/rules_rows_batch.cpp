/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Scratch code of milestone M0 of the Stage 1 GPU plan (gprs/batch_proto.hpp, bit 2): the row
// rules as batch rounds. It is a file of its own so that rules_rows.cpp compiles to the code of
// the project branch: with the rounds in that file the compiler stopped inlining singleton_row
// into the sequential loop.

#include "batch_rounds.hpp"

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

// Copies of the two constants of rules_rows.cpp, which that file keeps to itself.
constexpr double bound_rounding_units   = 4.;
constexpr double forcing_rounding_units = 8.;

struct work_t {
  std::vector<int32_t> rows;
  // Free columns of a forcing row and the value each is fixed at.
  std::vector<int32_t> cols;
  std::vector<double> values;
  struct bound_t {
    int32_t col;
    double lower;
    double upper;
    int32_t row;
  };
  // Rows of a round to delete without a bound (empty, redundant), the bounds of the round in the
  // order of their rows, and the rows that give them (singleton, forcing).
  std::vector<int32_t> deleted;
  std::vector<bound_t> bounds;
  std::vector<int32_t> givers;
  std::vector<double> best_lower, best_upper;
  std::vector<uint8_t> seen;
  std::vector<int32_t> touched;
};

struct context_t {
  state_t& st;
  work_budget_t& budget;
  postsolve_t& ps;
  const tolerances_t& tol;
  work_t& work;
  rule_result_t& result;

  void finding()
  {
    ++result.findings;
    budget.found();
  }
};

// A round has three parts. FIND: every
// listed row is tested on the state as the round found it; the rows to delete and the bounds
// they give are collected. SELECT: the bounds are reduced per column, the largest lower and the
// smallest upper one, the first of equal values in the order of the rows. APPLY: the rows
// without a bound are deleted in ascending index, the bounds are written in ascending column
// index, and a row that gave a bound is deleted when the bounds of its columns are at least as
// tight as its own; otherwise it stays and is listed again.

// What FIND says of a row (find/class of a step file, gprs/step_dump.hpp).
constexpr uint8_t class_none        = 0;
constexpr uint8_t class_empty       = 1;
constexpr uint8_t class_redundant   = 2;
constexpr uint8_t class_singleton   = 3;
constexpr uint8_t class_forcing_min = 4;
constexpr uint8_t class_forcing_max = 5;
constexpr uint8_t class_infeasible  = 6;

// The tests of visit_row without its changes of rows and bounds. The activity refresh stays:
// it writes the activities of its own row only.
rule_outcome_t decide_row(context_t& c, int32_t row, uint8_t& kind, bool& refreshed)
{
  state_t& st = c.st;
  work_t& w   = c.work;
  // The designer's form deletes a row that gives a bound with the others.
  std::vector<int32_t>& givers = (proto::mode() & proto::no_repair) ? w.deleted : w.givers;
  kind                         = class_infeasible;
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
    kind = class_empty;
    return rule_outcome_t::ok;
  }
  refreshed = refresh_activity(st, row);
  if (refreshed) { c.budget.spend(st.csr.used[row]); }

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
    kind = class_redundant;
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
    givers.push_back(row);
    w.bounds.push_back({col, lo, up, row});
    kind = class_singleton;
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
    givers.push_back(row);
    for (size_t k = 0; k < w.cols.size(); ++k) {
      w.bounds.push_back({w.cols[k], w.values[k], w.values[k], row});
    }
    kind = at_minimum ? class_forcing_min : class_forcing_max;
    return rule_outcome_t::ok;
  }
  kind = class_none;
  return rule_outcome_t::ok;
}

// One round on the sorted list c.work.rows.
rule_outcome_t batch_step(context_t& c, step_dump::scope_t& scope)
{
  using bound_t          = work_t::bound_t;
  state_t& st            = c.st;
  work_t& w              = c.work;
  const int mode         = proto::mode();
  const bool round_first = (mode & proto::am2_round_first) != 0;
  const bool recording   = scope.recording();
  std::vector<int32_t> visited, deleted_rows, kept_rows;
  std::vector<uint8_t> kinds, refreshes;
  std::vector<double> applied_lower, applied_upper;

  // FIND
  w.deleted.clear();
  w.bounds.clear();
  w.givers.clear();
  scope.start();
  rule_outcome_t outcome = rule_outcome_t::ok;
  for (int32_t row : w.rows) {
    if (!st.row_alive[row]) { continue; }
    ++proto::counters().visits[0];
    uint8_t kind   = class_none;
    bool refreshed = false;
    outcome        = decide_row(c, row, kind, refreshed);
    if (recording) {
      visited.push_back(row);
      kinds.push_back(kind);
      refreshes.push_back(refreshed);
    }
    if (outcome != rule_outcome_t::ok) { break; }
  }
  scope.found(st);
  scope.candidates = w.bounds.size();
  if (recording) {
    step_dump::writer_t& f = scope.file();
    f.array("find/row", visited);
    f.array("find/class", kinds);
    f.array("find/refreshed", refreshes);
    std::vector<int32_t> rows, cols;
    std::vector<double> lower, upper;
    for (const bound_t& b : w.bounds) {
      rows.push_back(b.row);
      cols.push_back(b.col);
      lower.push_back(b.lower);
      upper.push_back(b.upper);
    }
    f.array("find/bound/row", rows);
    f.array("find/bound/col", cols);
    f.array("find/bound/lower_raw", lower);
    f.array("find/bound/upper_raw", upper);
  }
  if (outcome != rule_outcome_t::ok) { return outcome; }

  // SELECT
  scope.start();
  if (round_first) {
    for (bound_t& b : w.bounds) {
      if (!st.is_integer(b.col)) { continue; }
      b.lower = round_lower_integer(b.lower, c.tol);
      b.upper = round_upper_integer(b.upper, c.tol);
    }
  }
  w.touched.clear();
  for (const bound_t& b : w.bounds) {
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
  scope.touched = w.touched.size();

  // APPLY
  for (int32_t row : w.deleted) {
    st.delete_row(row);
    c.finding();
    if (recording) { deleted_rows.push_back(row); }
  }
  for (int32_t col : w.touched) {
    double lo = w.best_lower[col];
    double up = w.best_upper[col];
    if (st.is_integer(col) && !round_first) {
      lo = round_lower_integer(lo, c.tol);
      up = round_upper_integer(up, c.tol);
    }
    if (lo - up > c.tol.feasibility) {
      // AM-1: no verdict from two candidates of one round. The column takes the upper one;
      // the row of the lower one is not honoured below, stays and decides at its next visit.
      if (!(mode & proto::am1_no_verdict)) {
        outcome = rule_outcome_t::infeasible;
        break;
      }
      ++proto::counters().crossings_cut;
    }
    if (lo > up) { lo = up; }
    if (recording) {
      applied_lower.push_back(lo);
      applied_upper.push_back(up);
    }
    if (lo > -inf && st.is_live(col)) {
      bound_change_t change = tighten_lower(st, c.ps, col, lo);
      if (change.outcome != rule_outcome_t::ok) {
        outcome = change.outcome;
        break;
      }
      if (change.changed) {
        c.budget.spend(st.csc.used[col]);
        c.finding();
      }
    }
    if (up < inf && st.is_live(col)) {
      bound_change_t change = tighten_upper(st, c.ps, col, up);
      if (change.outcome != rule_outcome_t::ok) {
        outcome = change.outcome;
        break;
      }
      if (change.changed) {
        c.budget.spend(st.csc.used[col]);
        c.finding();
      }
    }
  }
  if (outcome == rule_outcome_t::ok) {
    // The repair of the validity critique: a row whose candidate was cut (bounds that cross)
    // stays and is listed again; its next visit tests it on the new bounds in its own units.
    size_t at = 0;
    for (int32_t row : w.givers) {
      bool honoured = true;
      for (; at < w.bounds.size() && w.bounds[at].row == row; ++at) {
        const bound_t& b = w.bounds[at];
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
        if (recording) { deleted_rows.push_back(row); }
      } else {
        ++proto::counters().kept_givers;
        st.row_frontier.push(list_bit(row_list::row_rules), row);
        ++scope.kept;
        if (recording) { kept_rows.push_back(row); }
      }
    }
  }
  scope.applied();
  scope.deleted = w.deleted.size() + w.givers.size() - scope.kept;
  if (recording) {
    step_dump::writer_t& f = scope.file();
    std::vector<double> lower, upper;
    for (const bound_t& b : w.bounds) {
      lower.push_back(b.lower);
      upper.push_back(b.upper);
    }
    f.array("find/bound/lower", lower);
    f.array("find/bound/upper", upper);
    lower.clear();
    upper.clear();
    for (int32_t col : w.touched) {
      lower.push_back(w.best_lower[col]);
      upper.push_back(w.best_upper[col]);
    }
    f.array("reduce/col", w.touched);
    f.array("reduce/lower", lower);
    f.array("reduce/upper", upper);
    f.array("apply/lower", applied_lower);
    f.array("apply/upper", applied_upper);
    f.array("apply/deleted", deleted_rows);
    f.array("apply/kept", kept_rows);
  }
  return outcome;
}

}  // namespace

rule_result_t proto::run_row_rules_batch(state_t& st,
                                         work_budget_t& budget,
                                         postsolve_t& ps,
                                         const tolerances_t& tol)
{
  // Scratch of the rounds; nothing in it outlives a round but the sizes.
  static thread_local work_t w;
  rule_result_t result;
  context_t c{st, budget, ps, tol, w, result};
  int64_t rounds = 0;
  if (w.seen.size() != (size_t)st.ncols) {
    w.seen.assign(st.ncols, 0);
    w.best_lower.assign(st.ncols, -inf);
    w.best_upper.assign(st.ncols, inf);
  }
  while (!st.row_frontier.empty(row_list::row_rules)) {
    if (c.budget.stop()) {
      result.stopped = true;
      break;
    }
    st.row_frontier.take(row_list::row_rules, w.rows);
    std::sort(w.rows.begin(), w.rows.end());
    ++rounds;
    if (w.rows.size() < 1000) { ++proto::counters().rounds_small[0]; }
    step_dump::scope_t scope(0, rounds - 1, st, w.rows, result, c.budget);
    result.outcome = batch_step(c, scope);
    scope.finish(st, result, c.budget);
    if (result.outcome != rule_outcome_t::ok) { return result; }
    if (step_dump::step_limit() != 0 && rounds >= step_dump::step_limit()) { break; }
  }
  proto::note_call(0, rounds);
  return result;
}

}  // namespace gprs
