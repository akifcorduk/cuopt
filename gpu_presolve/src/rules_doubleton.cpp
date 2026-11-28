/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "saved_row.hpp"

#include <gprs/assert.hpp>
#include <gprs/presolve.hpp>
#include <gprs/probe.hpp>
#include <gprs/rules.hpp>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace gprs {

struct doubleton_t::work_t {
  alias_forest_t forest;
  std::vector<alias_map_t> maps;
  std::vector<int32_t> rows;
  // Collected rows that closed a cycle of the batch.
  std::vector<int32_t> cycle_rows;
  // CSR slot of the entry of the root being substituted in each row, -1 without one. All -1
  // outside the maps of one root.
  std::vector<int64_t> root_slot;
  // By union-find root of the forest: a map of the batch lies in that tree. All 0 between calls.
  std::vector<uint8_t> tree_has_map;
};

namespace {

constexpr rule_outcome_t ok         = rule_outcome_t::ok;
constexpr rule_outcome_t infeasible = rule_outcome_t::infeasible;

// A transferred bound is a difference divided by the scale, two rounded operations. Twice
// their error is allowed for when the bound of an integer root is rounded.
constexpr double transfer_error_units = 4.;

// The two free entries of the row, the smaller column first, and its side less the terms of its
// fixed columns, summed in storage order as rebuild() does.
alias_edge_t read_edge(const state_t& st, int32_t row)
{
  alias_edge_t edge{row, -1, -1, 0., 0., 0.};
  dd_t fixed_terms = scan_row(st, row, [&edge](int32_t col, double value) {
    if (edge.col_a < 0) {
      edge.col_a = col;
      edge.a     = value;
    } else {
      gprs_assert(edge.col_b < 0);
      edge.col_b = col;
      edge.b     = value;
    }
  });
  gprs_assert(edge.col_b >= 0);
  if (edge.col_a > edge.col_b) {
    std::swap(edge.col_a, edge.col_b);
    std::swap(edge.a, edge.b);
  }
  edge.rhs = dd_residual(st.row_upper[row], fixed_terms);
  return edge;
}

// The bounds of map.col as explicit bounds of the root, which is live or was fixed by an earlier
// map of the batch.
rule_outcome_t transfer_bounds(state_t& st,
                               postsolve_t& ps,
                               const tolerances_t& tol,
                               const alias_map_t& map)
{
  int32_t root = map.root;
  gprs_assert(st.col_status[root] != col_status_t::removed);
  double lower = (st.col_lower[map.col] - map.offset) / map.scale;
  double upper = (st.col_upper[map.col] - map.offset) / map.scale;
  if (map.scale < 0) { std::swap(lower, upper); }
  if (st.is_integer(root)) {
    // An integer root is rounded here with the tolerance in the units of the column: a value of
    // the root that the rounding of tighten_lower / tighten_upper would let through moves the
    // column by |scale| times the distance to its bound.
    double slack = tol.feasibility / std::fmax(1., std::fabs(map.scale));
    double error = transfer_error_units * rounding_unit;
    if (std::isfinite(lower)) { lower = std::ceil(lower - slack - error * std::fabs(lower)); }
    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }
  }
  if (lower > -inf) {
    if (st.is_live(root)) {
      if (tighten_lower(st, ps, root, lower).outcome != ok) { return infeasible; }
    } else if (lower - st.col_lower[root] > tol.feasibility) {
      return infeasible;
    }
  }
  if (upper < inf) {
    if (st.is_live(root)) {
      if (tighten_upper(st, ps, root, upper).outcome != ok) { return infeasible; }
    } else if (st.col_upper[root] - upper > tol.feasibility) {
      return infeasible;
    }
  }
  return ok;
}

void set_root_slots(const state_t& st, int32_t root, std::vector<int64_t>& root_slot, bool set)
{
  const line_store_t& csc = st.csc;
  for (int64_t p = csc.begin(root); p < csc.end(root); ++p) {
    if (csc.live(p)) { root_slot[csc.index[p]] = set ? csc.twin[p] : -1; }
  }
}

// x[map.col] = map.scale * x[map.root] + map.offset in every row of the column and in the cost.
void substitute(state_t& st,
                postsolve_t& ps,
                const tolerances_t& tol,
                const alias_map_t& map,
                std::vector<int64_t>& root_slot)
{
  int32_t col = map.col, root = map.root;
  // move_entry can reallocate the arrays of the CSC: every access goes through st.csc.
  for (int64_t p = st.csc.begin(col); p < st.csc.end(col); ++p) {
    if (!st.csc.live(p)) { continue; }
    int32_t row  = st.csc.index[p];
    int64_t slot = st.csc.twin[p];
    double a     = st.csc.value[p];
    double moved = a * map.scale;
    if (map.offset != 0.) { st.shift_row_sides(row, a, map.offset); }
    int64_t at = root_slot[row];
    if (at < 0) {
      st.move_entry(slot, root, moved);
      root_slot[row] = slot;
      continue;
    }
    double old = st.csr.value[at];
    double sum = old + moved;
    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) {
      st.delete_entry(at);
      root_slot[row] = -1;
    } else {
      st.set_coefficient(at, sum);
    }
    st.delete_entry(slot);
  }
  double cost = st.cost[col];
  if (cost != 0.) {
    double moved = cost * map.scale;
    double old   = st.cost[root];
    double sum   = old + moved;
    if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + std::fabs(moved))) { sum = 0.; }
    st.set_cost(root, sum);
    st.add_objective_offset(cost, map.offset);
    st.set_cost(col, 0.);
  }
  st.remove_col(col);
  ps.push_alias(col, root, map.row, map.scale, map.offset);
}

// ---- Probe (probe.hpp, alias_batch): all trees of a call in one step.

// The bounds of map.col as candidates for explicit bounds of the root, each rounded as
// transfer_bounds rounds it; -inf and inf without one.
struct transfer_t {
  double lower;
  double upper;
};

transfer_t transfer_candidate(const state_t& st, const tolerances_t& tol, const alias_map_t& map)
{
  double lower = (st.col_lower[map.col] - map.offset) / map.scale;
  double upper = (st.col_upper[map.col] - map.offset) / map.scale;
  if (map.scale < 0) { std::swap(lower, upper); }
  if (st.is_integer(map.root)) {
    double slack = tol.feasibility / std::fmax(1., std::fabs(map.scale));
    double error = transfer_error_units * rounding_unit;
    if (std::isfinite(lower)) { lower = std::ceil(lower - slack - error * std::fabs(lower)); }
    if (std::isfinite(upper)) { upper = std::floor(upper + slack + error * std::fabs(upper)); }
  }
  return {lower, upper};
}

// One entry of a substituted column: it moves to the root of its column in its row.
struct batch_term_t {
  int32_t row;
  int32_t col;
  // Position of the map of the column in the maps of the batch: today's order of application.
  int32_t order;
  int64_t slot;
  double a;
  double moved;
  double offset;
};

struct batch_work_t {
  std::vector<transfer_t> candidates;
  std::vector<int32_t> applied;
  std::vector<batch_term_t> terms;
  std::vector<batch_term_t> shifts;
  std::vector<batch_term_t> run;
  std::vector<int32_t> touched;
  std::vector<uint8_t> row_touched;
};

// The entries of the substituted columns of one root, folded per row: the entry of the root
// first, then the moved entries in ascending substituted column, as one compensated sum with
// one cancellation test.
void substitute_root(state_t& st,
                     const tolerances_t& tol,
                     int32_t root,
                     batch_work_t& b,
                     std::vector<int64_t>& root_slot)
{
  std::vector<batch_term_t>& terms = b.terms;
  std::sort(terms.begin(), terms.end(), [](const batch_term_t& x, const batch_term_t& y) {
    return x.row != y.row ? x.row < y.row : x.col < y.col;
  });
  set_root_slots(st, root, root_slot, true);
  for (size_t k = 0; k < terms.size();) {
    int32_t row = terms[k].row;
    size_t end  = k;
    while (end < terms.size() && terms[end].row == row) {
      ++end;
    }
    if (!b.row_touched[row]) {
      b.row_touched[row] = 1;
      b.touched.push_back(row);
    }
    int64_t at = root_slot[row];
    double old = at >= 0 ? st.csr.value[at] : 0.;
    dd_t sum{old, 0.};
    double size = std::fabs(old);
    for (size_t t = k; t < end; ++t) {
      double error;
      sum.hi = two_sum(sum.hi, terms[t].moved, error);
      sum.lo += error;
      size += std::fabs(terms[t].moved);
    }
    double folded  = dd_value(sum);
    bool single    = at < 0 && end - k == 1;
    bool cancelled = !single && std::fabs(folded) <= tol.cancellation * size;
    if (single) { folded = terms[k].moved; }

    // What today's order gives: a running plain sum over the maps as they come, with a test
    // on every partial sum; a cell that cancelled starts again with the next entry.
    b.run.assign(terms.begin() + k, terms.begin() + end);
    std::sort(b.run.begin(), b.run.end(), [](const batch_term_t& x, const batch_term_t& y) {
      return x.order < y.order;
    });
    bool present   = at >= 0;
    double running = old;
    for (const batch_term_t& term : b.run) {
      if (!present) {
        present = true;
        running = term.moved;
        continue;
      }
      double partial = running + term.moved;
      if (std::fabs(partial) <= tol.cancellation * (std::fabs(running) + std::fabs(term.moved))) {
        present = false;
      } else {
        running = partial;
      }
    }
    probe::count("alias_cells");
    if (!single) { probe::count("alias_cells_folded"); }
    if (cancelled) { probe::count("alias_cells_cancelled"); }
    if (present == cancelled) {
      probe::count("alias_fold_differs_entry");
    } else if (present && running != folded) {
      probe::count("alias_fold_differs_value");
    }

    size_t first = k;
    if (cancelled) {
      if (at >= 0) {
        st.delete_entry(at);
        root_slot[row] = -1;
      }
    } else if (at >= 0) {
      if (folded != old) { st.set_coefficient(at, folded); }
    } else {
      st.move_entry(terms[k].slot, root, folded);
      first = k + 1;
    }
    for (size_t t = first; t < end; ++t) {
      st.delete_entry(terms[t].slot);
    }
    k = end;
  }
  set_root_slots(st, root, root_slot, false);
  terms.clear();
}

// The maps of one root, w.maps[begin, end): their bounds go to the root by one reduction, a
// map whose candidate the reduction cut is left with its row and its column, the others are
// substituted together or, with the root fixed, fixed at their images.
rule_outcome_t apply_root(state_t& st,
                          postsolve_t& ps,
                          const tolerances_t& tol,
                          const std::vector<alias_map_t>& maps,
                          size_t begin,
                          size_t end,
                          batch_work_t& b,
                          std::vector<int64_t>& root_slot,
                          rule_result_t& result,
                          work_budget_t& budget)
{
  int32_t root = maps[begin].root;
  gprs_assert(st.is_live(root));
  double best_lower = -inf, best_upper = inf;
  b.candidates.clear();
  for (size_t k = begin; k < end; ++k) {
    transfer_t c = transfer_candidate(st, tol, maps[k]);
    b.candidates.push_back(c);
    if (c.lower > best_lower) { best_lower = c.lower; }
    if (c.upper < best_upper) { best_upper = c.upper; }
  }
  double lower = st.col_lower[root], upper = st.col_upper[root];
  double new_lower = best_lower > lower ? best_lower : lower;
  double new_upper = best_upper < upper ? best_upper : upper;
  if (new_lower == inf || new_upper == -inf || new_lower - new_upper > tol.feasibility) {
    return infeasible;
  }
  if (new_lower > new_upper) {
    // Two bounds that cross within the tolerance: the column takes the upper one, and never
    // leaves the box it had.
    double value = new_upper >= lower ? new_upper : lower;
    new_lower    = value;
    new_upper    = value;
    probe::count("alias_transfer_crossings");
  }
  if (new_lower > lower && tighten_lower(st, ps, root, new_lower).outcome != ok) {
    return infeasible;
  }
  if (st.is_live(root) && new_upper < upper &&
      tighten_upper(st, ps, root, new_upper).outcome != ok) {
    return infeasible;
  }
  if (st.is_live(root) && new_lower == new_upper) { fix_column(st, ps, root, new_lower); }

  // In ascending substituted column.
  b.applied.clear();
  for (size_t k = begin; k < end; ++k) {
    const transfer_t& c = b.candidates[k - begin];
    if (c.lower > st.col_lower[root] || c.upper < st.col_upper[root]) {
      probe::count("alias_maps_cut");
      continue;
    }
    b.applied.push_back(k);
  }
  std::sort(b.applied.begin(), b.applied.end(), [&maps](int32_t x, int32_t y) {
    return maps[x].col < maps[y].col;
  });
  for (int32_t k : b.applied) {
    st.delete_row(maps[k].row);
  }
  if (!st.is_live(root)) {
    for (int32_t k : b.applied) {
      const alias_map_t& map = maps[k];
      double low = st.col_lower[map.col], high = st.col_upper[map.col];
      double value = map.scale * st.col_lower[root] + map.offset;
      if (value < low) { value = low; }
      if (value > high) { value = high; }
      fix_column(st, ps, map.col, value);
      probe::count("alias_children_fixed");
      ++result.findings;
      budget.found();
    }
    return ok;
  }

  double old_cost = st.cost[root];
  dd_t cost_sum{old_cost, 0.};
  double cost_size = std::fabs(old_cost);
  int32_t costs    = 0;
  for (int32_t k : b.applied) {
    const alias_map_t& map = maps[k];
    for (int64_t p = st.csc.begin(map.col); p < st.csc.end(map.col); ++p) {
      if (!st.csc.live(p)) { continue; }
      double a = st.csc.value[p];
      batch_term_t term{st.csc.index[p], map.col, k, st.csc.twin[p], a, a * map.scale, map.offset};
      b.terms.push_back(term);
      if (map.offset != 0.) { b.shifts.push_back(term); }
    }
    double cost = st.cost[map.col];
    if (cost != 0.) {
      double moved = cost * map.scale;
      double error;
      cost_sum.hi = two_sum(cost_sum.hi, moved, error);
      cost_sum.lo += error;
      cost_size += std::fabs(moved);
      ++costs;
      st.add_objective_offset(cost, map.offset);
      st.set_cost(map.col, 0.);
    }
  }
  substitute_root(st, tol, root, b, root_slot);
  if (costs > 0) {
    double folded = dd_value(cost_sum);
    if (std::fabs(folded) <= tol.cancellation * cost_size) { folded = 0.; }
    st.set_cost(root, folded);
    if (costs > 1) { probe::count("alias_costs_folded"); }
  }
  for (int32_t k : b.applied) {
    const alias_map_t& map = maps[k];
    st.remove_col(map.col);
    ps.push_alias(map.col, root, map.row, map.scale, map.offset);
    probe::count("alias_maps_substituted");
    ++result.findings;
    budget.found();
  }
  return ok;
}

// The side shifts of the batch, per row as one compensated sum in ascending substituted
// column, and the rewrite of the rows that the batch touched.
void finish_batch(state_t& st, batch_work_t& b)
{
  std::vector<batch_term_t>& shifts = b.shifts;
  std::sort(shifts.begin(), shifts.end(), [](const batch_term_t& x, const batch_term_t& y) {
    return x.row != y.row ? x.row < y.row : x.col < y.col;
  });
  for (size_t k = 0; k < shifts.size();) {
    int32_t row = shifts[k].row;
    dd_t amount;
    size_t end = k;
    for (; end < shifts.size() && shifts[end].row == row; ++end) {
      dd_add_product(amount, shifts[end].a, shifts[end].offset);
    }
    if (end - k > 1) { probe::count("alias_shifts_folded"); }
    if (st.row_alive[row]) { st.shift_row_sides_by(row, amount); }
    k = end;
  }
  shifts.clear();
  std::sort(b.touched.begin(), b.touched.end());
  for (int32_t row : b.touched) {
    b.row_touched[row] = 0;
    if (!st.row_alive[row] || probe::on(probe::alias_keep_order)) { continue; }
    probe::count("alias_rows_rewritten");
    if (st.rewrite_row_sorted(row)) { probe::count("alias_rows_out_of_order"); }
  }
  b.touched.clear();
}

int32_t tree_of(const alias_forest_t& forest, int32_t col)
{
  while (forest.link[col] != col) {
    col = forest.link[col];
  }
  return col;
}

}  // namespace

doubleton_t::doubleton_t() : work(new work_t) {}

doubleton_t::~doubleton_t() = default;

rule_result_t doubleton_t::run(state_t& st,
                               work_budget_t& budget,
                               postsolve_t& ps,
                               const options_t& opt)
{
  work_t& w = *work;
  if (w.forest.link.size() != (size_t)st.ncols) {
    w.forest.init(st.ncols);
    w.tree_has_map.assign(st.ncols, 0);
  }
  if (w.root_slot.size() != (size_t)st.nrows) { w.root_slot.assign(st.nrows, -1); }
  const tolerances_t& tol    = opt.tol;
  const list_mask_t own_list = list_bit(row_list::doubleton);
  rule_result_t result;

  st.row_frontier.take(row_list::doubleton, w.rows);
  // Probe (probe.hpp, alias_batch): the edges in ascending row, which makes the forest the
  // minimum spanning forest under the row index, and the whole list as one step.
  bool batch = probe::on(probe::alias_batch);
  if (batch && !std::is_sorted(w.rows.begin(), w.rows.end())) {
    std::sort(w.rows.begin(), w.rows.end());
  }
  w.cycle_rows.clear();
  size_t next = 0;
  for (; next < w.rows.size(); ++next) {
    if (!batch && budget.stop()) {
      result.stopped = true;
      break;
    }
    int32_t row = w.rows[next];
    if (!st.row_alive[row]) { continue; }
    budget.spend(line_visit_work);
    double rhs = st.row_upper[row];
    if (st.row_free_size[row] != 2 || st.row_lower[row] != rhs || !std::isfinite(rhs)) { continue; }
    alias_edge_t edge = read_edge(st, row);
    budget.spend((int64_t)st.csr.used[row] + st.csc.size[edge.col_a] + st.csc.size[edge.col_b]);
    if (!w.forest.add_edge(edge)) { w.cycle_rows.push_back(row); }
  }
  for (; next < w.rows.size(); ++next) {
    if (st.row_alive[w.rows[next]]) { st.row_frontier.push(own_list, w.rows[next]); }
  }

  w.forest.freeze(st, w.maps);
  if (batch) {
    static batch_work_t b;
    if (b.row_touched.size() != (size_t)st.nrows) { b.row_touched.assign(st.nrows, 0); }
    probe::count("alias_batches");
    probe::count("alias_maps", w.maps.size());
    size_t begin = 0;
    while (begin < w.maps.size() && result.outcome == ok) {
      size_t end = begin;
      while (end < w.maps.size() && w.maps[end].root == w.maps[begin].root) {
        ++end;
      }
      result.outcome = apply_root(st, ps, tol, w.maps, begin, end, b, w.root_slot, result, budget);
      begin          = end;
    }
    if (result.outcome == ok) {
      finish_batch(st, b);
    } else {
      b.terms.clear();
      b.shifts.clear();
      for (int32_t row : b.touched) {
        b.row_touched[row] = 0;
      }
      b.touched.clear();
    }
  }
  // No row of a map is left without its substitution from here on: the budget is not tested.
  for (size_t m = 0; !batch && m < w.maps.size(); ++m) {
    st.delete_row(w.maps[m].row);
  }
  size_t k = batch ? w.maps.size() : 0;
  while (k < w.maps.size() && result.outcome == ok) {
    int32_t root = w.maps[k].root;
    bool marked  = false;
    for (; k < w.maps.size() && w.maps[k].root == root; ++k) {
      const alias_map_t& map = w.maps[k];
      gprs_assert(st.is_live(map.col));
      result.outcome = transfer_bounds(st, ps, tol, map);
      if (result.outcome != ok) { break; }
      if (st.is_live(root)) {
        if (!marked) {
          set_root_slots(st, root, w.root_slot, true);
          marked = true;
        }
        substitute(st, ps, tol, map, w.root_slot);
      } else {
        double lower = st.col_lower[map.col], upper = st.col_upper[map.col];
        double value = map.scale * st.col_lower[root] + map.offset;
        if (value < lower) { value = lower; }
        if (value > upper) { value = upper; }
        fix_column(st, ps, map.col, value);
      }
      ++result.findings;
      budget.found();
    }
    if (marked) { set_root_slots(st, root, w.root_slot, false); }
  }

  if (result.outcome == ok) {
    // A row that closed a cycle can be a tree edge of the next batch. So can a cut edge of a
    // tree that lost a column: the batch tried it in one direction only. A cut edge of a tree
    // without a map is inadmissible in both directions and comes back with its next event.
    for (int32_t row : w.cycle_rows) {
      st.row_frontier.push(own_list, row);
    }
    for (const alias_map_t& map : w.maps) {
      w.tree_has_map[tree_of(w.forest, map.col)] = 1;
    }
    for (const alias_edge_t& edge : w.forest.edges) {
      if (st.row_alive[edge.row] && w.tree_has_map[tree_of(w.forest, edge.col_a)]) {
        st.row_frontier.push(own_list, edge.row);
      }
    }
    for (const alias_map_t& map : w.maps) {
      w.tree_has_map[tree_of(w.forest, map.col)] = 0;
    }
  }
  w.forest.clear();
  return result;
}

}  // namespace gprs
