/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization {

namespace mip {
template <typename i_t, typename f_t>
class problem_t;
}

namespace presolve_core {

enum class status_t { OK, INFEASIBLE, UNBOUNDED_OR_INFEASIBLE };
enum class executor_t { DEVICE, HOST };

struct options_t {
  executor_t executor = executor_t::DEVICE;
  int max_rounds      = 100;

  bool singleton_rows      = true;
  bool redundant_rows      = true;
  bool fixed_columns       = true;
  bool doubleton_equations = true;
  bool duplicate_columns   = true;
  // A row whose smallest activity is its upper side (or whose largest is its lower side) holds
  // only with every column at the bound that gives that activity: the columns are fixed there.
  bool forcing_rows = true;
  // Forcing rows are given up when the rounds they set off have not come to rest after this
  // many rounds: the caller runs the rules again without them. Such a cascade is a chain, one
  // link per few rounds, and the dual of each link is the dual of the one before times a
  // ratio of entries: after some tens of links the restored duals mean nothing.
  int forcing_cascade_rounds = 30;
  // The column rules of the LP presolve. Both rest on the objective, so they are off for a
  // caller that must keep every feasible point.
  bool dual_fixing   = true;
  bool slack_columns = true;
  // A column without a cost that neither a row nor a bound stops from moving in one direction
  // satisfies every row it is in by moving far enough: the rows leave. Needs the dual
  // postsolve's records, so it runs only with dual_postsolve.
  bool ray_columns = true;
  // Two pairs of columns that each stand for one difference (p - q, both paid for) and that an
  // equation sets equal become one pair.
  bool pair_merges = true;
  // An inequality row with two entries, c x + a y in [lo, hi], whose column x needs no bounds
  // of its own (it is free, or the row and the bounds of y imply its bounds): the row's value
  // s = c x + a y takes the place of x as a column with the bounds [lo, hi], and the row
  // leaves. Each entry of x in another row becomes an entry on s and one on y. Two such steps
  // turn t >= |f| into two columns that are not below zero. Runs with doubleton_equations.
  bool row_slack_substitution = true;
  // Such a step is taken when it adds at most this many nonzeros, net of the two that leave
  // with the row, and only for a column x with at most row_slack_max_column entries.
  int row_slack_fill       = 1;
  int row_slack_max_column = 8;
  // A column that costs more than its rows can pay stays at its lower bound; what a row can
  // pay is set by its cheapest covering column. Looked for when the other rules have come to
  // rest. The cost must exceed the payment by this margin, relative to their sizes.
  bool dominated_columns   = true;
  double domination_margin = 1e-9;
  // Of columns with the same entries, all but the cheapest are fixed at their lower bound when
  // the cheapest has room to take over: no upper bound, or one that a row implies. A reduction
  // by the objective, like dual fixing. Runs before duplicate columns are merged.
  bool dominated_duplicates = false;
  // A slack column with bounds and a cost in an equation: removing it moves its cost onto
  // every other column of the row. Off: only slack columns without a cost and free columns
  // leave.
  bool costed_slack_columns = true;
  // A column with a cost and one entry, in an inequality: taken as a slack of the equation at
  // the side it is pushed against also when the bound in its way is finite but implied by
  // the row and the bounds of the row's other columns.
  bool implied_free_columns = true;
  // A column with a cost and one entry, in an inequality, leaves at all: the row is then the
  // equation at the side the cost pushes the column against. This cuts off feasible points that
  // are not optimal, so it is off for a caller that must keep every feasible point.
  bool costed_inequality_slacks = true;

  // LP only, before the other rules: rows and columns that colour refinement cannot tell
  // apart are folded into one row and one column per class. Taken when rows plus columns
  // shrink by at least the given share.
  bool lp_fold              = true;
  double fold_min_reduction = 0.01;
  int fold_max_rounds       = 1000;
  // Two numbers of the model count as equal for the fold within this: absolute for numbers
  // below one, relative above. 0 compares exactly.
  double fold_tolerance = 1e-8;
  // LP only, after the fold: a row that is a multiple of another leaves, and the other row
  // keeps the tightest sides. Taken when at least the given share of the rows leaves.
  bool parallel_rows            = true;
  double parallel_tolerance     = 1e-9;
  double parallel_min_reduction = 0.01;

  // A row with a finite side stops each of its columns where the other columns, at the bounds
  // that leave it the most room, use that side up. Such a bound replaces a looser or missing
  // bound of the column. Looked for when the other rules have come to rest, at most
  // propagation_sweeps times: every sweep can build on the bounds of the sweep before, and the
  // dual postsolve passes a reduced cost back along that chain, one row per link.
  // Off: on the 49 public LPfeas models the bounds make the solve no faster on average, and a
  // valid bound of a second sweep kept both PDLP and barrier from converging on one of them.
  bool bound_propagation = false;
  int propagation_sweeps = 1;
  // A finite bound moves only by more than this, absolute and relative to the bound.
  double propagation_min_step = 1e-2;
  // A bound larger than this is not taken.
  double propagation_max_bound = 1e7;
  // The entry of the column must be at least this share of the largest entry of the row: the
  // dual postsolve divides by it.
  double propagation_min_pivot = 1e-3;
  // The bounds are given up when the rounds a sweep sets off have not come to rest after this
  // many rounds: the caller runs the rules again without the sweeps. Such a cascade is a
  // chain like that of forcing rows, and the restored duals grow along it in the same way.
  int propagation_cascade_rounds = 30;

  // MIP only. A row with one finite side can be missed by at most d, the distance of its
  // activity bound from that side. An integer column whose entry is larger than d decides alone
  // whether the row matters, so the entry becomes d and the side moves with it: the integer
  // points stay, the relaxation shrinks. Looked for when the other rules have come to rest, at
  // most coefficient_passes times. An entry moves only by more than coefficient_min_change of
  // its size.
  bool coefficient_tightening   = false;
  int coefficient_passes        = 4;
  double coefficient_min_change = 1e-3;

  // LP only, last: a column with a finite lower bound above zero is moved so that the bound is
  // zero, x = x' + l. The right-hand sides and the objective offset take the part of the lower
  // bounds. A first-order solver starts at the point of the box nearest to zero, which for such
  // a column is its lower bound: the move keeps that start and takes the constant part of the
  // model out of the way (L1_sixm250obs: 4,900 PDLP iterations instead of 11,600). A negative
  // lower bound stays: moving it would move the start from zero to the bound
  // (fhnw-binschedule1, one such column: 215,000 PDLP iterations instead of 178,000). Bounds
  // larger than shift_max_bound stay as well.
  bool shift_lower_bounds = true;
  double shift_max_bound  = 1e6;

  // Keeps what the postsolve needs to restore row duals and reduced costs. Off for MIP.
  bool dual_postsolve = false;

  // Off: the problem is left with its reduced rows, bounds and cost only, without the column
  // view and its derived tables. For a caller that builds another problem from them.
  bool finish_problem = true;

  // A row is infeasible when an activity bound misses a side by more than this (relative).
  double feasibility_tolerance = 1e-6;
  // A side counts as implied by the bounds when the activity bound reaches it within this.
  double implied_tolerance = 1e-9;
  // A column is fixed when its bounds are closer than this (relative to the lower bound).
  double fix_tolerance = 1e-9;
  // A continuous column whose bounds are closer than this (absolute) is fixed as well, at its
  // lower bound.
  double near_fix_tolerance        = 1e-6;
  double integrality_tolerance     = 1e-5;
  double min_singleton_coefficient = 1e-7;

  // A substitution x = (b - a y) / c is taken only when |a / c| is at most this.
  double max_substitution_factor = 1e3;
  // Two entries that meet in one position are dropped when their sum is below this, relative
  // to the larger of them.
  double cancel_tolerance = 1e-10;
  // Two columns are duplicates when every pair of entries, and the cost, agree to this.
  double duplicate_tolerance = 1e-9;
  // Substitutions wait for a rebuild. It runs when the nonzeros they claim plus the nonzeros
  // of removed rows reach this share of the matrix, when a round changes nothing else, and at
  // the end.
  double rebuild_threshold = 0.05;
  // A rebuild that took less than this share of the nonzeros out of the matrix was the last
  // one: no further substitutions or merges are looked for.
  double min_rebuild_gain = 1e-3;
  // A slack column stays when its removal would put one of its bounds into a finite side of
  // its row and that bound, times the entry, is more than this many times the side (the side
  // counted as at least 1). Such a side would take over the scale of the right-hand sides.
  double slack_side_limit = 1e4;
  // A slack column with a cost stays when the side of its row, over its entry, is more than
  // this. Its value is of that size, and its removal puts its cost times that into the
  // objective as a constant, with costs on the other columns of the row that cancel it: the
  // objective becomes a small difference of large numbers and the solvers lose it.
  double slack_cost_side_limit = 1e4;
};

struct stats_t {
  int rounds             = 0;
  int64_t rows_redundant = 0;
  int64_t rows_singleton = 0;
  int64_t cols_fixed     = 0;
  int64_t bound_changes  = 0;
  int64_t substitutions  = 0;
  // Doubleton findings summed over the rounds. A finding that loses a conflict or waits behind
  // a claim is found again later, so this counts it once per round.
  int64_t substitution_findings     = 0;
  int rebuilds                      = 0;
  int64_t merges                    = 0;
  int64_t pair_merges               = 0;
  int64_t row_slacks                = 0;
  int64_t cols_dual_fixed           = 0;
  int64_t cols_dominated            = 0;
  int64_t cols_dominated_duplicates = 0;
  int64_t slack_columns             = 0;
  int64_t rows_forcing              = 0;
  int64_t rows_ray                  = 0;
  int64_t bounds_tightened          = 0;
  int propagation_sweeps            = 0;
  int64_t coefficients_tightened    = 0;
  int64_t rows_tightened            = 0;
  // The rounds were stopped because forcing rows set off a cascade that did not end.
  bool forcing_cascade = false;
  // The same for the bounds taken from rows.
  bool propagation_cascade = false;
  // The most rounds the rules needed to come to rest after a sweep.
  int rounds_after_sweep = 0;
  int unbounded_col      = -1;
  int infeasible_row     = -1;
  int infeasible_col     = -1;

  // Seconds, with the stream synchronised at the end of each phase.
  double t_load    = 0;
  double t_detect  = 0;
  double t_commit  = 0;
  double t_store   = 0;
  double t_total   = 0;
  double t_accept  = 0;
  double t_rebuild = 0;

  // The parts of t_store: renumbering and dropping dead entries, the column view, the log's
  // move to the host, and the problem's own refresh of its derived tables.
  double t_store_compact   = 0;
  double t_store_transpose = 0;
  double t_store_log       = 0;
  double t_store_refresh   = 0;
};

// What the second leaving column of a substitution record says when there is none.
enum sub_record_kind_t : int { SUB_EQUATION = -1, SUB_ROW_SLACK = -2 };

enum row_record_kind_t : uint8_t {
  REC_ROW_REDUNDANT   = 1,
  REC_ROW_SINGLETON   = 2,
  REC_ROW_FORCING_MIN = 6,
  REC_ROW_FORCING_MAX = 7,
  REC_ROW_RAY_UP      = 8,
  REC_ROW_RAY_DOWN    = 9
};

// The postsolve log. A layer is the group of records written by one commit. Layers are undone
// in reverse order; inside a layer no record needs the result of another.
template <typename i_t, typename f_t>
struct postsolve_t {
  struct layer_t {
    i_t row_begin;
    i_t row_end;
    i_t col_begin;
    i_t col_end;
    i_t sub_begin;
    i_t sub_end;
    i_t mrg_begin;
    i_t mrg_end;
    i_t slk_begin;
    i_t slk_end;
    i_t bnd_begin;
    i_t bnd_end;
  };

  i_t n_rows_orig{0};
  i_t n_cols_orig{0};
  // The original columns and the columns added during the presolve.
  i_t n_cols_total{0};
  std::vector<i_t> row_new_to_old;
  std::vector<i_t> col_new_to_old;

  // Removed rows. For a singleton row: its column, coefficient and the sides it had after the
  // removed columns were taken off.
  std::vector<i_t> row;
  std::vector<uint8_t> row_kind;
  std::vector<i_t> row_col;
  std::vector<f_t> row_coef;
  std::vector<f_t> row_lo;
  std::vector<f_t> row_hi;

  // Removed columns with the value they take.
  std::vector<i_t> col;
  std::vector<f_t> col_value;

  // Substituted columns: c x + a y = b gives x from y.
  std::vector<i_t> sub_row;
  std::vector<i_t> sub_x;
  std::vector<i_t> sub_y;
  std::vector<f_t> sub_c;
  std::vector<f_t> sub_a;
  std::vector<f_t> sub_b;
  // For an equation that set two pairs of columns equal: the second column that left, the
  // column it equals and its cost; SUB_EQUATION for a doubleton equation. SUB_ROW_SLACK marks
  // an inequality row c x + a y whose value took the place of x: the column at sub_x holds
  // that value in the reduced problem, and x = (value - a y) / c.
  std::vector<i_t> sub_x2;
  std::vector<i_t> sub_y2;
  std::vector<f_t> sub_cost2;

  // Merged duplicate columns: z = x_j + lambda x_k, with the bounds x_j and x_k had.
  std::vector<i_t> mrg_j;
  std::vector<i_t> mrg_k;
  std::vector<i_t> mrg_z;
  std::vector<f_t> mrg_lambda;
  std::vector<f_t> mrg_lj;
  std::vector<f_t> mrg_uj;
  std::vector<f_t> mrg_lk;
  std::vector<f_t> mrg_uk;

  // Removed slack columns: a x_j in row r, the cost of x_j, the sides the row had (after the
  // removed columns were taken off) and the bounds of x_j. The other entries of the row are a
  // range of the arena, as column indices.
  std::vector<i_t> slk_row;
  std::vector<i_t> slk_col;
  std::vector<f_t> slk_a;
  std::vector<f_t> slk_cost;
  std::vector<f_t> slk_lo;
  std::vector<f_t> slk_hi;
  std::vector<f_t> slk_lb;
  std::vector<f_t> slk_ub;
  std::vector<i_t> slk_begin;
  std::vector<i_t> slk_end;

  // The value of a removed slack column from the other columns of its row. In an equation it
  // is what the equation leaves. Otherwise it is the point of its bounds and of what the row
  // allows that is nearest to the bound the row's dual points at.
  f_t slack_value(i_t i, const std::vector<f_t>& x, f_t row_dual) const
  {
    f_t rest = 0;
    for (i_t p = slk_begin[i]; p < slk_end[i]; ++p) {
      rest += arena_val[p] * x[arena_row[p]];
    }
    const f_t a = slk_a[i];
    if (slk_lo[i] == slk_hi[i]) { return (slk_lo[i] - rest) / a; }
    const f_t e0   = (slk_lo[i] - rest) / a;
    const f_t e1   = (slk_hi[i] - rest) / a;
    const f_t low  = std::max(std::min(e0, e1), slk_lb[i]);
    const f_t high = std::min(std::max(e0, e1), slk_ub[i]);
    f_t value = std::isfinite(slk_lb[i]) ? slk_lb[i] : (std::isfinite(slk_ub[i]) ? slk_ub[i] : 0);
    if (row_dual > 0) { value = a > 0 ? slk_ub[i] : slk_lb[i]; }
    if (row_dual < 0) { value = a > 0 ? slk_lb[i] : slk_ub[i]; }
    return std::min(std::max(value, low), high);
  }

  std::vector<layer_t> layers;

  // For the dual postsolve, when it was asked for: the cost of each removed or substituted
  // column at that moment and its entries (a range of the arena), and for a substitution the
  // bounds of x and of y before the rebuild moved the bounds of x onto y.
  bool has_dual{false};
  std::vector<f_t> col_cost;
  std::vector<i_t> col_begin;
  std::vector<i_t> col_end;
  std::vector<f_t> sub_cost;
  std::vector<f_t> sub_from_l;
  std::vector<f_t> sub_from_u;
  std::vector<f_t> sub_target_l;
  std::vector<f_t> sub_target_u;
  std::vector<i_t> sub_begin;
  std::vector<i_t> sub_end;
  // For a singleton row: the bounds it gave to its column and the column's bounds after the
  // commit. sub_from_l/u: the bounds a substituted x gave to y; sub_target_l/u: the bounds of
  // y after the rebuild.
  std::vector<f_t> row_from_l;
  std::vector<f_t> row_from_u;
  std::vector<f_t> row_bound_l;
  std::vector<f_t> row_bound_u;
  // For a forcing row and for a row that left because of a ray column: its entries in the
  // columns alive then, a range of the arena (column indices).
  std::vector<i_t> row_arena_begin;
  std::vector<i_t> row_arena_end;
  std::vector<i_t> arena_row;
  std::vector<f_t> arena_val;

  // Bounds that a row gave to a column: the column, its entry in the row, whether the bound
  // is an upper one, and the row as an index into the source rows. A source row is kept once
  // per commit with its entries in the columns alive then, a range of the arena.
  std::vector<i_t> bnd_col;
  std::vector<i_t> bnd_src;
  std::vector<f_t> bnd_coef;
  std::vector<uint8_t> bnd_upper;
  std::vector<i_t> src_row;
  std::vector<i_t> src_begin;
  std::vector<i_t> src_end;

  // The names of the original problem. The reduced problem has none.
  std::vector<std::string> var_names;
  std::vector<std::string> row_names;

  std::vector<f_t> restore_primal(const std::vector<f_t>& reduced) const
  {
    std::vector<f_t> full(n_cols_total, 0);
    for (size_t i = 0; i < col_new_to_old.size(); ++i) {
      full[col_new_to_old[i]] = reduced[i];
    }
    for (auto layer = layers.rbegin(); layer != layers.rend(); ++layer) {
      for (i_t i = layer->col_begin; i < layer->col_end; ++i) {
        full[col[i]] = col_value[i];
      }
      if (!row_arena_begin.empty()) {
        for (i_t i = layer->row_begin; i < layer->row_end; ++i) {
          move_ray_column(i, full);
        }
      }
      for (i_t i = layer->slk_begin; i < layer->slk_end; ++i) {
        full[slk_col[i]] = slack_value(i, full, 0);
      }
      for (i_t i = layer->sub_begin; i < layer->sub_end; ++i) {
        if (sub_x2[i] == SUB_ROW_SLACK) {
          full[sub_x[i]] = (full[sub_x[i]] - sub_a[i] * full[sub_y[i]]) / sub_c[i];
          continue;
        }
        full[sub_x[i]] = (sub_b[i] - sub_a[i] * full[sub_y[i]]) / sub_c[i];
        if (sub_x2[i] >= 0) { full[sub_x2[i]] = full[sub_y2[i]]; }
      }
      // A merged column is split again. x_k starts at the bound that leaves x_j the most
      // room, x_j is cut to its bounds, and x_k takes the rest.
      for (i_t i = layer->mrg_begin; i < layer->mrg_end; ++i) {
        const f_t lambda = mrg_lambda[i];
        const f_t z      = full[mrg_z[i]];
        f_t start        = lambda > 0 ? mrg_lk[i] : mrg_uk[i];
        if (!std::isfinite(start)) { start = lambda > 0 ? mrg_uk[i] : mrg_lk[i]; }
        if (!std::isfinite(start)) { start = 0; }
        f_t x_j = z - lambda * start;
        if (x_j < mrg_lj[i]) { x_j = mrg_lj[i]; }
        if (x_j > mrg_uj[i]) { x_j = mrg_uj[i]; }
        full[mrg_j[i]] = x_j;
        full[mrg_k[i]] = (z - x_j) / lambda;
      }
    }
    full.resize(n_cols_orig);
    return full;
  }

  // A row that left because of a ray column: the column moves as far as the row asks.
  void move_ray_column(i_t i, std::vector<f_t>& x) const
  {
    if (row_kind[i] != REC_ROW_RAY_UP && row_kind[i] != REC_ROW_RAY_DOWN) { return; }
    const bool up  = row_kind[i] == REC_ROW_RAY_UP;
    const i_t j    = row_col[i];
    const f_t a    = row_coef[i];
    const f_t side = up == (a > 0) ? row_lo[i] : row_hi[i];
    if (!std::isfinite(side)) { return; }
    f_t rest = 0;
    for (i_t p = row_arena_begin[i]; p < row_arena_end[i]; ++p) {
      if (arena_row[p] != j) { rest += arena_val[p] * x[arena_row[p]]; }
    }
    const f_t need = (side - rest) / a;
    if (up ? need > x[j] : need < x[j]) { x[j] = need; }
  }

  struct restored_t {
    std::vector<f_t> x;
    std::vector<f_t> y;
    std::vector<f_t> d;
    // Forcing rows whose dual would have left the scale of the reduced solution's duals and
    // was left at zero.
    i_t forcing_rows_left{0};
  };

  // A forcing row's dual is taken only up to this many times the largest dual or reduced cost
  // of the reduced solution. Forcing rows that fix each other's columns form chains, and each
  // link multiplies the dual by a ratio of two matrix entries: without the limit a chain of a
  // few links turns the rounding of a first-order solution into numbers that cancel no more.
  // A row past the limit keeps a zero dual and its columns keep the reduced cost they have.
  // The LP path then undoes the solution again without any forcing dual: a chain that has
  // passed the limit once has already put large numbers into the rows before it.
  f_t forcing_dual_limit{(f_t)1e6};

  // Restores the primal solution, the row duals y and the reduced costs d of the original
  // problem from those of the reduced one. The problem is a minimisation and d = c - A^T y: a
  // row dual is positive when the lower side of its row holds, negative when the upper side
  // does; a reduced cost is positive at a lower bound and negative at an upper bound.
  // Each record is undone in the problem as it was when the record was written:
  //  - a removed column gets d from its cost and its saved entries;
  //  - a singleton row takes the reduced cost of its column when the bound that the reduced
  //    cost points at is the bound this row set in its commit: that bound is the row;
  //  - two pairs of columns that an equation set equal share the reduced costs of the merged
  //    pair, and the equation gets the dual that fits;
  //  - a substituted column x gets d = 0 and its equation the dual that makes it so, unless
  //    the reduced cost of its target y points at a bound that x gave to y: then the
  //    equation's dual clears d of y and x keeps a reduced cost;
  //  - the two columns of a merge share the reduced cost of the merged column;
  //  - a forcing row takes the smallest dual of the sign of its active side that leaves no
  //    column of the row with a reduced cost pointing away from the bound the row put it at;
  //  - a row that left because of a ray column keeps a zero dual and moves that column;
  //  - a bound that a row gave to a column is that row: a reduced cost that points at the
  //    bound moves onto the row's dual, and the other columns of the row take their part of
  //    it, each towards the bound that the row counted it at.
  // "The bound this record set" is an exact comparison of stored numbers, not a test of
  // where the solution sits: a solver's point that is not exactly at a bound keeps the same
  // complementarity miss before and after.
  restored_t restore(const std::vector<f_t>& reduced_x,
                     const std::vector<f_t>& reduced_y,
                     const std::vector<f_t>& reduced_d) const
  {
    return restore(reduced_x, reduced_y, reduced_d, forcing_dual_limit);
  }

  // The same with the limit on a forcing row's dual given by the caller; 0 leaves every
  // forcing row without a dual.
  restored_t restore(const std::vector<f_t>& reduced_x,
                     const std::vector<f_t>& reduced_y,
                     const std::vector<f_t>& reduced_d,
                     f_t forcing_limit_factor) const
  {
    restored_t out;
    std::vector<f_t>& x = out.x;
    std::vector<f_t>& y = out.y;
    std::vector<f_t>& d = out.d;
    x.assign(n_cols_total, 0);
    d.assign(n_cols_total, 0);
    y.assign(n_rows_orig, 0);
    for (size_t i = 0; i < col_new_to_old.size(); ++i) {
      x[col_new_to_old[i]] = reduced_x[i];
      d[col_new_to_old[i]] = reduced_d[i];
    }
    for (size_t i = 0; i < row_new_to_old.size(); ++i) {
      y[row_new_to_old[i]] = reduced_y[i];
    }
    f_t dual_scale = 1;
    for (const f_t value : reduced_y) {
      dual_scale = std::max(dual_scale, std::abs(value));
    }
    for (const f_t value : reduced_d) {
      dual_scale = std::max(dual_scale, std::abs(value));
    }
    const f_t forcing_limit = forcing_limit_factor * dual_scale;
    for (auto layer = layers.rbegin(); layer != layers.rend(); ++layer) {
      for (i_t i = layer->bnd_end; i > layer->bnd_begin; --i) {
        const i_t q   = i - 1;
        const i_t j   = bnd_col[q];
        const f_t d_j = d[j];
        if (bnd_upper[q] ? d_j >= 0 : d_j <= 0) { continue; }
        const i_t src  = bnd_src[q];
        const f_t step = d_j / bnd_coef[q];
        y[src_row[src]] += step;
        for (i_t p = src_begin[src]; p < src_end[src]; ++p) {
          d[arena_row[p]] -= arena_val[p] * step;
        }
        d[j] = 0;
      }
      // A slack column: its value from its row, its cost back onto the row's dual, and the
      // reduced cost that the row's dual leaves it.
      for (i_t i = layer->slk_begin; i < layer->slk_end; ++i) {
        const i_t r   = slk_row[i];
        x[slk_col[i]] = slack_value(i, x, y[r]);
        y[r] += slk_cost[i] / slk_a[i];
        d[slk_col[i]] = slk_cost[i] - slk_a[i] * y[r];
      }
      for (i_t i = layer->mrg_begin; i < layer->mrg_end; ++i) {
        const f_t lambda = mrg_lambda[i];
        const f_t z      = x[mrg_z[i]];
        f_t start        = lambda > 0 ? mrg_lk[i] : mrg_uk[i];
        if (!std::isfinite(start)) { start = lambda > 0 ? mrg_uk[i] : mrg_lk[i]; }
        if (!std::isfinite(start)) { start = 0; }
        f_t x_j = z - lambda * start;
        if (x_j < mrg_lj[i]) { x_j = mrg_lj[i]; }
        if (x_j > mrg_uj[i]) { x_j = mrg_uj[i]; }
        x[mrg_j[i]] = x_j;
        x[mrg_k[i]] = (z - x_j) / lambda;
        d[mrg_j[i]] = d[mrg_z[i]];
        d[mrg_k[i]] = lambda * d[mrg_z[i]];
      }
      for (i_t i = layer->sub_begin; i < layer->sub_end; ++i) {
        const i_t cx = sub_x[i];
        const i_t cy = sub_y[i];
        const f_t c  = sub_c[i];
        const f_t a  = sub_a[i];
        const f_t b  = sub_b[i];
        if (sub_x2[i] == SUB_ROW_SLACK) {
          // The column held the row's value: its reduced cost is the row's dual, and x itself
          // is held by the row alone, so its reduced cost is zero. The other column keeps its
          // reduced cost.
          x[cx]         = (x[cx] - a * x[cy]) / c;
          y[sub_row[i]] = d[cx];
          d[cx]         = 0;
          continue;
        }
        x[cx] = (b - a * x[cy]) / c;
        // The reduced cost x would have with a zero dual on its equation.
        f_t d_x = sub_cost[i];
        for (i_t p = sub_begin[i]; p < sub_end[i]; ++p) {
          d_x -= arena_val[p] * y[arena_row[p]];
        }
        if (sub_x2[i] >= 0) {
          // Two pairs set equal. The reduced cost of each merged column is the sum of those
          // of the two columns it stands for, and the two columns of the pair that left have
          // reduced costs that add up to their costs, whatever the equation's dual is. The
          // pair takes as much of the first merged column's reduced cost as it can hold.
          const i_t x2   = sub_x2[i];
          const i_t y2   = sub_y2[i];
          const f_t both = sub_cost[i] + sub_cost2[i];
          f_t first      = d[cy] > 0 ? d[cy] : 0;
          if (first > both) { first = both; }
          const f_t second = both - first;
          x[x2]            = x[y2];
          y[sub_row[i]]    = (d_x - first) / c;
          d[cx]            = first;
          d[x2]            = second;
          d[cy] -= first;
          d[y2] -= second;
          continue;
        }
        const f_t d_y_after  = d[cy];
        const f_t d_y_before = d_y_after + (a / c) * d_x;
        const bool on_x      = (d_y_after > 0 && sub_from_l[i] == sub_target_l[i]) ||
                          (d_y_after < 0 && sub_from_u[i] == sub_target_u[i]);
        const f_t dual = on_x ? d_y_before / a : d_x / c;
        y[sub_row[i]]  = dual;
        d[cx]          = d_x - c * dual;
        d[cy]          = d_y_before - a * dual;
      }
      for (i_t i = layer->col_begin; i < layer->col_end; ++i) {
        f_t d_j = col_cost[i];
        for (i_t p = col_begin[i]; p < col_end[i]; ++p) {
          d_j -= arena_val[p] * y[arena_row[p]];
        }
        x[col[i]] = col_value[i];
        d[col[i]] = d_j;
      }
      for (i_t i = layer->row_begin; i < layer->row_end; ++i) {
        if (row_kind[i] == REC_ROW_RAY_UP || row_kind[i] == REC_ROW_RAY_DOWN) {
          // The row is not needed to hold the column, so its dual stays zero.
          move_ray_column(i, x);
          continue;
        }
        if (row_kind[i] == REC_ROW_FORCING_MIN || row_kind[i] == REC_ROW_FORCING_MAX) {
          // At the smallest activity the upper side holds and the dual is negative: a column
          // with a positive entry sits at its lower bound and needs d >= 0, one with a negative
          // entry sits at its upper bound and needs d <= 0. The largest activity mirrors it.
          const bool at_min = row_kind[i] == REC_ROW_FORCING_MIN;
          f_t step          = 0;
          for (i_t p = row_arena_begin[i]; p < row_arena_end[i]; ++p) {
            const f_t ratio = d[arena_row[p]] / arena_val[p];
            const f_t need  = at_min ? -ratio : ratio;
            if (need > step) { step = need; }
          }
          if (step > forcing_limit) {
            ++out.forcing_rows_left;
          } else if (step > 0) {
            const f_t dual = at_min ? -step : step;
            y[row[i]]      = dual;
            for (i_t p = row_arena_begin[i]; p < row_arena_end[i]; ++p) {
              d[arena_row[p]] -= arena_val[p] * dual;
            }
          }
          continue;
        }
        if (row_kind[i] != REC_ROW_SINGLETON) { continue; }
        const i_t j = row_col[i];
        const f_t a = row_coef[i];
        if ((d[j] > 0 && row_from_l[i] == row_bound_l[i]) ||
            (d[j] < 0 && row_from_u[i] == row_bound_u[i])) {
          y[row[i]] = d[j] / a;
          d[j]      = 0;
        }
      }
    }
    x.resize(n_cols_orig);
    d.resize(n_cols_orig);
    return out;
  }

  // Maps a point of the original problem into the reduced one.
  std::vector<f_t> crush_primal(const std::vector<f_t>& full) const
  {
    std::vector<f_t> extended(full);
    extended.resize(n_cols_total, 0);
    for (const auto& layer : layers) {
      for (i_t i = layer.mrg_begin; i < layer.mrg_end; ++i) {
        extended[mrg_z[i]] = extended[mrg_j[i]] + mrg_lambda[i] * extended[mrg_k[i]];
      }
      // A column that took the place of an inequality row holds the row's value.
      for (i_t i = layer.sub_begin; i < layer.sub_end; ++i) {
        if (sub_x2[i] != SUB_ROW_SLACK) { continue; }
        extended[sub_x[i]] = sub_c[i] * extended[sub_x[i]] + sub_a[i] * extended[sub_y[i]];
      }
    }
    std::vector<f_t> reduced(col_new_to_old.size());
    for (size_t i = 0; i < col_new_to_old.size(); ++i) {
      reduced[i] = extended[col_new_to_old[i]];
    }
    return reduced;
  }
};

template <typename i_t, typename f_t>
struct result_t {
  status_t status{status_t::OK};
  stats_t stats;
  postsolve_t<i_t, f_t> postsolve;
};

// Reduces the problem in place. The problem stays on the device with the device executor; the
// host executor copies its arrays to the host, runs the same rounds there and copies the result
// back.
template <typename i_t, typename f_t>
result_t<i_t, f_t> run(mip::problem_t<i_t, f_t>& problem, const options_t& options = {});

}  // namespace presolve_core
}  // namespace cuopt::mathematical_optimization
