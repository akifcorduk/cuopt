/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/executor.cuh>
#include <presolve/core/presolve_core.hpp>

#include <mip_heuristics/problem/problem.cuh>
#include <utilities/macros.cuh>

namespace cuopt::mathematical_optimization::presolve_core {

enum row_tag_t : uint8_t {
  ROW_NONE        = 0,
  ROW_REDUNDANT   = REC_ROW_REDUNDANT,
  ROW_SINGLETON   = REC_ROW_SINGLETON,
  ROW_INFEASIBLE  = 3,
  ROW_DOUBLETON   = 4,
  ROW_SLACK       = 5,
  ROW_FORCING_MIN = REC_ROW_FORCING_MIN,
  ROW_FORCING_MAX = REC_ROW_FORCING_MAX,
  ROW_RAY_UP      = REC_ROW_RAY_UP,
  ROW_RAY_DOWN    = REC_ROW_RAY_DOWN,
  ROW_SOURCE      = 10
};
enum col_tag_t : uint8_t {
  COL_NONE       = 0,
  COL_TOUCHED    = 1,
  COL_FIXED      = 2,
  COL_INFEASIBLE = 3,
  COL_MOVED      = 4,
  COL_SLACK      = 5,
  COL_RAY_UP     = 6,
  COL_RAY_DOWN   = 7
};
// A pending substitution claims its columns until the rebuild: the column that leaves, and the
// column it is written in. A column can be the target of several substitutions.
// A pending merge claims its two columns: the entries of the first move to the new column, the
// entries of the second are dropped.
// CLAIM_SLACK: the column stays, but from the rebuild on it holds the value of an inequality
// row; its old entries are written on itself and on the target.
enum col_claim_t : uint8_t {
  CLAIM_NONE       = 0,
  CLAIM_LEAVES     = 1,
  CLAIM_TARGET     = 2,
  CLAIM_MERGE_KEEP = 3,
  CLAIM_MERGE_DROP = 4,
  CLAIM_SLACK      = 5
};

// What a functor sees. Rows and columns keep their index for the whole call; a removed one stays
// in the arrays with its alive flag off.
template <typename i_t, typename f_t>
struct view_t {
  i_t n_rows;
  i_t n_cols;

  const i_t* row_start;
  const i_t* col_idx;
  const f_t* val;
  const i_t* col_start;
  const i_t* row_idx;
  const f_t* cval;

  f_t* lb;
  f_t* ub;
  const f_t* row_lo;
  const f_t* row_hi;
  const f_t* cost;
  const uint8_t* is_int;

  uint8_t* row_alive;
  uint8_t* col_alive;
  f_t* col_value;

  // Derived per row: the part of removed columns, and the activity bounds over the live ones as
  // a finite sum plus the number of infinite terms.
  f_t* row_fixed;
  f_t* act_min;
  f_t* act_max;
  i_t* min_inf;
  i_t* max_inf;
  i_t* row_live;

  i_t* sing_col;
  f_t* sing_coef;

  uint8_t* row_changed;
  uint8_t* col_changed;
  uint8_t* row_tag;
  uint8_t* col_tag;

  i_t* rec_row;
  uint8_t* rec_row_kind;
  i_t* rec_row_col;
  f_t* rec_row_coef;
  f_t* rec_row_lo;
  f_t* rec_row_hi;
  i_t* rec_col;
  f_t* rec_col_value;
};

template <typename X, typename i_t, typename f_t>
struct state_t {
  template <typename T>
  using vec  = typename X::template vec<T>;
  using f_t2 = typename type_2<f_t>::type;

  explicit state_t(const X& x)
    : exec(x),
      row_start(x.template make<i_t>(0)),
      col_idx(x.template make<i_t>(0)),
      val(x.template make<f_t>(0)),
      col_start(x.template make<i_t>(0)),
      row_idx(x.template make<i_t>(0)),
      cval(x.template make<f_t>(0)),
      lb(x.template make<f_t>(0)),
      ub(x.template make<f_t>(0)),
      row_lo(x.template make<f_t>(0)),
      row_hi(x.template make<f_t>(0)),
      cost(x.template make<f_t>(0)),
      types(x.template make<var_t>(0)),
      is_int(x.template make<uint8_t>(0)),
      row_alive(x.template make<uint8_t>(0)),
      col_alive(x.template make<uint8_t>(0)),
      col_value(x.template make<f_t>(0)),
      row_fixed(x.template make<f_t>(0)),
      act_min(x.template make<f_t>(0)),
      act_max(x.template make<f_t>(0)),
      min_inf(x.template make<i_t>(0)),
      max_inf(x.template make<i_t>(0)),
      row_live(x.template make<i_t>(0)),
      sing_col(x.template make<i_t>(0)),
      sing_coef(x.template make<f_t>(0)),
      row_changed(x.template make<uint8_t>(0)),
      col_changed(x.template make<uint8_t>(0)),
      row_tag(x.template make<uint8_t>(0)),
      col_tag(x.template make<uint8_t>(0)),
      rec_row(x.template make<i_t>(0)),
      rec_row_kind(x.template make<uint8_t>(0)),
      rec_row_col(x.template make<i_t>(0)),
      rec_row_coef(x.template make<f_t>(0)),
      rec_row_lo(x.template make<f_t>(0)),
      rec_row_hi(x.template make<f_t>(0)),
      rec_col(x.template make<i_t>(0)),
      rec_col_value(x.template make<f_t>(0)),
      row_claim(x.template make<uint8_t>(0)),
      row_prio(x.template make<uint64_t>(0)),
      cand_x(x.template make<i_t>(0)),
      cand_y(x.template make<i_t>(0)),
      cand_c(x.template make<f_t>(0)),
      cand_a(x.template make<f_t>(0)),
      cand_b(x.template make<f_t>(0)),
      cand_hi(x.template make<f_t>(0)),
      cand_x2(x.template make<i_t>(0)),
      cand_y2(x.template make<i_t>(0)),
      col_claim(x.template make<uint8_t>(0)),
      minp_any(x.template make<uint64_t>(0)),
      minp_leaves(x.template make<uint64_t>(0)),
      sub_y(x.template make<i_t>(0)),
      sub_mul(x.template make<f_t>(0)),
      sub_const(x.template make<f_t>(0)),
      rec_sub_row(x.template make<i_t>(0)),
      rec_sub_x(x.template make<i_t>(0)),
      rec_sub_y(x.template make<i_t>(0)),
      rec_sub_c(x.template make<f_t>(0)),
      rec_sub_a(x.template make<f_t>(0)),
      rec_sub_b(x.template make<f_t>(0)),
      rec_sub_x2(x.template make<i_t>(0)),
      rec_sub_y2(x.template make<i_t>(0)),
      rec_sub_cost2(x.template make<f_t>(0)),
      merge_partner(x.template make<i_t>(0)),
      merge_lambda(x.template make<f_t>(0)),
      rec_mrg_j(x.template make<i_t>(0)),
      rec_mrg_k(x.template make<i_t>(0)),
      rec_mrg_z(x.template make<i_t>(0)),
      rec_mrg_lambda(x.template make<f_t>(0)),
      rec_mrg_lj(x.template make<f_t>(0)),
      rec_mrg_uj(x.template make<f_t>(0)),
      rec_mrg_lk(x.template make<f_t>(0)),
      rec_mrg_uk(x.template make<f_t>(0)),
      arena_row(x.template make<i_t>(0)),
      arena_val(x.template make<f_t>(0)),
      rec_col_cost(x.template make<f_t>(0)),
      rec_col_begin(x.template make<i_t>(0)),
      rec_col_end(x.template make<i_t>(0)),
      rec_sub_cost(x.template make<f_t>(0)),
      rec_sub_from_l(x.template make<f_t>(0)),
      rec_sub_from_u(x.template make<f_t>(0)),
      rec_sub_target_l(x.template make<f_t>(0)),
      rec_sub_target_u(x.template make<f_t>(0)),
      rec_sub_begin(x.template make<i_t>(0)),
      rec_sub_end(x.template make<i_t>(0)),
      rec_row_from_l(x.template make<f_t>(0)),
      rec_row_from_u(x.template make<f_t>(0)),
      rec_row_bound_l(x.template make<f_t>(0)),
      rec_row_bound_u(x.template make<f_t>(0)),
      rec_row_begin(x.template make<i_t>(0)),
      rec_row_end(x.template make<i_t>(0)),
      col_dirty(x.template make<uint8_t>(0)),
      col_row(x.template make<i_t>(0)),
      col_coef(x.template make<f_t>(0)),
      slack_col(x.template make<i_t>(0)),
      slack_a(x.template make<f_t>(0)),
      slack_ratio(x.template make<f_t>(0)),
      slack_lo(x.template make<f_t>(0)),
      slack_hi(x.template make<f_t>(0)),
      slack_offset(x.template make<f_t>(0)),
      rec_slk_row(x.template make<i_t>(0)),
      rec_slk_col(x.template make<i_t>(0)),
      rec_slk_a(x.template make<f_t>(0)),
      rec_slk_cost(x.template make<f_t>(0)),
      rec_slk_lo(x.template make<f_t>(0)),
      rec_slk_hi(x.template make<f_t>(0)),
      rec_slk_lb(x.template make<f_t>(0)),
      rec_slk_ub(x.template make<f_t>(0)),
      rec_slk_begin(x.template make<i_t>(0)),
      rec_slk_end(x.template make<i_t>(0)),
      row_amax(x.template make<f_t>(0)),
      row_mag(x.template make<f_t>(0)),
      row_pieces(x),
      row_src(x.template make<i_t>(0)),
      prop_lb(x.template make<f_t>(0)),
      prop_ub(x.template make<f_t>(0)),
      prop_lb_coef(x.template make<f_t>(0)),
      prop_ub_coef(x.template make<f_t>(0)),
      prop_lb_row(x.template make<i_t>(0)),
      prop_ub_row(x.template make<i_t>(0)),
      rec_bnd_col(x.template make<i_t>(0)),
      rec_bnd_src(x.template make<i_t>(0)),
      rec_bnd_coef(x.template make<f_t>(0)),
      rec_bnd_upper(x.template make<uint8_t>(0)),
      rec_src_row(x.template make<i_t>(0)),
      rec_src_begin(x.template make<i_t>(0)),
      rec_src_end(x.template make<i_t>(0))
  {
  }

  view_t<i_t, f_t> view()
  {
    view_t<i_t, f_t> v;
    v.n_rows        = n_rows;
    v.n_cols        = n_cols;
    v.row_start     = row_start.data();
    v.col_idx       = col_idx.data();
    v.val           = val.data();
    v.col_start     = col_start.data();
    v.row_idx       = row_idx.data();
    v.cval          = cval.data();
    v.lb            = lb.data();
    v.ub            = ub.data();
    v.row_lo        = row_lo.data();
    v.row_hi        = row_hi.data();
    v.cost          = cost.data();
    v.is_int        = is_int.data();
    v.row_alive     = row_alive.data();
    v.col_alive     = col_alive.data();
    v.col_value     = col_value.data();
    v.row_fixed     = row_fixed.data();
    v.act_min       = act_min.data();
    v.act_max       = act_max.data();
    v.min_inf       = min_inf.data();
    v.max_inf       = max_inf.data();
    v.row_live      = row_live.data();
    v.sing_col      = sing_col.data();
    v.sing_coef     = sing_coef.data();
    v.row_changed   = row_changed.data();
    v.col_changed   = col_changed.data();
    v.row_tag       = row_tag.data();
    v.col_tag       = col_tag.data();
    v.rec_row       = rec_row.data();
    v.rec_row_kind  = rec_row_kind.data();
    v.rec_row_col   = rec_row_col.data();
    v.rec_row_coef  = rec_row_coef.data();
    v.rec_row_lo    = rec_row_lo.data();
    v.rec_row_hi    = rec_row_hi.data();
    v.rec_col       = rec_col.data();
    v.rec_col_value = rec_col_value.data();
    return v;
  }

  X exec;
  i_t n_rows{0};
  i_t n_cols{0};
  i_t nnz{0};
  bool has_types{false};
  // What rebuilds have moved from the columns into the objective offset.
  f_t obj_offset{0};

  // The problem: rows, columns, bounds, sides, cost, types.
  vec<i_t> row_start;
  vec<i_t> col_idx;
  vec<f_t> val;
  vec<i_t> col_start;
  vec<i_t> row_idx;
  vec<f_t> cval;
  vec<f_t> lb;
  vec<f_t> ub;
  vec<f_t> row_lo;
  vec<f_t> row_hi;
  vec<f_t> cost;
  vec<var_t> types;
  vec<uint8_t> is_int;

  vec<uint8_t> row_alive;
  vec<uint8_t> col_alive;
  vec<f_t> col_value;

  // Derived data, computed again for the rows marked as changed.
  vec<f_t> row_fixed;
  vec<f_t> act_min;
  vec<f_t> act_max;
  vec<i_t> min_inf;
  vec<i_t> max_inf;
  vec<i_t> row_live;

  // Findings of the current round.
  vec<i_t> sing_col;
  vec<f_t> sing_coef;
  vec<uint8_t> row_changed;
  vec<uint8_t> col_changed;
  vec<uint8_t> row_tag;
  vec<uint8_t> col_tag;

  // Postsolve records. A row and a column leave at most once, so the sizes are known at the
  // start and nothing is allocated in a round.
  vec<i_t> rec_row;
  vec<uint8_t> rec_row_kind;
  vec<i_t> rec_row_col;
  vec<f_t> rec_row_coef;
  vec<f_t> rec_row_lo;
  vec<f_t> rec_row_hi;
  vec<i_t> rec_col;
  vec<f_t> rec_col_value;
  i_t n_row_rec{0};
  i_t n_col_rec{0};
  std::vector<typename postsolve_t<i_t, f_t>::layer_t> layers;

  // Pending substitutions. A row that defines one is claimed, with the column that leaves (x),
  // the column it is written in (y) and the equation c x + a y = b.
  vec<uint8_t> row_claim;
  vec<uint64_t> row_prio;
  vec<i_t> cand_x;
  vec<i_t> cand_y;
  vec<f_t> cand_c;
  vec<f_t> cand_a;
  vec<f_t> cand_b;
  vec<f_t> cand_hi;
  // A row that ties two pairs of columns together gives up two columns: the second one that
  // leaves and its target, -1 for a doubleton equation.
  vec<i_t> cand_x2;
  vec<i_t> cand_y2;
  vec<uint8_t> col_claim;
  vec<uint64_t> minp_any;
  vec<uint64_t> minp_leaves;
  // For a column that leaves: x = sub_const + sub_mul * y.
  vec<i_t> sub_y;
  vec<f_t> sub_mul;
  vec<f_t> sub_const;
  i_t n_pending{0};

  // Substitution records. A column leaves at most once.
  vec<i_t> rec_sub_row;
  vec<i_t> rec_sub_x;
  vec<i_t> rec_sub_y;
  vec<f_t> rec_sub_c;
  vec<f_t> rec_sub_a;
  vec<f_t> rec_sub_b;
  vec<i_t> rec_sub_x2;
  vec<i_t> rec_sub_y2;
  vec<f_t> rec_sub_cost2;
  i_t n_sub_rec{0};

  // Pending merges of duplicate columns, stored with the column that keeps its entries, and
  // their records. A merged column can merge again, so these records grow at a rebuild.
  vec<i_t> merge_partner;
  vec<f_t> merge_lambda;
  i_t n_merge_pending{0};
  vec<i_t> rec_mrg_j;
  vec<i_t> rec_mrg_k;
  vec<i_t> rec_mrg_z;
  vec<f_t> rec_mrg_lambda;
  vec<f_t> rec_mrg_lj;
  vec<f_t> rec_mrg_uj;
  vec<f_t> rec_mrg_lk;
  vec<f_t> rec_mrg_uk;
  i_t n_mrg_rec{0};
  // The number of columns of the problem as it came in. Columns added later follow them.
  i_t n_cols_orig{0};

  // What the dual postsolve needs, kept only when it is asked for. A column that leaves has
  // its entries in the rows alive at that moment saved in the arena, with its cost. A
  // substitution also keeps the bounds of its two columns before the rebuild moved them.
  bool dual{false};
  // Off when the caller takes only the reduced rows, bounds and cost out of the problem and
  // builds its own problem from them: the output step then skips the column view and the
  // problem's refresh.
  bool finish{true};
  vec<i_t> arena_row;
  vec<f_t> arena_val;
  i_t arena_size{0};
  vec<f_t> rec_col_cost;
  vec<i_t> rec_col_begin;
  vec<i_t> rec_col_end;
  vec<f_t> rec_sub_cost;
  vec<f_t> rec_sub_from_l;
  vec<f_t> rec_sub_from_u;
  vec<f_t> rec_sub_target_l;
  vec<f_t> rec_sub_target_u;
  vec<i_t> rec_sub_begin;
  vec<i_t> rec_sub_end;
  // For a singleton row: the bounds it gave to its column, and the column's bounds after the
  // commit that removed the row.
  vec<f_t> rec_row_from_l;
  vec<f_t> rec_row_from_u;
  vec<f_t> rec_row_bound_l;
  vec<f_t> rec_row_bound_u;
  vec<i_t> rec_row_begin;
  vec<i_t> rec_row_end;

  // The column rules. A column is looked at again when one of its rows left or changed its
  // sides, or when its cost changed. For a column with one live entry: its row and the entry.
  vec<uint8_t> col_dirty;
  vec<i_t> col_row;
  vec<f_t> col_coef;
  // Per row, for the commit of a slack column: the column, its entry, cost / entry, the sides
  // before, and the part of the objective offset.
  vec<i_t> slack_col;
  vec<f_t> slack_a;
  vec<f_t> slack_ratio;
  vec<f_t> slack_lo;
  vec<f_t> slack_hi;
  vec<f_t> slack_offset;
  // Slack column records. The other entries of the row are in the arena.
  vec<i_t> rec_slk_row;
  vec<i_t> rec_slk_col;
  vec<f_t> rec_slk_a;
  vec<f_t> rec_slk_cost;
  vec<f_t> rec_slk_lo;
  vec<f_t> rec_slk_hi;
  vec<f_t> rec_slk_lb;
  vec<f_t> rec_slk_ub;
  vec<i_t> rec_slk_begin;
  vec<i_t> rec_slk_end;
  i_t n_slk_rec{0};

  // Bound propagation, when it is on. Per row, from the row rule: the largest entry and the
  // size of the terms of the activity, for the rounding of a bound. Per column: the bounds a
  // sweep found, with the row and the entry they come from; a row index of -1 is no finding.
  bool propagate{false};
  vec<f_t> row_amax;
  vec<f_t> row_mag;
  // The long rows of the current matrix cut into pieces; set again after every rebuild.
  pieces_t<X, i_t> row_pieces;
  vec<i_t> row_src;
  vec<f_t> prop_lb;
  vec<f_t> prop_ub;
  vec<f_t> prop_lb_coef;
  vec<f_t> prop_ub_coef;
  vec<i_t> prop_lb_row;
  vec<i_t> prop_ub_row;
  // The records: a bound can move in every sweep, so they grow. The rows that gave bounds in
  // one sweep are kept once each, with their entries in the arena.
  vec<i_t> rec_bnd_col;
  vec<i_t> rec_bnd_src;
  vec<f_t> rec_bnd_coef;
  vec<uint8_t> rec_bnd_upper;
  vec<i_t> rec_src_row;
  vec<i_t> rec_src_begin;
  vec<i_t> rec_src_end;
  i_t n_bnd_rec{0};
  i_t n_src_rec{0};
};

template <typename X, typename i_t, typename f_t>
void load(state_t<X, i_t, f_t>& s, mip::problem_t<i_t, f_t>& pb)
{
  using f_t2 = typename type_2<f_t>::type;
  const X& x = s.exec;

  cuopt_assert(pb.objective_coefficients.size() == (size_t)pb.n_variables,
               "the presolve core takes one problem, not a batch");
  cuopt_assert(pb.constraint_lower_bounds.size() == (size_t)pb.n_constraints,
               "the presolve core takes one problem, not a batch");
  cuopt_assert(pb.reverse_offsets.size() == (size_t)pb.n_variables + 1,
               "the column view of the problem must be built");

  s.n_rows = pb.n_constraints;
  s.n_cols = pb.n_variables;
  s.nnz    = pb.nnz;

  s.row_start = x.take(pb.offsets);
  s.col_idx   = x.take(pb.variables);
  s.val       = x.take(pb.coefficients);
  s.col_start = x.take(pb.reverse_offsets);
  s.row_idx   = x.take(pb.reverse_constraints);
  s.cval      = x.take(pb.reverse_coefficients);
  s.row_lo    = x.take(pb.constraint_lower_bounds);
  s.row_hi    = x.take(pb.constraint_upper_bounds);
  s.cost      = x.take(pb.objective_coefficients);
  s.types     = x.take(pb.variable_types);
  s.has_types = s.types.size() == (size_t)s.n_cols;
  auto bounds = x.take(pb.variable_bounds);

  const i_t n_rows = s.n_rows;
  const i_t n_cols = s.n_cols;

  x.resize(s.lb, n_cols);
  x.resize(s.ub, n_cols);
  x.resize(s.is_int, n_cols);
  x.resize(s.col_alive, n_cols);
  x.resize(s.col_value, n_cols);
  x.resize(s.col_changed, n_cols);
  x.resize(s.col_tag, n_cols);
  x.resize(s.rec_col, n_cols);
  x.resize(s.rec_col_value, n_cols);
  x.resize(s.col_claim, n_cols);
  x.resize(s.minp_any, n_cols);
  x.resize(s.minp_leaves, n_cols);
  x.resize(s.sub_y, n_cols);
  x.resize(s.sub_mul, n_cols);
  x.resize(s.sub_const, n_cols);
  x.resize(s.rec_sub_row, n_cols);
  x.resize(s.rec_sub_x, n_cols);
  x.resize(s.rec_sub_y, n_cols);
  x.resize(s.rec_sub_c, n_cols);
  x.resize(s.rec_sub_a, n_cols);
  x.resize(s.rec_sub_b, n_cols);
  x.resize(s.rec_sub_x2, n_cols);
  x.resize(s.rec_sub_y2, n_cols);
  x.resize(s.rec_sub_cost2, n_cols);
  x.resize(s.merge_partner, n_cols);
  x.resize(s.merge_lambda, n_cols);
  s.n_cols_orig = n_cols;
  x.resize(s.col_dirty, n_cols);
  x.resize(s.col_row, n_cols);
  x.resize(s.col_coef, n_cols);
  x.resize(s.rec_slk_row, n_cols);
  x.resize(s.rec_slk_col, n_cols);
  x.resize(s.rec_slk_a, n_cols);
  x.resize(s.rec_slk_cost, n_cols);
  x.resize(s.rec_slk_lo, n_cols);
  x.resize(s.rec_slk_hi, n_cols);
  x.resize(s.rec_slk_lb, n_cols);
  x.resize(s.rec_slk_ub, n_cols);
  x.resize(s.rec_slk_begin, n_cols);
  x.resize(s.rec_slk_end, n_cols);
  x.resize(s.slack_col, n_rows);
  x.resize(s.slack_a, n_rows);
  x.resize(s.slack_ratio, n_rows);
  x.resize(s.slack_lo, n_rows);
  x.resize(s.slack_hi, n_rows);
  x.resize(s.slack_offset, n_rows);
  if (s.propagate) {
    x.resize(s.row_amax, n_rows);
    x.resize(s.row_mag, n_rows);
    x.resize(s.row_src, n_rows);
    x.resize(s.prop_lb, n_cols);
    x.resize(s.prop_ub, n_cols);
    x.resize(s.prop_lb_coef, n_cols);
    x.resize(s.prop_ub_coef, n_cols);
    x.resize(s.prop_lb_row, n_cols);
    x.resize(s.prop_ub_row, n_cols);
  }
  if (s.dual) {
    x.resize(s.rec_row_from_l, n_rows);
    x.resize(s.rec_row_from_u, n_rows);
    x.resize(s.rec_row_bound_l, n_rows);
    x.resize(s.rec_row_bound_u, n_rows);
    x.resize(s.rec_row_begin, n_rows);
    x.resize(s.rec_row_end, n_rows);
    x.resize(s.rec_col_cost, n_cols);
    x.resize(s.rec_col_begin, n_cols);
    x.resize(s.rec_col_end, n_cols);
    x.resize(s.rec_sub_cost, n_cols);
    x.resize(s.rec_sub_from_l, n_cols);
    x.resize(s.rec_sub_from_u, n_cols);
    x.resize(s.rec_sub_target_l, n_cols);
    x.resize(s.rec_sub_target_u, n_cols);
    x.resize(s.rec_sub_begin, n_cols);
    x.resize(s.rec_sub_end, n_cols);
  }

  x.resize(s.row_alive, n_rows);
  x.resize(s.row_fixed, n_rows);
  x.resize(s.act_min, n_rows);
  x.resize(s.act_max, n_rows);
  x.resize(s.min_inf, n_rows);
  x.resize(s.max_inf, n_rows);
  x.resize(s.row_live, n_rows);
  x.resize(s.sing_col, n_rows);
  x.resize(s.sing_coef, n_rows);
  x.resize(s.row_changed, n_rows);
  x.resize(s.row_tag, n_rows);
  x.resize(s.rec_row, n_rows);
  x.resize(s.rec_row_kind, n_rows);
  x.resize(s.rec_row_col, n_rows);
  x.resize(s.rec_row_coef, n_rows);
  x.resize(s.rec_row_lo, n_rows);
  x.resize(s.rec_row_hi, n_rows);
  x.resize(s.row_claim, n_rows);
  x.resize(s.row_prio, n_rows);
  x.resize(s.cand_x, n_rows);
  x.resize(s.cand_y, n_rows);
  x.resize(s.cand_c, n_rows);
  x.resize(s.cand_a, n_rows);
  x.resize(s.cand_b, n_rows);
  x.resize(s.cand_hi, n_rows);
  x.resize(s.cand_x2, n_rows);
  x.resize(s.cand_y2, n_rows);

  auto v               = s.view();
  const f_t2* b        = bounds.data();
  const var_t* types   = s.types.data();
  uint8_t* is_int      = s.is_int.data();
  uint8_t* row_claim   = s.row_claim.data();
  uint8_t* col_claim   = s.col_claim.data();
  uint8_t* col_dirty   = s.col_dirty.data();
  const bool has_types = s.has_types;
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    v.lb[j]          = b[j].x;
    v.ub[j]          = b[j].y;
    is_int[j]        = has_types && types[j] == var_t::INTEGER;
    v.col_alive[j]   = 1;
    v.col_value[j]   = 0;
    v.col_changed[j] = 1;
    v.col_tag[j]     = COL_NONE;
    col_claim[j]     = CLAIM_NONE;
    col_dirty[j]     = 1;
  });
  for_each_index(x, n_rows, [=] PSC_HD(i_t r) {
    v.row_alive[r]   = 1;
    v.row_fixed[r]   = 0;
    v.row_changed[r] = 1;
    v.row_tag[r]     = ROW_NONE;
    row_claim[r]     = 0;
  });
  s.row_pieces = cut_ranges<X, i_t>(x, n_rows, s.row_start.data());
}

// Makes room for columns added at the end. The new slots are filled by the caller.
template <typename X, typename i_t, typename f_t>
void grow_columns(state_t<X, i_t, f_t>& s, i_t n_cols)
{
  const X& x = s.exec;
  x.resize(s.lb, n_cols);
  x.resize(s.ub, n_cols);
  x.resize(s.cost, n_cols);
  if (s.has_types) { x.resize(s.types, n_cols); }
  x.resize(s.is_int, n_cols);
  x.resize(s.col_alive, n_cols);
  x.resize(s.col_value, n_cols);
  x.resize(s.col_changed, n_cols);
  x.resize(s.col_tag, n_cols);
  x.resize(s.rec_col, n_cols);
  x.resize(s.rec_col_value, n_cols);
  x.resize(s.col_claim, n_cols);
  x.resize(s.minp_any, n_cols);
  x.resize(s.minp_leaves, n_cols);
  x.resize(s.sub_y, n_cols);
  x.resize(s.sub_mul, n_cols);
  x.resize(s.sub_const, n_cols);
  x.resize(s.rec_sub_row, n_cols);
  x.resize(s.rec_sub_x, n_cols);
  x.resize(s.rec_sub_y, n_cols);
  x.resize(s.rec_sub_c, n_cols);
  x.resize(s.rec_sub_a, n_cols);
  x.resize(s.rec_sub_b, n_cols);
  x.resize(s.rec_sub_x2, n_cols);
  x.resize(s.rec_sub_y2, n_cols);
  x.resize(s.rec_sub_cost2, n_cols);
  x.resize(s.merge_partner, n_cols);
  x.resize(s.merge_lambda, n_cols);
  x.resize(s.col_dirty, n_cols);
  x.resize(s.col_row, n_cols);
  x.resize(s.col_coef, n_cols);
  x.resize(s.rec_slk_row, n_cols);
  x.resize(s.rec_slk_col, n_cols);
  x.resize(s.rec_slk_a, n_cols);
  x.resize(s.rec_slk_cost, n_cols);
  x.resize(s.rec_slk_lo, n_cols);
  x.resize(s.rec_slk_hi, n_cols);
  x.resize(s.rec_slk_lb, n_cols);
  x.resize(s.rec_slk_ub, n_cols);
  x.resize(s.rec_slk_begin, n_cols);
  x.resize(s.rec_slk_end, n_cols);
  if (s.propagate) {
    x.resize(s.prop_lb, n_cols);
    x.resize(s.prop_ub, n_cols);
    x.resize(s.prop_lb_coef, n_cols);
    x.resize(s.prop_ub_coef, n_cols);
    x.resize(s.prop_lb_row, n_cols);
    x.resize(s.prop_ub_row, n_cols);
  }
  if (s.dual) {
    x.resize(s.rec_col_cost, n_cols);
    x.resize(s.rec_col_begin, n_cols);
    x.resize(s.rec_col_end, n_cols);
    x.resize(s.rec_sub_cost, n_cols);
    x.resize(s.rec_sub_from_l, n_cols);
    x.resize(s.rec_sub_from_u, n_cols);
    x.resize(s.rec_sub_target_l, n_cols);
    x.resize(s.rec_sub_target_u, n_cols);
    x.resize(s.rec_sub_begin, n_cols);
    x.resize(s.rec_sub_end, n_cols);
  }
  s.n_cols = n_cols;
}

// Makes room for more records of bounds and of the rows they come from.
template <typename X, typename i_t, typename f_t>
void reserve_bound_records(state_t<X, i_t, f_t>& s, i_t extra)
{
  const size_t bounds = (size_t)s.n_bnd_rec + (size_t)extra;
  if (bounds > s.rec_bnd_col.size()) {
    const size_t capacity = bounds > 2 * s.rec_bnd_col.size() ? bounds : 2 * s.rec_bnd_col.size();
    s.exec.resize(s.rec_bnd_col, capacity);
    s.exec.resize(s.rec_bnd_src, capacity);
    s.exec.resize(s.rec_bnd_coef, capacity);
    s.exec.resize(s.rec_bnd_upper, capacity);
  }
  const size_t rows = (size_t)s.n_src_rec + (size_t)extra;
  if (rows > s.rec_src_row.size()) {
    const size_t capacity = rows > 2 * s.rec_src_row.size() ? rows : 2 * s.rec_src_row.size();
    s.exec.resize(s.rec_src_row, capacity);
    s.exec.resize(s.rec_src_begin, capacity);
    s.exec.resize(s.rec_src_end, capacity);
  }
}

// Makes room for more saved entries. The arena doubles when it is full.
template <typename X, typename i_t, typename f_t>
void reserve_arena(state_t<X, i_t, f_t>& s, i_t extra)
{
  const size_t needed = (size_t)s.arena_size + (size_t)extra;
  if (needed <= s.arena_row.size()) { return; }
  const size_t capacity = needed > 2 * s.arena_row.size() ? needed : 2 * s.arena_row.size();
  s.exec.resize(s.arena_row, capacity);
  s.exec.resize(s.arena_val, capacity);
}

}  // namespace cuopt::mathematical_optimization::presolve_core
