/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/state.cuh>

#include <pdlp/utils.cuh>

namespace cuopt::mathematical_optimization::presolve_core {

// Builds the column view of a row view. The sort is stable, so the rows of a column come out in
// increasing order on both executors.
template <typename X, typename i_t, typename f_t>
void transpose(const X& x,
               i_t n_rows,
               i_t n_cols,
               i_t nnz,
               const i_t* row_start,
               const i_t* col_idx,
               const f_t* val,
               typename X::template vec<i_t>& col_start,
               typename X::template vec<i_t>& row_idx,
               typename X::template vec<f_t>& cval)
{
  x.resize(col_start, (size_t)n_cols + 1);
  x.resize(row_idx, nnz);
  x.resize(cval, nnz);
  auto keys      = x.template make<i_t>(nnz);
  auto perm      = x.template make<i_t>(nnz);
  auto entry_row = x.template make<i_t>(nnz);
  i_t* ky        = keys.data();
  i_t* pm        = perm.data();
  i_t* er        = entry_row.data();
  i_t* cs        = col_start.data();
  i_t* ri        = row_idx.data();
  f_t* cv        = cval.data();

  const auto pieces = cut_ranges<X, i_t>(x, n_rows, row_start);
  for_each_piece(x, pieces, n_rows, row_start, [=] PSC_HD(i_t r, i_t begin, i_t end, i_t) {
    for (i_t k = begin; k < end; ++k) {
      er[k] = r;
      ky[k] = col_idx[k];
      pm[k] = k;
    }
  });
  stable_sort_by_key(x, ky, (size_t)nnz, pm);
  for_each_index(x, nnz, [=] PSC_HD(i_t p) {
    ri[p] = er[pm[p]];
    cv[p] = val[pm[p]];
  });
  for_each_index(x, n_cols + 1, [=] PSC_HD(i_t j) {
    i_t lo = 0;
    i_t hi = nnz;
    while (lo < hi) {
      const i_t mid = lo + (hi - lo) / 2;
      if (ky[mid] < j) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    cs[j] = lo;
  });
}

// What a row keeps at the output: its live entries, and the part of its removed columns.
template <typename i_t, typename f_t>
struct row_part_t {
  f_t fixed;
  i_t live;
};

// Output: dead rows, columns and entries are dropped, the part of removed columns is taken off
// the row sides and added to the objective offset, rows and columns are renumbered once, and
// the arrays go back into the problem.
template <typename X, typename i_t, typename f_t>
void store(state_t<X, i_t, f_t>& s,
           mip::problem_t<i_t, f_t>& pb,
           postsolve_t<i_t, f_t>& post,
           stats_t& stats)
{
  phase_timer_t timer;
  using f_t2       = typename type_2<f_t>::type;
  const X& x       = s.exec;
  auto v           = s.view();
  const i_t n_rows = s.n_rows;
  const i_t n_cols = s.n_cols;

  auto row_new = x.template make<i_t>((size_t)n_rows + 1);
  auto col_new = x.template make<i_t>((size_t)n_cols + 1);
  i_t* rn      = row_new.data();
  i_t* cn      = col_new.data();
  for_each_index(x, n_rows + 1, [=] PSC_HD(i_t r) { rn[r] = r < n_rows && v.row_alive[r]; });
  for_each_index(x, n_cols + 1, [=] PSC_HD(i_t j) { cn[j] = j < n_cols && v.col_alive[j]; });
  const i_t m = lengths_to_starts<X, i_t>(x, row_new);
  const i_t n = lengths_to_starts<X, i_t>(x, col_new);

  auto new_start = x.template make<i_t>((size_t)m + 1);
  auto new_lo    = x.template make<f_t>(m);
  auto new_hi    = x.template make<f_t>(m);
  i_t* ns        = new_start.data();
  f_t* nlo       = new_lo.data();
  f_t* nhi       = new_hi.data();
  using part_t   = row_part_t<i_t, f_t>;
  for_each_index(x, (i_t)1, [=] PSC_HD(i_t) { ns[m] = 0; });
  reduce_ranges(
    x,
    s.row_pieces,
    n_rows,
    v.row_start,
    part_t{0, 0},
    [=] PSC_HD(i_t r) { return !v.row_alive[r]; },
    [=] PSC_HD(part_t & w, i_t k) {
      const i_t j = v.col_idx[k];
      if (v.col_alive[j]) {
        ++w.live;
      } else {
        w.fixed += v.val[k] * v.col_value[j];
      }
    },
    [=] PSC_HD(part_t & w, const part_t& later) {
      w.live += later.live;
      w.fixed += later.fixed;
    },
    [=] PSC_HD(i_t r, const part_t& w) {
      ns[rn[r]]  = w.live;
      nlo[rn[r]] = v.row_lo[r] - w.fixed;
      nhi[rn[r]] = v.row_hi[r] - w.fixed;
    });
  const i_t new_nnz = lengths_to_starts<X, i_t>(x, new_start);
  auto piece_start  = piece_offsets(x, s.row_pieces, v.row_start, [=] PSC_HD(i_t k) -> i_t {
    return v.col_alive[v.col_idx[k]] != 0;
  });
  const i_t* ps     = piece_start.data();

  auto new_col_idx = x.template make<i_t>(new_nnz);
  auto new_val     = x.template make<f_t>(new_nnz);
  i_t* nci         = new_col_idx.data();
  f_t* nv          = new_val.data();
  for_each_piece(
    x, s.row_pieces, n_rows, v.row_start, [=] PSC_HD(i_t r, i_t begin, i_t end, i_t piece) {
      if (!v.row_alive[r]) { return; }
      i_t pos = ns[rn[r]] + (piece < 0 ? 0 : ps[piece]);
      for (i_t k = begin; k < end; ++k) {
        const i_t j = v.col_idx[k];
        if (!v.col_alive[j]) { continue; }
        nci[pos] = cn[j];
        nv[pos]  = v.val[k];
        ++pos;
      }
    });

  auto new_bounds        = x.template make<f_t2>(n);
  auto new_cost          = x.template make<f_t>(n);
  auto new_types         = x.template make<var_t>(s.has_types ? n : 0);
  f_t2* nb               = new_bounds.data();
  f_t* nc                = new_cost.data();
  var_t* nt              = new_types.data();
  const var_t* old_types = s.types.data();
  const bool has_types   = s.has_types;
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    if (!v.col_alive[j]) { return; }
    f_t2 b;
    b.x       = v.lb[j];
    b.y       = v.ub[j];
    nb[cn[j]] = b;
    nc[cn[j]] = v.cost[j];
    if (has_types) { nt[cn[j]] = old_types[j]; }
  });

  const f_t offset_delta =
    s.obj_offset + blocked_sum<X, i_t, f_t>(x, n_cols, [=] PSC_HD(i_t j) -> f_t {
      return v.col_alive[j] ? (f_t)0 : v.cost[j] * v.col_value[j];
    });
  stats.t_store_compact = timer.lap(x);

  auto new_col_start = x.template make<i_t>(0);
  auto new_row_idx   = x.template make<i_t>(0);
  auto new_cval      = x.template make<f_t>(0);
  if (s.finish) {
    transpose<X, i_t, f_t>(x, m, n, new_nnz, ns, nci, nv, new_col_start, new_row_idx, new_cval);
  }
  stats.t_store_transpose = timer.lap(x);

  // The implied-integer flags of the problem follow their columns.
  auto old_flags      = x.take(pb.presolve_data.var_flags);
  const i_t n_flagged = (i_t)old_flags.size();
  if (n_flagged == s.n_cols_orig && n_flagged > 0) {
    auto new_flags = x.template make<i_t>(n);
    i_t* nf        = new_flags.data();
    const i_t* of  = old_flags.data();
    for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
      if (v.col_alive[j]) { nf[cn[j]] = j < n_flagged ? of[j] : 0; }
    });
    x.give(new_flags, pb.presolve_data.var_flags);
  } else {
    x.give(old_flags, pb.presolve_data.var_flags);
  }

  // The log and the maps move to the host once, here.
  auto alive_rows = x.template make<i_t>(m);
  auto alive_cols = x.template make<i_t>(n);
  copy_index_if(x, n_rows, alive_rows.data(), [=] PSC_HD(i_t r) { return v.row_alive[r] != 0; });
  copy_index_if(x, n_cols, alive_cols.data(), [=] PSC_HD(i_t j) { return v.col_alive[j] != 0; });
  post.n_rows_orig    = n_rows;
  post.n_cols_orig    = s.n_cols_orig;
  post.n_cols_total   = n_cols;
  post.row_new_to_old = x.to_host(alive_rows);
  post.col_new_to_old = x.to_host(alive_cols);
  x.resize(s.rec_row, s.n_row_rec);
  x.resize(s.rec_row_kind, s.n_row_rec);
  x.resize(s.rec_row_col, s.n_row_rec);
  x.resize(s.rec_row_coef, s.n_row_rec);
  x.resize(s.rec_row_lo, s.n_row_rec);
  x.resize(s.rec_row_hi, s.n_row_rec);
  x.resize(s.rec_col, s.n_col_rec);
  x.resize(s.rec_col_value, s.n_col_rec);
  post.row       = x.to_host(s.rec_row);
  post.row_kind  = x.to_host(s.rec_row_kind);
  post.row_col   = x.to_host(s.rec_row_col);
  post.row_coef  = x.to_host(s.rec_row_coef);
  post.row_lo    = x.to_host(s.rec_row_lo);
  post.row_hi    = x.to_host(s.rec_row_hi);
  post.col       = x.to_host(s.rec_col);
  post.col_value = x.to_host(s.rec_col_value);
  x.resize(s.rec_sub_row, s.n_sub_rec);
  x.resize(s.rec_sub_x, s.n_sub_rec);
  x.resize(s.rec_sub_y, s.n_sub_rec);
  x.resize(s.rec_sub_c, s.n_sub_rec);
  x.resize(s.rec_sub_a, s.n_sub_rec);
  x.resize(s.rec_sub_b, s.n_sub_rec);
  x.resize(s.rec_sub_x2, s.n_sub_rec);
  x.resize(s.rec_sub_y2, s.n_sub_rec);
  x.resize(s.rec_sub_cost2, s.n_sub_rec);
  post.sub_x2     = x.to_host(s.rec_sub_x2);
  post.sub_y2     = x.to_host(s.rec_sub_y2);
  post.sub_cost2  = x.to_host(s.rec_sub_cost2);
  post.sub_row    = x.to_host(s.rec_sub_row);
  post.sub_x      = x.to_host(s.rec_sub_x);
  post.sub_y      = x.to_host(s.rec_sub_y);
  post.sub_c      = x.to_host(s.rec_sub_c);
  post.sub_a      = x.to_host(s.rec_sub_a);
  post.sub_b      = x.to_host(s.rec_sub_b);
  post.mrg_j      = x.to_host(s.rec_mrg_j);
  post.mrg_k      = x.to_host(s.rec_mrg_k);
  post.mrg_z      = x.to_host(s.rec_mrg_z);
  post.mrg_lambda = x.to_host(s.rec_mrg_lambda);
  post.mrg_lj     = x.to_host(s.rec_mrg_lj);
  post.mrg_uj     = x.to_host(s.rec_mrg_uj);
  post.mrg_lk     = x.to_host(s.rec_mrg_lk);
  post.mrg_uk     = x.to_host(s.rec_mrg_uk);
  x.resize(s.rec_slk_row, s.n_slk_rec);
  x.resize(s.rec_slk_col, s.n_slk_rec);
  x.resize(s.rec_slk_a, s.n_slk_rec);
  x.resize(s.rec_slk_cost, s.n_slk_rec);
  x.resize(s.rec_slk_lo, s.n_slk_rec);
  x.resize(s.rec_slk_hi, s.n_slk_rec);
  x.resize(s.rec_slk_lb, s.n_slk_rec);
  x.resize(s.rec_slk_ub, s.n_slk_rec);
  x.resize(s.rec_slk_begin, s.n_slk_rec);
  x.resize(s.rec_slk_end, s.n_slk_rec);
  post.slk_row   = x.to_host(s.rec_slk_row);
  post.slk_col   = x.to_host(s.rec_slk_col);
  post.slk_a     = x.to_host(s.rec_slk_a);
  post.slk_cost  = x.to_host(s.rec_slk_cost);
  post.slk_lo    = x.to_host(s.rec_slk_lo);
  post.slk_hi    = x.to_host(s.rec_slk_hi);
  post.slk_lb    = x.to_host(s.rec_slk_lb);
  post.slk_ub    = x.to_host(s.rec_slk_ub);
  post.slk_begin = x.to_host(s.rec_slk_begin);
  post.slk_end   = x.to_host(s.rec_slk_end);
  x.resize(s.arena_row, s.arena_size);
  x.resize(s.arena_val, s.arena_size);
  post.arena_row = x.to_host(s.arena_row);
  post.arena_val = x.to_host(s.arena_val);
  post.has_dual  = s.dual;
  if (s.dual) {
    x.resize(s.rec_col_cost, s.n_col_rec);
    x.resize(s.rec_col_begin, s.n_col_rec);
    x.resize(s.rec_col_end, s.n_col_rec);
    x.resize(s.rec_sub_cost, s.n_sub_rec);
    x.resize(s.rec_sub_from_l, s.n_sub_rec);
    x.resize(s.rec_sub_from_u, s.n_sub_rec);
    x.resize(s.rec_sub_target_l, s.n_sub_rec);
    x.resize(s.rec_sub_target_u, s.n_sub_rec);
    x.resize(s.rec_sub_begin, s.n_sub_rec);
    x.resize(s.rec_sub_end, s.n_sub_rec);
    x.resize(s.rec_row_from_l, s.n_row_rec);
    x.resize(s.rec_row_from_u, s.n_row_rec);
    x.resize(s.rec_row_bound_l, s.n_row_rec);
    x.resize(s.rec_row_bound_u, s.n_row_rec);
    x.resize(s.rec_row_begin, s.n_row_rec);
    x.resize(s.rec_row_end, s.n_row_rec);
    post.row_from_l      = x.to_host(s.rec_row_from_l);
    post.row_from_u      = x.to_host(s.rec_row_from_u);
    post.row_bound_l     = x.to_host(s.rec_row_bound_l);
    post.row_bound_u     = x.to_host(s.rec_row_bound_u);
    post.row_arena_begin = x.to_host(s.rec_row_begin);
    post.row_arena_end   = x.to_host(s.rec_row_end);
    post.col_cost        = x.to_host(s.rec_col_cost);
    post.col_begin       = x.to_host(s.rec_col_begin);
    post.col_end         = x.to_host(s.rec_col_end);
    post.sub_cost        = x.to_host(s.rec_sub_cost);
    post.sub_from_l      = x.to_host(s.rec_sub_from_l);
    post.sub_from_u      = x.to_host(s.rec_sub_from_u);
    post.sub_target_l    = x.to_host(s.rec_sub_target_l);
    post.sub_target_u    = x.to_host(s.rec_sub_target_u);
    post.sub_begin       = x.to_host(s.rec_sub_begin);
    post.sub_end         = x.to_host(s.rec_sub_end);
    x.resize(s.rec_bnd_col, s.n_bnd_rec);
    x.resize(s.rec_bnd_src, s.n_bnd_rec);
    x.resize(s.rec_bnd_coef, s.n_bnd_rec);
    x.resize(s.rec_bnd_upper, s.n_bnd_rec);
    x.resize(s.rec_src_row, s.n_src_rec);
    x.resize(s.rec_src_begin, s.n_src_rec);
    x.resize(s.rec_src_end, s.n_src_rec);
    post.bnd_col   = x.to_host(s.rec_bnd_col);
    post.bnd_src   = x.to_host(s.rec_bnd_src);
    post.bnd_coef  = x.to_host(s.rec_bnd_coef);
    post.bnd_upper = x.to_host(s.rec_bnd_upper);
    post.src_row   = x.to_host(s.rec_src_row);
    post.src_begin = x.to_host(s.rec_src_begin);
    post.src_end   = x.to_host(s.rec_src_end);
  }
  post.layers = s.layers;
  // The names stay with the original problem: they move into the log and are not renumbered.
  post.var_names = std::move(pb.var_names);
  post.row_names = std::move(pb.row_names);
  pb.var_names.clear();
  pb.row_names.clear();
  stats.t_store_log = timer.lap(x);

  x.give(new_start, pb.offsets);
  x.give(new_col_idx, pb.variables);
  x.give(new_val, pb.coefficients);
  x.give(new_col_start, pb.reverse_offsets);
  x.give(new_row_idx, pb.reverse_constraints);
  x.give(new_cval, pb.reverse_coefficients);
  x.give(new_lo, pb.constraint_lower_bounds);
  x.give(new_hi, pb.constraint_upper_bounds);
  x.give(new_cost, pb.objective_coefficients);
  x.give(new_bounds, pb.variable_bounds);
  x.give(new_types, pb.variable_types);

  pb.n_constraints = m;
  pb.n_variables   = n;
  pb.nnz           = new_nnz;
  pb.presolve_data.objective_offset += offset_delta;
  pb.objective_offset += offset_delta;
  pb.empty = new_nnz == 0;

  if (!s.finish) {
    stats.t_store_refresh = timer.lap(x);
    return;
  }
  // The same refresh the problem's constructor runs for these sizes.
  auto stream       = pb.handle_ptr->get_stream();
  const bool is_mip = pb.original_problem_ptr->get_problem_category() != problem_category_t::LP;
  if (is_mip) {
    pb.integer_indices.resize(n, stream);
    pb.is_binary_variable.resize(n, stream);
    pb.compute_n_integer_vars();
    pb.compute_binary_var_table();
    pb.compute_vars_with_objective_coeffs();
  }
  pb.compute_auxiliary_data();
  pb.combined_bounds.resize(m, stream);
  pdlp::combine_constraint_bounds<i_t, f_t>(pb, pb.combined_bounds);
  cuopt_func_call(pb.check_problem_representation(true, is_mip));
  stats.t_store_refresh = timer.lap(x);
}

}  // namespace cuopt::mathematical_optimization::presolve_core
