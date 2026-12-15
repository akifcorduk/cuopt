/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/rules.cuh>

namespace cuopt::mathematical_optimization::presolve_core {

// Bound propagation. A row  lo <= a x_j + R <= hi  with a finite upper side holds only while
// a x_j <= hi - min(R), and with a finite lower side only while a x_j >= lo - max(R): each side
// gives every column of the row a bound, when the activity of the other columns is finite.
//
// Detection is one pass over the columns on the frozen state: a column walks its rows, reads
// their activities as the row rule left them, and keeps the tightest lower and upper bound with
// the row each comes from. All columns see the same bounds, those before the sweep, so the
// result does not depend on an order. A bound is rounded outwards by the rounding error of the
// row's activity.
//
// Not looked at: a column with one entry (the slack rule reads its bounds), a row that waits
// for a rebuild or whose activity is not current, and an entry that is small against the
// largest entry of its row.
template <typename X, typename i_t, typename f_t>
void detect_bounds(state_t<X, i_t, f_t>& s, const options_t& options)
{
  auto v                   = s.view();
  const f_t inf            = std::numeric_limits<f_t>::infinity();
  const f_t eps            = std::numeric_limits<f_t>::epsilon();
  const f_t min_step       = (f_t)options.propagation_min_step;
  const f_t max_bound      = (f_t)options.propagation_max_bound;
  const f_t min_pivot      = (f_t)options.propagation_min_pivot;
  const f_t int_tol        = (f_t)options.integrality_tolerance;
  const uint8_t* row_claim = s.row_claim.data();
  const uint8_t* col_claim = s.col_claim.data();
  const f_t* row_amax      = s.row_amax.data();
  const f_t* row_mag       = s.row_mag.data();
  f_t* prop_lb             = s.prop_lb.data();
  f_t* prop_ub             = s.prop_ub.data();
  f_t* prop_lb_coef        = s.prop_lb_coef.data();
  f_t* prop_ub_coef        = s.prop_ub_coef.data();
  i_t* prop_lb_row         = s.prop_lb_row.data();
  i_t* prop_ub_row         = s.prop_ub_row.data();

  for_each_index(s.exec, s.n_cols, [=] PSC_HD(i_t j) {
    prop_lb_row[j] = -1;
    prop_ub_row[j] = -1;
    if (!v.col_alive[j] || col_claim[j]) { return; }
    const f_t lb = v.lb[j];
    const f_t ub = v.ub[j];
    f_t best_lb  = -inf;
    f_t best_ub  = inf;
    i_t lb_row   = -1;
    i_t ub_row   = -1;
    f_t lb_coef  = 0;
    f_t ub_coef  = 0;
    i_t live     = 0;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r]) { continue; }
      ++live;
      const f_t a     = v.cval[k];
      const f_t mag_a = a < 0 ? -a : a;
      if (row_claim[r] || v.row_changed[r] || v.row_tag[r] != ROW_NONE || a == 0 ||
          mag_a < min_pivot * row_amax[r]) {
        continue;
      }
      const f_t lo       = v.row_lo[r] - v.row_fixed[r];
      const f_t hi       = v.row_hi[r] - v.row_fixed[r];
      const f_t at_min   = a > 0 ? lb : ub;
      const f_t at_max   = a > 0 ? ub : lb;
      const bool min_fin = at_min > -inf && at_min < inf;
      const bool max_fin = at_max > -inf && at_max < inf;
      const f_t rounding = (f_t)(v.row_live[r] + 6) * eps;
      if (hi < inf && v.min_inf[r] == (min_fin ? 0 : 1)) {
        const f_t rest  = v.act_min[r] - (min_fin ? a * at_min : (f_t)0);
        const f_t error = rounding * ((hi < 0 ? -hi : hi) + row_mag[r]) / mag_a;
        const f_t bound = (hi - rest) / a;
        if (a > 0 && bound + error < best_ub) {
          best_ub = bound + error;
          ub_row  = r;
          ub_coef = a;
        } else if (a < 0 && bound - error > best_lb) {
          best_lb = bound - error;
          lb_row  = r;
          lb_coef = a;
        }
      }
      if (lo > -inf && v.max_inf[r] == (max_fin ? 0 : 1)) {
        const f_t rest  = v.act_max[r] - (max_fin ? a * at_max : (f_t)0);
        const f_t error = rounding * ((lo < 0 ? -lo : lo) + row_mag[r]) / mag_a;
        const f_t bound = (lo - rest) / a;
        if (a > 0 && bound - error > best_lb) {
          best_lb = bound - error;
          lb_row  = r;
          lb_coef = a;
        } else if (a < 0 && bound + error < best_ub) {
          best_ub = bound + error;
          ub_row  = r;
          ub_coef = a;
        }
      }
    }
    if (live < 2) { return; }
    if (v.is_int[j]) {
      best_lb = ceil(best_lb - int_tol);
      best_ub = floor(best_ub + int_tol);
    }
    // An infinite bound is always replaced. A finite one moves only by a step that is worth
    // another look at the column's rows.
    if (lb_row >= 0 && best_lb > lb && best_lb <= max_bound && best_lb >= -max_bound &&
        (lb == -inf ||
         (best_lb - lb > min_step && best_lb - lb > min_step * (lb < 0 ? -lb : lb)))) {
      prop_lb[j]      = best_lb;
      prop_lb_coef[j] = lb_coef;
      prop_lb_row[j]  = lb_row;
    }
    if (ub_row >= 0 && best_ub < ub && best_ub <= max_bound && best_ub >= -max_bound &&
        (ub == inf || (ub - best_ub > min_step && ub - best_ub > min_step * (ub < 0 ? -ub : ub)))) {
      prop_ub[j]      = best_ub;
      prop_ub_coef[j] = ub_coef;
      prop_ub_row[j]  = ub_row;
    }
  });
}

// Commit of the bounds a sweep found. The records are one layer: per bound the column, the
// side, the entry and the row; per row that gave a bound, once, its entries in the columns
// alive now. Returns the number of bounds moved, or -1 when the bounds of a column cross.
template <typename X, typename i_t, typename f_t>
int64_t commit_bounds(state_t<X, i_t, f_t>& s, const options_t& options, stats_t& stats)
{
  const X& x              = s.exec;
  auto v                  = s.view();
  const f_t feas_tol      = (f_t)options.feasibility_tolerance;
  const bool dual         = s.dual;
  uint8_t* col_dirty      = s.col_dirty.data();
  const f_t* prop_lb      = s.prop_lb.data();
  const f_t* prop_ub      = s.prop_ub.data();
  const f_t* prop_lb_coef = s.prop_lb_coef.data();
  const f_t* prop_ub_coef = s.prop_ub_coef.data();
  const i_t* prop_lb_row  = s.prop_lb_row.data();
  const i_t* prop_ub_row  = s.prop_ub_row.data();

  const i_t n_lb = count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return prop_lb_row[j] >= 0; });
  const i_t n_ub = count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return prop_ub_row[j] >= 0; });
  if (n_lb + n_ub == 0) { return 0; }

  // Several columns can mark one row as a source; they all write the same mark.
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (prop_lb_row[j] < 0 && prop_ub_row[j] < 0) { return; }
    f_t new_lb = prop_lb_row[j] >= 0 ? prop_lb[j] : v.lb[j];
    f_t new_ub = prop_ub_row[j] >= 0 ? prop_ub[j] : v.ub[j];
    if (new_lb > new_ub) {
      const f_t scale = scale_of(new_lb) > scale_of(new_ub) ? scale_of(new_lb) : scale_of(new_ub);
      if (new_lb - new_ub > feas_tol * scale) {
        v.col_tag[j] = COL_INFEASIBLE;
        return;
      }
      // They meet within the tolerance: a bound that did not move stays where it is.
      if (prop_ub_row[j] < 0) {
        new_lb = new_ub;
      } else {
        new_ub = new_lb;
      }
    }
    v.lb[j]          = new_lb;
    v.ub[j]          = new_ub;
    v.col_changed[j] = 1;
    col_dirty[j]     = 1;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (v.row_alive[r]) { v.row_changed[r] = 1; }
    }
    if (dual && prop_lb_row[j] >= 0) { v.row_tag[prop_lb_row[j]] = ROW_SOURCE; }
    if (dual && prop_ub_row[j] >= 0) { v.row_tag[prop_ub_row[j]] = ROW_SOURCE; }
  });
  const i_t bad =
    first_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_INFEASIBLE; });
  if (bad < s.n_cols) {
    stats.infeasible_col = bad;
    return -1;
  }

  if (dual) {
    reserve_bound_records(s, n_lb + n_ub);
    const i_t src_base = s.n_src_rec;
    i_t* src_row       = s.rec_src_row.data();
    i_t* src_begin     = s.rec_src_begin.data();
    i_t* src_end       = s.rec_src_end.data();
    i_t* row_src       = s.row_src.data();
    const i_t n_src    = copy_index_if(x, s.n_rows, src_row + src_base, [=] PSC_HD(i_t r) {
      return v.row_alive[r] && v.row_tag[r] == ROW_SOURCE;
    });
    auto lengths       = x.template make<i_t>((size_t)n_src + 1);
    i_t* ln            = lengths.data();
    for_each_index(x, n_src + 1, [=] PSC_HD(i_t i) {
      i_t n = 0;
      if (i < n_src) {
        const i_t r = src_row[src_base + i];
        for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
          n += v.col_alive[v.col_idx[k]];
        }
        row_src[r] = src_base + i;
      }
      ln[i] = n;
    });
    const i_t total = lengths_to_starts<X, i_t>(x, lengths);
    reserve_arena(s, total);
    const i_t at   = s.arena_size;
    i_t* arena_idx = s.arena_row.data();
    f_t* arena_val = s.arena_val.data();
    for_each_index(x, n_src, [=] PSC_HD(i_t i) {
      const i_t r             = src_row[src_base + i];
      i_t pos                 = at + ln[i];
      src_begin[src_base + i] = pos;
      for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
        const i_t q = v.col_idx[k];
        if (!v.col_alive[q]) { continue; }
        arena_idx[pos] = q;
        arena_val[pos] = v.val[k];
        ++pos;
      }
      src_end[src_base + i] = pos;
      v.row_tag[r]          = ROW_NONE;
    });
    s.arena_size += total;

    // The lower bounds first, then the upper bounds, each in the order of the columns.
    const i_t base     = s.n_bnd_rec;
    i_t* rec_col       = s.rec_bnd_col.data();
    i_t* rec_src       = s.rec_bnd_src.data();
    f_t* rec_coef      = s.rec_bnd_coef.data();
    uint8_t* rec_upper = s.rec_bnd_upper.data();
    copy_index_if(x, s.n_cols, rec_col + base, [=] PSC_HD(i_t j) { return prop_lb_row[j] >= 0; });
    copy_index_if(
      x, s.n_cols, rec_col + base + n_lb, [=] PSC_HD(i_t j) { return prop_ub_row[j] >= 0; });
    for_each_index(x, n_lb + n_ub, [=] PSC_HD(i_t i) {
      const i_t j         = rec_col[base + i];
      const bool upper    = i >= n_lb;
      rec_src[base + i]   = row_src[upper ? prop_ub_row[j] : prop_lb_row[j]];
      rec_coef[base + i]  = upper ? prop_ub_coef[j] : prop_lb_coef[j];
      rec_upper[base + i] = upper;
    });
    s.n_bnd_rec += n_lb + n_ub;
    s.n_src_rec += n_src;
    typename postsolve_t<i_t, f_t>::layer_t layer{};
    layer.bnd_begin = base;
    layer.bnd_end   = base + n_lb + n_ub;
    s.layers.push_back(layer);
  }

  stats.bounds_tightened += n_lb + n_ub;
  ++stats.propagation_sweeps;
  return (int64_t)n_lb + n_ub;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
