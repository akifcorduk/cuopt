/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/state.cuh>

#include <cmath>
#include <limits>

namespace cuopt::mathematical_optimization::presolve_core {

template <typename f_t>
PSC_HD inline f_t scale_of(f_t v)
{
  const f_t a = v < 0 ? -v : v;
  return a > 1 ? a : 1;
}

// One stretch of a row, entries in order.
template <typename i_t, typename f_t>
PSC_HD inline row_part_t<i_t, f_t> scan_row_part(const view_t<i_t, f_t>& v, i_t begin, i_t end)
{
  const f_t inf = std::numeric_limits<f_t>::infinity();
  row_part_t<i_t, f_t> part{0, 0, 0, 0, 0, 0, -1, 0};
  for (i_t k = begin; k < end; ++k) {
    const i_t j = v.col_idx[k];
    const f_t a = v.val[k];
    if (!v.col_alive[j]) {
      part.fixed += a * v.col_value[j];
      continue;
    }
    ++part.live;
    part.last        = j;
    part.last_a      = a;
    const f_t at_min = a > 0 ? v.lb[j] : v.ub[j];
    const f_t at_max = a > 0 ? v.ub[j] : v.lb[j];
    if (at_min > -inf && at_min < inf) {
      part.act_min += a * at_min;
    } else {
      ++part.min_inf;
    }
    if (at_max > -inf && at_max < inf) {
      part.act_max += a * at_max;
    } else {
      ++part.max_inf;
    }
  }
  return part;
}

// Stores the derived data of a row and tags it.
template <typename i_t, typename f_t>
PSC_HD inline void finish_row(const view_t<i_t, f_t>& v,
                              i_t r,
                              const row_part_t<i_t, f_t>& row,
                              f_t feas_tol,
                              f_t implied_tol,
                              f_t min_coef,
                              bool do_redundant,
                              bool do_singleton)
{
  const f_t inf  = std::numeric_limits<f_t>::infinity();
  v.row_fixed[r] = row.fixed;
  v.act_min[r]   = row.act_min;
  v.act_max[r]   = row.act_max;
  v.min_inf[r]   = row.min_inf;
  v.max_inf[r]   = row.max_inf;
  v.row_live[r]  = row.live;
  v.sing_col[r]  = row.last;
  v.sing_coef[r] = row.last_a;

  const f_t lo = v.row_lo[r] - row.fixed;
  const f_t hi = v.row_hi[r] - row.fixed;

  const bool below = row.max_inf == 0 && row.act_max < lo - feas_tol * scale_of(lo);
  const bool above = row.min_inf == 0 && row.act_min > hi + feas_tol * scale_of(hi);
  const bool lo_implied =
    lo == -inf || (row.min_inf == 0 && row.act_min >= lo - implied_tol * scale_of(lo));
  const bool hi_implied =
    hi == inf || (row.max_inf == 0 && row.act_max <= hi + implied_tol * scale_of(hi));
  const f_t abs_a = row.last_a < 0 ? -row.last_a : row.last_a;

  uint8_t tag = ROW_NONE;
  if (below || above) {
    tag = ROW_INFEASIBLE;
  } else if (do_redundant && lo_implied && hi_implied) {
    tag = ROW_REDUNDANT;
  } else if (do_singleton && row.live == 1 && abs_a >= min_coef) {
    tag = ROW_SINGLETON;
  }
  v.row_tag[r] = tag;
}

// Detection only: reads the frozen state and writes one tag per changed row.
// Removed columns count with their value, live ones with their bounds, entries in row order.
// With blocks, every block of a changed row is added up by its own thread and the row adds its
// block sums in order.
template <typename X, typename i_t, typename f_t>
void detect_rows(state_t<X, i_t, f_t>& s, const options_t& options)
{
  auto v                   = s.view();
  const f_t feas_tol       = (f_t)options.feasibility_tolerance;
  const f_t implied_tol    = (f_t)options.implied_tolerance;
  const f_t min_coef       = (f_t)options.min_singleton_coefficient;
  const bool do_redundant  = options.redundant_rows;
  const bool do_singleton  = options.singleton_rows;
  const uint8_t* row_claim = s.row_claim.data();

  const i_t block             = s.block_size();
  const i_t* first            = s.row_block_start.data();
  const i_t* block_row        = s.block_row.data();
  const i_t* block_begin      = s.block_begin.data();
  row_part_t<i_t, f_t>* parts = s.block_part.data();
  for_each_index(s.exec, (i_t)s.block_row.size(), [=] PSC_HD(i_t b) {
    const i_t r = block_row[b];
    if (!v.row_alive[r] || !v.row_changed[r] || row_claim[r]) { return; }
    const i_t begin = block_begin[b];
    parts[b]        = scan_row_part(v, begin, block_end(begin, v.row_start[r + 1], block));
  });
  for_each_index(s.exec, s.n_rows, [=] PSC_HD(i_t r) {
    if (!v.row_alive[r] || !v.row_changed[r] || row_claim[r]) { return; }
    v.row_changed[r]         = 0;
    row_part_t<i_t, f_t> row = parts[first[r]];
    for (i_t b = first[r] + 1; b < first[r + 1]; ++b) {
      row.fixed += parts[b].fixed;
      row.act_min += parts[b].act_min;
      row.act_max += parts[b].act_max;
      row.min_inf += parts[b].min_inf;
      row.max_inf += parts[b].max_inf;
      row.live += parts[b].live;
      if (parts[b].live > 0) {
        row.last   = parts[b].last;
        row.last_a = parts[b].last_a;
      }
    }
    finish_row(v, r, row, feas_tol, implied_tol, min_coef, do_redundant, do_singleton);
  });
}

// Commit of the row findings: bounds from singleton rows merge per column (the largest lower
// and the smallest upper bound win), the tagged rows leave, their records form one layer.
// Returns the number of changes, or -1 when a column's bounds cross.
template <typename X, typename i_t, typename f_t>
int64_t commit_rows(state_t<X, i_t, f_t>& s, const options_t& options, stats_t& stats)
{
  const X& x         = s.exec;
  auto v             = s.view();
  const f_t feas_tol = (f_t)options.feasibility_tolerance;
  const f_t int_tol  = (f_t)options.integrality_tolerance;

  const i_t n_singleton =
    count_index_if(x, s.n_rows, [=] PSC_HD(i_t r) { return v.row_tag[r] == ROW_SINGLETON; });
  const i_t n_redundant =
    count_index_if(x, s.n_rows, [=] PSC_HD(i_t r) { return v.row_tag[r] == ROW_REDUNDANT; });
  if (n_singleton + n_redundant == 0) { return 0; }

  i_t n_bound_changes = 0;
  if (n_singleton > 0) {
    for_each_index(x, s.n_rows, [=] PSC_HD(i_t r) {
      if (v.row_tag[r] == ROW_SINGLETON) { v.col_tag[v.sing_col[r]] = COL_TOUCHED; }
    });
    // The bounds the singleton rows give to a column: one thread per block of the column
    // finds the tightest of its part, then the column takes the tightest of its blocks. A
    // minimum or maximum does not depend on the order.
    const f_t inf           = std::numeric_limits<f_t>::infinity();
    const i_t block         = s.block_size();
    const i_t n_cblocks     = (i_t)s.cblock_col.size();
    const i_t* cfirst       = s.col_block_start.data();
    const i_t* cblock_col   = s.cblock_col.data();
    const i_t* cblock_begin = s.cblock_begin.data();
    auto part_lb            = x.template make<f_t>(n_cblocks);
    auto part_ub            = x.template make<f_t>(n_cblocks);
    f_t* plb                = part_lb.data();
    f_t* pub                = part_ub.data();
    for_each_index(x, n_cblocks, [=] PSC_HD(i_t b) {
      const i_t j = cblock_col[b];
      if (v.col_tag[j] != COL_TOUCHED) { return; }
      f_t best_lb   = -inf;
      f_t best_ub   = inf;
      const i_t end = block_end(cblock_begin[b], v.col_start[j + 1], block);
      for (i_t k = cblock_begin[b]; k < end; ++k) {
        const i_t r = v.row_idx[k];
        if (!v.row_alive[r] || v.row_tag[r] != ROW_SINGLETON) { continue; }
        const f_t a  = v.cval[k];
        const f_t lo = v.row_lo[r] - v.row_fixed[r];
        const f_t hi = v.row_hi[r] - v.row_fixed[r];
        const f_t pl = a > 0 ? lo / a : hi / a;
        const f_t pu = a > 0 ? hi / a : lo / a;
        if (pl > best_lb) { best_lb = pl; }
        if (pu < best_ub) { best_ub = pu; }
      }
      plb[b] = best_lb;
      pub[b] = best_ub;
    });
    for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
      if (v.col_tag[j] != COL_TOUCHED) { return; }
      f_t new_lb = v.lb[j];
      f_t new_ub = v.ub[j];
      for (i_t b = cfirst[j]; b < cfirst[j + 1]; ++b) {
        if (plb[b] > new_lb) { new_lb = plb[b]; }
        if (pub[b] < new_ub) { new_ub = pub[b]; }
      }
      if (v.is_int[j]) {
        new_lb = ceil(new_lb - int_tol);
        new_ub = floor(new_ub + int_tol);
      }
      uint8_t tag = COL_NONE;
      if (new_lb > new_ub) {
        const f_t scale = scale_of(new_lb) > scale_of(new_ub) ? scale_of(new_lb) : scale_of(new_ub);
        if (new_lb - new_ub > feas_tol * scale) {
          tag = COL_INFEASIBLE;
        } else {
          new_ub = new_lb;
        }
      }
      if (tag == COL_NONE && (new_lb != v.lb[j] || new_ub != v.ub[j])) {
        v.lb[j] = new_lb;
        v.ub[j] = new_ub;
        tag     = COL_MOVED;
      }
      v.col_tag[j] = tag;
    });
    const i_t bad =
      first_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_INFEASIBLE; });
    if (bad < s.n_cols) {
      stats.infeasible_col = bad;
      return -1;
    }
    n_bound_changes =
      count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_MOVED; });
    // The rows of a column whose bounds moved are looked at again.
    mark_rows_of_columns(s, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_MOVED; });
    for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
      if (v.col_tag[j] != COL_MOVED) { return; }
      v.col_tag[j]     = COL_NONE;
      v.col_changed[j] = 1;
    });
  }

  const i_t base  = s.n_row_rec;
  const i_t count = copy_index_if(x, s.n_rows, s.rec_row.data() + base, [=] PSC_HD(i_t r) {
    return v.row_tag[r] == ROW_SINGLETON || v.row_tag[r] == ROW_REDUNDANT;
  });
  cuopt_assert(count == n_singleton + n_redundant, "every tagged row gets one record");
  const bool dual = s.dual;
  f_t* from_l     = s.rec_row_from_l.data();
  f_t* from_u     = s.rec_row_from_u.data();
  f_t* bound_l    = s.rec_row_bound_l.data();
  f_t* bound_u    = s.rec_row_bound_u.data();
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t r              = v.rec_row[base + i];
    v.rec_row_kind[base + i] = v.row_tag[r];
    v.rec_row_col[base + i]  = v.sing_col[r];
    v.rec_row_coef[base + i] = v.sing_coef[r];
    v.rec_row_lo[base + i]   = v.row_lo[r] - v.row_fixed[r];
    v.rec_row_hi[base + i]   = v.row_hi[r] - v.row_fixed[r];
    if (dual) {
      const f_t a          = v.sing_coef[r];
      const f_t lo         = v.row_lo[r] - v.row_fixed[r];
      const f_t hi         = v.row_hi[r] - v.row_fixed[r];
      const bool singleton = v.row_tag[r] == ROW_SINGLETON;
      from_l[base + i]     = singleton ? (a > 0 ? lo / a : hi / a) : 0;
      from_u[base + i]     = singleton ? (a > 0 ? hi / a : lo / a) : 0;
      bound_l[base + i]    = singleton ? v.lb[v.sing_col[r]] : 0;
      bound_u[base + i]    = singleton ? v.ub[v.sing_col[r]] : 0;
    }
    v.row_alive[r] = 0;
    v.row_tag[r]   = ROW_NONE;
  });
  s.n_row_rec += count;
  s.layers.push_back({base, base + count, s.n_col_rec, s.n_col_rec});

  stats.rows_singleton += n_singleton;
  stats.rows_redundant += n_redundant;
  stats.bound_changes += n_bound_changes;
  return (int64_t)count + n_bound_changes;
}

// Columns whose bounds meet leave with their value. Their part of each row is taken off the
// sides when the row is looked at again, in the row's own order.
template <typename X, typename i_t, typename f_t>
int64_t commit_fixed_columns(state_t<X, i_t, f_t>& s, const options_t& options, stats_t& stats)
{
  const X& x         = s.exec;
  auto v             = s.view();
  const f_t inf      = std::numeric_limits<f_t>::infinity();
  const f_t fix_tol  = (f_t)options.fix_tolerance;
  const bool enabled = options.fixed_columns;

  const uint8_t* col_claim = s.col_claim.data();
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (!v.col_alive[j] || !v.col_changed[j] || col_claim[j]) { return; }
    v.col_changed[j]  = 0;
    const bool finite = v.lb[j] > -inf && v.ub[j] < inf;
    if (enabled && finite && v.ub[j] - v.lb[j] <= fix_tol * scale_of(v.lb[j])) {
      v.col_tag[j] = COL_FIXED;
    }
  });

  const i_t base  = s.n_col_rec;
  const i_t count = copy_index_if(
    x, s.n_cols, s.rec_col.data() + base, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_FIXED; });
  if (count == 0) { return 0; }
  if (s.dual) {
    // The entries of each column in the rows alive now, and its cost, for the dual postsolve:
    // counted per block of a column, placed by a scan over the blocks, written per block.
    const i_t block         = s.block_size();
    const i_t n_cblocks     = (i_t)s.cblock_col.size();
    const i_t* cfirst       = s.col_block_start.data();
    const i_t* cblock_col   = s.cblock_col.data();
    const i_t* cblock_begin = s.cblock_begin.data();
    auto counts             = x.template make<i_t>((size_t)n_cblocks + 1);
    i_t* cnt                = counts.data();
    for_each_index(x, n_cblocks + 1, [=] PSC_HD(i_t b) {
      i_t n = 0;
      if (b < n_cblocks && v.col_tag[cblock_col[b]] == COL_FIXED) {
        const i_t j   = cblock_col[b];
        const i_t end = block_end(cblock_begin[b], v.col_start[j + 1], block);
        for (i_t k = cblock_begin[b]; k < end; ++k) {
          n += v.row_alive[v.row_idx[k]];
        }
      }
      cnt[b] = n;
    });
    const i_t total = lengths_to_starts<X, i_t>(x, counts);
    reserve_arena(s, total);
    const i_t at   = s.arena_size;
    i_t* arena_row = s.arena_row.data();
    f_t* arena_val = s.arena_val.data();
    i_t* begin     = s.rec_col_begin.data();
    i_t* end       = s.rec_col_end.data();
    f_t* saved     = s.rec_col_cost.data();
    for_each_index(x, n_cblocks, [=] PSC_HD(i_t b) {
      const i_t j = cblock_col[b];
      if (v.col_tag[j] != COL_FIXED) { return; }
      i_t pos        = at + cnt[b];
      const i_t stop = block_end(cblock_begin[b], v.col_start[j + 1], block);
      for (i_t k = cblock_begin[b]; k < stop; ++k) {
        const i_t r = v.row_idx[k];
        if (!v.row_alive[r]) { continue; }
        arena_row[pos] = r;
        arena_val[pos] = v.cval[k];
        ++pos;
      }
    });
    for_each_index(x, count, [=] PSC_HD(i_t i) {
      const i_t j     = v.rec_col[base + i];
      begin[base + i] = at + cnt[cfirst[j]];
      end[base + i]   = at + cnt[cfirst[j + 1]];
      saved[base + i] = v.cost[j];
    });
    s.arena_size += total;
  }
  mark_rows_of_columns(s, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_FIXED; });
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t j               = v.rec_col[base + i];
    const f_t value           = v.is_int[j] ? round(v.lb[j]) : v.lb[j];
    v.rec_col_value[base + i] = value;
    v.col_value[j]            = value;
    v.col_alive[j]            = 0;
    v.col_tag[j]              = COL_NONE;
  });
  s.n_col_rec += count;
  s.layers.push_back({s.n_row_rec, s.n_row_rec, base, base + count});

  stats.cols_fixed += count;
  return count;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
