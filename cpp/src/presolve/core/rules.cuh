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

// What a walk over the entries of a row collects for the row rules.
template <typename i_t, typename f_t>
struct row_walk_t {
  f_t act_min;
  f_t act_max;
  f_t fixed;
  f_t last_a;
  f_t amax;
  f_t mag;
  i_t min_inf;
  i_t max_inf;
  i_t live;
  i_t last;
};

// Detection only: reads the frozen state and writes one tag per changed row.
// Removed columns count with their value, live ones with their bounds, entries in row order
// (a long row: piece by piece, see reduce_ranges).
template <typename X, typename i_t, typename f_t>
void detect_rows(state_t<X, i_t, f_t>& s, const options_t& options)
{
  auto v                  = s.view();
  const f_t inf           = std::numeric_limits<f_t>::infinity();
  const f_t feas_tol      = (f_t)options.feasibility_tolerance;
  const f_t implied_tol   = (f_t)options.implied_tolerance;
  const f_t min_coef      = (f_t)options.min_singleton_coefficient;
  const bool do_redundant = options.redundant_rows;
  const bool do_singleton = options.singleton_rows;
  const bool do_forcing   = options.forcing_rows;

  const uint8_t* row_claim = s.row_claim.data();
  const bool keep_scale    = s.propagate;
  f_t* row_amax            = s.row_amax.data();
  f_t* row_mag             = s.row_mag.data();
  using walk_t             = row_walk_t<i_t, f_t>;
  walk_t zero{};
  zero.last       = -1;
  const auto skip = [=] PSC_HD(i_t r) {
    return !v.row_alive[r] || !v.row_changed[r] || row_claim[r];
  };
  const auto step = [=] PSC_HD(walk_t & w, i_t k) {
    const i_t j = v.col_idx[k];
    const f_t a = v.val[k];
    if (!v.col_alive[j]) {
      w.fixed += a * v.col_value[j];
      return;
    }
    ++w.live;
    w.last                = j;
    w.last_a              = a;
    const f_t at_min      = a > 0 ? v.lb[j] : v.ub[j];
    const f_t at_max      = a > 0 ? v.ub[j] : v.lb[j];
    const bool min_finite = at_min > -inf && at_min < inf;
    const bool max_finite = at_max > -inf && at_max < inf;
    if (min_finite) {
      w.act_min += a * at_min;
    } else {
      ++w.min_inf;
    }
    if (max_finite) {
      w.act_max += a * at_max;
    } else {
      ++w.max_inf;
    }
    if (keep_scale) {
      const f_t low    = min_finite ? a * at_min : (f_t)0;
      const f_t high   = max_finite ? a * at_max : (f_t)0;
      const f_t m_low  = low < 0 ? -low : low;
      const f_t m_high = high < 0 ? -high : high;
      const f_t m_a    = a < 0 ? -a : a;
      w.mag += m_low > m_high ? m_low : m_high;
      if (m_a > w.amax) { w.amax = m_a; }
    }
  };
  const auto join = [=] PSC_HD(walk_t & w, const walk_t& later) {
    w.act_min += later.act_min;
    w.act_max += later.act_max;
    w.fixed += later.fixed;
    w.mag += later.mag;
    w.min_inf += later.min_inf;
    w.max_inf += later.max_inf;
    w.live += later.live;
    if (later.amax > w.amax) { w.amax = later.amax; }
    if (later.last >= 0) {
      w.last   = later.last;
      w.last_a = later.last_a;
    }
  };
  const auto done = [=] PSC_HD(i_t r, const walk_t& w) {
    v.row_changed[r]  = 0;
    const f_t act_min = w.act_min;
    const f_t act_max = w.act_max;
    const f_t fixed   = w.fixed;
    const i_t min_inf = w.min_inf;
    const i_t max_inf = w.max_inf;
    const i_t live    = w.live;
    const i_t last    = w.last;
    const f_t last_a  = w.last_a;
    if (keep_scale) {
      row_amax[r] = w.amax;
      row_mag[r]  = w.mag;
    }
    v.row_fixed[r] = fixed;
    v.act_min[r]   = act_min;
    v.act_max[r]   = act_max;
    v.min_inf[r]   = min_inf;
    v.max_inf[r]   = max_inf;
    v.row_live[r]  = live;
    v.sing_col[r]  = last;
    v.sing_coef[r] = last_a;

    const f_t lo = v.row_lo[r] - fixed;
    const f_t hi = v.row_hi[r] - fixed;

    const bool below = max_inf == 0 && act_max < lo - feas_tol * scale_of(lo);
    const bool above = min_inf == 0 && act_min > hi + feas_tol * scale_of(hi);
    const bool lo_implied =
      lo == -inf || (min_inf == 0 && act_min >= lo - implied_tol * scale_of(lo));
    const bool hi_implied =
      hi == inf || (max_inf == 0 && act_max <= hi + implied_tol * scale_of(hi));
    const f_t abs_a = last_a < 0 ? -last_a : last_a;

    uint8_t tag = ROW_NONE;
    if (below || above) {
      tag = ROW_INFEASIBLE;
    } else if (do_redundant && lo_implied && hi_implied) {
      tag = ROW_REDUNDANT;
    } else if (do_singleton && live == 1 && abs_a >= min_coef) {
      tag = ROW_SINGLETON;
    } else if (do_forcing && live > 0 && hi < inf && min_inf == 0 &&
               act_min >= hi - implied_tol * scale_of(hi)) {
      tag = ROW_FORCING_MIN;
    } else if (do_forcing && live > 0 && lo > -inf && max_inf == 0 &&
               act_max <= lo + implied_tol * scale_of(lo)) {
      tag = ROW_FORCING_MAX;
    }
    v.row_tag[r] = tag;
  };
  reduce_ranges(s.exec, s.row_pieces, s.n_rows, v.row_start, zero, skip, step, join, done);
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
  const i_t n_forcing = count_index_if(x, s.n_rows, [=] PSC_HD(i_t r) {
    return v.row_tag[r] == ROW_FORCING_MIN || v.row_tag[r] == ROW_FORCING_MAX;
  });
  if (n_singleton + n_redundant + n_forcing == 0) { return 0; }

  i_t n_bound_changes = 0;
  if (n_singleton + n_forcing > 0) {
    for_each_index(x, s.n_rows, [=] PSC_HD(i_t r) {
      if (v.row_tag[r] == ROW_SINGLETON) { v.col_tag[v.sing_col[r]] = COL_TOUCHED; }
      if (v.row_tag[r] == ROW_FORCING_MIN || v.row_tag[r] == ROW_FORCING_MAX) {
        for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
          if (v.col_alive[v.col_idx[k]]) { v.col_tag[v.col_idx[k]] = COL_TOUCHED; }
        }
      }
    });
    // One thread per column walks its rows in order, so the merge needs no atomics.
    for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
      if (v.col_tag[j] != COL_TOUCHED) { return; }
      f_t new_lb = v.lb[j];
      f_t new_ub = v.ub[j];
      for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
        const i_t r = v.row_idx[k];
        if (!v.row_alive[r]) { continue; }
        const f_t a = v.cval[k];
        if (v.row_tag[r] == ROW_FORCING_MIN || v.row_tag[r] == ROW_FORCING_MAX) {
          // The column goes to the bound that gives the row its forced activity.
          const bool to_lower = (v.row_tag[r] == ROW_FORCING_MIN) == (a > 0);
          if (to_lower) {
            if (v.lb[j] < new_ub) { new_ub = v.lb[j]; }
          } else {
            if (v.ub[j] > new_lb) { new_lb = v.ub[j]; }
          }
          continue;
        }
        if (v.row_tag[r] != ROW_SINGLETON) { continue; }
        const f_t lo = v.row_lo[r] - v.row_fixed[r];
        const f_t hi = v.row_hi[r] - v.row_fixed[r];
        const f_t pl = a > 0 ? lo / a : hi / a;
        const f_t pu = a > 0 ? hi / a : lo / a;
        if (pl > new_lb) { new_lb = pl; }
        if (pu < new_ub) { new_ub = pu; }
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
    for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
      if (v.col_tag[j] != COL_MOVED) { return; }
      v.col_tag[j]     = COL_NONE;
      v.col_changed[j] = 1;
      for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
        const i_t r = v.row_idx[k];
        if (v.row_alive[r]) { v.row_changed[r] = 1; }
      }
    });
  }

  const i_t base  = s.n_row_rec;
  const i_t count = copy_index_if(x, s.n_rows, s.rec_row.data() + base, [=] PSC_HD(i_t r) {
    return v.row_tag[r] == ROW_SINGLETON || v.row_tag[r] == ROW_REDUNDANT ||
           v.row_tag[r] == ROW_FORCING_MIN || v.row_tag[r] == ROW_FORCING_MAX;
  });
  cuopt_assert(count == n_singleton + n_redundant + n_forcing, "every tagged row gets one record");
  const bool dual    = s.dual;
  uint8_t* col_dirty = s.col_dirty.data();
  f_t* from_l        = s.rec_row_from_l.data();
  f_t* from_u        = s.rec_row_from_u.data();
  f_t* bound_l       = s.rec_row_bound_l.data();
  f_t* bound_u       = s.rec_row_bound_u.data();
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
    for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
      col_dirty[v.col_idx[k]] = 1;
    }
  });
  if (dual && n_forcing > 0) {
    // The entries of each forcing row in the columns alive now, for the dual postsolve.
    auto lengths    = x.template make<i_t>((size_t)count + 1);
    i_t* ln         = lengths.data();
    const auto kept = [=] PSC_HD(i_t i) {
      return v.rec_row_kind[base + i] == REC_ROW_FORCING_MIN ||
             v.rec_row_kind[base + i] == REC_ROW_FORCING_MAX;
    };
    for_each_index(x, count + 1, [=] PSC_HD(i_t i) {
      i_t n = 0;
      if (i < count && kept(i)) {
        const i_t r = v.rec_row[base + i];
        for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
          n += v.col_alive[v.col_idx[k]];
        }
      }
      ln[i] = n;
    });
    const i_t total = lengths_to_starts<X, i_t>(x, lengths);
    reserve_arena(s, total);
    const i_t at   = s.arena_size;
    i_t* arena_idx = s.arena_row.data();
    f_t* arena_val = s.arena_val.data();
    i_t* rec_begin = s.rec_row_begin.data();
    i_t* rec_end   = s.rec_row_end.data();
    for_each_index(x, count, [=] PSC_HD(i_t i) {
      i_t pos             = at + ln[i];
      rec_begin[base + i] = pos;
      if (kept(i)) {
        const i_t r = v.rec_row[base + i];
        for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
          const i_t q = v.col_idx[k];
          if (!v.col_alive[q]) { continue; }
          arena_idx[pos] = q;
          arena_val[pos] = v.val[k];
          ++pos;
        }
      }
      rec_end[base + i] = pos;
    });
    s.arena_size += total;
  } else if (dual) {
    i_t* rec_begin = s.rec_row_begin.data();
    i_t* rec_end   = s.rec_row_end.data();
    for_each_index(x, count, [=] PSC_HD(i_t i) {
      rec_begin[base + i] = 0;
      rec_end[base + i]   = 0;
    });
  }
  s.n_row_rec += count;
  s.layers.push_back({base, base + count, s.n_col_rec, s.n_col_rec});

  stats.rows_forcing += n_forcing;
  stats.rows_singleton += n_singleton;
  stats.rows_redundant += n_redundant;
  stats.bound_changes += n_bound_changes;
  return (int64_t)count + n_bound_changes;
}

// Columns whose bounds meet are tagged with their value.
template <typename X, typename i_t, typename f_t>
void tag_fixed_columns(state_t<X, i_t, f_t>& s, const options_t& options)
{
  auto v             = s.view();
  const f_t inf      = std::numeric_limits<f_t>::infinity();
  const f_t fix_tol  = (f_t)options.fix_tolerance;
  const f_t near_tol = (f_t)options.near_fix_tolerance;
  const bool enabled = options.fixed_columns;

  const uint8_t* col_claim = s.col_claim.data();
  for_each_index(s.exec, s.n_cols, [=] PSC_HD(i_t j) {
    if (!v.col_alive[j] || !v.col_changed[j] || col_claim[j]) { return; }
    v.col_changed[j]  = 0;
    const bool finite = v.lb[j] > -inf && v.ub[j] < inf;
    const f_t width   = v.ub[j] - v.lb[j];
    if (enabled && finite &&
        (width <= fix_tol * scale_of(v.lb[j]) || (!v.is_int[j] && width <= near_tol))) {
      v.col_value[j] = v.is_int[j] ? round(v.lb[j]) : v.lb[j];
      v.col_tag[j]   = COL_FIXED;
    }
  });
}

// The tagged columns leave with their value: those whose bounds met and those the dual
// argument fixed. Their part of each row is taken off the sides when the row is looked at
// again, in the row's own order.
template <typename X, typename i_t, typename f_t>
int64_t commit_fixed_columns(state_t<X, i_t, f_t>& s, stats_t& stats)
{
  const X& x = s.exec;
  auto v     = s.view();

  const i_t base  = s.n_col_rec;
  const i_t count = copy_index_if(
    x, s.n_cols, s.rec_col.data() + base, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_FIXED; });
  if (count == 0) { return 0; }
  if (s.dual) {
    // The entries of each column in the rows alive now, and its cost, for the dual postsolve.
    auto lengths = x.template make<i_t>((size_t)count + 1);
    i_t* ln      = lengths.data();
    for_each_index(x, count + 1, [=] PSC_HD(i_t i) {
      i_t n = 0;
      if (i < count) {
        const i_t j = v.rec_col[base + i];
        for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
          n += v.row_alive[v.row_idx[k]];
        }
      }
      ln[i] = n;
    });
    const i_t total = lengths_to_starts<X, i_t>(x, lengths);
    reserve_arena(s, total);
    const i_t at   = s.arena_size;
    i_t* arena_row = s.arena_row.data();
    f_t* arena_val = s.arena_val.data();
    i_t* begin     = s.rec_col_begin.data();
    i_t* end       = s.rec_col_end.data();
    f_t* saved     = s.rec_col_cost.data();
    for_each_index(x, count, [=] PSC_HD(i_t i) {
      const i_t j     = v.rec_col[base + i];
      i_t pos         = at + ln[i];
      begin[base + i] = pos;
      for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
        const i_t r = v.row_idx[k];
        if (!v.row_alive[r]) { continue; }
        arena_row[pos] = r;
        arena_val[pos] = v.cval[k];
        ++pos;
      }
      end[base + i]   = pos;
      saved[base + i] = v.cost[j];
    });
    s.arena_size += total;
  }
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t j               = v.rec_col[base + i];
    const f_t value           = v.col_value[j];
    v.rec_col_value[base + i] = value;
    v.col_value[j]            = value;
    v.col_alive[j]            = 0;
    v.col_tag[j]              = COL_NONE;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (v.row_alive[r]) { v.row_changed[r] = 1; }
    }
  });
  s.n_col_rec += count;
  s.layers.push_back({s.n_row_rec, s.n_row_rec, base, base + count});

  stats.cols_fixed += count;
  return count;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
