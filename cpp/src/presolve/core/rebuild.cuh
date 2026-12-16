/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/columns.cuh>
#include <presolve/core/duplicate.cuh>
#include <presolve/core/store.cuh>

namespace cuopt::mathematical_optimization::presolve_core {

// The rebuild applies every pending substitution at once and drops the entries of removed rows
// and columns. Rows and columns keep their index; a removed one is left empty.
//
//   1. The bounds and the cost of a column that leaves move onto its target.
//   2. Every live row is written again: an entry on a column that leaves becomes an entry on its
//      target, and the constant part comes off the row's sides, as does the part of removed
//      columns.
//   3. The entries are sorted by row and column; entries that meet in one position are added in
//      that order and dropped when they cancel.
//   4. The column view is built from the rows.
//   5. The substitutions are written to the log as one layer and the claims are cleared.
//
// A column that takes the place of an inequality row (CLAIM_SLACK) stays: it gets the row's
// sides as bounds, its cost and entries are divided by its entry in the row, and each of its
// entries is written a second time on the target.
//
// What a row gives up at a rebuild: the constant part that comes off its sides, and whether any
// of its entries moved.
template <typename f_t>
struct row_shift_t {
  f_t shift;
  int touched;
};

// Returns false when the bounds of a target column cross.
template <typename X, typename i_t, typename f_t>
bool rebuild(state_t<X, i_t, f_t>& s, const options_t& options, stats_t& stats)
{
  const X& x           = s.exec;
  auto v               = s.view();
  const i_t n_rows     = s.n_rows;
  const i_t n_cols     = s.n_cols;
  const f_t feas_tol   = (f_t)options.feasibility_tolerance;
  const f_t int_tol    = (f_t)options.integrality_tolerance;
  const f_t cancel_tol = (f_t)options.cancel_tolerance;
  uint8_t* row_claim   = s.row_claim.data();
  uint8_t* col_claim   = s.col_claim.data();
  uint8_t* col_dirty   = s.col_dirty.data();
  const i_t* cand_x    = s.cand_x.data();
  const i_t* cand_y    = s.cand_y.data();
  const i_t* cand_x2   = s.cand_x2.data();
  const i_t* cand_y2   = s.cand_y2.data();
  const f_t* cand_c    = s.cand_c.data();
  const f_t* cand_a    = s.cand_a.data();
  const f_t* cand_b    = s.cand_b.data();
  const f_t* cand_hi   = s.cand_hi.data();
  const i_t* sub_y     = s.sub_y.data();
  const f_t* sub_mul   = s.sub_mul.data();
  const f_t* sub_const = s.sub_const.data();
  f_t* cost            = s.cost.data();
  f_t* row_lo          = s.row_lo.data();
  f_t* row_hi          = s.row_hi.data();

  // The records of the substitutions are written first: they keep what the columns are before
  // the rebuild changes them.
  const i_t base  = s.n_sub_rec;
  i_t* rec_row    = s.rec_sub_row.data();
  i_t* rec_x      = s.rec_sub_x.data();
  i_t* rec_y      = s.rec_sub_y.data();
  f_t* rec_c      = s.rec_sub_c.data();
  f_t* rec_a      = s.rec_sub_a.data();
  f_t* rec_b      = s.rec_sub_b.data();
  i_t* rec_x2     = s.rec_sub_x2.data();
  i_t* rec_y2     = s.rec_sub_y2.data();
  f_t* rec_cost2  = s.rec_sub_cost2.data();
  const i_t count = copy_index_if(
    x, n_rows, rec_row + base, [=] PSC_HD(i_t r) { return v.row_alive[r] && row_claim[r]; });
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t r         = rec_row[base + i];
    rec_x[base + i]     = cand_x[r];
    rec_y[base + i]     = cand_y[r];
    rec_c[base + i]     = cand_c[r];
    rec_a[base + i]     = cand_a[r];
    rec_b[base + i]     = cand_b[r];
    rec_x2[base + i]    = cand_x2[r];
    rec_y2[base + i]    = cand_y2[r];
    rec_cost2[base + i] = cand_x2[r] >= 0 ? cost[cand_x2[r]] : (f_t)0;
  });
  if (s.dual && count > 0) {
    // For the dual postsolve: the leaving column's entries outside its equation, its cost,
    // and the bounds of both columns as they are now.
    auto lengths = x.template make<i_t>((size_t)count + 1);
    i_t* ln      = lengths.data();
    for_each_index(x, count + 1, [=] PSC_HD(i_t i) {
      i_t n = 0;
      if (i < count && cand_x2[rec_row[base + i]] != SUB_ROW_SLACK) {
        const i_t r = rec_row[base + i];
        const i_t j = cand_x[r];
        for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
          const i_t q = v.row_idx[k];
          n += v.row_alive[q] && q != r;
        }
      }
      ln[i] = n;
    });
    const i_t total = lengths_to_starts<X, i_t>(x, lengths);
    reserve_arena(s, total);
    const i_t at   = s.arena_size;
    i_t* arena_row = s.arena_row.data();
    f_t* arena_val = s.arena_val.data();
    i_t* begin     = s.rec_sub_begin.data();
    i_t* end       = s.rec_sub_end.data();
    f_t* saved     = s.rec_sub_cost.data();
    f_t* from_l    = s.rec_sub_from_l.data();
    f_t* from_u    = s.rec_sub_from_u.data();
    for_each_index(x, count, [=] PSC_HD(i_t i) {
      const i_t r     = rec_row[base + i];
      const i_t j     = cand_x[r];
      i_t pos         = at + ln[i];
      begin[base + i] = pos;
      if (cand_x2[r] == SUB_ROW_SLACK) {
        end[base + i]    = pos;
        saved[base + i]  = cost[j];
        from_l[base + i] = 0;
        from_u[base + i] = 0;
        return;
      }
      for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
        const i_t q = v.row_idx[k];
        if (!v.row_alive[q] || q == r) { continue; }
        arena_row[pos] = q;
        arena_val[pos] = v.cval[k];
        ++pos;
      }
      end[base + i]    = pos;
      saved[base + i]  = cost[j];
      const f_t e0     = (cand_b[r] - cand_c[r] * v.lb[j]) / cand_a[r];
      const f_t e1     = (cand_b[r] - cand_c[r] * v.ub[j]) / cand_a[r];
      from_l[base + i] = e0 < e1 ? e0 : e1;
      from_u[base + i] = e0 < e1 ? e1 : e0;
    });
    s.arena_size += total;
  }

  // 1. Bounds and cost onto the targets. One thread per target walks its rows in order.
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    if (col_claim[j] != CLAIM_TARGET) { return; }
    f_t new_lb   = v.lb[j];
    f_t new_ub   = v.ub[j];
    f_t new_cost = cost[j];
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r] || !row_claim[r]) { continue; }
      if (cand_y[r] == j) {
        const i_t cx = cand_x[r];
        if (cand_x2[r] != SUB_ROW_SLACK) {
          const f_t e0 = (cand_b[r] - cand_c[r] * v.lb[cx]) / cand_a[r];
          const f_t e1 = (cand_b[r] - cand_c[r] * v.ub[cx]) / cand_a[r];
          const f_t pl = e0 < e1 ? e0 : e1;
          const f_t pu = e0 < e1 ? e1 : e0;
          if (pl > new_lb) { new_lb = pl; }
          if (pu < new_ub) { new_ub = pu; }
        }
        new_cost += cost[cx] * sub_mul[cx];
      } else if (cand_y2[r] == j) {
        // The second column of a pair that leaves is set equal to this one.
        const i_t cx = cand_x2[r];
        if (v.lb[cx] > new_lb) { new_lb = v.lb[cx]; }
        if (v.ub[cx] < new_ub) { new_ub = v.ub[cx]; }
        new_cost += cost[cx];
      }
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
    cost[j]      = new_cost;
    v.col_tag[j] = tag;
  });
  const i_t bad =
    first_index_if(x, n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_INFEASIBLE; });
  if (bad < n_cols) {
    stats.infeasible_col = bad;
    return false;
  }
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    if (v.col_tag[j] != COL_MOVED) { return; }
    v.col_tag[j]     = COL_NONE;
    v.col_changed[j] = 1;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (v.row_alive[r]) { v.row_changed[r] = 1; }
    }
  });

  if (s.dual && count > 0) {
    // The bounds of each target after the move, for the dual postsolve.
    f_t* target_l = s.rec_sub_target_l.data();
    f_t* target_u = s.rec_sub_target_u.data();
    for_each_index(x, count, [=] PSC_HD(i_t i) {
      const i_t t        = cand_y[rec_row[base + i]];
      target_l[base + i] = v.lb[t];
      target_u[base + i] = v.ub[t];
    });
  }

  // The objective offset takes the constant part of the columns that leave and the value of
  // the removed columns. After that these columns carry no cost.
  s.obj_offset += blocked_sum<X, i_t, f_t>(x, n_cols, [=] PSC_HD(i_t j) -> f_t {
    if (col_claim[j] == CLAIM_LEAVES) { return cost[j] * sub_const[j]; }
    return v.col_alive[j] ? (f_t)0 : cost[j] * v.col_value[j];
  });

  // A column that takes the place of its row: the row's sides are its bounds.
  const i_t n_slack = count_index_if(
    x, count, [=] PSC_HD(i_t i) { return cand_x2[rec_row[base + i]] == SUB_ROW_SLACK; });
  if (n_slack > 0) {
    for_each_index(x, count, [=] PSC_HD(i_t i) {
      const i_t r = rec_row[base + i];
      if (cand_x2[r] != SUB_ROW_SLACK) { return; }
      const i_t j = cand_x[r];
      v.lb[j]     = cand_b[r];
      v.ub[j]     = cand_hi[r];
      cost[j] *= sub_const[j];
      v.col_changed[j] = 1;
    });
  }

  // Every pending merge gets a new column at the end. Its bounds are the sum of the two
  // ranges and its cost the cost of the column whose entries it takes.
  const i_t n_merge  = s.n_merge_pending;
  auto merge_rank    = x.template make<i_t>((size_t)n_cols + 1);
  auto merged_lb     = x.template make<f_t>(n_merge);
  auto merged_ub     = x.template make<f_t>(n_merge);
  auto merged_cost   = x.template make<f_t>(n_merge);
  auto merged_int    = x.template make<uint8_t>(n_merge);
  const i_t mrg_base = s.n_mrg_rec;
  if (n_merge > 0) {
    x.resize(s.rec_mrg_j, (size_t)mrg_base + n_merge);
    x.resize(s.rec_mrg_k, (size_t)mrg_base + n_merge);
    x.resize(s.rec_mrg_z, (size_t)mrg_base + n_merge);
    x.resize(s.rec_mrg_lambda, (size_t)mrg_base + n_merge);
    x.resize(s.rec_mrg_lj, (size_t)mrg_base + n_merge);
    x.resize(s.rec_mrg_uj, (size_t)mrg_base + n_merge);
    x.resize(s.rec_mrg_lk, (size_t)mrg_base + n_merge);
    x.resize(s.rec_mrg_uk, (size_t)mrg_base + n_merge);
    i_t* rank                = merge_rank.data();
    i_t* target_of           = s.sub_y.data();
    const i_t* merge_partner = s.merge_partner.data();
    const f_t* merge_lambda  = s.merge_lambda.data();
    f_t* mlb                 = merged_lb.data();
    f_t* mub                 = merged_ub.data();
    f_t* mcost               = merged_cost.data();
    uint8_t* mint            = merged_int.data();
    i_t* rj                  = s.rec_mrg_j.data();
    i_t* rk                  = s.rec_mrg_k.data();
    i_t* rz                  = s.rec_mrg_z.data();
    f_t* rlambda             = s.rec_mrg_lambda.data();
    f_t* rlj                 = s.rec_mrg_lj.data();
    f_t* ruj                 = s.rec_mrg_uj.data();
    f_t* rlk                 = s.rec_mrg_lk.data();
    f_t* ruk                 = s.rec_mrg_uk.data();
    for_each_index(x, n_cols + 1, [=] PSC_HD(i_t j) {
      rank[j] = j < n_cols && col_claim[j] == CLAIM_MERGE_KEEP;
    });
    lengths_to_starts<X, i_t>(x, merge_rank);
    for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
      if (col_claim[j] != CLAIM_MERGE_KEEP) { return; }
      const i_t i           = rank[j];
      const i_t k           = merge_partner[j];
      const f_t lambda      = merge_lambda[j];
      target_of[j]          = n_cols + i;
      mlb[i]                = v.lb[j] + lambda * (lambda > 0 ? v.lb[k] : v.ub[k]);
      mub[i]                = v.ub[j] + lambda * (lambda > 0 ? v.ub[k] : v.lb[k]);
      mcost[i]              = cost[j];
      mint[i]               = v.is_int[j];
      rj[mrg_base + i]      = j;
      rk[mrg_base + i]      = k;
      rz[mrg_base + i]      = n_cols + i;
      rlambda[mrg_base + i] = lambda;
      rlj[mrg_base + i]     = v.lb[j];
      ruj[mrg_base + i]     = v.ub[j];
      rlk[mrg_base + i]     = v.lb[k];
      ruk[mrg_base + i]     = v.ub[k];
    });
  }

  // 2. The rows are written again.
  auto start = x.template make<i_t>((size_t)n_rows + 1);
  i_t* st    = start.data();
  // The entries one old entry is written as.
  const auto written = [=] PSC_HD(i_t k) -> i_t {
    const i_t j = v.col_idx[k];
    if (!v.col_alive[j] || col_claim[j] == CLAIM_MERGE_DROP) { return 0; }
    return col_claim[j] == CLAIM_SLACK ? 2 : 1;
  };
  const auto leaves = [=] PSC_HD(i_t r) { return !v.row_alive[r] || row_claim[r]; };
  for_each_index(x, n_rows + 1, [=] PSC_HD(i_t r) { st[r] = 0; });
  reduce_ranges(
    x,
    s.row_pieces,
    n_rows,
    v.row_start,
    (i_t)0,
    leaves,
    [=] PSC_HD(i_t & n, i_t k) { n += written(k); },
    [=] PSC_HD(i_t & n, const i_t& later) { n += later; },
    [=] PSC_HD(i_t r, const i_t& n) { st[r] = n; });
  const i_t n_written = lengths_to_starts<X, i_t>(x, start);
  auto piece_start    = piece_offsets(x, s.row_pieces, v.row_start, written);
  const i_t* ps       = piece_start.data();

  auto keys    = x.template make<uint64_t>(n_written);
  auto values  = x.template make<f_t>(n_written);
  uint64_t* ky = keys.data();
  f_t* vl      = values.data();
  for_each_piece(
    x, s.row_pieces, n_rows, v.row_start, [=] PSC_HD(i_t r, i_t begin, i_t end, i_t piece) {
      if (!v.row_alive[r] || row_claim[r]) { return; }
      i_t pos = st[r] + (piece < 0 ? 0 : ps[piece]);
      for (i_t k = begin; k < end; ++k) {
        const i_t j = v.col_idx[k];
        const f_t a = v.val[k];
        if (!v.col_alive[j] || col_claim[j] == CLAIM_MERGE_DROP) { continue; }
        i_t target = j;
        f_t value  = a;
        if (col_claim[j] == CLAIM_LEAVES) {
          target = sub_y[j];
          value  = a * sub_mul[j];
        } else if (col_claim[j] == CLAIM_SLACK) {
          ky[pos] = ((uint64_t)(uint32_t)r << 32) | (uint32_t)sub_y[j];
          vl[pos] = a * sub_mul[j];
          ++pos;
          value = a * sub_const[j];
        } else if (col_claim[j] == CLAIM_MERGE_KEEP) {
          target = sub_y[j];
        }
        ky[pos] = ((uint64_t)(uint32_t)r << 32) | (uint32_t)target;
        vl[pos] = value;
        ++pos;
      }
    });
  using shift_t = row_shift_t<f_t>;
  reduce_ranges(
    x,
    s.row_pieces,
    n_rows,
    v.row_start,
    shift_t{0, 0},
    leaves,
    [=] PSC_HD(shift_t & w, i_t k) {
      const i_t j = v.col_idx[k];
      const f_t a = v.val[k];
      if (!v.col_alive[j]) {
        w.shift += a * v.col_value[j];
      } else if (col_claim[j] == CLAIM_LEAVES) {
        w.shift += a * sub_const[j];
        w.touched = 1;
      } else if (col_claim[j] == CLAIM_MERGE_DROP || col_claim[j] == CLAIM_SLACK ||
                 col_claim[j] == CLAIM_MERGE_KEEP) {
        w.touched = 1;
      }
    },
    [=] PSC_HD(shift_t & w, const shift_t& later) {
      w.shift += later.shift;
      w.touched |= later.touched;
    },
    [=] PSC_HD(i_t r, const shift_t& w) {
      row_lo[r] -= w.shift;
      row_hi[r] -= w.shift;
      v.row_fixed[r] = 0;
      if (w.touched) { v.row_changed[r] = 1; }
    });

  // 3. Sort by row and column; add what meets in one position.
  stable_sort_by_key(x, ky, (size_t)n_written, vl);
  auto keep = x.template make<i_t>((size_t)n_written + 1);
  i_t* kp   = keep.data();
  for_each_index(x, n_written + 1, [=] PSC_HD(i_t p) {
    if (p == n_written || (p > 0 && ky[p] == ky[p - 1])) {
      kp[p] = 0;
      return;
    }
    f_t sum     = vl[p];
    f_t largest = sum < 0 ? -sum : sum;
    i_t q       = p + 1;
    while (q < n_written && ky[q] == ky[p]) {
      const f_t term = vl[q];
      const f_t mag  = term < 0 ? -term : term;
      sum += term;
      if (mag > largest) { largest = mag; }
      ++q;
    }
    const f_t mag = sum < 0 ? -sum : sum;
    vl[p]         = sum;
    kp[p]         = q == p + 1 || mag > cancel_tol * largest;
  });
  const i_t new_nnz = lengths_to_starts<X, i_t>(x, keep);

  auto new_start   = x.template make<i_t>((size_t)n_rows + 1);
  auto new_col_idx = x.template make<i_t>(new_nnz);
  auto new_val     = x.template make<f_t>(new_nnz);
  auto new_keys    = x.template make<uint64_t>(new_nnz);
  i_t* ns          = new_start.data();
  i_t* nci         = new_col_idx.data();
  f_t* nv          = new_val.data();
  uint64_t* nk     = new_keys.data();
  for_each_index(x, n_written, [=] PSC_HD(i_t p) {
    if (kp[p + 1] == kp[p]) { return; }
    nk[kp[p]]  = ky[p];
    nci[kp[p]] = (i_t)(uint32_t)ky[p];
    nv[kp[p]]  = vl[p];
  });
  for_each_index(x, n_rows + 1, [=] PSC_HD(i_t r) {
    const uint64_t first = (uint64_t)(uint32_t)r << 32;
    i_t lo               = 0;
    i_t hi               = new_nnz;
    while (lo < hi) {
      const i_t mid = lo + (hi - lo) / 2;
      if (nk[mid] < first) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    ns[r] = lo;
  });

  // 5. The rows of the substitutions go, then the claims.
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t r    = rec_row[base + i];
    v.row_alive[r] = 0;
    row_claim[r]   = 0;
  });
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    if (col_claim[j] == CLAIM_LEAVES || col_claim[j] == CLAIM_MERGE_KEEP ||
        col_claim[j] == CLAIM_MERGE_DROP) {
      v.col_alive[j] = 0;
      v.col_value[j] = 0;
    }
    if (!v.col_alive[j]) { cost[j] = 0; }
    col_claim[j] = CLAIM_NONE;
    col_dirty[j] = 1;
  });
  s.n_sub_rec += count;
  typename postsolve_t<i_t, f_t>::layer_t layer{};
  layer.sub_begin = base;
  layer.sub_end   = base + count;
  layer.mrg_begin = mrg_base;
  layer.mrg_end   = mrg_base + n_merge;
  s.layers.push_back(layer);
  s.n_pending       = 0;
  s.n_merge_pending = 0;
  s.n_mrg_rec += n_merge;

  // The added columns take their place after the existing ones.
  const i_t n_cols_new = n_cols + n_merge;
  if (n_merge > 0) {
    grow_columns(s, n_cols_new);
    auto w               = s.view();
    f_t* new_cost        = s.cost.data();
    uint8_t* new_is_int  = s.is_int.data();
    uint8_t* new_claim   = s.col_claim.data();
    uint8_t* new_dirty   = s.col_dirty.data();
    var_t* new_types     = s.types.data();
    const bool has_types = s.has_types;
    const f_t* mlb       = merged_lb.data();
    const f_t* mub       = merged_ub.data();
    const f_t* mcost     = merged_cost.data();
    const uint8_t* mint  = merged_int.data();
    for_each_index(x, n_merge, [=] PSC_HD(i_t i) {
      const i_t z      = n_cols + i;
      w.lb[z]          = mlb[i];
      w.ub[z]          = mub[i];
      new_cost[z]      = mcost[i];
      new_is_int[z]    = mint[i];
      w.col_alive[z]   = 1;
      w.col_value[z]   = 0;
      w.col_changed[z] = 1;
      w.col_tag[z]     = COL_NONE;
      new_claim[z]     = CLAIM_NONE;
      new_dirty[z]     = 1;
      if (has_types) { new_types[z] = mint[i] ? var_t::INTEGER : var_t::CONTINUOUS; }
    });
  }

  // 4. The new rows replace the old ones and the column view follows.
  s.row_start  = std::move(new_start);
  s.col_idx    = std::move(new_col_idx);
  s.val        = std::move(new_val);
  s.nnz        = new_nnz;
  s.row_pieces = cut_ranges<X, i_t>(x, n_rows, s.row_start.data());
  transpose<X, i_t, f_t>(x,
                         n_rows,
                         n_cols_new,
                         new_nnz,
                         s.row_start.data(),
                         s.col_idx.data(),
                         s.val.data(),
                         s.col_start,
                         s.row_idx,
                         s.cval);

  stats.substitutions += count;
  stats.row_slacks += n_slack;
  ++stats.rebuilds;
  return true;
}

// The nonzeros a rebuild would rewrite or drop: the columns that leave and the removed rows.
template <typename X, typename i_t, typename f_t>
int64_t rebuild_load(state_t<X, i_t, f_t>& s)
{
  auto v                   = s.view();
  const uint8_t* col_claim = s.col_claim.data();
  const int64_t leaving    = sum_index(s.exec, s.n_cols, [=] PSC_HD(i_t j) -> i_t {
    const bool leaves = col_claim[j] != CLAIM_NONE && col_claim[j] != CLAIM_TARGET;
    return leaves ? v.col_start[j + 1] - v.col_start[j] : 0;
  });
  const int64_t dead       = sum_index(s.exec, s.n_rows, [=] PSC_HD(i_t r) -> i_t {
    return v.row_alive[r] ? 0 : v.row_start[r + 1] - v.row_start[r];
  });
  return leaving + dead;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
