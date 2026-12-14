/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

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
  const i_t* cand_x    = s.cand_x.data();
  const i_t* cand_y    = s.cand_y.data();
  const f_t* cand_c    = s.cand_c.data();
  const f_t* cand_a    = s.cand_a.data();
  const f_t* cand_b    = s.cand_b.data();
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
  const i_t count = copy_index_if(
    x, n_rows, rec_row + base, [=] PSC_HD(i_t r) { return v.row_alive[r] && row_claim[r]; });
  for_each_index(x, count, [=] PSC_HD(i_t i) {
    const i_t r     = rec_row[base + i];
    rec_x[base + i] = cand_x[r];
    rec_y[base + i] = cand_y[r];
    rec_c[base + i] = cand_c[r];
    rec_a[base + i] = cand_a[r];
    rec_b[base + i] = cand_b[r];
  });
  const f_t inf           = std::numeric_limits<f_t>::infinity();
  const i_t cblock        = s.block_size();
  const i_t n_cblocks     = (i_t)s.cblock_col.size();
  const i_t* cfirst       = s.col_block_start.data();
  const i_t* cblock_col   = s.cblock_col.data();
  const i_t* cblock_begin = s.cblock_begin.data();
  const i_t* sub_row      = s.sub_row.data();
  if (s.dual && count > 0) {
    // For the dual postsolve: the leaving column's entries outside its equation, its cost,
    // and the bounds it gives to its target. The entries are counted per block of a column,
    // placed by a scan over the blocks and written per block.
    auto counts = x.template make<i_t>((size_t)n_cblocks + 1);
    i_t* cnt    = counts.data();
    for_each_index(x, n_cblocks + 1, [=] PSC_HD(i_t b) {
      i_t n = 0;
      if (b < n_cblocks && col_claim[cblock_col[b]] == CLAIM_LEAVES) {
        const i_t j   = cblock_col[b];
        const i_t r   = sub_row[j];
        const i_t end = block_end(cblock_begin[b], v.col_start[j + 1], cblock);
        for (i_t k = cblock_begin[b]; k < end; ++k) {
          const i_t q = v.row_idx[k];
          n += v.row_alive[q] && q != r;
        }
      }
      cnt[b] = n;
    });
    const i_t total = lengths_to_starts<X, i_t>(x, counts);
    reserve_arena(s, total);
    const i_t at   = s.arena_size;
    i_t* arena_row = s.arena_row.data();
    f_t* arena_val = s.arena_val.data();
    i_t* begin     = s.rec_sub_begin.data();
    i_t* end       = s.rec_sub_end.data();
    f_t* saved     = s.rec_sub_cost.data();
    f_t* from_l    = s.rec_sub_from_l.data();
    f_t* from_u    = s.rec_sub_from_u.data();
    for_each_index(x, n_cblocks, [=] PSC_HD(i_t b) {
      const i_t j = cblock_col[b];
      if (col_claim[j] != CLAIM_LEAVES) { return; }
      const i_t r    = sub_row[j];
      i_t pos        = at + cnt[b];
      const i_t stop = block_end(cblock_begin[b], v.col_start[j + 1], cblock);
      for (i_t k = cblock_begin[b]; k < stop; ++k) {
        const i_t q = v.row_idx[k];
        if (!v.row_alive[q] || q == r) { continue; }
        arena_row[pos] = q;
        arena_val[pos] = v.cval[k];
        ++pos;
      }
    });
    for_each_index(x, count, [=] PSC_HD(i_t i) {
      const i_t r      = rec_row[base + i];
      const i_t j      = cand_x[r];
      begin[base + i]  = at + cnt[cfirst[j]];
      end[base + i]    = at + cnt[cfirst[j + 1]];
      saved[base + i]  = cost[j];
      const f_t e0     = (cand_b[r] - cand_c[r] * v.lb[j]) / cand_a[r];
      const f_t e1     = (cand_b[r] - cand_c[r] * v.ub[j]) / cand_a[r];
      from_l[base + i] = e0 < e1 ? e0 : e1;
      from_u[base + i] = e0 < e1 ? e1 : e0;
    });
    s.arena_size += total;
  }

  // 1. Bounds and cost onto the targets. One thread per block of a target column finds the
  // tightest bounds of its part and adds up its part of the cost; the column takes the
  // tightest of its blocks and adds their cost sums in order.
  auto part_lb   = x.template make<f_t>(n_cblocks);
  auto part_ub   = x.template make<f_t>(n_cblocks);
  auto part_cost = x.template make<f_t>(n_cblocks);
  f_t* plb       = part_lb.data();
  f_t* pub       = part_ub.data();
  f_t* pcost     = part_cost.data();
  for_each_index(x, n_cblocks, [=] PSC_HD(i_t b) {
    const i_t j = cblock_col[b];
    if (col_claim[j] != CLAIM_TARGET) { return; }
    f_t best_lb   = -inf;
    f_t best_ub   = inf;
    f_t sum       = 0;
    const i_t end = block_end(cblock_begin[b], v.col_start[j + 1], cblock);
    for (i_t k = cblock_begin[b]; k < end; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r] || !row_claim[r] || cand_y[r] != j) { continue; }
      const i_t cx = cand_x[r];
      const f_t e0 = (cand_b[r] - cand_c[r] * v.lb[cx]) / cand_a[r];
      const f_t e1 = (cand_b[r] - cand_c[r] * v.ub[cx]) / cand_a[r];
      const f_t pl = e0 < e1 ? e0 : e1;
      const f_t pu = e0 < e1 ? e1 : e0;
      if (pl > best_lb) { best_lb = pl; }
      if (pu < best_ub) { best_ub = pu; }
      sum += cost[cx] * sub_mul[cx];
    }
    plb[b]   = best_lb;
    pub[b]   = best_ub;
    pcost[b] = sum;
  });
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    if (col_claim[j] != CLAIM_TARGET) { return; }
    f_t new_lb   = v.lb[j];
    f_t new_ub   = v.ub[j];
    f_t new_cost = cost[j];
    for (i_t b = cfirst[j]; b < cfirst[j + 1]; ++b) {
      if (plb[b] > new_lb) { new_lb = plb[b]; }
      if (pub[b] < new_ub) { new_ub = pub[b]; }
      new_cost += pcost[b];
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
  mark_rows_of_columns(s, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_MOVED; });
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    if (v.col_tag[j] != COL_MOVED) { return; }
    v.col_tag[j]     = COL_NONE;
    v.col_changed[j] = 1;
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

  // 2. The rows are written again, one thread per block of a row. A scan over the blocks
  // gives every block the place of its first entry.
  const i_t block        = s.block_size();
  const i_t n_blocks     = (i_t)s.block_row.size();
  const i_t* first       = s.row_block_start.data();
  const i_t* block_row   = s.block_row.data();
  const i_t* block_begin = s.block_begin.data();
  auto block_count       = x.template make<i_t>((size_t)n_blocks + 1);
  auto block_shift       = x.template make<f_t>(n_blocks);
  auto block_touched     = x.template make<uint8_t>(n_blocks);
  i_t* bc                = block_count.data();
  f_t* bs                = block_shift.data();
  uint8_t* bt            = block_touched.data();
  for_each_index(x, n_blocks + 1, [=] PSC_HD(i_t b) {
    i_t live = 0;
    if (b < n_blocks) {
      const i_t r = block_row[b];
      if (v.row_alive[r] && !row_claim[r]) {
        const i_t end = block_end(block_begin[b], v.row_start[r + 1], block);
        for (i_t k = block_begin[b]; k < end; ++k) {
          const i_t j = v.col_idx[k];
          live += v.col_alive[j] && col_claim[j] != CLAIM_MERGE_DROP;
        }
      }
    }
    bc[b] = live;
  });
  const i_t n_written = lengths_to_starts<X, i_t>(x, block_count);

  auto keys    = x.template make<uint64_t>(n_written);
  auto values  = x.template make<f_t>(n_written);
  uint64_t* ky = keys.data();
  f_t* vl      = values.data();
  for_each_index(x, n_blocks, [=] PSC_HD(i_t b) {
    const i_t r  = block_row[b];
    f_t shift    = 0;
    bool touched = false;
    if (v.row_alive[r] && !row_claim[r]) {
      i_t pos       = bc[b];
      const i_t end = block_end(block_begin[b], v.row_start[r + 1], block);
      for (i_t k = block_begin[b]; k < end; ++k) {
        const i_t j = v.col_idx[k];
        const f_t a = v.val[k];
        if (!v.col_alive[j]) {
          shift += a * v.col_value[j];
          continue;
        }
        if (col_claim[j] == CLAIM_MERGE_DROP) {
          touched = true;
          continue;
        }
        i_t target = j;
        f_t value  = a;
        if (col_claim[j] == CLAIM_LEAVES) {
          target = sub_y[j];
          value  = a * sub_mul[j];
          shift += a * sub_const[j];
          touched = true;
        } else if (col_claim[j] == CLAIM_MERGE_KEEP) {
          target  = sub_y[j];
          touched = true;
        }
        ky[pos] = ((uint64_t)(uint32_t)r << 32) | (uint32_t)target;
        vl[pos] = value;
        ++pos;
      }
    }
    bs[b] = shift;
    bt[b] = touched;
  });
  // What moved into the sides of a row is the sum over its blocks, in order.
  for_each_index(x, n_rows, [=] PSC_HD(i_t r) {
    if (!v.row_alive[r] || row_claim[r]) { return; }
    f_t shift    = bs[first[r]];
    bool touched = bt[first[r]];
    for (i_t b = first[r] + 1; b < first[r + 1]; ++b) {
      shift += bs[b];
      touched = touched || bt[b];
    }
    row_lo[r] -= shift;
    row_hi[r] -= shift;
    v.row_fixed[r] = 0;
    if (touched) { v.row_changed[r] = 1; }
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
  auto new_row_of  = x.template make<i_t>(new_nnz);
  i_t* ns          = new_start.data();
  i_t* nci         = new_col_idx.data();
  f_t* nv          = new_val.data();
  uint64_t* nk     = new_keys.data();
  i_t* nro         = new_row_of.data();
  for_each_index(x, n_written, [=] PSC_HD(i_t p) {
    if (kp[p + 1] == kp[p]) { return; }
    nk[kp[p]]  = ky[p];
    nci[kp[p]] = (i_t)(uint32_t)ky[p];
    nv[kp[p]]  = vl[p];
    nro[kp[p]] = (i_t)(ky[p] >> 32);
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
  });
  s.n_sub_rec += count;
  s.layers.push_back({s.n_row_rec,
                      s.n_row_rec,
                      s.n_col_rec,
                      s.n_col_rec,
                      base,
                      base + count,
                      mrg_base,
                      mrg_base + n_merge});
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
      if (has_types) { new_types[z] = mint[i] ? var_t::INTEGER : var_t::CONTINUOUS; }
    });
  }

  // 4. The new rows replace the old ones and the column view follows.
  s.row_start = std::move(new_start);
  s.col_idx   = std::move(new_col_idx);
  s.val       = std::move(new_val);
  s.nnz       = new_nnz;
  transpose<X, i_t, f_t>(
    x, n_cols_new, new_nnz, nro, s.col_idx.data(), s.val.data(), s.col_start, s.row_idx, s.cval);

  build_row_blocks(s);
  build_col_blocks(s);

  stats.substitutions += count;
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
