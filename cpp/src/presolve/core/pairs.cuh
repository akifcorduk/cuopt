/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/duplicate.cuh>

namespace cuopt::mathematical_optimization::presolve_core {

// Pairs of columns tied by an equation.
//
// Two columns p and q whose entries are each other's negatives enter every row as a (p - q):
// the model only sees their difference, and with c_p + c_q >= 0 it pays for both, so for a
// given difference each of them is as small as its lower bound allows. This is how an
// absolute value is written in an LP (min |y| as min p + q with y = p - q).
//
// An equation with four entries, a (p_i - q_i) - a (p_j - q_j) = 0, says that two such pairs
// have the same difference. If the lower bounds of the columns that the equation sets equal
// are the same, the pairs take the same values: p_i = p_j and q_i = q_j. One pair leaves; its
// entries and costs move onto the other pair, and the equation is gone. A model with one pair
// per residual and many equal residuals (L1 regression on tables) shrinks by the size of its
// groups.
//
// The detection has two passes. Per column, a key of its rows and entry sizes brings a column
// next to its negative; the two are compared entry by entry. Per row, an equation over two
// such pairs becomes a finding with the column that leaves (x), the column it is set equal to
// (y), and the same for the second column of the pair. Findings are accepted by the same
// priorities as doubleton equations; the matrix changes at the rebuild, which treats both
// columns of the pair as substitutions x = y.
// Returns the number of findings accepted.
template <typename X, typename i_t, typename f_t>
int64_t accept_pair_merges(state_t<X, i_t, f_t>& s,
                           const options_t& options,
                           int round,
                           stats_t& stats)
{
  const X& x            = s.exec;
  auto v                = s.view();
  const f_t inf         = std::numeric_limits<f_t>::infinity();
  const f_t tol         = (f_t)options.duplicate_tolerance;
  const i_t n_cols      = s.n_cols;
  const i_t n_rows      = s.n_rows;
  const uint64_t top    = 1ULL << 63;
  const uint32_t salt   = (uint32_t)round * 0x85ebca6bU + 7U;
  uint8_t* row_claim    = s.row_claim.data();
  uint8_t* col_claim    = s.col_claim.data();
  uint64_t* row_prio    = s.row_prio.data();
  uint64_t* minp_any    = s.minp_any.data();
  uint64_t* minp_leaves = s.minp_leaves.data();
  i_t* cand_x           = s.cand_x.data();
  i_t* cand_y           = s.cand_y.data();
  i_t* cand_x2          = s.cand_x2.data();
  i_t* cand_y2          = s.cand_y2.data();
  f_t* cand_c           = s.cand_c.data();
  f_t* cand_a           = s.cand_a.data();
  f_t* cand_b           = s.cand_b.data();
  i_t* sub_y            = s.sub_y.data();
  f_t* sub_mul          = s.sub_mul.data();
  f_t* sub_const        = s.sub_const.data();
  const f_t* cost       = s.cost.data();

  // The negative of each column, -1 when it has none.
  auto partner = x.template make<i_t>(n_cols);
  auto keys    = x.template make<uint64_t>(n_cols);
  auto ids     = x.template make<i_t>(n_cols);
  auto start   = x.template make<i_t>(n_cols);
  i_t* mate    = partner.data();
  uint64_t* ky = keys.data();
  i_t* id      = ids.data();
  i_t* st      = start.data();
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    mate[j]    = -1;
    id[j]      = j;
    ky[j]      = top | (uint64_t)(uint32_t)j;
    i_t length = 0;
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    if (!v.col_alive[j] || col_claim[j] != CLAIM_NONE || v.is_int[j]) { return; }
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r]) { continue; }
      const f_t a = v.cval[k];
      ++length;
      h = mix64(h ^ (uint64_t)(uint32_t)r);
      h = mix64(h ^ coarse_bits(a < 0 ? -a : a));
    }
    if (length > 0) { ky[j] = h & ~top; }
  });
  stable_sort_by_key(x, ky, (size_t)n_cols, id);
  for_each_index(x, n_cols, [=] PSC_HD(i_t p) { st[p] = p > 0 && ky[p] == ky[p - 1] ? 0 : p; });
  max_scan<X, i_t>(x, st, (size_t)n_cols);
  for_each_index(x, n_cols, [=] PSC_HD(i_t p) {
    if ((ky[p] & top) || ((p - st[p]) & 1) || p + 1 >= n_cols || ky[p + 1] != ky[p]) { return; }
    const i_t j  = id[p];
    const i_t k  = id[p + 1];
    i_t pj       = v.col_start[j];
    i_t pk       = v.col_start[k];
    const i_t ej = v.col_start[j + 1];
    const i_t ek = v.col_start[k + 1];
    bool same    = true;
    while (true) {
      while (pj < ej && !v.row_alive[v.row_idx[pj]]) {
        ++pj;
      }
      while (pk < ek && !v.row_alive[v.row_idx[pk]]) {
        ++pk;
      }
      if (pj == ej || pk == ek) {
        same = pj == ej && pk == ek;
        break;
      }
      const f_t a    = v.cval[pj];
      const f_t b    = v.cval[pk];
      const f_t miss = a + b;
      const f_t mag  = a < 0 ? -a : a;
      if (v.row_idx[pj] != v.row_idx[pk] || a == 0 || (miss < 0 ? -miss : miss) > tol * mag) {
        same = false;
        break;
      }
      ++pj;
      ++pk;
    }
    if (same) {
      mate[j] = k;
      mate[k] = j;
    }
  });
  const i_t n_pairs = count_index_if(x, n_cols, [=] PSC_HD(i_t j) { return mate[j] > j; });
  if (n_pairs < 2) { return 0; }

  // The findings: an equation over two pairs, without a right-hand side.
  for_each_index(x, n_rows, [=] PSC_HD(i_t r) {
    if (!v.row_alive[r] || v.row_changed[r] || row_claim[r] || v.row_live[r] != 4) { return; }
    const f_t b = v.row_lo[r] - v.row_fixed[r];
    if (b != v.row_hi[r] - v.row_fixed[r] || b != 0) { return; }
    i_t col[4]  = {-1, -1, -1, -1};
    f_t coef[4] = {0, 0, 0, 0};
    i_t found   = 0;
    for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
      const i_t j = v.col_idx[k];
      if (!v.col_alive[j]) { continue; }
      if (found < 4) {
        col[found]  = j;
        coef[found] = v.val[k];
      }
      ++found;
    }
    if (found != 4) { return; }
    i_t m0 = -1;
    for (i_t t = 1; t < 4; ++t) {
      if (mate[col[0]] == col[t]) { m0 = t; }
    }
    if (m0 < 0) { return; }
    i_t o1 = -1;
    i_t o2 = -1;
    for (i_t t = 1; t < 4; ++t) {
      if (t == m0) { continue; }
      if (o1 < 0) {
        o1 = t;
      } else {
        o2 = t;
      }
    }
    if (mate[col[o1]] != col[o2]) { return; }
    // The four entries must have one size: the equation then sets columns equal, not
    // multiples of each other.
    const f_t size = coef[0] < 0 ? -coef[0] : coef[0];
    for (i_t t = 1; t < 4; ++t) {
      const f_t gap = (coef[t] < 0 ? -coef[t] : coef[t]) - size;
      if ((gap < 0 ? -gap : gap) > tol * size) { return; }
    }
    if ((coef[0] < 0) == (coef[m0] < 0) || (coef[o1] < 0) == (coef[o2] < 0)) { return; }
    // The pair with the shorter columns leaves; of two alike, the one with the larger index.
    const i_t len_a  = v.col_start[col[0] + 1] - v.col_start[col[0]];
    const i_t len_b  = v.col_start[col[o1] + 1] - v.col_start[col[o1]];
    const i_t low_a  = col[0] < col[m0] ? col[0] : col[m0];
    const i_t low_b  = col[o1] < col[o2] ? col[o1] : col[o2];
    const bool first = len_a != len_b ? len_a < len_b : low_a > low_b;
    const i_t xa     = first ? col[0] : col[o1];
    const i_t xb     = first ? col[m0] : col[o2];
    const f_t ca     = first ? coef[0] : coef[o1];
    const i_t t1     = first ? col[o1] : col[0];
    const i_t t2     = first ? col[o2] : col[m0];
    const f_t c1     = first ? coef[o1] : coef[0];
    // A column that leaves is set equal to the column with the opposite entry.
    const i_t ta = (c1 < 0) != (ca < 0) ? t1 : t2;
    const i_t tb = ta == t1 ? t2 : t1;
    if (col_claim[xa] != CLAIM_NONE || col_claim[xb] != CLAIM_NONE ||
        (col_claim[ta] != CLAIM_NONE && col_claim[ta] != CLAIM_TARGET) ||
        (col_claim[tb] != CLAIM_NONE && col_claim[tb] != CLAIM_TARGET)) {
      return;
    }
    if (!(v.lb[xa] > -inf) || v.lb[xa] != v.lb[ta] || !(v.lb[xb] > -inf) || v.lb[xb] != v.lb[tb]) {
      return;
    }
    if (cost[xa] + cost[xb] < 0 || cost[ta] + cost[tb] < 0) { return; }
    cand_x[r]    = xa;
    cand_y[r]    = ta;
    cand_x2[r]   = xb;
    cand_y2[r]   = tb;
    cand_c[r]    = ca;
    cand_a[r]    = -ca;
    cand_b[r]    = 0;
    row_prio[r]  = ((uint64_t)mix32((uint32_t)r * 0x9e3779b9U + salt) << 32) | (uint32_t)r;
    v.row_tag[r] = ROW_DOUBLETON;
  });
  const i_t n_found =
    count_index_if(x, n_rows, [=] PSC_HD(i_t r) { return v.row_tag[r] == ROW_DOUBLETON; });
  if (n_found == 0) { return 0; }

  // Per column the best priority among all findings on it, and among those that want it to
  // leave.
  for_each_index(x, n_rows, [=] PSC_HD(i_t r) {
    if (v.row_tag[r] != ROW_DOUBLETON) { return; }
    v.col_tag[cand_x[r]]  = COL_TOUCHED;
    v.col_tag[cand_y[r]]  = COL_TOUCHED;
    v.col_tag[cand_x2[r]] = COL_TOUCHED;
    v.col_tag[cand_y2[r]] = COL_TOUCHED;
  });
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    if (v.col_tag[j] != COL_TOUCHED) { return; }
    v.col_tag[j]    = COL_NONE;
    uint64_t any    = ~(uint64_t)0;
    uint64_t leaves = ~(uint64_t)0;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r] || v.row_tag[r] != ROW_DOUBLETON) { continue; }
      const uint64_t p = row_prio[r];
      if (p < any) { any = p; }
      if ((cand_x[r] == j || cand_x2[r] == j) && p < leaves) { leaves = p; }
    }
    minp_any[j]    = any;
    minp_leaves[j] = leaves;
  });
  for_each_index(x, n_rows, [=] PSC_HD(i_t r) {
    if (v.row_tag[r] != ROW_DOUBLETON) { return; }
    v.row_tag[r]     = ROW_NONE;
    const i_t xa     = cand_x[r];
    const i_t xb     = cand_x2[r];
    const i_t ta     = cand_y[r];
    const i_t tb     = cand_y2[r];
    const uint64_t p = row_prio[r];
    if (p != minp_any[xa] || p != minp_any[xb] || p > minp_leaves[ta] || p > minp_leaves[tb]) {
      return;
    }
    row_claim[r]  = 1;
    col_claim[xa] = CLAIM_LEAVES;
    col_claim[xb] = CLAIM_LEAVES;
    col_claim[ta] = CLAIM_TARGET;
    col_claim[tb] = CLAIM_TARGET;
    sub_y[xa]     = ta;
    sub_mul[xa]   = 1;
    sub_const[xa] = 0;
    sub_y[xb]     = tb;
    sub_mul[xb]   = 1;
    sub_const[xb] = 0;
  });

  const i_t n_pending =
    count_index_if(x, n_rows, [=] PSC_HD(i_t r) { return v.row_alive[r] && row_claim[r]; });
  const int64_t accepted = (int64_t)n_pending - s.n_pending;
  s.n_pending            = n_pending;
  stats.pair_merges += accepted;
  return accepted;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
