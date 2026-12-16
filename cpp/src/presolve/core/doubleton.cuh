/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/rules.cuh>

namespace cuopt::mathematical_optimization::presolve_core {

PSC_HD inline uint32_t mix32(uint32_t v)
{
  v ^= v >> 16;
  v *= 0x7feb352dU;
  v ^= v >> 15;
  v *= 0x846ca68bU;
  v ^= v >> 16;
  return v;
}

template <typename f_t>
PSC_HD inline bool is_integral(f_t v)
{
  const f_t d = v - round(v);
  return (d < 0 ? -d : d) <= (f_t)1e-9 * scale_of(v);
}

// Doubleton equations c x + a y = b. Detection finds, per row, the column x that would leave and
// the column y it would be written in. Two findings conflict when they want the same column to
// leave, or when one wants a column to leave that the other writes in. Each finding has a hashed
// priority; a finding is accepted when no finding of higher priority conflicts with it, so a
// chain of equations gives up a share of its links in every round instead of one link.
// An accepted finding only claims its row and its two columns. The matrix changes at the rebuild.
//
// An inequality row with two entries, c x + a y in [lo, hi], is a finding of the same kind when
// x needs no bounds of its own: the row's value takes the place of x as a column (see
// row_slack_substitution). The column x is then not removed but written again, which for the
// conflicts is the same as leaving.
// Returns the number of findings accepted in this call.
template <typename X, typename i_t, typename f_t>
int64_t accept_doubletons(state_t<X, i_t, f_t>& s,
                          const options_t& options,
                          int round,
                          stats_t& stats)
{
  const X& x            = s.exec;
  auto v                = s.view();
  const f_t inf         = std::numeric_limits<f_t>::infinity();
  const f_t max_factor  = (f_t)options.max_substitution_factor;
  const uint32_t salt   = (uint32_t)round * 0x85ebca6bU + 1U;
  uint8_t* row_claim    = s.row_claim.data();
  uint8_t* col_claim    = s.col_claim.data();
  uint64_t* row_prio    = s.row_prio.data();
  uint64_t* minp_any    = s.minp_any.data();
  uint64_t* minp_leaves = s.minp_leaves.data();
  i_t* cand_x           = s.cand_x.data();
  i_t* cand_y           = s.cand_y.data();
  f_t* cand_c           = s.cand_c.data();
  f_t* cand_a           = s.cand_a.data();
  f_t* cand_b           = s.cand_b.data();
  i_t* sub_y            = s.sub_y.data();
  f_t* sub_mul          = s.sub_mul.data();
  f_t* sub_const        = s.sub_const.data();
  i_t* cand_x2          = s.cand_x2.data();
  i_t* cand_y2          = s.cand_y2.data();
  f_t* cand_hi          = s.cand_hi.data();
  const bool slacks     = options.row_slack_substitution;
  const i_t slack_fill  = (i_t)options.row_slack_fill + 2;
  const i_t slack_len   = (i_t)options.row_slack_max_column;
  // A row longer than this is not searched for the other column: its entry counts as new.
  const i_t scan_limit = 4096;

  // Detection. Only rows whose derived data is current: a row changed in this round waits for
  // the next one.
  for_each_index(x, s.n_rows, [=] PSC_HD(i_t r) {
    if (!v.row_alive[r] || v.row_changed[r] || row_claim[r] || v.row_live[r] != 2) { return; }
    const f_t b         = v.row_lo[r] - v.row_fixed[r];
    const f_t hi        = v.row_hi[r] - v.row_fixed[r];
    const bool equation = b == hi && b > -inf && b < inf;
    if (!equation && !(slacks && b < hi && (b > -inf || hi < inf))) { return; }

    i_t col[2]  = {-1, -1};
    f_t coef[2] = {0, 0};
    i_t found   = 0;
    for (i_t k = v.row_start[r]; k < v.row_start[r + 1]; ++k) {
      const i_t j = v.col_idx[k];
      if (!v.col_alive[j]) { continue; }
      if (found < 2) {
        col[found]  = j;
        coef[found] = v.val[k];
      }
      ++found;
    }
    if (found != 2 || col[0] == col[1] || coef[0] == 0 || coef[1] == 0) { return; }

    // The column that leaves: a continuous one before an integer one, then the shorter column,
    // then the smaller index.
    const i_t len0 = v.col_start[col[0] + 1] - v.col_start[col[0]];
    const i_t len1 = v.col_start[col[1] + 1] - v.col_start[col[1]];
    i_t first      = 0;
    if (v.is_int[col[0]] != v.is_int[col[1]]) {
      first = v.is_int[col[0]] ? 1 : 0;
    } else if (len0 != len1) {
      first = len0 < len1 ? 0 : 1;
    }
    for (i_t attempt = 0; attempt < 2; ++attempt) {
      const i_t ix    = attempt == 0 ? first : 1 - first;
      const i_t cx    = col[ix];
      const i_t cy    = col[1 - ix];
      const f_t c     = coef[ix];
      const f_t a     = coef[1 - ix];
      const f_t ratio = a / c;
      if (col_claim[cx] != CLAIM_NONE ||
          (col_claim[cy] != CLAIM_NONE && col_claim[cy] != CLAIM_TARGET)) {
        continue;
      }
      if ((ratio < 0 ? -ratio : ratio) > max_factor) { continue; }
      if (equation) {
        // An integer column leaves only when the equation keeps it integer for every integer y.
        if (v.is_int[cx] && !(v.is_int[cy] && is_integral(ratio) && is_integral(b / c))) {
          continue;
        }
      } else {
        if (v.is_int[cx] || (c < 0 ? -c : c) * max_factor < 1) { continue; }
        // The bounds the row and the bounds of y give x; its own must not be tighter.
        const f_t ay_min = a > 0 ? a * v.lb[cy] : a * v.ub[cy];
        const f_t ay_max = a > 0 ? a * v.ub[cy] : a * v.lb[cy];
        const f_t cx_lo  = b - ay_max;
        const f_t cx_hi  = hi - ay_min;
        const f_t imp_lo = c > 0 ? cx_lo / c : cx_hi / c;
        const f_t imp_hi = c > 0 ? cx_hi / c : cx_lo / c;
        if (!(v.lb[cx] == -inf || v.lb[cx] <= imp_lo)) { continue; }
        if (!(v.ub[cx] == inf || v.ub[cx] >= imp_hi)) { continue; }
        // The entries the step adds: one on y in every other row of x that has none.
        if (v.col_start[cx + 1] - v.col_start[cx] > slack_len) { continue; }
        i_t fill = 0;
        for (i_t k = v.col_start[cx]; k < v.col_start[cx + 1]; ++k) {
          const i_t q = v.row_idx[k];
          if (!v.row_alive[q] || q == r || row_claim[q]) { continue; }
          bool has = false;
          if (v.row_start[q + 1] - v.row_start[q] <= scan_limit) {
            for (i_t p = v.row_start[q]; p < v.row_start[q + 1] && !has; ++p) {
              has = v.col_idx[p] == cy;
            }
          }
          fill += !has;
        }
        if (fill > slack_fill) { continue; }
      }
      cand_x[r]  = cx;
      cand_y[r]  = cy;
      cand_c[r]  = c;
      cand_a[r]  = a;
      cand_b[r]  = b;
      cand_hi[r] = hi;
      cand_x2[r] = equation ? (i_t)SUB_EQUATION : (i_t)SUB_ROW_SLACK;
      cand_y2[r] = -1;
      // An equation wins every conflict with a row that would become a column: it removes a
      // column, and the other step would add an entry to the equation and keep it from that.
      row_prio[r] = ((uint64_t)(equation ? 0 : 1) << 63) |
                    ((uint64_t)(mix32((uint32_t)r * 0x9e3779b9U + salt) >> 1) << 32) | (uint32_t)r;
      v.row_tag[r] = ROW_DOUBLETON;
      return;
    }
  });

  const i_t n_found =
    count_index_if(x, s.n_rows, [=] PSC_HD(i_t r) { return v.row_tag[r] == ROW_DOUBLETON; });
  if (n_found == 0) { return 0; }
  stats.substitution_findings += n_found;

  // Per column the best priority among all findings on it, and among those that want it to
  // leave. One thread per column walks its rows, so the minima need no atomics.
  for_each_index(x, s.n_rows, [=] PSC_HD(i_t r) {
    if (v.row_tag[r] != ROW_DOUBLETON) { return; }
    v.col_tag[cand_x[r]] = COL_TOUCHED;
    v.col_tag[cand_y[r]] = COL_TOUCHED;
  });
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (v.col_tag[j] != COL_TOUCHED) { return; }
    v.col_tag[j]    = COL_NONE;
    uint64_t any    = ~(uint64_t)0;
    uint64_t leaves = ~(uint64_t)0;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r] || v.row_tag[r] != ROW_DOUBLETON) { continue; }
      const uint64_t p = row_prio[r];
      if (p < any) { any = p; }
      if (cand_x[r] == j && p < leaves) { leaves = p; }
    }
    minp_any[j]    = any;
    minp_leaves[j] = leaves;
  });

  // A finding wins when it is the best on the column that leaves and no better finding wants
  // its target to leave.
  for_each_index(x, s.n_rows, [=] PSC_HD(i_t r) {
    if (v.row_tag[r] != ROW_DOUBLETON) { return; }
    v.row_tag[r]     = ROW_NONE;
    const i_t cx     = cand_x[r];
    const i_t cy     = cand_y[r];
    const uint64_t p = row_prio[r];
    if (p != minp_any[cx] || p > minp_leaves[cy]) { return; }
    // For a row that becomes a column, sub_const holds the factor of the column's own entries.
    const bool slack = cand_x2[r] == SUB_ROW_SLACK;
    row_claim[r]     = 1;
    col_claim[cx]    = slack ? CLAIM_SLACK : CLAIM_LEAVES;
    col_claim[cy]    = CLAIM_TARGET;
    sub_y[cx]        = cy;
    sub_mul[cx]      = -cand_a[r] / cand_c[r];
    sub_const[cx]    = slack ? 1 / cand_c[r] : cand_b[r] / cand_c[r];
  });

  const i_t n_pending =
    count_index_if(x, s.n_rows, [=] PSC_HD(i_t r) { return v.row_alive[r] && row_claim[r]; });
  const int64_t accepted = (int64_t)n_pending - s.n_pending;
  s.n_pending            = n_pending;
  return accepted;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
