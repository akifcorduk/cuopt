/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/doubleton.cuh>

#include <cstring>

namespace cuopt::mathematical_optimization::presolve_core {

PSC_HD inline uint64_t mix64(uint64_t h)
{
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h;
}

// The bits of a value with the low part of the mantissa rounded away, so that values that agree
// to about nine digits give the same number. Two such values can still land on different sides
// of a rounding step; then a pair is missed, never merged wrongly, since every pair is compared
// entry by entry afterwards.
template <typename f_t>
PSC_HD inline uint64_t coarse_bits(f_t value)
{
  const double v = (double)value;
  if (v == 0) { return 0; }
  uint64_t bits;
  memcpy(&bits, &v, sizeof(bits));
  return (bits + (1ULL << 19)) & ~((1ULL << 20) - 1);
}

// Duplicate columns: columns j and k with entries in the same rows, a_k = lambda a_j and
// c_k = lambda c_j. The two are replaced by one new column z = x_j + lambda x_k, which takes the
// entries and the cost of j and the sum of the two ranges as its bounds. The new column is added
// at the end and both old ones leave: this is the rule that exercises additions.
//
// A key per column (row pattern, coefficients relative to the first one, cost relative to the
// first coefficient) sorts duplicates next to each other. Inside a run of equal keys the columns
// are paired by position, and each pair is compared entry by entry. A pair that passes claims
// its two columns; the rebuild adds the new column.
// Integer columns are merged only with lambda = 1 or -1, so the new column has no holes; a pair
// of an integer and a continuous column is left alone.
// Returns the number of pairs accepted.
template <typename X, typename i_t, typename f_t>
int64_t accept_duplicate_columns(state_t<X, i_t, f_t>& s, const options_t& options, stats_t& stats)
{
  const X& x           = s.exec;
  auto v               = s.view();
  const i_t n_cols     = s.n_cols;
  const uint64_t top   = 1ULL << 63;
  const f_t tol        = (f_t)options.duplicate_tolerance;
  const f_t max_factor = (f_t)options.max_substitution_factor;
  uint8_t* col_claim   = s.col_claim.data();
  i_t* merge_partner   = s.merge_partner.data();
  f_t* merge_lambda    = s.merge_lambda.data();

  auto keys    = x.template make<uint64_t>(n_cols);
  auto ids     = x.template make<i_t>(n_cols);
  auto start   = x.template make<i_t>(n_cols);
  uint64_t* ky = keys.data();
  i_t* id      = ids.data();
  i_t* st      = start.data();

  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    id[j]      = j;
    ky[j]      = top | (uint64_t)(uint32_t)j;
    f_t first  = 0;
    i_t length = 0;
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    if (!v.col_alive[j] || col_claim[j] != CLAIM_NONE) { return; }
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r]) { continue; }
      const f_t a = v.cval[k];
      if (length == 0) { first = a; }
      ++length;
      h = mix64(h ^ (uint64_t)(uint32_t)r);
      h = mix64(h ^ coarse_bits(a / first));
    }
    if (length == 0 || first == 0) { return; }
    h     = mix64(h ^ coarse_bits(v.cost[j] / first));
    h     = mix64(h ^ (uint64_t)v.is_int[j]);
    ky[j] = h & ~top;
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
    f_t lambda   = 0;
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
      const f_t a = v.cval[pj];
      const f_t b = v.cval[pk];
      if (v.row_idx[pj] != v.row_idx[pk] || a == 0 || b == 0) {
        same = false;
        break;
      }
      if (lambda == 0) { lambda = b / a; }
      const f_t expected = lambda * a;
      const f_t miss     = b - expected;
      const f_t mag_b    = b < 0 ? -b : b;
      const f_t mag_e    = expected < 0 ? -expected : expected;
      if ((miss < 0 ? -miss : miss) > tol * (mag_b > mag_e ? mag_b : mag_e)) {
        same = false;
        break;
      }
      ++pj;
      ++pk;
    }
    if (!same || lambda == 0) { return; }

    const f_t mag = lambda < 0 ? -lambda : lambda;
    if (mag > max_factor || mag * max_factor < 1) { return; }
    const f_t cost_k = v.cost[k];
    const f_t cost_e = lambda * v.cost[j];
    const f_t cost_m = cost_k - cost_e;
    const f_t mag_ck = cost_k < 0 ? -cost_k : cost_k;
    const f_t mag_ce = cost_e < 0 ? -cost_e : cost_e;
    if ((cost_m < 0 ? -cost_m : cost_m) > tol * (mag_ck > mag_ce ? mag_ck : mag_ce)) { return; }
    if (v.is_int[j] != v.is_int[k] || (v.is_int[j] && mag != 1)) { return; }

    col_claim[j]     = CLAIM_MERGE_KEEP;
    col_claim[k]     = CLAIM_MERGE_DROP;
    merge_partner[j] = k;
    merge_lambda[j]  = lambda;
  });

  const i_t accepted =
    count_index_if(x, n_cols, [=] PSC_HD(i_t j) { return col_claim[j] == CLAIM_MERGE_KEEP; });
  s.n_merge_pending = accepted;
  stats.merges += accepted;
  return accepted;
}

// An image of a value in which a smaller value is a smaller number.
template <typename f_t>
PSC_HD inline uint64_t ordered_bits(f_t value)
{
  const double v = (double)value;
  uint64_t bits;
  memcpy(&bits, &v, sizeof(bits));
  return (bits >> 63) ? ~bits : bits | (1ULL << 63);
}

// Dominated duplicates: columns j and k with the same entries in the same rows and c_j <= c_k.
// Whatever x_k does above its lower bound, x_j does for the same rows at no higher cost: move
// the amount from x_k to x_j. That needs room above x_j. It has the room when it has no upper
// bound, or when a row keeps it below the bound anyway: after the move every row holds as it
// did and every other column is inside its bounds, so x_j is below what that row allows. x_k is
// then fixed at its lower bound. Set partitioning with several columns for the same set of rows
// is the classic case: all but the cheapest leave, and the cheapest stays a binary column (a
// merge would make it a column with the range 0 to 2).
//
// All findings of a pass hold together: a column is fixed only against the cheapest of its
// group, which stays, and fixing other columns at a bound only narrows what a row allows.
// A group holds integer columns only or continuous columns only, so the amount moved onto an
// integer column is whole.
//
// A feasible point with x_k above its lower bound has no image in the reduced problem: this is
// a reduction by the objective, like dual fixing. The columns are tagged as fixed; the next
// round removes them. Returns their number.
template <typename X, typename i_t, typename f_t>
int64_t detect_dominated_duplicates(state_t<X, i_t, f_t>& s,
                                    const options_t& options,
                                    stats_t& stats)
{
  const X& x               = s.exec;
  auto v                   = s.view();
  const i_t n_cols         = s.n_cols;
  const uint64_t top       = 1ULL << 63;
  const f_t inf            = std::numeric_limits<f_t>::infinity();
  const f_t tol            = (f_t)options.duplicate_tolerance;
  const f_t implied_tol    = (f_t)options.implied_tolerance;
  const f_t int_tol        = (f_t)options.integrality_tolerance;
  const uint8_t* row_claim = s.row_claim.data();
  const uint8_t* col_claim = s.col_claim.data();

  auto keys    = x.template make<uint64_t>(n_cols);
  auto ids     = x.template make<i_t>(n_cols);
  auto start   = x.template make<i_t>(n_cols);
  auto room    = x.template make<uint8_t>(n_cols);
  uint64_t* ky = keys.data();
  i_t* id      = ids.data();
  i_t* st      = start.data();
  uint8_t* rm  = room.data();

  // Cheapest first; the second sort keeps that order inside a group.
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    id[j] = j;
    ky[j] = ordered_bits(v.cost[j]);
  });
  stable_sort_by_key(x, ky, (size_t)n_cols, id);

  for_each_index(x, n_cols, [=] PSC_HD(i_t p) {
    const i_t j = id[p];
    ky[p]       = top | (uint64_t)(uint32_t)j;
    if (!v.col_alive[j] || col_claim[j] != CLAIM_NONE || v.col_tag[j] != COL_NONE) { return; }
    i_t length = 0;
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r]) { continue; }
      ++length;
      h = mix64(h ^ (uint64_t)(uint32_t)r);
      h = mix64(h ^ coarse_bits(v.cval[k]));
    }
    if (length == 0) { return; }
    h     = mix64(h ^ (uint64_t)v.is_int[j]);
    ky[p] = h & ~top;
  });
  stable_sort_by_key(x, ky, (size_t)n_cols, id);
  for_each_index(x, n_cols, [=] PSC_HD(i_t p) { st[p] = p > 0 && ky[p] == ky[p - 1] ? 0 : p; });
  max_scan<X, i_t>(x, st, (size_t)n_cols);

  // Whether the cheapest column of each group has the room.
  for_each_index(x, n_cols, [=] PSC_HD(i_t p) {
    rm[p] = 0;
    if ((ky[p] & top) || st[p] != p || p + 1 >= n_cols || ky[p + 1] != ky[p]) { return; }
    const i_t j  = id[p];
    const f_t ub = v.ub[j];
    if (ub == inf) {
      rm[p] = 1;
      return;
    }
    const f_t lb      = v.lb[j];
    const bool finite = lb > -inf;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r] || row_claim[r] || v.row_changed[r]) { continue; }
      const f_t a = v.cval[k];
      if (a == 0) { continue; }
      // The most the row allows the column: its side less the least the others take.
      const f_t side = (a > 0 ? v.row_hi[r] : v.row_lo[r]) - v.row_fixed[r];
      if (a > 0 ? !(side < inf) : !(side > -inf)) { continue; }
      const i_t others_inf = (a > 0 ? v.min_inf[r] : v.max_inf[r]) - (finite ? 0 : 1);
      if (others_inf != 0) { continue; }
      const f_t others = (a > 0 ? v.act_min[r] : v.act_max[r]) - (finite ? a * lb : (f_t)0);
      f_t most         = (side - others) / a;
      if (v.is_int[j]) { most = floor(most + int_tol); }
      if (most <= ub + implied_tol * scale_of(ub)) {
        rm[p] = 1;
        return;
      }
    }
  });

  // Every other column of such a group, when it is the same column entry by entry.
  for_each_index(x, n_cols, [=] PSC_HD(i_t p) {
    const i_t head = st[p];
    if ((ky[p] & top) || head == p || !rm[head]) { return; }
    const i_t j = id[head];
    const i_t k = id[p];
    if (!(v.lb[k] > -inf) || !(v.cost[k] >= v.cost[j])) { return; }
    i_t pj       = v.col_start[j];
    i_t pk       = v.col_start[k];
    const i_t ej = v.col_start[j + 1];
    const i_t ek = v.col_start[k + 1];
    while (true) {
      while (pj < ej && !v.row_alive[v.row_idx[pj]]) {
        ++pj;
      }
      while (pk < ek && !v.row_alive[v.row_idx[pk]]) {
        ++pk;
      }
      if (pj == ej || pk == ek) {
        if (pj != ej || pk != ek) { return; }
        break;
      }
      const f_t a     = v.cval[pj];
      const f_t b     = v.cval[pk];
      const f_t miss  = b - a;
      const f_t mag_a = a < 0 ? -a : a;
      const f_t mag_b = b < 0 ? -b : b;
      if (v.row_idx[pj] != v.row_idx[pk] ||
          (miss < 0 ? -miss : miss) > tol * (mag_a > mag_b ? mag_a : mag_b)) {
        return;
      }
      ++pj;
      ++pk;
    }
    v.col_value[k] = v.is_int[k] ? round(v.lb[k]) : v.lb[k];
    v.col_tag[k]   = COL_FIXED;
  });

  const i_t found =
    count_index_if(x, n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_FIXED; });
  stats.cols_dominated_duplicates += found;
  return found;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
