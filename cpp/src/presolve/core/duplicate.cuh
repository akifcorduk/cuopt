/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

  // The key of a column: the sum of a hash per live entry (its row, and its coefficient
  // relative to the first live one), then the relative cost, the type and the length. A sum
  // of integers does not depend on the order or on how the column is cut into blocks, so the
  // blocks of a column can be hashed by different threads.
  const i_t block         = s.block_size();
  const i_t n_cblocks     = (i_t)s.cblock_col.size();
  const i_t* cfirst       = s.col_block_start.data();
  const i_t* cblock_col   = s.cblock_col.data();
  const i_t* cblock_begin = s.cblock_begin.data();
  auto part_first         = x.template make<f_t>(n_cblocks);
  auto part_live          = x.template make<i_t>(n_cblocks);
  auto part_hash          = x.template make<uint64_t>(n_cblocks);
  auto col_first          = x.template make<f_t>(n_cols);
  f_t* pfirst             = part_first.data();
  i_t* plive              = part_live.data();
  uint64_t* phash         = part_hash.data();
  f_t* cf                 = col_first.data();
  for_each_index(x, n_cblocks, [=] PSC_HD(i_t b) {
    const i_t j = cblock_col[b];
    f_t first   = 0;
    i_t live    = 0;
    if (v.col_alive[j] && col_claim[j] == CLAIM_NONE) {
      const i_t end = block_end(cblock_begin[b], v.col_start[j + 1], block);
      for (i_t k = cblock_begin[b]; k < end; ++k) {
        if (!v.row_alive[v.row_idx[k]]) { continue; }
        if (live == 0) { first = v.cval[k]; }
        ++live;
      }
    }
    pfirst[b] = first;
    plive[b]  = live;
  });
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    f_t first = 0;
    i_t live  = 0;
    for (i_t b = cfirst[j]; b < cfirst[j + 1]; ++b) {
      if (live == 0 && plive[b] > 0) { first = pfirst[b]; }
      live += plive[b];
    }
    cf[j] = first;
  });
  for_each_index(x, n_cblocks, [=] PSC_HD(i_t b) {
    const i_t j     = cblock_col[b];
    const f_t first = cf[j];
    uint64_t sum    = 0;
    if (first != 0) {
      const i_t end = block_end(cblock_begin[b], v.col_start[j + 1], block);
      for (i_t k = cblock_begin[b]; k < end; ++k) {
        const i_t r = v.row_idx[k];
        if (!v.row_alive[r]) { continue; }
        sum += mix64(mix64((uint64_t)(uint32_t)r + 0x9e3779b97f4a7c15ULL) ^
                     coarse_bits(v.cval[k] / first));
      }
    }
    phash[b] = sum;
  });
  for_each_index(x, n_cols, [=] PSC_HD(i_t j) {
    id[j]           = j;
    ky[j]           = top | (uint64_t)(uint32_t)j;
    const f_t first = cf[j];
    if (first == 0) { return; }
    uint64_t h = 0;
    i_t live   = 0;
    for (i_t b = cfirst[j]; b < cfirst[j + 1]; ++b) {
      h += phash[b];
      live += plive[b];
    }
    h     = mix64(h ^ coarse_bits(v.cost[j] / first));
    h     = mix64(h ^ (uint64_t)v.is_int[j]);
    h     = mix64(h ^ (uint64_t)(uint32_t)live);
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

}  // namespace cuopt::mathematical_optimization::presolve_core
