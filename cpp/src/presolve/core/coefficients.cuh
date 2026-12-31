/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/rules.cuh>

namespace cuopt::mathematical_optimization::presolve_core {

template <typename i_t, typename f_t>
struct tightened_t {
  f_t delta;
  i_t count;
};

// Coefficient tightening, for rows with one finite side.
//
// Take  sum a_i x_i <= hi  and let d = (largest activity) - hi > 0: the most by which the row
// can be missed. An integer column x_j with a_j > d decides alone whether the row matters: with
// x_j one step below its upper bound u_j the other columns already have more room than they
// can use. The entry becomes d and the side hi - (a_j - d) u_j. At x_j = u_j the row asks the
// same of the other columns as before, below it the row is as redundant as before: no integer
// point is lost and none is won, but the points of the relaxation become fewer.
//
// The largest activity and the side move by the same amount, so d stays what it was and every
// entry of the row can be tightened in the same pass. An entry a_j < -d mirrors this with the
// lower bound of x_j; a row with a lower side only is the same row times -1.
//
// The rows are read as the row rule left them (activities current, nothing waiting for a
// rebuild). Both views of the matrix take the new entries by the same test on the same
// numbers. No postsolve record: no point of the problem changes.
//
// Returns the number of entries changed.
template <typename X, typename i_t, typename f_t>
int64_t tighten_coefficients(state_t<X, i_t, f_t>& s, const options_t& options, stats_t& stats)
{
  const X& x               = s.exec;
  auto v                   = s.view();
  const i_t n_rows         = s.n_rows;
  const f_t inf            = std::numeric_limits<f_t>::infinity();
  const f_t feas_tol       = (f_t)options.feasibility_tolerance;
  const f_t min_change     = (f_t)options.coefficient_min_change;
  const uint8_t* row_claim = s.row_claim.data();
  const uint8_t* col_claim = s.col_claim.data();
  uint8_t* col_dirty       = s.col_dirty.data();
  f_t* row_lo              = s.row_lo.data();
  f_t* row_hi              = s.row_hi.data();
  f_t* val                 = s.val.data();
  f_t* cval                = s.cval.data();
  auto slack               = x.template make<f_t>(n_rows);
  auto upper_side          = x.template make<uint8_t>(n_rows);
  auto changed             = x.template make<i_t>(n_rows);
  f_t* sl                  = slack.data();
  uint8_t* up              = upper_side.data();
  i_t* cnt                 = changed.data();

  // The rows that can be missed, and by how much.
  for_each_index(x, n_rows, [=] PSC_HD(i_t r) {
    sl[r]  = 0;
    up[r]  = 0;
    cnt[r] = 0;
    if (!v.row_alive[r] || row_claim[r] || v.row_changed[r] || v.row_tag[r] != ROW_NONE) { return; }
    const f_t lo     = v.row_lo[r] - v.row_fixed[r];
    const f_t hi     = v.row_hi[r] - v.row_fixed[r];
    const bool upper = hi < inf;
    const bool lower = lo > -inf;
    if (upper == lower) { return; }
    if (upper ? v.max_inf[r] != 0 : v.min_inf[r] != 0) { return; }
    f_t d = upper ? v.act_max[r] - hi : lo - v.act_min[r];
    // A row that cannot be missed leaves by the rule for redundant rows.
    if (!(d > feas_tol * scale_of(upper ? hi : lo))) { return; }
    // Entries and bounds of integer columns are mostly whole numbers, and so is d then, up to
    // the rounding of the activity.
    const f_t whole = round(d);
    const f_t off   = d > whole ? d - whole : whole - d;
    if (whole > 0 && off <= (f_t)1e-9 * scale_of(d)) { d = whole; }
    sl[r] = d;
    up[r] = upper;
  });

  // Whether an entry is tightened: the same test for the side, the row view and the column
  // view.
  const auto tightens = [=] PSC_HD(i_t r, i_t j, f_t a) {
    if (!v.col_alive[j] || !v.is_int[j] || col_claim[j]) { return false; }
    const f_t mag = a < 0 ? -a : a;
    return mag - sl[r] > min_change * mag;
  };

  // The side of each row moves by the sum over its tightened entries, in entry order.
  using acc_t = tightened_t<i_t, f_t>;
  reduce_ranges_by_range(
    x,
    s.row_pieces,
    n_rows,
    v.row_start,
    acc_t{0, 0},
    [=] PSC_HD(i_t r) { return !(sl[r] > 0); },
    [=] PSC_HD(acc_t & w, i_t r, i_t k) {
      const i_t j = v.col_idx[k];
      const f_t a = v.val[k];
      if (!tightens(r, j, a)) { return; }
      const f_t d      = sl[r];
      const f_t entry  = a > 0 ? d : -d;
      const f_t at_max = a > 0 ? v.ub[j] : v.lb[j];
      const f_t at_min = a > 0 ? v.lb[j] : v.ub[j];
      w.delta += (entry - a) * (up[r] ? at_max : at_min);
      ++w.count;
    },
    [=] PSC_HD(acc_t & w, const acc_t& later) {
      w.delta += later.delta;
      w.count += later.count;
    },
    [=] PSC_HD(i_t r, const acc_t& w) {
      cnt[r] = w.count;
      if (w.count == 0) { return; }
      if (up[r]) {
        row_hi[r] += w.delta;
      } else {
        row_lo[r] += w.delta;
      }
      v.row_changed[r] = 1;
    });

  const i_t rows = count_index_if(x, n_rows, [=] PSC_HD(i_t r) { return cnt[r] > 0; });
  if (rows == 0) { return 0; }

  // The entries, in the row view and in the column view.
  for_each_piece(x, s.row_pieces, n_rows, v.row_start, [=] PSC_HD(i_t r, i_t begin, i_t end, i_t) {
    if (cnt[r] == 0) { return; }
    const f_t d = sl[r];
    for (i_t k = begin; k < end; ++k) {
      const f_t a = val[k];
      if (tightens(r, v.col_idx[k], a)) { val[k] = a > 0 ? d : -d; }
    }
  });
  for_each_index(x, s.n_cols, [=] PSC_HD(i_t j) {
    if (!v.col_alive[j] || !v.is_int[j] || col_claim[j]) { return; }
    bool touched = false;
    for (i_t k = v.col_start[j]; k < v.col_start[j + 1]; ++k) {
      const i_t r = v.row_idx[k];
      if (!v.row_alive[r] || cnt[r] == 0) { continue; }
      const f_t a = cval[k];
      if (tightens(r, j, a)) {
        cval[k] = a > 0 ? sl[r] : -sl[r];
        touched = true;
      }
    }
    if (touched) { col_dirty[j] = 1; }
  });

  const int64_t entries =
    (int64_t)blocked_sum<X, i_t, f_t>(x, n_rows, [=] PSC_HD(i_t r) -> f_t { return (f_t)cnt[r]; });
  stats.coefficients_tightened += entries;
  stats.rows_tightened += rows;
  return entries;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
