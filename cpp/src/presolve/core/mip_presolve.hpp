/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/lp_presolve.hpp>

#include <cmath>
#include <optional>
#include <vector>

namespace cuopt::mathematical_optimization::presolve_core {

// The rules as the MIP solve path runs them. No rule that needs a dual postsolve and none that
// holds for an LP only (the fold, the move of lower bounds, pair merges). Bounds from rows are
// on: an integer column rounds them, and they feed the rules that fix columns and drop rows.
// Without dual reductions every feasible point of the user's problem keeps an image in the
// reduced problem: the rules that rest on the objective are off.
options_t mip_options(bool dual_reductions);

// The user's rows and bounds in the form the presolve read them, on the host. Kept only for a
// caller that hands in points of its own and wants them checked against the user's problem.
template <typename i_t, typename f_t>
struct mip_user_problem_t {
  std::vector<i_t> offsets;
  std::vector<i_t> indices;
  std::vector<f_t> values;
  std::vector<f_t> row_lo;
  std::vector<f_t> row_hi;
  std::vector<f_t> lower;
  std::vector<f_t> upper;
};

// The MIP presolve as the MIP solve path uses it: the user's problem in, on the device; the
// reduced problem out, on the device.
template <typename i_t, typename f_t>
struct mip_presolve_t {
  status_t status{status_t::OK};
  // False when the status is OK and the rules left a problem the solve path cannot take
  // (columns without a row): the caller keeps the user's problem, and the two maps between
  // points are the identity.
  bool applied{false};
  stats_t stats;
  // Set when the status is OK and the presolve was applied. It has the sense, the objective
  // scaling and the objective offset of the user's problem.
  std::optional<optimization_problem_t<i_t, f_t>> reduced;
  postsolve_t<i_t, f_t> postsolve;
  // Parallel rows are merged before the rules and again on what the rules leave.
  lp_rows_t<i_t, f_t> rows;
  lp_rows_t<i_t, f_t> rows_after;
  double seconds{0};
  double seconds_setup{0};
  double seconds_output{0};
  bool maximize{false};
  i_t n_rows_user{0};
  i_t n_cols_user{0};
  i_t nnz_user{0};
  i_t n_rows_reduced{0};
  i_t n_cols_reduced{0};
  i_t nnz_reduced{0};
  i_t n_integers_reduced{0};
  // Per column of the reduced problem a column of the user's problem: itself, or, for a column
  // the presolve added, one of the columns it stands for. Per column of the user's problem its
  // column in the reduced problem, or -1.
  std::vector<i_t> reduced_to_original;
  std::vector<i_t> original_to_reduced;
  std::vector<uint8_t> is_integer;
  mip_user_problem_t<i_t, f_t> user;

  // A point of the reduced problem as a point of the user's problem. An integer column that the
  // postsolve computes from other columns is set on the integer it is next to.
  std::vector<f_t> restore_primal(const std::vector<f_t>& reduced_point) const
  {
    if (!applied) { return reduced_point; }
    std::vector<f_t> full = postsolve.restore_primal(reduced_point);
    for (size_t j = 0; j < full.size() && j < is_integer.size(); ++j) {
      if (!is_integer[j] || original_to_reduced[j] >= 0) { continue; }
      const f_t nearest = std::round(full[j]);
      if (std::abs(full[j] - nearest) <= (f_t)1e-6) { full[j] = nearest; }
    }
    return full;
  }

  // A point of the user's problem as a point of the reduced problem.
  std::vector<f_t> crush_primal(const std::vector<f_t>& full_point) const
  {
    if (!applied) { return full_point; }
    return postsolve.crush_primal(full_point);
  }
};

// keep_user_problem: also copy the user's rows and bounds to the host (mip_presolve_t::user).
template <typename i_t, typename f_t>
mip_presolve_t<i_t, f_t> presolve_mip(const optimization_problem_t<i_t, f_t>& problem,
                                      const options_t& options,
                                      bool keep_user_problem = false);

}  // namespace cuopt::mathematical_optimization::presolve_core
