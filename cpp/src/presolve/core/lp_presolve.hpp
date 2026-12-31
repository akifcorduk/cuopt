/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/presolve_core.hpp>

#include <cuopt/mathematical_optimization/optimization_problem.hpp>

#include <cuda/stream>
#include <rmm/device_uvector.hpp>

#include <optional>
#include <vector>

namespace cuopt::mathematical_optimization::presolve_core {

// What the fold of an LP leaves for the postsolve: the class of every row and column of the
// user's problem, and the class sizes.
template <typename i_t>
struct lp_fold_t {
  bool applied{false};
  bool check_failed{false};
  int rounds{0};
  double seconds{0};
  i_t n_rows{0};
  i_t n_cols{0};
  i_t n_rows_folded{0};
  i_t n_cols_folded{0};
  i_t nnz_folded{0};
  i_t row_classes_seen{0};
  i_t col_classes_seen{0};
  std::vector<i_t> row_class;
  std::vector<i_t> col_class;
  std::vector<i_t> row_class_size;
  std::vector<i_t> col_class_size;
};

// What the merge of parallel rows leaves for the postsolve: the rows that stayed, and per row
// of the problem before the merge the rows its two sides came from and its ratio to the row
// it was merged into.
template <typename i_t, typename f_t>
struct lp_rows_t {
  bool applied{false};
  double seconds{0};
  i_t n_rows{0};
  i_t n_rows_kept{0};
  i_t found{0};
  std::vector<i_t> kept;
  std::vector<i_t> lo_src;
  std::vector<i_t> hi_src;
  std::vector<f_t> ratio;
};

// The LP presolve as the LP solve path uses it: the user's problem in, on the device; the
// reduced problem out, on the device; no host copy of the model on the way.
template <typename i_t, typename f_t>
struct lp_presolve_t {
  status_t status{status_t::OK};
  stats_t stats;
  // Set when the status is OK. It has the sense, the objective scaling and the objective
  // offset of the user's problem, so its objective values are the user's.
  std::optional<optimization_problem_t<i_t, f_t>> reduced;
  postsolve_t<i_t, f_t> postsolve;
  lp_fold_t<i_t> fold;
  // The merge of parallel rows runs twice: before the rules, and on what the rules leave.
  lp_rows_t<i_t, f_t> rows;
  lp_rows_t<i_t, f_t> rows_after;
  // Seconds of the whole call, and of the two problem set-ups inside it.
  double seconds{0};
  double seconds_setup{0};
  double seconds_output{0};
  bool maximize{false};
  i_t n_rows_reduced{0};
  i_t n_cols_reduced{0};
  // What was taken off each column of the reduced problem so that its lower bound is zero;
  // empty when no column was moved.
  std::vector<f_t> shift;
  i_t n_shifted{0};
};

// The user's problem without the names of its variables and rows, copied on the device.
template <typename i_t, typename f_t>
optimization_problem_t<i_t, f_t> without_names(const optimization_problem_t<i_t, f_t>& problem);

template <typename i_t, typename f_t>
lp_presolve_t<i_t, f_t> presolve_lp(const optimization_problem_t<i_t, f_t>& problem,
                                    const options_t& options = {});

// Takes the primal solution, the row duals and the reduced costs of the reduced problem and
// leaves those of the user's problem in the same vectors.
// Returns the number of forcing rows whose dual was left at zero: none, or, when a chain of
// forcing rows passed postsolve_t::forcing_dual_limit, every forcing row that wanted one.
template <typename i_t, typename f_t>
i_t undo_lp(const lp_presolve_t<i_t, f_t>& presolve,
            rmm::device_uvector<f_t>& primal,
            rmm::device_uvector<f_t>& dual,
            rmm::device_uvector<f_t>& reduced_cost,
            cuda::stream_ref stream);

}  // namespace cuopt::mathematical_optimization::presolve_core
