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

namespace cuopt::mathematical_optimization::presolve_core {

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
  bool maximize{false};
  i_t n_rows_reduced{0};
  i_t n_cols_reduced{0};
};

template <typename i_t, typename f_t>
lp_presolve_t<i_t, f_t> presolve_lp(const optimization_problem_t<i_t, f_t>& problem,
                                    const options_t& options = {});

// Takes the primal solution, the row duals and the reduced costs of the reduced problem and
// leaves those of the user's problem in the same vectors.
template <typename i_t, typename f_t>
void undo_lp(const lp_presolve_t<i_t, f_t>& presolve,
             rmm::device_uvector<f_t>& primal,
             rmm::device_uvector<f_t>& dual,
             rmm::device_uvector<f_t>& reduced_cost,
             cuda::stream_ref stream);

}  // namespace cuopt::mathematical_optimization::presolve_core
