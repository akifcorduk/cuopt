/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <presolve/core/lp_presolve.hpp>

#include <mip_heuristics/mip_constants.hpp>
#include <mip_heuristics/problem/problem.cuh>

#include <raft/util/cudart_utils.hpp>

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

namespace cuopt::mathematical_optimization::presolve_core {

template <typename i_t, typename f_t>
lp_presolve_t<i_t, f_t> presolve_lp(const optimization_problem_t<i_t, f_t>& op,
                                    const options_t& options)
{
  using f_t2   = typename type_2<f_t>::type;
  auto* handle = op.get_handle_ptr();
  auto stream  = handle->get_stream();
  lp_presolve_t<i_t, f_t> out;
  out.maximize = op.get_sense();

  // problem_t brings the user's problem into one form: sorted rows, a column view, both row
  // sides, default bounds and a minimisation.
  mip::problem_t<i_t, f_t> problem(
    op, typename mip_solver_settings_t<i_t, f_t>::tolerances_t{}, false, false);

  options_t core_options      = options;
  core_options.dual_postsolve = true;
  core_options.finish_problem = false;
  auto result                 = run(problem, core_options);
  out.status                  = result.status;
  out.stats                   = result.stats;
  out.postsolve               = std::move(result.postsolve);
  if (out.status != status_t::OK) { return out; }

  const i_t n        = problem.n_variables;
  const i_t m        = problem.n_constraints;
  const i_t nnz      = problem.nnz;
  out.n_rows_reduced = m;
  out.n_cols_reduced = n;

  optimization_problem_t<i_t, f_t> reduced(handle);
  reduced.set_maximize(out.maximize);
  reduced.set_objective_scaling_factor(op.get_objective_scaling_factor());
  const f_t offset = problem.presolve_data.objective_offset;
  reduced.set_objective_offset(out.maximize ? -offset : offset);

  // The setters copy from device pointers, so the reduced model never passes through the host.
  rmm::device_uvector<f_t> lower(n, stream);
  rmm::device_uvector<f_t> upper(n, stream);
  rmm::device_uvector<f_t> cost(n, stream);
  const f_t2* bounds = problem.variable_bounds.data();
  const f_t* c       = problem.objective_coefficients.data();
  f_t* lb            = lower.data();
  f_t* ub            = upper.data();
  f_t* user_cost     = cost.data();
  const f_t sign     = out.maximize ? (f_t)-1 : (f_t)1;
  thrust::for_each_n(
    handle->get_thrust_policy(), thrust::counting_iterator<i_t>(0), n, [=] __device__(i_t j) {
      lb[j]        = bounds[j].x;
      ub[j]        = bounds[j].y;
      user_cost[j] = sign * c[j];
    });
  reduced.set_csr_constraint_matrix(
    problem.coefficients.data(), nnz, problem.variables.data(), nnz, problem.offsets.data(), m + 1);
  reduced.set_constraint_lower_bounds(problem.constraint_lower_bounds.data(), m);
  reduced.set_constraint_upper_bounds(problem.constraint_upper_bounds.data(), m);
  reduced.set_variable_lower_bounds(lower.data(), n);
  reduced.set_variable_upper_bounds(upper.data(), n);
  reduced.set_objective_coefficients(cost.data(), n);
  handle->sync_stream();
  out.reduced.emplace(std::move(reduced));
  return out;
}

template <typename i_t, typename f_t>
void undo_lp(const lp_presolve_t<i_t, f_t>& presolve,
             rmm::device_uvector<f_t>& primal,
             rmm::device_uvector<f_t>& dual,
             rmm::device_uvector<f_t>& reduced_cost,
             cuda::stream_ref stream)
{
  const auto& post = presolve.postsolve;
  const size_t n   = (size_t)presolve.n_cols_reduced;
  const size_t m   = (size_t)presolve.n_rows_reduced;
  std::vector<f_t> x(n, 0);
  std::vector<f_t> y(m, 0);
  std::vector<f_t> d(n, 0);
  // A solve that stopped without a point leaves vectors of another size: the restore then
  // starts from zeros.
  if (primal.size() == n) { raft::copy(x.data(), primal.data(), n, stream); }
  if (dual.size() == m) { raft::copy(y.data(), dual.data(), m, stream); }
  if (reduced_cost.size() == n) { raft::copy(d.data(), reduced_cost.data(), n, stream); }
  stream.sync();

  // The log is in the minimisation form problem_t works in. The duals of max c'x are the
  // negated duals of min -c'x.
  const f_t sign = presolve.maximize ? (f_t)-1 : (f_t)1;
  if (presolve.maximize) {
    for (auto& value : y) {
      value = -value;
    }
    for (auto& value : d) {
      value = -value;
    }
  }
  auto full = post.restore(x, y, d);
  for (auto& value : full.y) {
    value *= sign;
  }
  for (auto& value : full.d) {
    value *= sign;
  }

  primal.resize(full.x.size(), stream);
  dual.resize(full.y.size(), stream);
  reduced_cost.resize(full.d.size(), stream);
  raft::copy(primal.data(), full.x.data(), full.x.size(), stream);
  raft::copy(dual.data(), full.y.data(), full.y.size(), stream);
  raft::copy(reduced_cost.data(), full.d.data(), full.d.size(), stream);
  stream.sync();
}

#if MIP_INSTANTIATE_FLOAT
template lp_presolve_t<int, float> presolve_lp(const optimization_problem_t<int, float>& problem,
                                               const options_t& options);
template void undo_lp(const lp_presolve_t<int, float>& presolve,
                      rmm::device_uvector<float>& primal,
                      rmm::device_uvector<float>& dual,
                      rmm::device_uvector<float>& reduced_cost,
                      cuda::stream_ref stream);
#endif

#if MIP_INSTANTIATE_DOUBLE
template lp_presolve_t<int, double> presolve_lp(const optimization_problem_t<int, double>& problem,
                                                const options_t& options);
template void undo_lp(const lp_presolve_t<int, double>& presolve,
                      rmm::device_uvector<double>& primal,
                      rmm::device_uvector<double>& dual,
                      rmm::device_uvector<double>& reduced_cost,
                      cuda::stream_ref stream);
#endif

}  // namespace cuopt::mathematical_optimization::presolve_core
