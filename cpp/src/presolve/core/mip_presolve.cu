/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <presolve/core/executor.cuh>
#include <presolve/core/lp_rows.cuh>
#include <presolve/core/mip_presolve.hpp>

#include <mip_heuristics/mip_constants.hpp>
#include <mip_heuristics/problem/problem.cuh>

#include <raft/util/cudart_utils.hpp>

#include <thrust/count.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <chrono>
#include <limits>

namespace cuopt::mathematical_optimization::presolve_core {

options_t mip_options(bool dual_reductions)
{
  options_t options;
  options.lp_fold            = false;
  options.shift_lower_bounds = false;
  options.dual_postsolve     = false;
  options.finish_problem     = false;
  options.ray_columns        = false;
  options.pair_merges        = false;
  // A bound that is off by the tolerance of a continuous column is not worth a fixed column.
  options.near_fix_tolerance = 0;

  options.bound_propagation      = true;
  options.propagation_sweeps     = 8;
  options.coefficient_tightening = true;
  // The cascade limits protect the duals of an LP. A MIP has none to restore.
  options.forcing_cascade_rounds     = std::numeric_limits<int>::max();
  options.propagation_cascade_rounds = std::numeric_limits<int>::max();

  options.dual_fixing              = dual_reductions;
  options.dominated_columns        = dual_reductions;
  options.dominated_duplicates     = dual_reductions;
  options.costed_inequality_slacks = dual_reductions;
  return options;
}

template <typename i_t, typename f_t>
mip_presolve_t<i_t, f_t> presolve_mip(const optimization_problem_t<i_t, f_t>& user_op,
                                      const options_t& options,
                                      bool keep_user_problem)
{
  using f_t2   = typename type_2<f_t>::type;
  auto* handle = user_op.get_handle_ptr();
  auto stream  = handle->get_stream();
  auto policy  = handle->get_thrust_policy();
  mip_presolve_t<i_t, f_t> out;
  out.maximize    = user_op.get_sense();
  out.n_rows_user = user_op.get_n_constraints();
  out.n_cols_user = user_op.get_n_variables();
  out.nnz_user    = user_op.get_nnz();

  const auto start = std::chrono::steady_clock::now();
  const auto since = [&](std::chrono::steady_clock::time_point from) {
    handle->sync_stream();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
  };

  // problem_t brings the user's problem into one form: sorted rows, a column view, both row
  // sides, default bounds and a minimisation. The presolve reads no names.
  const typename mip_solver_settings_t<i_t, f_t>::tolerances_t tolerances{};
  const optimization_problem_t<i_t, f_t> op = without_names(user_op);
  std::optional<mip::problem_t<i_t, f_t>> first;
  first.emplace(op, tolerances, false, false);
  mip::problem_t<i_t, f_t>* current = &*first;
  const i_t n_user                  = first->n_variables;
  const bool has_types              = n_user > 0 && first->variable_types.size() == (size_t)n_user;

  out.is_integer.assign((size_t)n_user, 0);
  if (has_types) {
    std::vector<var_t> types((size_t)n_user);
    raft::copy(types.data(), first->variable_types.data(), n_user, stream);
    handle->sync_stream();
    for (i_t j = 0; j < n_user; ++j) {
      out.is_integer[j] = types[j] == var_t::INTEGER;
    }
    // The rules take the bounds of an integer column as integers.
    f_t2* bounds      = first->variable_bounds.data();
    const var_t* tp   = first->variable_types.data();
    const f_t int_tol = (f_t)options.integrality_tolerance;
    thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), n_user, [=] __device__(i_t j) {
      if (tp[j] != var_t::INTEGER) { return; }
      bounds[j].x = ceil(bounds[j].x - int_tol);
      bounds[j].y = floor(bounds[j].y + int_tol);
    });
  }

  if (keep_user_problem) {
    const i_t m_user   = first->n_constraints;
    const i_t nnz_user = first->nnz;
    auto& user         = out.user;
    user.offsets.resize((size_t)m_user + 1);
    user.indices.resize((size_t)nnz_user);
    user.values.resize((size_t)nnz_user);
    user.row_lo.resize((size_t)m_user);
    user.row_hi.resize((size_t)m_user);
    user.lower.resize((size_t)n_user);
    user.upper.resize((size_t)n_user);
    std::vector<f_t2> both((size_t)n_user);
    if (first->offsets.size() == user.offsets.size()) {
      raft::copy(user.offsets.data(), first->offsets.data(), user.offsets.size(), stream);
    } else {
      std::fill(user.offsets.begin(), user.offsets.end(), 0);
    }
    raft::copy(user.indices.data(), first->variables.data(), nnz_user, stream);
    raft::copy(user.values.data(), first->coefficients.data(), nnz_user, stream);
    raft::copy(user.row_lo.data(), first->constraint_lower_bounds.data(), m_user, stream);
    raft::copy(user.row_hi.data(), first->constraint_upper_bounds.data(), m_user, stream);
    raft::copy(both.data(), first->variable_bounds.data(), n_user, stream);
    handle->sync_stream();
    for (i_t j = 0; j < n_user; ++j) {
      user.lower[j] = both[j].x;
      user.upper[j] = both[j].y;
    }
  }
  out.seconds_setup = since(start);

  // A row that is a multiple of another leaves; the other row keeps the tightest sides.
  std::optional<optimization_problem_t<i_t, f_t>> merged_op;
  std::optional<mip::problem_t<i_t, f_t>> merged;
  if (options.parallel_rows) {
    bool infeasible = false;
    merged_op       = merge_parallel_rows(op, *current, options, out.rows, infeasible);
    if (infeasible) {
      out.status  = status_t::INFEASIBLE;
      out.seconds = since(start);
      return out;
    }
    if (merged_op.has_value()) {
      const auto again = std::chrono::steady_clock::now();
      if (has_types) { merged_op->set_variable_types(current->variable_types.data(), n_user); }
      merged_op->set_problem_category(op.get_problem_category());
      merged.emplace(*merged_op, tolerances, false, false);
      first.reset();
      current = &*merged;
      out.seconds_setup += since(again);
    }
  }

  options_t core_options            = options;
  core_options.dual_postsolve       = false;
  core_options.finish_problem       = false;
  auto result                       = run(*current, core_options);
  mip::problem_t<i_t, f_t>& problem = *current;
  out.status                        = result.status;
  out.stats                         = result.stats;
  out.postsolve                     = std::move(result.postsolve);
  out.seconds                       = since(start);
  if (out.status != status_t::OK) { return out; }

  const auto output = std::chrono::steady_clock::now();
  const i_t n       = problem.n_variables;
  const i_t m       = problem.n_constraints;
  const i_t nnz     = problem.nnz;
  // Columns without a row are not a problem the solve path takes.
  if (n > 0 && (m == 0 || nnz == 0)) {
    out.applied = false;
    out.seconds = since(start);
    return out;
  }

  // The rules leave rows that have become multiples of each other.
  std::optional<optimization_problem_t<i_t, f_t>> final_op;
  if (options.parallel_rows && n > 0) {
    bool infeasible = false;
    final_op        = merge_parallel_rows(op, problem, options, out.rows_after, infeasible);
    if (infeasible) {
      out.status  = status_t::INFEASIBLE;
      out.seconds = since(start);
      return out;
    }
  }
  if (!final_op.has_value()) {
    final_op.emplace(handle);
    final_op->set_maximize(out.maximize);
    final_op->set_objective_scaling_factor(op.get_objective_scaling_factor());
    const f_t offset = problem.presolve_data.objective_offset;
    final_op->set_objective_offset(out.maximize ? -offset : offset);
    if (n > 0) {
      // The setters copy from device pointers, so the reduced model never passes through the
      // host.
      rmm::device_uvector<f_t> lower(n, stream);
      rmm::device_uvector<f_t> upper(n, stream);
      rmm::device_uvector<f_t> cost(n, stream);
      const f_t2* bounds = problem.variable_bounds.data();
      const f_t* c       = problem.objective_coefficients.data();
      f_t* lb            = lower.data();
      f_t* ub            = upper.data();
      f_t* user_cost     = cost.data();
      const f_t sign     = out.maximize ? (f_t)-1 : (f_t)1;
      thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), n, [=] __device__(i_t j) {
        lb[j]        = bounds[j].x;
        ub[j]        = bounds[j].y;
        user_cost[j] = sign * c[j];
      });
      final_op->set_csr_constraint_matrix(problem.coefficients.data(),
                                          nnz,
                                          problem.variables.data(),
                                          nnz,
                                          problem.offsets.data(),
                                          m + 1);
      final_op->set_constraint_lower_bounds(problem.constraint_lower_bounds.data(), m);
      final_op->set_constraint_upper_bounds(problem.constraint_upper_bounds.data(), m);
      final_op->set_variable_lower_bounds(lower.data(), n);
      final_op->set_variable_upper_bounds(upper.data(), n);
      final_op->set_objective_coefficients(cost.data(), n);
    }
  }
  if (n > 0 && problem.variable_types.size() == (size_t)n) {
    final_op->set_variable_types(problem.variable_types.data(), n);
    out.n_integers_reduced = (i_t)thrust::count(
      policy, problem.variable_types.begin(), problem.variable_types.begin() + n, var_t::INTEGER);
  }
  final_op->set_problem_category(user_op.get_problem_category());
  out.n_cols_reduced = n;
  out.n_rows_reduced = n > 0 ? final_op->get_n_constraints() : 0;
  out.nnz_reduced    = n > 0 ? final_op->get_nnz() : 0;

  // A column the presolve added stands for the columns it was made of; the first of them that
  // is a column of the user's problem is its place in the map.
  const auto& post  = out.postsolve;
  const i_t n_added = post.n_cols_total - post.n_cols_orig;
  std::vector<i_t> stands_for((size_t)n_added, 0);
  for (size_t i = 0; i < post.mrg_z.size(); ++i) {
    i_t j = post.mrg_j[i];
    if (j >= post.n_cols_orig) { j = stands_for[j - post.n_cols_orig]; }
    stands_for[post.mrg_z[i] - post.n_cols_orig] = j;
  }
  out.reduced_to_original.resize((size_t)n);
  out.original_to_reduced.assign((size_t)post.n_cols_orig, -1);
  for (i_t i = 0; i < n; ++i) {
    const i_t old = post.col_new_to_old[i];
    if (old < post.n_cols_orig) {
      out.reduced_to_original[i]   = old;
      out.original_to_reduced[old] = i;
    } else {
      out.reduced_to_original[i] = stands_for[old - post.n_cols_orig];
    }
  }

  out.reduced.emplace(std::move(*final_op));
  out.applied        = true;
  out.seconds_output = since(output);
  out.seconds        = since(start);
  return out;
}

#if MIP_INSTANTIATE_FLOAT
template mip_presolve_t<int, float> presolve_mip(const optimization_problem_t<int, float>& problem,
                                                 const options_t& options,
                                                 bool keep_user_problem);
#endif

#if MIP_INSTANTIATE_DOUBLE
template mip_presolve_t<int, double> presolve_mip(
  const optimization_problem_t<int, double>& problem,
  const options_t& options,
  bool keep_user_problem);
#endif

}  // namespace cuopt::mathematical_optimization::presolve_core
