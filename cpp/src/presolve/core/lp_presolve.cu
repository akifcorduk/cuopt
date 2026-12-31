/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <presolve/core/executor.cuh>
#include <presolve/core/lp_fold.cuh>
#include <presolve/core/lp_presolve.hpp>
#include <presolve/core/lp_rows.cuh>

#include <mip_heuristics/mip_constants.hpp>
#include <mip_heuristics/problem/problem.cuh>

#include <raft/util/cudart_utils.hpp>

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <chrono>

namespace cuopt::mathematical_optimization::presolve_core {

// Undoes a merge of parallel rows on the row duals: a row that left gets no dual, except
// that the dual of a row that took a side from another row belongs to that row, divided by
// its ratio. The duals are those of a minimisation.
template <typename i_t, typename f_t>
static std::vector<f_t> undo_rows(const lp_rows_t<i_t, f_t>& rows, const std::vector<f_t>& y)
{
  std::vector<f_t> before((size_t)rows.n_rows, 0);
  for (size_t i = 0; i < rows.kept.size(); ++i) {
    before[rows.kept[i]] = y[i];
  }
  for (size_t i = 0; i < rows.kept.size(); ++i) {
    const i_t k    = rows.kept[i];
    const f_t dual = before[k];
    const i_t src  = dual > 0 ? rows.lo_src[k] : (dual < 0 ? rows.hi_src[k] : k);
    if (src != k) {
      before[src] = dual / rows.ratio[src];
      before[k]   = 0;
    }
  }
  return before;
}

// The user's problem without the names of its variables and rows. problem_t copies every name,
// strings on the host, and the presolve reads none of them: with tens of millions of columns
// that copy alone takes longer than the whole presolve. The arrays are copied on the device.
template <typename i_t, typename f_t>
optimization_problem_t<i_t, f_t> without_names(const optimization_problem_t<i_t, f_t>& op)
{
  optimization_problem_t<i_t, f_t> bare(op.get_handle_ptr());
  bare.set_maximize(op.get_sense());
  bare.set_objective_scaling_factor(op.get_objective_scaling_factor());
  bare.set_objective_offset(op.get_objective_offset());
  const auto& values  = op.get_constraint_matrix_values();
  const auto& indices = op.get_constraint_matrix_indices();
  const auto& offsets = op.get_constraint_matrix_offsets();
  if (!values.is_empty()) {
    bare.set_csr_constraint_matrix(values.data(),
                                   (i_t)values.size(),
                                   indices.data(),
                                   (i_t)indices.size(),
                                   offsets.data(),
                                   (i_t)offsets.size());
  }
  const auto& row_lo = op.get_constraint_lower_bounds();
  const auto& row_hi = op.get_constraint_upper_bounds();
  const auto& sides  = op.get_constraint_bounds();
  const auto& kinds  = op.get_row_types();
  if (!row_lo.is_empty()) { bare.set_constraint_lower_bounds(row_lo.data(), (i_t)row_lo.size()); }
  if (!row_hi.is_empty()) { bare.set_constraint_upper_bounds(row_hi.data(), (i_t)row_hi.size()); }
  if (!sides.is_empty()) { bare.set_constraint_bounds(sides.data(), (i_t)sides.size()); }
  if (!kinds.is_empty()) { bare.set_row_types(kinds.data(), (i_t)kinds.size()); }
  const auto& lower = op.get_variable_lower_bounds();
  const auto& upper = op.get_variable_upper_bounds();
  const auto& cost  = op.get_objective_coefficients();
  const auto& types = op.get_variable_types();
  if (!lower.is_empty()) { bare.set_variable_lower_bounds(lower.data(), (i_t)lower.size()); }
  if (!upper.is_empty()) { bare.set_variable_upper_bounds(upper.data(), (i_t)upper.size()); }
  if (!cost.is_empty()) { bare.set_objective_coefficients(cost.data(), (i_t)cost.size()); }
  if (!types.is_empty()) { bare.set_variable_types(types.data(), (i_t)types.size()); }
  bare.set_problem_category(op.get_problem_category());
  return bare;
}

template <typename i_t, typename f_t>
lp_presolve_t<i_t, f_t> presolve_lp(const optimization_problem_t<i_t, f_t>& user_op,
                                    const options_t& options)
{
  using f_t2   = typename type_2<f_t>::type;
  auto* handle = user_op.get_handle_ptr();
  auto stream  = handle->get_stream();
  lp_presolve_t<i_t, f_t> out;
  out.maximize = user_op.get_sense();

  // problem_t brings the user's problem into one form: sorted rows, a column view, both row
  // sides, default bounds and a minimisation.
  const auto start = std::chrono::steady_clock::now();
  const auto since = [&](std::chrono::steady_clock::time_point from) {
    handle->sync_stream();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
  };
  const typename mip_solver_settings_t<i_t, f_t>::tolerances_t tolerances{};
  std::optional<optimization_problem_t<i_t, f_t>> bare;
  const size_t n_names = user_op.get_variable_names().size() + user_op.get_row_names().size();
  if (n_names >= 100000 && !user_op.has_quadratic_objective() &&
      !user_op.has_quadratic_constraints()) {
    bare.emplace(without_names(user_op));
  }
  const optimization_problem_t<i_t, f_t>& op = bare.has_value() ? *bare : user_op;
  std::optional<mip::problem_t<i_t, f_t>> first;
  first.emplace(op, tolerances, false, false);
  out.seconds_setup = since(start);

  std::optional<optimization_problem_t<i_t, f_t>> folded_op;
  std::optional<mip::problem_t<i_t, f_t>> folded;
  if (options.lp_fold) {
    folded_op = fold_lp(op, *first, options, out.fold);
    if (folded_op.has_value()) {
      const auto again = std::chrono::steady_clock::now();
      first.reset();
      folded.emplace(*folded_op, tolerances, false, false);
      out.seconds_setup += since(again);
    }
  }
  mip::problem_t<i_t, f_t>* current = folded.has_value() ? &*folded : &*first;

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
      merged.emplace(*merged_op, tolerances, false, false);
      out.seconds_setup += since(again);
      current = &*merged;
    }
  }

  options_t core_options      = options;
  core_options.dual_postsolve = true;
  core_options.finish_problem = false;
  auto result                 = run(*current, core_options);
  // Forcing rows, or bounds taken from rows, that set off a cascade without end are given up:
  // the rules run again without them, on the problem as it was.
  std::optional<mip::problem_t<i_t, f_t>> retry;
  while (result.status == status_t::OK &&
         (result.stats.forcing_cascade || result.stats.propagation_cascade)) {
    const auto again = std::chrono::steady_clock::now();
    const auto& stage_op =
      merged_op.has_value() ? *merged_op : (folded_op.has_value() ? *folded_op : op);
    merged.reset();
    folded.reset();
    first.reset();
    retry.emplace(stage_op, tolerances, false, false);
    out.seconds_setup += since(again);
    current = &*retry;
    if (result.stats.propagation_cascade) {
      core_options.bound_propagation = false;
    } else {
      core_options.forcing_rows = false;
    }
    result = run(*current, core_options);
  }
  mip::problem_t<i_t, f_t>& problem = *current;
  out.status                        = result.status;
  out.stats                         = result.stats;
  out.postsolve                     = std::move(result.postsolve);
  out.seconds                       = since(start);
  if (out.status != status_t::OK) { return out; }

  const auto output  = std::chrono::steady_clock::now();
  const i_t n        = problem.n_variables;
  const i_t m        = problem.n_constraints;
  const i_t nnz      = problem.nnz;
  out.n_rows_reduced = m;
  out.n_cols_reduced = n;

  // Lower bounds to zero. The sum for the offset is taken in blocks, in column order.
  if (options.shift_lower_bounds && n > 0 && m > 0 && nnz > 0) {
    const device_exec_t x{handle};
    f_t2* b          = problem.variable_bounds.data();
    const f_t limit  = (f_t)options.shift_max_bound;
    const auto moves = [=] PSC_HD(i_t j) {
      const f_t l = b[j].x;
      return l > 0 && l <= limit;
    };
    out.n_shifted = count_index_if(x, n, moves);
    if (out.n_shifted > 0) {
      rmm::device_uvector<f_t> shift(n, stream);
      f_t* sh             = shift.data();
      const f_t* cost_now = problem.objective_coefficients.data();
      for_each_index(x, n, [=] PSC_HD(i_t j) {
        const bool take = moves(j);
        const f_t l     = b[j].x;
        sh[j]           = take ? l : (f_t)0;
        if (take) {
          b[j].x = 0;
          b[j].y -= l;
        }
      });
      const f_t moved = blocked_sum<device_exec_t, i_t, f_t>(
        x, n, [=] PSC_HD(i_t j) -> f_t { return cost_now[j] * sh[j]; });
      std::vector<f_t> host_shift(n);
      raft::copy(host_shift.data(), shift.data(), n, stream);
      handle->sync_stream();
      const i_t* off    = problem.offsets.data();
      const i_t* var    = problem.variables.data();
      const f_t* val    = problem.coefficients.data();
      f_t* row_lo       = problem.constraint_lower_bounds.data();
      f_t* row_hi       = problem.constraint_upper_bounds.data();
      const auto pieces = cut_ranges<device_exec_t, i_t>(x, m, off);
      reduce_ranges(
        x,
        pieces,
        m,
        off,
        (f_t)0,
        [=] PSC_HD(i_t) { return false; },
        [=] PSC_HD(f_t & part, i_t k) { part += val[k] * sh[var[k]]; },
        [=] PSC_HD(f_t & part, const f_t& later) { part += later; },
        [=] PSC_HD(i_t r, const f_t& part) {
          row_lo[r] -= part;
          row_hi[r] -= part;
        });
      problem.presolve_data.objective_offset += moved;
      problem.objective_offset += moved;
      out.shift = std::move(host_shift);
    }
  }

  // The rules leave rows that have become multiples of each other.
  if (options.parallel_rows) {
    bool infeasible = false;
    auto final_op   = merge_parallel_rows(op, problem, options, out.rows_after, infeasible);
    if (infeasible) {
      out.status  = status_t::INFEASIBLE;
      out.seconds = since(start);
      return out;
    }
    if (final_op.has_value()) {
      out.n_rows_reduced = out.rows_after.n_rows_kept;
      out.reduced.emplace(std::move(*final_op));
      out.seconds_output = since(output);
      out.seconds        = since(start);
      return out;
    }
  }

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
  // A problem that the presolve has solved completely stays empty: the setters take no empty
  // arrays, and the solve path asks for zero rows and zero columns.
  if (n > 0 && m > 0 && nnz > 0) {
    reduced.set_csr_constraint_matrix(problem.coefficients.data(),
                                      nnz,
                                      problem.variables.data(),
                                      nnz,
                                      problem.offsets.data(),
                                      m + 1);
    reduced.set_constraint_lower_bounds(problem.constraint_lower_bounds.data(), m);
    reduced.set_constraint_upper_bounds(problem.constraint_upper_bounds.data(), m);
    reduced.set_variable_lower_bounds(lower.data(), n);
    reduced.set_variable_upper_bounds(upper.data(), n);
    reduced.set_objective_coefficients(cost.data(), n);
  }
  out.reduced.emplace(std::move(reduced));
  out.seconds_output = since(output);
  out.seconds        = since(start);
  return out;
}

template <typename i_t, typename f_t>
i_t undo_lp(const lp_presolve_t<i_t, f_t>& presolve,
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
  // The columns come back from a lower bound of zero to their own.
  for (size_t j = 0; j < presolve.shift.size() && j < n; ++j) {
    x[j] += presolve.shift[j];
  }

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
  // The second merge came after the rules, so it is undone before them.
  if (presolve.rows_after.applied) { y = undo_rows(presolve.rows_after, y); }
  auto full = post.restore(x, y, d);
  // A forcing row past the limit means a chain of forcing rows has grown the duals; the rows
  // undone before it already carry that growth. The duals are then restored without any
  // forcing dual: bounded, and with a reduced cost that can point away from the bound on the
  // columns those rows fixed.
  const i_t forcing_left = full.forcing_rows_left;
  if (forcing_left > 0) { full = post.restore(x, y, d, (f_t)0); }
  // The first merge of parallel rows came before the rules, so it is undone after them.
  if (presolve.rows.applied) { full.y = undo_rows(presolve.rows, full.y); }
  for (auto& value : full.y) {
    value *= sign;
  }
  for (auto& value : full.d) {
    value *= sign;
  }

  // The fold was the first step of the presolve, so it is undone last: a column takes the
  // value of its class; the dual of a class row and the reduced cost of a class column are
  // shared evenly by the members.
  const auto& fold = presolve.fold;
  if (fold.applied) {
    std::vector<f_t> x_user((size_t)fold.n_cols);
    std::vector<f_t> d_user((size_t)fold.n_cols);
    std::vector<f_t> y_user((size_t)fold.n_rows);
    for (size_t j = 0; j < x_user.size(); ++j) {
      const i_t u = fold.col_class[j];
      x_user[j]   = full.x[u];
      d_user[j]   = full.d[u] / (f_t)fold.col_class_size[u];
    }
    for (size_t i = 0; i < y_user.size(); ++i) {
      const i_t t = fold.row_class[i];
      y_user[i]   = full.y[t] / (f_t)fold.row_class_size[t];
    }
    full.x = std::move(x_user);
    full.y = std::move(y_user);
    full.d = std::move(d_user);
  }

  primal.resize(full.x.size(), stream);
  dual.resize(full.y.size(), stream);
  reduced_cost.resize(full.d.size(), stream);
  raft::copy(primal.data(), full.x.data(), full.x.size(), stream);
  raft::copy(dual.data(), full.y.data(), full.y.size(), stream);
  raft::copy(reduced_cost.data(), full.d.data(), full.d.size(), stream);
  stream.sync();
  return forcing_left > 0 ? full.forcing_rows_left : 0;
}

#if MIP_INSTANTIATE_FLOAT
template optimization_problem_t<int, float> without_names(
  const optimization_problem_t<int, float>& problem);
template lp_presolve_t<int, float> presolve_lp(const optimization_problem_t<int, float>& problem,
                                               const options_t& options);
template int undo_lp(const lp_presolve_t<int, float>& presolve,
                     rmm::device_uvector<float>& primal,
                     rmm::device_uvector<float>& dual,
                     rmm::device_uvector<float>& reduced_cost,
                     cuda::stream_ref stream);
#endif

#if MIP_INSTANTIATE_DOUBLE
template optimization_problem_t<int, double> without_names(
  const optimization_problem_t<int, double>& problem);
template lp_presolve_t<int, double> presolve_lp(const optimization_problem_t<int, double>& problem,
                                                const options_t& options);
template int undo_lp(const lp_presolve_t<int, double>& presolve,
                     rmm::device_uvector<double>& primal,
                     rmm::device_uvector<double>& dual,
                     rmm::device_uvector<double>& reduced_cost,
                     cuda::stream_ref stream);
#endif

}  // namespace cuopt::mathematical_optimization::presolve_core
