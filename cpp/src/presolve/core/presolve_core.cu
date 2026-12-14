/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <presolve/core/presolve_core.hpp>
#include <presolve/core/rules.cuh>
#include <presolve/core/store.cuh>

#include <mip_heuristics/mip_constants.hpp>

#include <chrono>

namespace cuopt::mathematical_optimization::presolve_core {

namespace {

struct phase_timer_t {
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

  template <typename X>
  double lap(const X& x)
  {
    x.sync();
    const auto now       = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - start).count();
    start                = now;
    return seconds;
  }
};

// A round: detect on the state as it is, then commit; first the row rules, then the columns
// whose bounds met. A change is seen by the other rows one round later.
template <typename X, typename i_t, typename f_t>
result_t<i_t, f_t> run_with(const X& x, mip::problem_t<i_t, f_t>& pb, const options_t& options)
{
  result_t<i_t, f_t> result;
  stats_t& stats = result.stats;
  phase_timer_t total;
  phase_timer_t phase;

  state_t<X, i_t, f_t> s(x);
  load(s, pb);
  stats.t_load = phase.lap(x);

  // Semi-continuous columns need rules of their own: a problem that has one is left as it is.
  const var_t* types    = s.types.data();
  const bool has_types  = s.has_types;
  const bool can_reduce = !has_types || count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) {
                                          return types[j] == var_t::SEMI_CONTINUOUS;
                                        }) == 0;
  const int max_rounds  = can_reduce ? options.max_rounds : 0;

  auto v = s.view();
  for (int round = 0; round < max_rounds; ++round) {
    detect_rows(s, options);
    const i_t bad_row =
      first_index_if(x, s.n_rows, [=] PSC_HD(i_t r) { return v.row_tag[r] == ROW_INFEASIBLE; });
    stats.t_detect += phase.lap(x);
    if (bad_row < s.n_rows) {
      stats.infeasible_row = bad_row;
      result.status        = status_t::INFEASIBLE;
      break;
    }

    const int64_t row_changes = commit_rows(s, options, stats);
    if (row_changes < 0) {
      result.status = status_t::INFEASIBLE;
      stats.t_commit += phase.lap(x);
      break;
    }
    const int64_t col_changes = commit_fixed_columns(s, options, stats);
    stats.t_commit += phase.lap(x);

    ++stats.rounds;
    if (row_changes + col_changes == 0) { break; }
  }

  store(s, pb, result.postsolve);
  stats.t_store = phase.lap(x);
  stats.t_total = total.lap(x);
  return result;
}

}  // namespace

template <typename i_t, typename f_t>
result_t<i_t, f_t> run(mip::problem_t<i_t, f_t>& problem, const options_t& options)
{
  if (options.executor == executor_t::DEVICE) {
    return run_with(device_exec_t{problem.handle_ptr}, problem, options);
  }
  return run_with(host_exec_t{problem.handle_ptr}, problem, options);
}

#if MIP_INSTANTIATE_FLOAT
template result_t<int, float> run(mip::problem_t<int, float>& problem, const options_t& options);
#endif

#if MIP_INSTANTIATE_DOUBLE
template result_t<int, double> run(mip::problem_t<int, double>& problem, const options_t& options);
#endif

}  // namespace cuopt::mathematical_optimization::presolve_core
