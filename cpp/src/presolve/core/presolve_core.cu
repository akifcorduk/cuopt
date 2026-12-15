/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <presolve/core/bounds.cuh>
#include <presolve/core/presolve_core.hpp>
#include <presolve/core/rebuild.cuh>

#include <mip_heuristics/mip_constants.hpp>

#include <cstdio>
#include <cstdlib>

namespace cuopt::mathematical_optimization::presolve_core {

namespace {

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
  s.dual      = options.dual_postsolve;
  s.finish    = options.finish_problem;
  s.propagate = options.bound_propagation && options.propagation_sweeps > 0;
  load(s, pb);
  stats.t_load = phase.lap(x);

  // Semi-continuous columns need rules of their own: a problem that has one is left as it is.
  const var_t* types    = s.types.data();
  const bool has_types  = s.has_types;
  const bool can_reduce = !has_types || count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) {
                                          return types[j] == var_t::SEMI_CONTINUOUS;
                                        }) == 0;
  const int max_rounds  = can_reduce ? options.max_rounds : 0;

  bool duplicates_checked = false;
  bool substitute         = options.doubleton_equations;
  bool merge_duplicates   = options.duplicate_columns;
  int sweeps_left         = s.propagate ? options.propagation_sweeps : 0;
  // Rounds since the last sweep that moved a bound; before the first, since the start.
  int since_sweep = 0;
  for (int round = 0; round < max_rounds; ++round) {
    auto v = s.view();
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
    // The columns: those whose bounds met, those the objective fixes, then the slacks.
    tag_fixed_columns(s, options);
    const i_t by_bounds =
      count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_FIXED; });
    const bool bounded = detect_columns(s, options, stats);
    stats.cols_dual_fixed +=
      count_index_if(x, s.n_cols, [=] PSC_HD(i_t j) { return v.col_tag[j] == COL_FIXED; }) -
      by_bounds;
    if (!bounded) {
      result.status = status_t::UNBOUNDED_OR_INFEASIBLE;
      stats.t_commit += phase.lap(x);
      break;
    }
    const int64_t fixed_changes = commit_fixed_columns(s, stats);
    const int64_t ray_changes   = commit_ray_columns(s, stats);
    const int64_t slack_changes = commit_slack_columns(s, stats);
    const int64_t col_changes   = fixed_changes + ray_changes + slack_changes;
    stats.t_commit += phase.lap(x);

    const int64_t accepted = substitute ? accept_doubletons(s, options, round, stats) : 0;
    stats.t_accept += phase.lap(x);
    ++stats.rounds;
    ++since_sweep;

    // Pending substitutions wait until they and the removed rows are a large enough share of
    // the matrix, or until nothing else moves.
    const int64_t changes = row_changes + col_changes + accepted;
    const bool pending    = s.n_pending > 0 || s.n_merge_pending > 0;
    bool rebuilt          = false;
    if (pending &&
        (changes == 0 || (double)rebuild_load(s) >= options.rebuild_threshold * (double)s.nnz)) {
      rebuilt              = true;
      const i_t nnz_before = s.nnz;
      if (!rebuild(s, options, stats)) { result.status = status_t::INFEASIBLE; }
      // A rebuild writes the whole matrix again. One that took little out of it does not pay
      // for the next.
      if ((double)(nnz_before - s.nnz) < options.min_rebuild_gain * (double)nnz_before) {
        substitute       = false;
        merge_duplicates = false;
      }
    }
    stats.t_rebuild += phase.lap(x);
    if (result.status != status_t::OK) { break; }
    const bool swept = stats.propagation_sweeps > 0;
    if (swept && changes > 0 && since_sweep > stats.rounds_after_sweep) {
      stats.rounds_after_sweep = since_sweep;
    }
    if (swept && changes > 0 && since_sweep >= options.propagation_cascade_rounds) {
      stats.propagation_cascade = true;
      break;
    }
    if (!swept && stats.rows_forcing > 0 && changes > 0 &&
        since_sweep >= options.forcing_cascade_rounds) {
      stats.forcing_cascade = true;
      break;
    }

    // Bounds from the rows and duplicate columns need a pass over all columns, so they are
    // looked for only when the other rules have come to rest; duplicates again after something
    // has changed since. At rest every row's activity is current and nothing waits for a
    // rebuild.
    if (changes == 0 && !rebuilt) {
      if (sweeps_left > 0) {
        --sweeps_left;
        detect_bounds(s, options);
        stats.t_detect += phase.lap(x);
        // TEMP-EXPERIMENT (not for a commit): print a small sweep.
        if (std::getenv("CUOPT_PSC_DEBUG_BOUNDS") != nullptr) {
          const auto h_lb_row = x.to_host(s.prop_lb_row);
          const auto h_ub_row = x.to_host(s.prop_ub_row);
          size_t found        = 0;
          for (size_t j = 0; j < h_lb_row.size(); ++j) {
            found += (h_lb_row[j] >= 0) + (h_ub_row[j] >= 0);
          }
          printf("PSC_DEBUG sweep at round %d: %zu bounds\n", stats.rounds, found);
          if (found <= 40) {
            const auto h_plb   = x.to_host(s.prop_lb);
            const auto h_pub   = x.to_host(s.prop_ub);
            const auto h_lbc   = x.to_host(s.prop_lb_coef);
            const auto h_ubc   = x.to_host(s.prop_ub_coef);
            const auto h_lb    = x.to_host(s.lb);
            const auto h_ub    = x.to_host(s.ub);
            const auto h_amin  = x.to_host(s.act_min);
            const auto h_amax  = x.to_host(s.act_max);
            const auto h_imin  = x.to_host(s.min_inf);
            const auto h_imax  = x.to_host(s.max_inf);
            const auto h_lo    = x.to_host(s.row_lo);
            const auto h_hi    = x.to_host(s.row_hi);
            const auto h_fix   = x.to_host(s.row_fixed);
            const auto h_live  = x.to_host(s.row_live);
            const auto h_rs    = x.to_host(s.row_start);
            const auto h_ci    = x.to_host(s.col_idx);
            const auto h_val   = x.to_host(s.val);
            const auto h_alive = x.to_host(s.col_alive);
            const auto h_chg   = x.to_host(s.row_changed);
            const auto h_cost  = x.to_host(s.cost);
            for (size_t j = 0; j < h_lb_row.size(); ++j) {
              for (int side = 0; side < 2; ++side) {
                const i_t r = side == 0 ? h_lb_row[j] : h_ub_row[j];
                if (r < 0) { continue; }
                printf(
                  "PSC_DEBUG col %zu %s: [%.17g, %.17g] -> %.17g coef %.17g cost %g | row %d live "
                  "%d "
                  "changed %d lo %.17g hi %.17g fixed %.17g act_min %.17g (%d inf) act_max %.17g "
                  "(%d inf)\n",
                  j,
                  side == 0 ? "lb" : "ub",
                  h_lb[j],
                  h_ub[j],
                  side == 0 ? h_plb[j] : h_pub[j],
                  side == 0 ? h_lbc[j] : h_ubc[j],
                  h_cost[j],
                  (int)r,
                  (int)h_live[r],
                  (int)h_chg[r],
                  h_lo[r],
                  h_hi[r],
                  h_fix[r],
                  h_amin[r],
                  (int)h_imin[r],
                  h_amax[r],
                  (int)h_imax[r]);
                if (h_live[r] <= 12) {
                  for (i_t k = h_rs[r]; k < h_rs[r + 1]; ++k) {
                    const i_t q = h_ci[k];
                    printf("PSC_DEBUG    entry col %d a %.17g alive %d [%.17g, %.17g]\n",
                           (int)q,
                           h_val[k],
                           (int)h_alive[q],
                           h_lb[q],
                           h_ub[q]);
                  }
                }
              }
            }
          }
        }
        const int64_t tightened = commit_bounds(s, options, stats);
        stats.t_commit += phase.lap(x);
        if (tightened < 0) {
          result.status = status_t::INFEASIBLE;
          break;
        }
        if (tightened > 0) {
          duplicates_checked = false;
          since_sweep        = 0;
          continue;
        }
      }
      if (!merge_duplicates || duplicates_checked) { break; }
      const int64_t merged = accept_duplicate_columns(s, options, stats);
      stats.t_accept += phase.lap(x);
      duplicates_checked = true;
      if (merged == 0) { break; }
    } else {
      duplicates_checked = false;
    }
  }
  if (result.status == status_t::OK && (s.n_pending > 0 || s.n_merge_pending > 0)) {
    if (!rebuild(s, options, stats)) { result.status = status_t::INFEASIBLE; }
    stats.t_rebuild += phase.lap(x);
  }

  store(s, pb, result.postsolve, stats);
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
