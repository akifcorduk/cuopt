/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization {

namespace mip {
template <typename i_t, typename f_t>
class problem_t;
}

namespace presolve_core {

enum class status_t { OK, INFEASIBLE };
enum class executor_t { DEVICE, HOST };

struct options_t {
  executor_t executor = executor_t::DEVICE;
  int max_rounds      = 100;

  bool singleton_rows      = true;
  bool redundant_rows      = true;
  bool fixed_columns       = true;
  bool doubleton_equations = true;
  bool duplicate_columns   = true;

  // A row is infeasible when an activity bound misses a side by more than this (relative).
  double feasibility_tolerance = 1e-6;
  // A side counts as implied by the bounds when the activity bound reaches it within this.
  double implied_tolerance = 1e-9;
  // A column is fixed when its bounds are closer than this (relative to the lower bound).
  double fix_tolerance             = 1e-9;
  double integrality_tolerance     = 1e-5;
  double min_singleton_coefficient = 1e-7;

  // A substitution x = (b - a y) / c is taken only when |a / c| is at most this.
  double max_substitution_factor = 1e3;
  // Two entries that meet in one position are dropped when their sum is below this, relative
  // to the larger of them.
  double cancel_tolerance = 1e-10;
  // Two columns are duplicates when every pair of entries, and the cost, agree to this.
  double duplicate_tolerance = 1e-9;
  // Substitutions wait for a rebuild. It runs when the nonzeros they claim plus the nonzeros
  // of removed rows reach this share of the matrix, when a round changes nothing else, and at
  // the end.
  double rebuild_threshold = 0.05;
};

struct stats_t {
  int rounds             = 0;
  int64_t rows_redundant = 0;
  int64_t rows_singleton = 0;
  int64_t cols_fixed     = 0;
  int64_t bound_changes  = 0;
  int64_t substitutions  = 0;
  // Doubleton findings summed over the rounds. A finding that loses a conflict or waits behind
  // a claim is found again later, so this counts it once per round.
  int64_t substitution_findings = 0;
  int rebuilds                  = 0;
  int64_t merges                = 0;
  int infeasible_row            = -1;
  int infeasible_col            = -1;

  // Seconds, with the stream synchronised at the end of each phase.
  double t_load    = 0;
  double t_detect  = 0;
  double t_commit  = 0;
  double t_store   = 0;
  double t_total   = 0;
  double t_accept  = 0;
  double t_rebuild = 0;

  // The parts of t_store: renumbering and dropping dead entries, the column view, the log's
  // move to the host, and the problem's own refresh of its derived tables.
  double t_store_compact   = 0;
  double t_store_transpose = 0;
  double t_store_log       = 0;
  double t_store_refresh   = 0;
};

enum row_record_kind_t : uint8_t { REC_ROW_REDUNDANT = 1, REC_ROW_SINGLETON = 2 };

// The postsolve log. A layer is the group of records written by one commit. Layers are undone
// in reverse order; inside a layer no record needs the result of another.
template <typename i_t, typename f_t>
struct postsolve_t {
  struct layer_t {
    i_t row_begin;
    i_t row_end;
    i_t col_begin;
    i_t col_end;
    i_t sub_begin;
    i_t sub_end;
    i_t mrg_begin;
    i_t mrg_end;
  };

  i_t n_rows_orig{0};
  i_t n_cols_orig{0};
  // The original columns and the columns added during the presolve.
  i_t n_cols_total{0};
  std::vector<i_t> row_new_to_old;
  std::vector<i_t> col_new_to_old;

  // Removed rows. For a singleton row: its column, coefficient and the sides it had after the
  // removed columns were taken off.
  std::vector<i_t> row;
  std::vector<uint8_t> row_kind;
  std::vector<i_t> row_col;
  std::vector<f_t> row_coef;
  std::vector<f_t> row_lo;
  std::vector<f_t> row_hi;

  // Removed columns with the value they take.
  std::vector<i_t> col;
  std::vector<f_t> col_value;

  // Substituted columns: c x + a y = b gives x from y.
  std::vector<i_t> sub_row;
  std::vector<i_t> sub_x;
  std::vector<i_t> sub_y;
  std::vector<f_t> sub_c;
  std::vector<f_t> sub_a;
  std::vector<f_t> sub_b;

  // Merged duplicate columns: z = x_j + lambda x_k, with the bounds x_j and x_k had.
  std::vector<i_t> mrg_j;
  std::vector<i_t> mrg_k;
  std::vector<i_t> mrg_z;
  std::vector<f_t> mrg_lambda;
  std::vector<f_t> mrg_lj;
  std::vector<f_t> mrg_uj;
  std::vector<f_t> mrg_lk;
  std::vector<f_t> mrg_uk;

  std::vector<layer_t> layers;

  // The names of the original problem. The reduced problem has none.
  std::vector<std::string> var_names;
  std::vector<std::string> row_names;

  std::vector<f_t> restore_primal(const std::vector<f_t>& reduced) const
  {
    std::vector<f_t> full(n_cols_total, 0);
    for (size_t i = 0; i < col_new_to_old.size(); ++i) {
      full[col_new_to_old[i]] = reduced[i];
    }
    for (auto layer = layers.rbegin(); layer != layers.rend(); ++layer) {
      for (i_t i = layer->col_begin; i < layer->col_end; ++i) {
        full[col[i]] = col_value[i];
      }
      for (i_t i = layer->sub_begin; i < layer->sub_end; ++i) {
        full[sub_x[i]] = (sub_b[i] - sub_a[i] * full[sub_y[i]]) / sub_c[i];
      }
      // A merged column is split again. x_k starts at the bound that leaves x_j the most
      // room, x_j is cut to its bounds, and x_k takes the rest.
      for (i_t i = layer->mrg_begin; i < layer->mrg_end; ++i) {
        const f_t lambda = mrg_lambda[i];
        const f_t z      = full[mrg_z[i]];
        f_t start        = lambda > 0 ? mrg_lk[i] : mrg_uk[i];
        if (!std::isfinite(start)) { start = lambda > 0 ? mrg_uk[i] : mrg_lk[i]; }
        if (!std::isfinite(start)) { start = 0; }
        f_t x_j = z - lambda * start;
        if (x_j < mrg_lj[i]) { x_j = mrg_lj[i]; }
        if (x_j > mrg_uj[i]) { x_j = mrg_uj[i]; }
        full[mrg_j[i]] = x_j;
        full[mrg_k[i]] = (z - x_j) / lambda;
      }
    }
    full.resize(n_cols_orig);
    return full;
  }

  // Maps a point of the original problem into the reduced one.
  std::vector<f_t> crush_primal(const std::vector<f_t>& full) const
  {
    std::vector<f_t> extended(full);
    extended.resize(n_cols_total, 0);
    for (const auto& layer : layers) {
      for (i_t i = layer.mrg_begin; i < layer.mrg_end; ++i) {
        extended[mrg_z[i]] = extended[mrg_j[i]] + mrg_lambda[i] * extended[mrg_k[i]];
      }
    }
    std::vector<f_t> reduced(col_new_to_old.size());
    for (size_t i = 0; i < col_new_to_old.size(); ++i) {
      reduced[i] = extended[col_new_to_old[i]];
    }
    return reduced;
  }
};

template <typename i_t, typename f_t>
struct result_t {
  status_t status{status_t::OK};
  stats_t stats;
  postsolve_t<i_t, f_t> postsolve;
};

// Reduces the problem in place. The problem stays on the device with the device executor; the
// host executor copies its arrays to the host, runs the same rounds there and copies the result
// back.
template <typename i_t, typename f_t>
result_t<i_t, f_t> run(mip::problem_t<i_t, f_t>& problem, const options_t& options = {});

}  // namespace presolve_core
}  // namespace cuopt::mathematical_optimization
