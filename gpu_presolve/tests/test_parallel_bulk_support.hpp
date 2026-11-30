/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The parallel-rows sub-step of the device phase (device/src/rounds.cu) on the host, loop by
// loop what its kernels do, with the functions that they call (src/parallel_key.hpp,
// filter_tests.hpp, parallel_tests.hpp): the keys of the rows, their stable order, the
// comparison of every row of a bucket with the first one, and the merges of a bucket. For the
// tests of the shared decisions and of the composition, which need no device.

#include "../src/filter_tests.hpp"
#include "../src/parallel_key.hpp"
#include "../src/parallel_tests.hpp"

#include <gprs/device_rounds.hpp>
#include <gprs/presolve.hpp>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace bulk_parallel {

using namespace gprs;

struct counts_t {
  // Rows with a row of the same key before them, those of them that are no multiples of the
  // first row of their bucket, and the rows that the merges removed.
  int64_t candidates = 0;
  int64_t unlike     = 0;
  int64_t merged     = 0;
  bool infeasible    = false;
};

inline parallel::pair_limits_t limits_of(const options_t& opt)
{
  parallel::pair_limits_t limits;
  limits.keep_larger      = opt.parallel_keep_larger;
  limits.unequal_sides    = opt.parallel_unequal_sides;
  limits.drift            = opt.parallel_drift_share * opt.tol.feasibility;
  limits.skew             = opt.parallel_skew_units * rounding_unit;
  limits.carried.owed     = opt.parallel_tolerance_share * opt.tol.feasibility;
  limits.carried.side_off = opt.parallel_side_share * opt.tol.feasibility;
  return limits;
}

// The sub-step on a well-formed model in which no column is fixed and no row has sides that
// cross (the state after the start step of the phase): `reduced` gets the model without the
// removed rows and with the sides of the kept ones, `pre` the maps and the records (one batch
// of parallel_row records in the order of the merges). Nothing is written for an infeasible
// pair.
inline counts_t run(const model_t& m, const options_t& opt, model_t& reduced, pre_reduction_t& pre)
{
  counts_t counts;
  int32_t n = m.nrows;
  std::vector<uint8_t> alive(n, 1);
  std::vector<col_status_t> status(m.ncols, col_status_t::live);
  std::vector<int32_t> row_size(n);
  for (int32_t i = 0; i < n; ++i) {
    row_size[i] = (int32_t)(m.row_start[i + 1] - m.row_start[i]);
  }
  filter_view_t v;
  v.nrows      = n;
  v.ncols      = m.ncols;
  v.tol        = opt.tol;
  v.csr.start  = m.row_start.data();
  v.csr.used   = row_size.data();
  v.csr.size   = row_size.data();
  v.csr.index  = m.col_index.data();
  v.csr.value  = m.value.data();
  v.row_alive  = alive.data();
  v.col_status = status.data();

  // par_hash_kernel and par_keys_kernel.
  std::vector<uint64_t> key(n, 0);
  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  for (int32_t i = 0; i < n; ++i) {
    int64_t begin = m.row_start[i], end = m.row_start[i + 1];
    if (end - begin < 2) { continue; }
    parallel_key::core_scan_t scan = parallel_key::scan_core(v, i, begin, end, false);
    if (scan.length != end - begin) { continue; }
    uint64_t k = parallel_key::core_hash(v, begin, end, false, m.value[begin]) +
                 parallel_key::mix((uint64_t)(end - begin));
    key[i] = k == 0 ? 1 : k;
  }
  std::stable_sort(
    order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return key[a] < key[b]; });
  std::vector<uint64_t> sorted(n);
  for (int32_t k = 0; k < n; ++k) {
    sorted[k] = key[order[k]];
  }

  // par_groups_kernel and par_compare_kernel.
  std::vector<int32_t> partner(n, -1);
  std::vector<uint8_t> unlike(n, 0);
  for (int32_t k = 0; k < n; ++k) {
    if (sorted[k] == 0 || (k > 0 && sorted[k - 1] == sorted[k])) { continue; }
    for (int32_t j = k + 1; j < n && sorted[j] == sorted[k]; ++j) {
      partner[order[j]] = (int32_t)order[k];
      ++counts.candidates;
    }
  }
  for (int32_t row = 0; row < n; ++row) {
    int32_t first = partner[row];
    if (first < 0) { continue; }
    int64_t own_begin = m.row_start[row], first_begin = m.row_start[first];
    bool like = m.row_start[row + 1] - own_begin == m.row_start[first + 1] - first_begin;
    if (like) {
      double af = m.value[first_begin], bf = m.value[own_begin];
      double ratio           = parallel::pair_ratio(af, bf);
      parallel::parts_t af_p = parallel::parts_of(af), bf_p = parallel::parts_of(bf);
      bool identical = true;
      like           = parallel::ratio_usable(ratio);
      for (int64_t k = own_begin; k < m.row_start[row + 1] && like; ++k) {
        int64_t f = first_begin + (k - own_begin);
        double a = m.value[f], b = m.value[k];
        double size;
        like =
          m.col_index[k] == m.col_index[f] &&
          parallel::entry_parallel(opt.tol, a, b, ratio, identical) &&
          parallel::exact_multiple(parallel::parts_of(a), parallel::parts_of(b), af_p, bf_p, size);
      }
    }
    if (!like) {
      unlike[row] = 1;
      ++counts.unlike;
    }
  }

  // par_merge_kernel, counting and then applying, and par_records_kernel.
  parallel::pair_limits_t limits = limits_of(opt);
  std::vector<double> row_lower = m.row_lower, row_upper = m.row_upper;
  std::vector<uint8_t> made(n, 0);
  std::vector<int32_t> removed(n, -1), kept(n, -1);
  std::vector<double> ratio(n, 0.);
  parallel::bucket_rows_t rows;
  rows.row_start = m.row_start.data();
  rows.value     = m.value.data();
  rows.row_lower = row_lower.data();
  rows.row_upper = row_upper.data();
  rows.row_alive = alive.data();
  parallel::bucket_records_t records;
  records.made    = made.data();
  records.removed = removed.data();
  records.kept    = kept.data();
  records.ratio   = ratio.data();
  for (int pass = 0; pass < 2 && !counts.infeasible; ++pass) {
    bool apply     = pass == 1;
    int64_t merged = 0;
    for (int32_t k = 0; k < n; ++k) {
      if (sorted[k] == 0 || (k > 0 && sorted[k - 1] == sorted[k])) { continue; }
      int32_t end = k + 1;
      while (end < n && sorted[end] == sorted[k]) {
        ++end;
      }
      if (end == k + 1) { continue; }
      parallel::bucket_result_t result = parallel::merge_bucket(
        opt.tol, limits, order.data(), unlike.data(), k, end, apply, rows, records);
      if (result.infeasible) {
        counts.infeasible = true;
        break;
      }
      merged += result.merged;
    }
    // The two passes decide alike.
    if (apply && merged != counts.merged) { counts.merged = -1; }
    if (!apply) { counts.merged = merged; }
  }
  if (counts.infeasible) { return counts; }

  pre = pre_reduction_t();
  for (int32_t k = 0; k < n; ++k) {
    if (!made[k]) { continue; }
    pre.parallel_removed.push_back(removed[k]);
    pre.parallel_kept.push_back(kept[k]);
    pre.parallel_ratio.push_back(ratio[k]);
  }
  if (!pre.parallel_removed.empty()) {
    pre.batches.push_back(
      pre_batch_t{record_kind_t::parallel_row, (int64_t)pre.parallel_removed.size()});
  }
  reduced       = model_t();
  reduced.ncols = m.ncols;
  reduced.row_start.push_back(0);
  for (int32_t i = 0; i < n; ++i) {
    if (!alive[i]) { continue; }
    pre.row_origin.push_back(i);
    for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
      reduced.col_index.push_back(m.col_index[e]);
      reduced.value.push_back(m.value[e]);
    }
    reduced.row_start.push_back((int64_t)reduced.value.size());
    reduced.row_lower.push_back(row_lower[i]);
    reduced.row_upper.push_back(row_upper[i]);
  }
  reduced.nrows     = (int32_t)pre.row_origin.size();
  reduced.col_lower = m.col_lower;
  reduced.col_upper = m.col_upper;
  reduced.cost      = m.cost;
  reduced.col_type  = m.col_type;
  pre.col_origin.resize(m.ncols);
  std::iota(pre.col_origin.begin(), pre.col_origin.end(), 0);
  reduced.objective_offset = fixed_offset(m, pre);
  return counts;
}

}  // namespace bulk_parallel
