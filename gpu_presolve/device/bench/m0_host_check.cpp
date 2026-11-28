/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// m0_host_check <model.csr | --special <size scale>>
// The host side of the M0 kernel benchmark without a device (it builds without CUDA, so it also
// runs on the Mac). One JSON object on stdout:
// - the rows per length class;
// - the row maps of m0_ops.hpp run by the host executor: the activity fold against the engine's
//   state (bits), the scan of row tightening against today's search along the row, the keys of
//   the parallel rows with their buckets and one leader round;
// - the copies of engine functions in m0_ops.hpp against the engine's own functions, which
//   m0_engine_copy_rows.cpp and m0_engine_copy_tight.cpp reach by including the engine source.
// Exit code 1 when the fold or a copy differs.

#include "m0_host.hpp"

#include <gprs/io.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace gprs {
namespace m0 {
// m0_engine_copy_rows.cpp, m0_engine_copy_tight.cpp
void engine_row_key(const state_t& st, int32_t row, uint64_t& hash, int32_t& length);
int64_t engine_integral_denominator(double x, double eps, int64_t limit);
void engine_round_side(double side,
                       dd_t fixed_terms,
                       double scale,
                       int64_t divisor,
                       bool is_lower,
                       double feas,
                       double& value,
                       bool& exact,
                       bool& moved);
}  // namespace m0
}  // namespace gprs

int main(int argc, char** argv)
{
  using namespace gprs;
  using namespace gprs::m0;
  if (argc < 2) {
    fprintf(stderr, "usage: m0_host_check <model.csr | --special <size scale>>\n");
    return 2;
  }
  model_t model;
  std::string name = argv[1];
  if (name == "--special") {
    model = special_model(argc > 2 ? atof(argv[2]) : 0.01, 20261128);
    name  = "special";
  } else {
    std::string error;
    if (!read_csr_dump(name, model, error)) {
      fprintf(stderr, "%s\n", error.c_str());
      return 2;
    }
  }
  host_model_t h;
  host_prepare(model, h);
  const view_t& v = h.view;

  printf("{\"instance\": \"%s\", \"rows\": %d, \"cols\": %d, \"nnz\": %lld, ",
         name.c_str(),
         model.nrows,
         model.ncols,
         (long long)model.nnz());
  printf("\"longest_row\": %d, \"longest_col\": %d, \"fixed_cols\": %lld, ",
         h.longest_row < 0 ? 0 : h.row_size[h.longest_row],
         h.longest_col < 0 ? 0 : h.col_size[h.longest_col],
         (long long)std::count(h.col_status.begin(), h.col_status.end(), 1));
  printf("\"row_classes\": [");
  for (int c = 0; c < n_classes; ++c) {
    printf("%s[%d, %lld]",
           c > 0 ? ", " : "",
           h.row_class_begin[c + 1] - h.row_class_begin[c],
           (long long)h.row_class_nnz[c]);
  }
  printf("], ");

  fold_arrays_t fold;
  host_fold(v, fold);
  mismatch_t fold_diff = compare_fold_with_engine(h, fold, nullptr);
  printf("\"fold_map_against_engine\": {\"rows\": %lld, \"differ\": %lld, \"first\": %lld}, ",
         (long long)fold_diff.compared,
         (long long)fold_diff.differ,
         (long long)fold_diff.first);

  scan_arrays_t scan;
  host_scan(v, scan);
  scan_today_t today = host_scan_today(v, scan);
  printf(
    "\"scan\": {\"integer_rows\": %lld, \"factor_today\": %lld, \"factor_map\": %lld, "
    "\"factor_differs\": %lld, \"sides_differ\": %lld}, ",
    (long long)today.integer_rows,
    (long long)today.factor_today,
    (long long)today.factor_lcm,
    (long long)today.factor_differs,
    (long long)today.sides_differ);

  key_arrays_t keys;
  host_keys(v, keys);
  buckets_t buckets;
  host_sort_keys(keys, buckets);
  host_buckets(buckets);
  host_leader_round(v, keys, buckets);
  printf(
    "\"keys\": {\"keyed_rows\": %zu, \"buckets\": %lld, \"buckets_of_two\": %lld, "
    "\"pairs\": %zu, \"parallel\": %lld}, ",
    buckets.row.size(),
    (long long)buckets.buckets,
    (long long)buckets.buckets_of_two,
    buckets.pair_pos.size(),
    (long long)buckets.parallel);

  // The copies against the engine's functions.
  int64_t key_differ = 0;
  for (int32_t row = 0; row < model.nrows; ++row) {
    uint64_t hash;
    int32_t length;
    engine_row_key(*h.state, row, hash, length);
    // The engine keys a row from two free entries on and drops a core below two entries; the
    // start state has no fixed column, so its free entries are all entries of the row.
    bool keyed = h.row_size[row] >= 2 && length >= 2;
    bool fixed = false;
    for (int64_t e = model.row_start[row]; e < model.row_start[row + 1]; ++e) {
      fixed = fixed || h.col_status[model.col_index[e]] != 0;
    }
    // A row with a column that the benchmark takes as fixed has another core there.
    if (fixed) { continue; }
    if (keys.length[row] != (keyed ? length : 0) || (keyed && keys.hash[row] != hash)) {
      ++key_differ;
    }
  }
  int64_t denominator_differ = 0, side_differ = 0, sides = 0;
  rng_t rng{7};
  for (int64_t e = 0; e < model.nnz(); ++e) {
    double x       = std::fabs(model.value[e]);
    double product = (double)(1 + rng.below(12));
    if (engine_integral_denominator(x, 1e-9, 1000) != integral_denominator(x, 1e-9, 1000) ||
        engine_integral_denominator(x * product, 1e-9, 1000) !=
          integral_denominator(x * product, 1e-9, 1000)) {
      ++denominator_differ;
    }
  }
  for (int32_t row = 0; row < model.nrows; ++row) {
    for (int s = 0; s < 2; ++s) {
      double side = s == 0 ? model.row_lower[row] : model.row_upper[row];
      if (!std::isfinite(side)) { continue; }
      dd_t fixed{scan.fixed_hi[row], scan.fixed_lo[row]};
      double scale    = (double)(1 + rng.below(1000));
      int64_t divisor = 1 + rng.below(7);
      double value;
      bool exact, moved;
      engine_round_side(side, fixed, scale, divisor, s == 0, 1e-6, value, exact, moved);
      rounded_side_t mine = round_side(side, fixed, scale, divisor, s == 0, 1e-6);
      ++sides;
      if (memcmp(&value, &mine.value, sizeof(double)) != 0 || exact != mine.exact ||
          moved != mine.moved) {
        ++side_differ;
      }
    }
  }
  printf(
    "\"copies\": {\"row_keys_differ\": %lld, \"denominators\": %lld, "
    "\"denominators_differ\": %lld, \"sides\": %lld, \"sides_differ\": %lld}}\n",
    (long long)key_differ,
    (long long)(2 * model.nnz()),
    (long long)denominator_differ,
    (long long)sides,
    (long long)side_differ);
  host_release(h);
  return fold_diff.differ != 0 || key_differ != 0 || denominator_differ != 0 || side_differ != 0;
}
