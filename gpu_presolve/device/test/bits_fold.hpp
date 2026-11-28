/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The activity fold of numerics.hpp as functions of values: entry k of a row, in storage order,
// goes to lane k mod activity_lanes(n), a lane adds its terms in order with dd_add_product, and
// the lanes are merged by the fixed tree. The engine has it in state_build.cpp on the state
// (fold_light_row, fold_heavy_row); these are the forms that a device step would call. The rows
// here have no dead entry, so the rank of an entry is its position.

#include <gprs/numerics.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>

// GPRS_BITS_WRONG_FOLD gives a wrong fold, for the test of the test (CMake target
// value_bits_test_wrong_fold, which defines the macro for the device side only): the lanes are
// merged one after the other, not by the tree. (A wrong fold that deals entry k to lane k + 1
// is none: the tree groups lanes by their index modulo powers of two and dd_add is
// commutative, so a rotation of the lanes gives the same bits. Measured on the Mac.)

namespace gprs {
namespace bits {

// One side of one row. inf_rank is the sum of the ranks of the infinite entries: the rank of
// the single infinite entry when inf_count is 1 (the engine stores the sum of their slots).
struct fold_side_t {
  dd_t sum;
  double max_term   = 0.;
  int64_t inf_rank  = 0;
  int32_t inf_count = 0;
  uint32_t terms    = 0;
};

// What a fold returns for one side, as plain words.
struct fold_out_t {
  uint64_t hi;
  uint64_t lo;
  uint64_t max_term;
  int64_t inf_rank;
  int32_t inf_count;
  uint32_t terms;
};

// One term of one side into its lane. An infinite term enters as a * 0, as in the engine.
GPRS_HD inline void fold_term(
  fold_side_t& side, dd_t& lane, double a, double bound, int64_t rank, const tolerances_t& tol)
{
  bool infinite = is_infinite_term(a, bound, tol);
  side.inf_count += infinite;
  side.inf_rank += infinite ? rank : 0;
  double finite_bound = infinite ? 0. : bound;
  dd_add_product(lane, a, finite_bound);
  double magnitude = std::fabs(a * finite_bound);
  side.max_term    = magnitude > side.max_term ? magnitude : side.max_term;
  side.terms += !infinite;
}

// Both terms of entry `rank` of a row.
GPRS_HD inline void fold_entry(fold_side_t& min_side,
                               dd_t& lane_min,
                               fold_side_t& max_side,
                               dd_t& lane_max,
                               double a,
                               double lower,
                               double upper,
                               int64_t rank,
                               const tolerances_t& tol)
{
  fold_term(min_side, lane_min, a, min_activity_bound(a, lower, upper), rank, tol);
  fold_term(max_side, lane_max, a, max_activity_bound(a, lower, upper), rank, tol);
}

// The whole row by one thread. `lanes` holds 2 * max_activity_lanes elements.
GPRS_HD inline void fold_row_one_thread(const int32_t* index,
                                        const double* value,
                                        int32_t n,
                                        const double* col_lower,
                                        const double* col_upper,
                                        const tolerances_t& tol,
                                        dd_t* lanes,
                                        fold_side_t& min_side,
                                        fold_side_t& max_side)
{
  int32_t count  = activity_lanes(n);
  dd_t* lane_min = lanes;
  dd_t* lane_max = lanes + max_activity_lanes;
  for (int32_t l = 0; l < count; ++l) {
    lane_min[l] = dd_t{0., 0.};
    lane_max[l] = dd_t{0., 0.};
  }
  for (int32_t k = 0; k < n; ++k) {
    int32_t l = k & (count - 1);
    int32_t j = index[k];
    fold_entry(
      min_side, lane_min[l], max_side, lane_max[l], value[k], col_lower[j], col_upper[j], k, tol);
  }
#ifdef GPRS_BITS_WRONG_FOLD
  for (int32_t l = 1; l < count; ++l) {
    lane_min[0] = dd_add(lane_min[0], lane_min[l]);
    lane_max[0] = dd_add(lane_max[0], lane_max[l]);
  }
#else
  for (int32_t off = count / 2; off > 0; off /= 2) {
    for (int32_t l = 0; l < off; ++l) {
      lane_min[l] = dd_add(lane_min[l], lane_min[l + off]);
      lane_max[l] = dd_add(lane_max[l], lane_max[l + off]);
    }
  }
#endif
  min_side.sum = lane_min[0];
  max_side.sum = lane_max[0];
}

GPRS_HD inline fold_out_t fold_out(const fold_side_t& side)
{
  fold_out_t out;
  double words[3] = {side.sum.hi, side.sum.lo, side.max_term};
  uint64_t image[3];
  memcpy(image, words, sizeof(image));
  out.hi        = image[0];
  out.lo        = image[1];
  out.max_term  = image[2];
  out.inf_rank  = side.inf_rank;
  out.inf_count = side.inf_count;
  out.terms     = side.terms;
  return out;
}

}  // namespace bits
}  // namespace gprs
