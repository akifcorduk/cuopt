/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Host side of the M0 kernel benchmark (m0_kernels.cu): the engine's state as the reference of
// the activity fold, the row maps of m0_ops.hpp run by one host thread, and the host results
// that the device steps are compared with. Compiled with the options of the host engine.

#include "m0_ops.hpp"

#include <gprs/state.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace gprs {
namespace m0 {

struct rng_t {
  uint64_t state;
  uint64_t next()
  {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  uint64_t below(uint64_t n) { return next() % n; }
  double unit() { return (next() >> 11) * 0x1p-53; }
};

// A model made for the bit comparisons: rows of 0, 1, 2, ..., 64, 65, ..., 8,192, 8,193, 65,535
// to 65,537, 1e5, 1e6 and 2e6 entries, each with finite terms only, with 1, 2, 3, 100 and (from
// 65,536 entries) 65,535 to 70,000 infinite terms, with cancellation inside a lane and between
// lanes, with integer rows whose coefficients are fractions, and with pairs of rows that are
// multiples of each other. Bounds hold signed zeros, subnormals, 2^52 and infinities; columns
// are integer and continuous. size_scale shrinks the blocks of columns (1 is the full model,
// about 5e7 nonzeros).
model_t special_model(double size_scale, uint64_t seed);

struct fold_arrays_t {
  std::vector<double> hi[2], lo[2], max_term[2];
  std::vector<uint16_t> count[2];
  std::vector<int32_t> rank[2];
  void assign(size_t n, uint8_t byte);
  fold_out_t out();
};

struct scan_arrays_t {
  std::vector<int32_t> free_entries;
  std::vector<uint16_t> flags;
  std::vector<int32_t> scale;
  std::vector<int64_t> divisor;
  std::vector<double> fixed_hi, fixed_lo, fixed_size, drift, low_value, up_value;
  void assign(size_t n);
  scan_out_t out();
};

struct key_arrays_t {
  std::vector<uint64_t> hash;
  std::vector<int32_t> length;
  std::vector<double> first_value;
  void assign(size_t n);
  key_out_t out();
};

// What the host derives from a model once.
struct host_model_t {
  const model_t* model = nullptr;
  state_t* state       = nullptr;  // the engine's state, built from the model
  std::vector<int32_t> row_size, col_size;
  std::vector<uint8_t> col_status;  // 1 where lower == upper: what the start step would fix
  // Scheduling lists: lines by length class, ascending inside a class.
  std::vector<int32_t> row_list, col_list;
  int32_t row_class_begin[n_classes + 1];
  int32_t col_class_begin[n_classes + 1];
  int64_t row_class_nnz[n_classes];
  int64_t col_class_nnz[n_classes];
  int32_t longest_row = -1, longest_col = -1;
  view_t view;
  double state_seconds = 0.;
};

void host_prepare(const model_t& model, host_model_t& h);
void host_release(host_model_t& h);

// Stable partition of the lines by length class.
void host_schedule(const std::vector<int32_t>& size,
                   std::vector<int32_t>& list,
                   int32_t* class_begin,
                   int64_t* class_nnz);

// The engine's fold of every row (state_t::fold_row_activity), or of the given rows; returns a
// checksum so that the loop is not removed.
double engine_fold(host_model_t& h, const std::vector<int32_t>* rows);

struct mismatch_t {
  int64_t compared = 0;
  int64_t differ   = 0;
  int64_t first    = -1;
  std::string what;
};

// Device (or host map) activities against the engine's state: hi, lo and max_term by bits, the
// count capped at 2, the rank where the count is 1. With `rows` only those rows.
mismatch_t compare_fold_with_engine(const host_model_t& h,
                                    const fold_arrays_t& a,
                                    const std::vector<int32_t>* rows);
// Bits of every array.
mismatch_t compare_fold(const fold_arrays_t& a, const fold_arrays_t& b);
// Rows outside `rows` must hold the byte pattern they were filled with.
mismatch_t untouched_fold(const fold_arrays_t& a, const std::vector<uint8_t>& mask, uint8_t byte);
// hi + lo as values (for a fold in another order): rows whose sum differs by more than
// 4 * 2^-53 * max_term * terms... reported as differing; counts and max_term must be equal.
mismatch_t compare_fold_values(const host_model_t& h,
                               const fold_arrays_t& a,
                               const std::vector<int32_t>& rows,
                               double& largest_relative);

void host_fold(const view_t& v, fold_arrays_t& a);
void host_scan(const view_t& v, scan_arrays_t& a);
void host_keys(const view_t& v, key_arrays_t& a);

// Field by field; scale_divisor counts rows whose scale or divisor differ, all the rows with
// any differing bit.
struct scan_mismatch_t {
  int64_t rows = 0, scale_divisor = 0, flags = 0, sides = 0, sums = 0, any = 0, first = -1;
};
scan_mismatch_t compare_scan(const scan_arrays_t& a, const scan_arrays_t& b);
mismatch_t compare_keys(const key_arrays_t& a, const key_arrays_t& b);

// Today's form of the scan (running sums in storage order, the scale searched along the row):
// a copy of scan_row, integral_factor and round_side of rules_tightening.cpp.
struct scan_today_t {
  int64_t integer_rows   = 0;  // rows whose free columns are all integer
  int64_t factor_today   = 0;  // of those, rows with a factor in today's search
  int64_t factor_lcm     = 0;  // rows with a factor in the map
  int64_t factor_differs = 0;  // scale or divisor differ, or only one side has a factor
  int64_t sides_differ   = 0;  // a rounded side differs where both have a factor
  double checksum        = 0.;
};
scan_today_t host_scan_today(const view_t& v, const scan_arrays_t& map);

// The parallel rows: the keyed rows sorted by (hash, length, row), the leader of every sorted
// position (the first position of its bucket), the pairs (a keyed row that is not its bucket's
// leader, with the leader) and the exact comparison of every pair.
struct buckets_t {
  std::vector<uint64_t> hash;
  std::vector<int32_t> length, row;
  std::vector<int32_t> leader_pos;
  int64_t buckets = 0, buckets_of_two = 0;
  std::vector<int32_t> pair_pos;       // sorted positions of the pair rows, ascending
  std::vector<uint8_t> pair_parallel;  // per pair
  int64_t parallel = 0;
};
void host_sort_keys(const key_arrays_t& keys, buckets_t& b);
void host_buckets(buckets_t& b);
void host_leader_round(const view_t& v, const key_arrays_t& keys, buckets_t& b);

// k entries that get a new column: distinct row-store slots and, for each, a column that its
// row does not hold; no two with the same (row, new column).
struct renames_t {
  std::vector<int64_t> slot;
  std::vector<int32_t> row, new_col;
};
void make_renames(const model_t& model, int64_t k, uint64_t seed, renames_t& r);

// The column store of the model after the renames: per column the (row, row-store slot) of its
// entries in ascending row.
struct columns_t {
  std::vector<int64_t> start;  // ncols + 1
  std::vector<int32_t> row;
  std::vector<int64_t> twin;
};
void host_columns(const model_t& model, const renames_t* renames, columns_t& c);

// The model without the dead rows and columns: both stores, lines renumbered in order.
struct rebuilt_t {
  int32_t nrows = 0, ncols = 0;
  std::vector<int64_t> row_start, col_start;
  std::vector<int32_t> col_index, row_index;
  std::vector<double> value, col_value;
  std::vector<int64_t> col_twin, row_twin;
};
void host_rebuild(const model_t& model,
                  const std::vector<uint8_t>& row_dead,
                  const std::vector<uint8_t>& col_dead,
                  rebuilt_t& r);

// Per list bit l: the lines whose mask has the bit and the sum of 8 + size over them; the sum
// of `findings`; the smallest index with a nonzero outcome (n when there is none).
struct status_record_t {
  uint64_t count[16];
  uint64_t work[16];
  uint64_t findings;
  uint64_t first_outcome;
};
void host_status(const std::vector<uint32_t>& mask,
                 const std::vector<int32_t>& size,
                 const std::vector<int32_t>& findings,
                 const std::vector<uint8_t>& outcome,
                 status_record_t& record);

double now_seconds();
std::string machine_json();

}  // namespace m0
}  // namespace gprs
