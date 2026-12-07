/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device phase (gprs/device/rounds.hpp): bulk reductions on the device arrays of the
// model, the compaction, and presolve_rounds(), which runs the engine on what is left.

#include "kernels.hpp"
#include "runtime.hpp"

#include "../../src/bulk_tests.hpp"
#include "../../src/filter_tests.hpp"
#include "../../src/forcing.hpp"
#include "../../src/implied.hpp"
#include "../../src/integral.hpp"
#include "../../src/parallel_tests.hpp"

#include <gprs/assert.hpp>
#include <gprs/device/rounds.hpp>
#include <gprs/device_rounds.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace gprs {
namespace device {

namespace {

#define CUDA_CHECK(call) GPRS_CUDA_CHECK(call)

// Thrown where the phase cannot go on; presolve_rounds() then drops it.
struct failure_t {
  rounds_dropped_t reason;
};

constexpr int block_dim         = 256;
constexpr int walk_chunk        = 32;
constexpr int walk_linear_steps = 8;
// A row above this many entries is one that a single thread should not read many times: the
// singleton sub-step leaves it after three columns that failed late.
constexpr int32_t long_row = 100000;
// A row above this many entries whose integral factor needs its entries one by one is left to
// the engine: one thread reads them.
constexpr int32_t tighten_long_row = 1 << 24;

// The bits of the status cell.
constexpr unsigned stop_infeasible = 1;
constexpr unsigned stop_unbounded  = 2;
constexpr unsigned stop_unsure     = 4;

// The counters: counter_cells cells each, so that the threads of a kernel do not all add to
// one address; the host adds the cells.
constexpr int counter_cells = 1024;
enum counter_t : int {
  c_rows = 0,        // rows deleted
  c_fixed,           // columns fixed
  c_bounds,          // bounds changed
  c_edits,           // sides and rows edited by row tightening, sides closed by the start step,
                     // implied sides dropped by the row rules
  c_dual,            // of c_fixed: by dual fixing
  c_kept_rows,       // rows that cannot take the terms of their fixed columns
  c_alias,           // columns substituted by a doubleton equation
  c_from_rows,       // columns that left by a col_from_rows record
  c_sgl_rows,        // rows with a singleton column that the singleton sub-step read
  c_sgl_fixed,       // of them: left for a term of a fixed column
  c_parallel,        // rows merged into a parallel row
  c_par_candidates,  // rows with a row of the same key before them
  c_par_unlike,      // of them: no multiple of the first row of their bucket
  c_count
};

unsigned blocks_for(int64_t n) { return (unsigned)((n + block_dim - 1) / block_dim); }

unsigned walk_blocks_for(int64_t slots)
{
  return blocks_for((slots + walk_chunk - 1) / walk_chunk);
}

struct plus_i32_t {
  __host__ __device__ int32_t operator()(int32_t a, int32_t b) const { return a + b; }
};

__device__ __forceinline__ int line_of(const int64_t* start, int lo, int hi, int64_t slot)
{
  while (hi - lo > 1) {
    int mid = lo + (hi - lo) / 2;
    if (start[mid] <= slot) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__device__ __forceinline__ int next_line(const int64_t* start, int n_lines, int line, int64_t slot)
{
  for (int step = 0; start[line + 1] <= slot; ++step) {
    if (step == walk_linear_steps) { return line_of(start, line, n_lines, slot); }
    ++line;
  }
  return line;
}

// The walk over the entries of the state build: thread t owns the slots [t * walk_chunk,
// (t + 1) * walk_chunk) and visits the rows that hold them part by part: between the two
// macros `row` is the row and [e, part_end) its entries among the slots of the thread. No
// `continue` at the level of the body.
#define GPRS_WALK_BEGIN(start, nrows, nnz)                                  \
  int64_t e = ((int64_t)blockIdx.x * block_dim + threadIdx.x) * walk_chunk; \
  if (e >= nnz) { return; }                                                 \
  int64_t walk_end = e + walk_chunk < nnz ? e + walk_chunk : nnz;           \
  int row          = line_of(start, 0, nrows, e);                           \
  while (e < walk_end) {                                                    \
    row              = next_line(start, nrows, row, e);                     \
    int64_t part_end = start[row + 1] < walk_end ? start[row + 1] : walk_end;

#define GPRS_WALK_END \
  e = part_end;       \
  }

__device__ __forceinline__ void count(unsigned long long* counter, int which, unsigned long long n)
{
  if (n == 0) { return; }
  unsigned cell = (blockIdx.x * (unsigned)block_dim + threadIdx.x) & (counter_cells - 1);
  atomicAdd(&counter[which * counter_cells + cell], n);
}

// The largest and the smallest of what the threads give a cell: the same in any order.
__device__ __forceinline__ void atomic_max(double* cell, double value)
{
  unsigned long long* bits = (unsigned long long*)cell;
  unsigned long long old   = *bits;
  while (value > __longlong_as_double((long long)old)) {
    unsigned long long seen = atomicCAS(bits, old, (unsigned long long)__double_as_longlong(value));
    if (seen == old) { break; }
    old = seen;
  }
}

__device__ __forceinline__ void atomic_min(double* cell, double value)
{
  unsigned long long* bits = (unsigned long long*)cell;
  unsigned long long old   = *bits;
  while (value < __longlong_as_double((long long)old)) {
    unsigned long long seen = atomicCAS(bits, old, (unsigned long long)__double_as_longlong(value));
    if (seen == old) { break; }
    old = seen;
  }
}

// ---- The start step, which is also what a round starts from ----

__global__ void start_cols_kernel(int64_t ncols,
                                  tolerances_t tol,
                                  const uint8_t* col_type,
                                  double* col_lower,
                                  double* col_upper,
                                  col_status_t* col_status,
                                  double* cand_lower,
                                  double* cand_upper,
                                  unsigned* col_mark,
                                  unsigned* status,
                                  unsigned long long* counter)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= ncols) { return; }
  // A fixed column that a row kept in the model is no finding of this round.
  bool was_fixed         = col_status[j] == col_status_t::fixed;
  col_status[j]          = col_status_t::live;
  cand_lower[j]          = -inf;
  cand_upper[j]          = inf;
  col_mark[j]            = 0;
  bulk::start_bounds_t b = bulk::start_bounds(col_lower[j], col_upper[j], col_type[j] != 0, tol);
  if (b.infeasible) {
    atomicOr(status, stop_infeasible);
    return;
  }
  count(counter, c_bounds, (b.lower != col_lower[j]) + (b.upper != col_upper[j]));
  // As the engine: a bound is written only when its value changes, so that the 0 of an
  // integer column does not become the -0 that the rounding gives.
  if (b.lower != col_lower[j]) { col_lower[j] = b.lower; }
  if (b.upper != col_upper[j]) { col_upper[j] = b.upper; }
  if (b.lower == b.upper) {
    if (!isfinite(b.lower)) {
      atomicOr(status, stop_unsure);
      return;
    }
    col_status[j] = col_status_t::fixed;
    count(counter, c_fixed, !was_fixed);
  }
}

__global__ void start_rows_kernel(int64_t nrows,
                                  tolerances_t tol,
                                  const int64_t* row_start,
                                  double* row_lower,
                                  double* row_upper,
                                  uint8_t* row_alive,
                                  int32_t* row_size,
                                  unsigned* status,
                                  unsigned long long* counter)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows) { return; }
  row_alive[i] = 1;
  row_size[i]  = (int32_t)(row_start[i + 1] - row_start[i]);
  double lower = row_lower[i];
  double upper = row_upper[i];
  if (lower <= upper) { return; }
  if (lower - upper > tol.feasibility) {
    atomicOr(status, stop_infeasible);
    return;
  }
  row_lower[i] = upper;
  count(counter, c_edits, 1);
}

// ---- Free sizes ----

__global__ void row_reset_kernel(int64_t nrows,
                                 int32_t* row_free,
                                 unsigned long long* row_slot,
                                 uint32_t* row_flags,
                                 unsigned long long* row_divisor)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows) { return; }
  row_free[i]    = 0;
  row_slot[i]    = 0;
  row_flags[i]   = 0;
  row_divisor[i] = 0;
}

// Per live row the number of its entries in live columns and the last slot of one, plus one.
__global__ void free_walk_kernel(int64_t nnz,
                                 int nrows,
                                 const int64_t* start,
                                 const int32_t* col,
                                 const col_status_t* col_status,
                                 const uint8_t* row_alive,
                                 int32_t* row_free,
                                 unsigned long long* row_slot)
{
  GPRS_WALK_BEGIN(start, nrows, nnz)
  if (row_alive[row]) {
    int free                = 0;
    unsigned long long last = 0;
    for (int64_t k = e; k < part_end; ++k) {
      if (col_status[col[k]] == col_status_t::live) {
        ++free;
        last = (unsigned long long)k + 1;
      }
    }
    if (free != 0) {
      atomicAdd(&row_free[row], free);
      atomicMax(&row_slot[row], last);
    }
  }
  GPRS_WALK_END
}

// ---- Empty, redundant and singleton rows ----

__global__ void rows_kernel(filter_view_t view,
                            uint8_t* row_alive,
                            const unsigned long long* row_slot,
                            double* cand_lower,
                            double* cand_upper,
                            unsigned* status,
                            unsigned long long* counter)
{
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at >= view.nrows) { return; }
  int32_t i = (int32_t)at;
  if (!row_alive[i]) { return; }
  const tolerances_t& tol = view.tol;
  int32_t free            = view.row_free_size[i];
  if (free == 0) {
    // The constant sum of the terms of its fixed columns.
    if (view.min_act.inf_count[i] != 0) { return; }
    double value = dd_value(dd_t{view.min_act.hi[i], view.min_act.lo[i]});
    if (value > view.row_upper[i] + tol.feasibility ||
        value < view.row_lower[i] - tol.feasibility) {
      atomicOr(status, stop_infeasible);
      return;
    }
    row_alive[i] = 0;
    count(counter, c_rows, 1);
    return;
  }
  bulk::row_gaps_t gaps = bulk::row_gaps(view, tol, i);
  if (gaps.infeasible) {
    atomicOr(status, stop_infeasible);
    return;
  }
  if (gaps.redundant) {
    row_alive[i] = 0;
    count(counter, c_rows, 1);
    return;
  }
  if (free != 1) { return; }
  int64_t e   = (int64_t)row_slot[i] - 1;
  int32_t col = view.csr.index[e];
  double a    = view.csr.value[e];
  // The terms of the fixed columns: an activity of the row without the term of the column.
  dd_t rest;
  bool have = false;
  for (int side = 0; side < 2 && !have; ++side) {
    const filter_view_t::activity_view_t& act = side == 0 ? view.min_act : view.max_act;
    int32_t infinite                          = act.inf_count[i];
    if (infinite == 0) {
      double own = side == 0 ? min_activity_bound(a, view.col_lower[col], view.col_upper[col])
                             : max_activity_bound(a, view.col_lower[col], view.col_upper[col]);
      rest       = dd_t{act.hi[i], act.lo[i]};
      dd_sub_product(rest, a, own);
      have = true;
    } else if (infinite == 1 && act.inf_slot[i] == e) {
      rest = dd_t{act.hi[i], act.lo[i]};
      have = true;
    }
  }
  if (!have) { return; }
  bulk::singleton_bounds_t b = bulk::singleton_bounds(view.row_lower[i],
                                                      view.row_upper[i],
                                                      rest,
                                                      a,
                                                      view.is_integer(col),
                                                      view.col_lower[col],
                                                      view.col_upper[col],
                                                      tol);
  if (b.infeasible) {
    atomicOr(status, stop_infeasible);
    return;
  }
  // A bound that is no number, or the infinity of the wrong sign: left to the engine.
  if (isnan(b.lower) || isnan(b.upper) || b.lower == inf || b.upper == -inf) { return; }
  row_alive[i] = 0;
  count(counter, c_rows, 1);
  if (b.lower > -inf) { atomic_max(&cand_lower[col], b.lower); }
  if (b.upper < inf) { atomic_min(&cand_upper[col], b.upper); }
}

// The candidates of a sub-step become the bounds of their columns.
__global__ void bounds_kernel(int64_t ncols,
                              tolerances_t tol,
                              const uint8_t* col_type,
                              double* col_lower,
                              double* col_upper,
                              col_status_t* col_status,
                              double* cand_lower,
                              double* cand_upper,
                              unsigned* status,
                              unsigned long long* counter)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= ncols) { return; }
  double low = cand_lower[j];
  double up  = cand_upper[j];
  if (low == -inf && up == inf) { return; }
  cand_lower[j] = -inf;
  cand_upper[j] = inf;
  if (col_status[j] != col_status_t::live) { return; }
  bulk::bulk_bounds_t b =
    bulk::bulk_bounds(col_lower[j], col_upper[j], low, up, col_type[j] != 0, tol);
  if (b.infeasible) {
    atomicOr(status, stop_infeasible);
    return;
  }
  if (!b.changed_lower && !b.changed_upper) { return; }
  if (b.fixed) {
    if (!isfinite(b.value)) {
      atomicOr(status, stop_unsure);
      return;
    }
    col_status[j] = col_status_t::fixed;
    count(counter, c_fixed, 1);
  }
  col_lower[j] = b.lower;
  col_upper[j] = b.upper;
  count(counter, c_bounds, (unsigned long long)b.changed_lower + b.changed_upper);
}

// ---- Forcing rows ----

// The same kernel drops the implied side of a ranged row that is not forcing (rules.hpp (a)):
// a thread writes the sides of its own row only, and dual fixing counts its locks after it.
__global__ void forcing_kernel(filter_view_t view,
                               uint8_t* row_alive,
                               double* row_lower,
                               double* row_upper,
                               unsigned* col_mark,
                               unsigned long long* counter)
{
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at >= view.nrows) { return; }
  int32_t i = (int32_t)at;
  if (!row_alive[i] || view.row_free_size[i] < 2) { return; }
  const tolerances_t& tol = view.tol;
  bulk::row_gaps_t gaps   = bulk::row_gaps(view, tol, i);
  // The rows step of the next round, or the engine.
  if (gaps.infeasible || gaps.redundant) { return; }
  for (int pass = 0; pass < 2; ++pass) {
    bool at_minimum = pass == 0;
    double gap      = at_minimum ? gaps.upper_gap : gaps.lower_gap;
    double error    = at_minimum ? gaps.min_error : gaps.max_error;
    if (at_minimum ? !(gap < inf) : !(gap > -inf)) { continue; }
    if (!forcing_possible(tol, gap, error)) { continue; }
    forcing_entries_t entries;
    for (int64_t e = view.csr.begin(i); e < view.csr.end(i); ++e) {
      int32_t col = view.csr.index[e];
      if (!view.is_live(col)) { continue; }
      double a     = view.csr.value[e];
      double value = at_minimum ? min_activity_bound(a, view.col_lower[col], view.col_upper[col])
                                : max_activity_bound(a, view.col_lower[col], view.col_upper[col]);
      entries.add(a, value, !view.is_integer(col));
    }
    if (!forcing(tol, entries, gap, error, at_minimum)) { continue; }
    for (int64_t e = view.csr.begin(i); e < view.csr.end(i); ++e) {
      int32_t col = view.csr.index[e];
      if (!view.is_live(col)) { continue; }
      bool to_lower = at_minimum == (view.csr.value[e] > 0);
      atomicOr(&col_mark[col], to_lower ? 1u : 2u);
    }
    row_alive[i] = 0;
    count(counter, c_rows, 1);
    return;
  }
  if (view.implied_sides && (gaps.lower_implied || gaps.upper_implied)) {
    if (gaps.lower_implied) {
      row_lower[i] = -inf;
    } else {
      row_upper[i] = inf;
    }
    count(counter, c_edits, 1);
  }
}

__global__ void forcing_cols_kernel(int64_t ncols,
                                    double* col_lower,
                                    double* col_upper,
                                    col_status_t* col_status,
                                    unsigned* col_mark,
                                    unsigned* status,
                                    unsigned long long* counter)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= ncols) { return; }
  unsigned mark = col_mark[j];
  if (mark == 0) { return; }
  col_mark[j] = 0;
  if (col_status[j] != col_status_t::live) { return; }
  // Two forcing rows that ask for both bounds of a live column: the engine says what that is.
  if (mark == 3) {
    atomicOr(status, stop_unsure);
    return;
  }
  double value = mark == 1 ? col_lower[j] : col_upper[j];
  if (!isfinite(value)) {
    atomicOr(status, stop_unsure);
    return;
  }
  col_lower[j]  = value;
  col_upper[j]  = value;
  col_status[j] = col_status_t::fixed;
  count(counter, c_fixed, 1);
}

// ---- Bound propagation ----

// The entries of every column in live rows: integer sums.
__global__ void col_entries_kernel(int64_t nnz,
                                   int nrows,
                                   const int64_t* start,
                                   const int32_t* col,
                                   const uint8_t* row_alive,
                                   int32_t* col_entries)
{
  GPRS_WALK_BEGIN(start, nrows, nnz)
  if (row_alive[row]) {
    for (int64_t k = e; k < part_end; ++k) {
      atomicAdd(&col_entries[col[k]], 1);
    }
  }
  GPRS_WALK_END
}

// propagate_side of the engine (src/rules_propagation.cpp) over the entries of a part, for the
// integer columns: the candidates that would change a bound go to the cells of their columns.
__global__ void propagation_kernel(filter_view_t view,
                                   int64_t nnz,
                                   bool integers,
                                   bool continuous,
                                   const int32_t* col_entries,
                                   int32_t min_entries,
                                   double* cand_lower,
                                   double* cand_upper)
{
  const tolerances_t& tol = view.tol;
  const int64_t* start    = view.csr.start;
  GPRS_WALK_BEGIN(start, view.nrows, nnz)
  if (view.row_alive[row]) {
    for (int s = 0; s < 2; ++s) {
      bool upper_side = s == 0;
      double side     = upper_side ? view.row_upper[row] : view.row_lower[row];
      if (isinf(side) || fabs(side) * tol.side_error > tol.feasibility) { continue; }
      const filter_view_t::activity_view_t& act = upper_side ? view.min_act : view.max_act;
      int32_t infinite                          = act.inf_count[row];
      if (infinite > 1) { continue; }
      int64_t from = e, to = part_end;
      if (infinite == 1) {
        int64_t slot = act.inf_slot[row];
        if (slot < e || slot >= part_end) { continue; }
        from = slot;
        to   = slot + 1;
      }
      for (int64_t k = from; k < to; ++k) {
        int32_t col = view.csr.index[k];
        if (!view.is_live(col)) { continue; }
        bool integer = view.is_integer(col);
        if (integer ? !integers : !continuous || col_entries[col] < min_entries) { continue; }
        candidate_t c;
        bool guarded = false;
        if (!candidate_of_finite_rest(view, tol, row, k, upper_side, c, guarded)) { continue; }
        bool is_upper = (view.csr.value[k] > 0) == upper_side;
        if (!integer) {
          // As the engine once the bounds of continuous columns are explicit: the candidate
          // moved outward by what the true quotient can lie beyond it, and taken when it
          // improves the bound by more than the step.
          double slack = candidate_slack(c);
          double bound = is_upper ? c.bound + slack : c.bound - slack;
          double step  = improvement_step(tol, bound);
          if (is_upper) {
            if (bound < view.col_upper[col] - step) { atomic_min(&cand_upper[col], bound); }
          } else {
            if (bound > view.col_lower[col] + step) { atomic_max(&cand_lower[col], bound); }
          }
          continue;
        }
        double rounding = bound_rounding(c.bound);
        if (is_upper) {
          double bound = c.bound + rounding;
          if (round_upper_integer(bound, tol) < view.col_upper[col]) {
            atomic_min(&cand_upper[col], bound);
          }
        } else {
          double bound = c.bound - rounding;
          if (round_lower_integer(bound, tol) > view.col_lower[col]) {
            atomic_max(&cand_lower[col], bound);
          }
        }
      }
    }
  }
  GPRS_WALK_END
}

// ---- Row tightening ----

// The flags of the entries of every row for row tightening and the gcd of its integer
// coefficients, as the walk of the start filters collects them (device/src/filters.cu).
__global__ void flags_kernel(filter_view_t view,
                             int64_t nnz,
                             uint32_t* row_flags,
                             unsigned long long* row_divisor)
{
  const int64_t* start = view.csr.start;
  GPRS_WALK_BEGIN(start, view.nrows, nnz)
  int64_t divisor;
  uint32_t flags =
    filter_test::entry_flags(view, 1u << rule::tightening, row, e, part_end, divisor);
  if (flags != 0) { atomicOr(&row_flags[row], flags); }
  if (divisor != 0) {
    unsigned long long* cell = &row_divisor[row];
    unsigned long long old   = *cell;
    while (true) {
      unsigned long long merged =
        (unsigned long long)tighten_parts::common_divisor((int64_t)old, divisor);
      if (merged == old) { break; }
      unsigned long long seen = atomicCAS(cell, old, merged);
      if (seen == old) { break; }
      old = seen;
    }
  }
  GPRS_WALK_END
}

// integer_row and strengthen_row of the engine (src/rules_tightening.cpp) for a row without a
// term of a fixed column. A row that the first edits is not strengthened in the same step:
// its activities are those of before the edit.
__global__ void tightening_kernel(filter_view_t view,
                                  double* value,
                                  double* row_lower,
                                  double* row_upper,
                                  const uint32_t* row_flags,
                                  const unsigned long long* row_divisor,
                                  unsigned* status,
                                  unsigned long long* counter)
{
  using namespace filter_test;
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at >= view.nrows) { return; }
  int32_t i = (int32_t)at;
  if (!view.row_alive[i]) { return; }
  uint32_t flags = row_flags[i];
  if (!(flags & entry_flag::has_free) || (flags & entry_flag::has_fixed)) { return; }
  const tolerances_t& tol = view.tol;
  int64_t begin           = view.csr.begin(i);
  int64_t end             = view.csr.end(i);
  double lower            = row_lower[i];
  double upper            = row_upper[i];
  if (!(flags & entry_flag::not_integer)) {
    double scale    = 1.;
    int64_t divisor = 1;
    bool rounding   = false;
    bool has        = true;
    if (flags & entry_flag::not_plain) {
      has = end - begin <= tighten_long_row &&
            tighten_parts::integral_factor(view, tol, i, scale, divisor, rounding);
    } else if (flags & entry_flag::factor_fails) {
      has = false;
    } else {
      divisor = (int64_t)row_divisor[i];
    }
    if (has) {
      bool has_lower = lower > -inf;
      bool has_upper = upper < inf;
      tighten_parts::rounded_side_t low, up;
      if (has_lower) {
        low = tighten_parts::round_side(lower, dd_t(), scale, divisor, true, tol.feasibility);
      }
      if (has_upper) {
        up = tighten_parts::round_side(upper, dd_t(), scale, divisor, false, tol.feasibility);
      }
      bool round_sides = low.exact && up.exact;
      if (round_sides && has_lower && has_upper && low.value > up.value) {
        atomicOr(status, stop_infeasible);
        return;
      }
      unsigned long long edits = 0;
      if (scale != 1. || divisor != 1 || rounding) {
        double factor = scale / divisor;
        for (int64_t e = begin; e < end; ++e) {
          value[e] = round(value[e] * factor);
        }
        if (has_lower) { lower *= factor; }
        if (has_upper) { upper *= factor; }
        ++edits;
      }
      if (round_sides) {
        double new_lower = has_lower ? low.value : lower;
        double new_upper = has_upper ? up.value : upper;
        // A side is written only when its value changes (0 stays 0 where the rounding
        // gives -0), as in the engine.
        if (new_lower != lower) {
          lower = new_lower;
          ++edits;
        }
        if (new_upper != upper) {
          upper = new_upper;
          ++edits;
        }
      }
      if (edits != 0) {
        row_lower[i] = lower;
        row_upper[i] = upper;
        count(counter, c_edits, edits);
        return;
      }
    }
  }
  if (!(flags & entry_flag::strengthens)) { return; }
  bulk::strengthening_t s = bulk::strengthening(view, tol, i);
  if (!s.possible) { return; }
  double side;
  if (!bulk::strengthened_side(view, tol, i, s, side)) { return; }
  unsigned long long edits = 0;
  for (int64_t e = begin; e < end; ++e) {
    if (!bulk::strengthens_entry(view, e, s.threshold)) { continue; }
    value[e] = value[e] > 0 ? s.magnitude : -s.magnitude;
    ++edits;
  }
  if (side != s.side) {
    (s.upper_side ? row_upper : row_lower)[i] = side;
    ++edits;
  }
  count(counter, c_edits, edits);
}

// ---- Dual fixing ----

// The locks of the live columns from the live rows: integer sums, the same in any order.
__global__ void locks_kernel(int64_t nnz,
                             int nrows,
                             const int64_t* start,
                             const int32_t* col,
                             const double* value,
                             const double* row_lower,
                             const double* row_upper,
                             const uint8_t* row_alive,
                             const col_status_t* col_status,
                             int32_t* down_locks,
                             int32_t* up_locks)
{
  GPRS_WALK_BEGIN(start, nrows, nnz)
  if (row_alive[row]) {
    int lower_finite = row_lower[row] > -inf;
    int upper_finite = row_upper[row] < inf;
    for (int64_t k = e; k < part_end; ++k) {
      int32_t j = col[k];
      if (col_status[j] != col_status_t::live) { continue; }
      bool positive = value[k] > 0;
      int up        = positive ? upper_finite : lower_finite;
      int down      = positive ? lower_finite : upper_finite;
      if (up != 0) { atomicAdd(&up_locks[j], up); }
      if (down != 0) { atomicAdd(&down_locks[j], down); }
    }
  }
  GPRS_WALK_END
}

__global__ void dual_kernel(int64_t ncols,
                            const double* cost,
                            const int32_t* down_locks,
                            const int32_t* up_locks,
                            double* col_lower,
                            double* col_upper,
                            col_status_t* col_status,
                            unsigned* status,
                            unsigned long long* counter)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= ncols || col_status[j] != col_status_t::live) { return; }
  double value = 0.;
  bulk::dual_fix_t fix =
    bulk::dual_fix(cost[j], down_locks[j], up_locks[j], col_lower[j], col_upper[j], value);
  if (fix == bulk::dual_fix_t::none) { return; }
  if (fix == bulk::dual_fix_t::unbounded) {
    atomicOr(status, stop_unbounded);
    return;
  }
  if (!isfinite(value)) {
    atomicOr(status, stop_unsure);
    return;
  }
  col_lower[j]  = value;
  col_upper[j]  = value;
  col_status[j] = col_status_t::fixed;
  count(counter, c_fixed, 1);
  count(counter, c_dual, 1);
}

// ---- Compaction ----

// The value of a fixed column that leaves the model, 0 for every other column: the fold on
// these as both bounds gives every row the compensated sum of its fixed terms.
__global__ void fixed_values_kernel(int64_t ncols,
                                    const double* col_lower,
                                    const col_status_t* col_status,
                                    const unsigned* col_mark,
                                    double* fixed_value)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= ncols) { return; }
  bool leaves    = col_status[j] == col_status_t::fixed && col_mark[j] == 0;
  fixed_value[j] = leaves ? col_lower[j] : 0.;
}

// A row with fixed terms takes them when its finite sides and the sum of their sizes stay
// where a double holds the tolerance (the first test of state_t::fixed_terms_absorbable, with
// the count of the fixed entries times their largest term as the bound of that sum).
__global__ void absorb_test_kernel(int64_t nrows,
                                   tolerances_t tol,
                                   const uint8_t* row_alive,
                                   const int32_t* row_size,
                                   const int32_t* row_free,
                                   const double* row_lower,
                                   const double* row_upper,
                                   const int32_t* fixed_infinite,
                                   const double* fixed_max_term,
                                   uint8_t* row_mark,
                                   unsigned long long* counter)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows) { return; }
  row_mark[i] = 0;
  if (!row_alive[i]) { return; }
  int32_t fixed = row_size[i] - row_free[i];
  if (fixed == 0) { return; }
  double limit = tol.feasibility / tol.side_error;
  bool takes   = fixed_infinite[i] == 0 && fixed * fixed_max_term[i] <= limit;
  double lower = row_lower[i];
  double upper = row_upper[i];
  if (!isinf(lower) && !(fabs(lower) <= limit)) { takes = false; }
  if (!isinf(upper) && !(fabs(upper) <= limit)) { takes = false; }
  if (!takes) {
    row_mark[i] = 1;
    count(counter, c_kept_rows, 1);
  }
}

// The fixed columns of a row that cannot take their terms stay in the model.
__global__ void keep_walk_kernel(int64_t nnz,
                                 int nrows,
                                 const int64_t* start,
                                 const int32_t* col,
                                 const col_status_t* col_status,
                                 const uint8_t* row_mark,
                                 unsigned* col_mark)
{
  GPRS_WALK_BEGIN(start, nrows, nnz)
  if (row_mark[row]) {
    for (int64_t k = e; k < part_end; ++k) {
      if (col_status[col[k]] == col_status_t::fixed) { col_mark[col[k]] = 1; }
    }
  }
  GPRS_WALK_END
}

// As the engine reads a row with terms of fixed columns out of its state (reduced_model): its
// finite sides less the sum, also when the sum is 0, which makes a side -0 a 0.
__global__ void absorb_sides_kernel(int64_t nrows,
                                    const uint8_t* row_alive,
                                    const int32_t* row_size,
                                    const int32_t* row_free,
                                    const double* fixed_hi,
                                    const double* fixed_lo,
                                    double* row_lower,
                                    double* row_upper)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows || !row_alive[i] || row_size[i] == row_free[i]) { return; }
  dd_t fixed{fixed_hi[i], fixed_lo[i]};
  if (row_lower[i] > -inf) { row_lower[i] = dd_residual(row_lower[i], fixed); }
  if (row_upper[i] < inf) { row_upper[i] = dd_residual(row_upper[i], fixed); }
}

// What stays: n + 1 flags each, the last one 0, so that the exclusive scan ends with the count.
__global__ void row_keep_kernel(int64_t nrows, const uint8_t* row_alive, uint8_t* keep)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i > nrows) { return; }
  keep[i] = i < nrows ? row_alive[i] : 0;
}

// absorb: a fixed column that no row keeps leaves the model with a record; else every fixed
// column stays. gone: columns that leave without one (their records exist already).
__global__ void col_keep_kernel(int64_t ncols,
                                bool absorb,
                                const col_status_t* col_status,
                                const unsigned* col_mark,
                                const uint8_t* gone,
                                uint8_t* keep,
                                uint8_t* leaves)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j > ncols) { return; }
  bool in    = j < ncols && (gone == nullptr || !gone[j]);
  bool live  = in && col_status[j] == col_status_t::live;
  bool fixed = in && col_status[j] == col_status_t::fixed;
  bool stays = fixed && (!absorb || col_mark[j] != 0);
  keep[j]    = live || stays;
  leaves[j]  = fixed && !stays;
}

__global__ void entry_keep_kernel(int64_t nnz,
                                  int nrows,
                                  const int64_t* start,
                                  const int32_t* col,
                                  const uint8_t* row_alive,
                                  const uint8_t* col_keep,
                                  const uint8_t* entry_live,
                                  uint8_t* keep)
{
  if (blockIdx.x == 0 && threadIdx.x == 0) { keep[nnz] = 0; }
  GPRS_WALK_BEGIN(start, nrows, nnz)
  bool alive = row_alive[row];
  for (int64_t k = e; k < part_end; ++k) {
    keep[k] = alive && col_keep[col[k]] && (entry_live == nullptr || entry_live[k]);
  }
  GPRS_WALK_END
}

__global__ void gather_entries_kernel(int64_t nnz,
                                      const uint8_t* keep,
                                      const int32_t* position,
                                      const int32_t* col,
                                      const double* value,
                                      const int32_t* col_new,
                                      int32_t* new_col,
                                      double* new_value)
{
  int64_t e = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (e >= nnz || !keep[e]) { return; }
  int32_t p    = position[e];
  new_col[p]   = col_new[col[e]];
  new_value[p] = value[e];
}

__global__ void gather_rows_kernel(int64_t nrows,
                                   int64_t new_nnz,
                                   const uint8_t* keep,
                                   const int32_t* row_new,
                                   const int64_t* row_start,
                                   const int32_t* position,
                                   const double* row_lower,
                                   const double* row_upper,
                                   const int32_t* row_origin,
                                   int64_t* new_row_start,
                                   double* new_row_lower,
                                   double* new_row_upper,
                                   int32_t* new_row_origin)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i > nrows) { return; }
  if (i == nrows) {
    new_row_start[row_new[nrows]] = new_nnz;
    return;
  }
  if (!keep[i]) { return; }
  int32_t r         = row_new[i];
  new_row_start[r]  = position[row_start[i]];
  new_row_lower[r]  = row_lower[i];
  new_row_upper[r]  = row_upper[i];
  new_row_origin[r] = row_origin != nullptr ? row_origin[i] : (int32_t)i;
}

__global__ void gather_cols_kernel(int64_t ncols,
                                   const uint8_t* keep,
                                   const uint8_t* leaves,
                                   const int32_t* col_new,
                                   const int32_t* leave_new,
                                   const double* col_lower,
                                   const double* col_upper,
                                   const double* cost,
                                   const uint8_t* col_type,
                                   const int32_t* col_origin,
                                   double* new_col_lower,
                                   double* new_col_upper,
                                   double* new_cost,
                                   uint8_t* new_col_type,
                                   int32_t* new_col_origin,
                                   int32_t* fixed_col,
                                   double* fixed_value,
                                   double* fixed_cost)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= ncols) { return; }
  int32_t origin = col_origin != nullptr ? col_origin[j] : (int32_t)j;
  if (keep[j]) {
    int32_t c         = col_new[j];
    new_col_lower[c]  = col_lower[j];
    new_col_upper[c]  = col_upper[j];
    new_cost[c]       = cost[j];
    new_col_type[c]   = col_type[j];
    new_col_origin[c] = origin;
  } else if (leaves[j]) {
    int32_t p      = leave_new[j];
    fixed_col[p]   = origin;
    fixed_value[p] = col_lower[j];
    fixed_cost[p]  = cost[j];
  }
}

// The work arrays of a model that a compaction left: every row alive, a column with equal
// bounds fixed (one that a row kept, or one that a rebuild without the terms left in).
__global__ void reset_cols_kernel(int64_t ncols,
                                  const double* col_lower,
                                  const double* col_upper,
                                  col_status_t* col_status,
                                  double* cand_lower,
                                  double* cand_upper,
                                  unsigned* col_mark)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= ncols) { return; }
  col_status[j] = col_lower[j] == col_upper[j] ? col_status_t::fixed : col_status_t::live;
  cand_lower[j] = -inf;
  cand_upper[j] = inf;
  col_mark[j]   = 0;
}

__global__ void reset_rows_kernel(int64_t nrows,
                                  const int64_t* row_start,
                                  uint8_t* row_alive,
                                  int32_t* row_size)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows) { return; }
  row_alive[i] = 1;
  row_size[i]  = (int32_t)(row_start[i + 1] - row_start[i]);
}

// ---- Doubleton equations ----

constexpr int32_t no_row = INT32_MAX;

__global__ void fill_kernel(int64_t n, int32_t* block, int32_t value)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k < n) { block[k] = value; }
}

// The substitution that a doubleton equation gives: x[child] = scale * x[parent] + offset.
struct dbl_pick_t {
  int32_t child;
  int32_t parent;
  double scale;
  double offset;
};

// Row i of a model without dead rows as a doubleton equation: the column
// that stays is the root that the alias forest of the engine takes for a tree of this one
// edge (bulk::better_root, with the first column of the row as the first of the tree), and
// the other one leaves when the edge is admissible in that direction. False: no substitution.
__device__ __forceinline__ bool dbl_pick(const filter_view_t& view,
                                         const int32_t* col_size,
                                         int32_t i,
                                         dbl_pick_t& pick)
{
  int64_t begin = view.csr.start[i];
  if (view.csr.start[i + 1] - begin != 2) { return false; }
  double rhs = view.row_upper[i];
  if (view.row_lower[i] != rhs || !isfinite(rhs)) { return false; }
  int32_t col_a = view.csr.index[begin], col_b = view.csr.index[begin + 1];
  // A fixed column that its row keeps: the row is left to the engine.
  if (!view.is_live(col_a) || !view.is_live(col_b)) { return false; }
  double a = view.csr.value[begin], b = view.csr.value[begin + 1];
  bool int_a = view.is_integer(col_a), int_b = view.is_integer(col_b);
  // The edge with a, and with b, as the child.
  bulk::edge_map_t map_a =
    bulk::edge_map(view.tol, int_a, int_b, a, b, rhs, view.col_lower[col_b], view.col_upper[col_b]);
  bulk::edge_map_t map_b =
    bulk::edge_map(view.tol, int_b, int_a, b, a, rhs, view.col_lower[col_a], view.col_upper[col_a]);
  bool root_b                 = bulk::better_root(int_b,
                                  map_a.admissible,
                                  col_size[col_b],
                                  col_b,
                                  int_a,
                                  map_b.admissible,
                                  col_size[col_a],
                                  col_a);
  const bulk::edge_map_t& map = root_b ? map_a : map_b;
  if (!map.admissible) { return false; }
  pick.child  = root_b ? col_a : col_b;
  pick.parent = root_b ? col_b : col_a;
  pick.scale  = map.scale;
  pick.offset = map.offset;
  return true;
}

// Every column that an equation would take out names the smallest such row.
__global__ void dbl_propose_kernel(filter_view_t view, const int32_t* col_size, int32_t* col_leave)
{
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at >= view.nrows) { return; }
  dbl_pick_t pick;
  if (!dbl_pick(view, col_size, (int32_t)at, pick)) { return; }
  atomicMin(&col_leave[pick.child], (int32_t)at);
}

// The column that a leaving column would be replaced by; a column that stays points at itself.
// parity is the number of steps to that column, modulo 2.
__global__ void dbl_links_kernel(filter_view_t view,
                                 const int32_t* col_size,
                                 const int32_t* col_leave,
                                 int32_t* col_parent,
                                 int32_t* next,
                                 uint8_t* parity)
{
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at >= view.ncols) { return; }
  int32_t c      = (int32_t)at;
  int32_t parent = c;
  if (col_leave[c] != no_row) {
    dbl_pick_t pick;
    dbl_pick(view, col_size, col_leave[c], pick);
    parent = pick.parent;
  }
  col_parent[c] = parent;
  next[c]       = parent;
  parity[c]     = parent != c;
}

// One step of pointer jumping: every column points at what its target pointed at, with the
// parity of the steps that this covers.
__global__ void dbl_jump_kernel(int64_t ncols,
                                const int32_t* next_in,
                                const uint8_t* parity_in,
                                int32_t* next_out,
                                uint8_t* parity_out,
                                unsigned* changed)
{
  int64_t c = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (c >= ncols) { return; }
  int32_t n     = next_in[c];
  int32_t nn    = next_in[n];
  next_out[c]   = nn;
  parity_out[c] = parity_in[c] ^ parity_in[n];
  if (nn != n) { *changed = 1; }
}

// The substitutions of the sub-step: a column leaves when it is an odd number of steps away
// from a column that stays, so that no leaving column is the target of another one. Its
// equation leaves, and its bounds go to its target as candidates.
__global__ void dbl_select_kernel(filter_view_t view,
                                  const int32_t* col_size,
                                  const int32_t* col_leave,
                                  const int32_t* root,
                                  const uint8_t* parity,
                                  uint8_t* col_alias,
                                  double* alias_scale,
                                  double* alias_offset,
                                  uint8_t* row_alive,
                                  double* cand_lower,
                                  double* cand_upper,
                                  unsigned* status,
                                  unsigned long long* counter)
{
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at > view.ncols) { return; }
  col_alias[at] = 0;
  if (at == view.ncols) { return; }
  int32_t c       = (int32_t)at;
  alias_scale[c]  = 0.;
  alias_offset[c] = 0.;
  int32_t row     = col_leave[c];
  // A target that leaves itself is no end of a chain: the columns form a cycle.
  if (row == no_row || !parity[c] || col_leave[root[c]] != no_row) { return; }
  dbl_pick_t pick;
  dbl_pick(view, col_size, row, pick);
  bulk::transferred_bounds_t bounds = bulk::transferred_bounds(view.col_lower[c],
                                                               view.col_upper[c],
                                                               pick.scale,
                                                               pick.offset,
                                                               view.is_integer(pick.parent),
                                                               view.tol);
  if (isnan(bounds.lower) || isnan(bounds.upper)) {
    atomicOr(status, stop_unsure);
    return;
  }
  col_alias[c]    = 1;
  alias_scale[c]  = pick.scale;
  alias_offset[c] = pick.offset;
  row_alive[row]  = 0;
  count(counter, c_alias, 1);
  if (bounds.lower > -inf) { atomic_max(&cand_lower[pick.parent], bounds.lower); }
  if (bounds.upper < inf) { atomic_min(&cand_upper[pick.parent], bounds.upper); }
}

// The substitutions in increasing index of the leaving column: the list for the costs, and
// the alias records in the indices of the input model.
__global__ void dbl_list_kernel(int64_t ncols,
                                const uint8_t* col_alias,
                                const int32_t* position,
                                const int32_t* col_parent,
                                const int32_t* col_leave,
                                const double* alias_scale,
                                const double* alias_offset,
                                const double* cost,
                                const int32_t* col_origin,
                                const int32_t* row_origin,
                                uint32_t* list_parent,
                                int32_t* list_child,
                                int32_t* rec_col,
                                int32_t* rec_rep,
                                int32_t* rec_row,
                                double* rec_scale,
                                double* rec_offset,
                                double* rec_cost)
{
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at >= ncols || !col_alias[at]) { return; }
  int32_t c      = (int32_t)at;
  int32_t k      = position[c];
  int32_t parent = col_parent[c];
  int32_t row    = col_leave[c];
  list_parent[k] = (uint32_t)parent;
  list_child[k]  = c;
  rec_col[k]     = col_origin != nullptr ? col_origin[c] : c;
  rec_rep[k]     = col_origin != nullptr ? col_origin[parent] : parent;
  rec_row[k]     = row_origin != nullptr ? row_origin[row] : row;
  rec_scale[k]   = alias_scale[c];
  rec_offset[k]  = alias_offset[c];
  rec_cost[k]    = cost[c];
}

// The costs of the leaving columns of one target, in increasing index of the leaving column,
// as substitute() of the engine adds them one after the other (src/alias_apply.hpp).
__global__ void dbl_cost_kernel(int64_t n,
                                tolerances_t tol,
                                const uint32_t* list_parent,
                                const int32_t* list_child,
                                const double* alias_scale,
                                double* cost,
                                unsigned* status)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k >= n || (k > 0 && list_parent[k - 1] == list_parent[k])) { return; }
  uint32_t parent = list_parent[k];
  double sum      = cost[parent];
  bool changed    = false;
  for (int64_t j = k; j < n && list_parent[j] == parent; ++j) {
    int32_t c = list_child[j];
    if (cost[c] == 0.) { continue; }
    double merged;
    if (!bulk::merged_entry(tol, sum, cost[c] * alias_scale[c], merged)) { merged = 0.; }
    sum     = merged;
    changed = true;
  }
  if (!changed) { return; }
  if (!isfinite(sum)) {
    atomicOr(status, stop_unsure);
    return;
  }
  cost[parent] = sum;
}

// The sides of a row less the offsets of its leaving columns times their coefficients: one
// compensated sum per row (the fold on the offsets).
__global__ void dbl_sides_kernel(int64_t nrows,
                                 const uint8_t* row_alive,
                                 const double* shift_hi,
                                 const double* shift_lo,
                                 double* row_lower,
                                 double* row_upper,
                                 unsigned* status)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows || !row_alive[i] || (shift_hi[i] == 0. && shift_lo[i] == 0.)) { return; }
  dd_t shift{shift_hi[i], shift_lo[i]};
  if (!isfinite(shift_hi[i]) || !isfinite(shift_lo[i])) {
    atomicOr(status, stop_unsure);
    return;
  }
  if (row_lower[i] > -inf) { row_lower[i] = dd_residual(row_lower[i], shift); }
  if (row_upper[i] < inf) { row_upper[i] = dd_residual(row_upper[i], shift); }
}

// Every entry with its row and the column it has after the substitutions as one key, and its
// coefficient there.
__global__ void dbl_keys_kernel(int64_t nnz,
                                int nrows,
                                int col_bits,
                                const int64_t* start,
                                const int32_t* col,
                                const double* value,
                                const uint8_t* col_alias,
                                const int32_t* col_parent,
                                const double* alias_scale,
                                unsigned long long* key,
                                double* new_value)
{
  GPRS_WALK_BEGIN(start, nrows, nnz)
  for (int64_t k = e; k < part_end; ++k) {
    int32_t c = col[k];
    double a  = value[k];
    if (col_alias[c]) {
      a = a * alias_scale[c];
      c = col_parent[c];
    }
    key[k]       = ((unsigned long long)row << col_bits) | (unsigned long long)c;
    new_value[k] = a;
  }
  GPRS_WALK_END
}

// The entries sorted by row and column, equal keys in the order they had in the row: the
// entries of one column of a row become one, added one after the other as substitute() of the
// engine does; two that cancel leave the row, and the next one starts anew.
__global__ void dbl_merge_kernel(int64_t nnz,
                                 tolerances_t tol,
                                 int col_bits,
                                 const unsigned long long* key,
                                 double* value,
                                 int32_t* col,
                                 uint8_t* entry_live,
                                 unsigned* status)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k >= nnz) { return; }
  unsigned long long own = key[k];
  col[k]                 = (int32_t)(own & ((1ull << col_bits) - 1));
  if (k > 0 && key[k - 1] == own) { return; }
  double sum = value[k];
  bool have  = true;
  for (int64_t j = k + 1; j < nnz && key[j] == own; ++j) {
    entry_live[j] = 0;
    if (!have) {
      sum  = value[j];
      have = true;
      continue;
    }
    double merged;
    have = bulk::merged_entry(tol, sum, value[j], merged);
    sum  = merged;
  }
  entry_live[k] = have;
  if (!have) { return; }
  if (!isfinite(sum)) {
    atomicOr(status, stop_unsure);
    return;
  }
  value[k] = sum;
}

// ---- Singleton columns ----

constexpr uint8_t sgl_none     = 0;
constexpr uint8_t sgl_pivot    = 1;  // a free singleton column leaves with its equation
constexpr uint8_t sgl_interval = 2;  // zero-cost singleton columns leave, the row stays
constexpr uint8_t sgl_whole    = 3;  // ... and the row has no side left

// The rows that hold a column with one entry.
__global__ void sgl_rows_kernel(int64_t nnz,
                                int nrows,
                                const int64_t* start,
                                const int32_t* col,
                                const int32_t* col_size,
                                uint8_t* row_has)
{
  GPRS_WALK_BEGIN(start, nrows, nnz)
  bool any = false;
  for (int64_t k = e; k < part_end; ++k) {
    any = any || col_size[col[k]] == 1;
  }
  if (any) { row_has[row] = 1; }
  GPRS_WALK_END
}

// The entry at slot e is one of a zero-cost singleton column that its row can project out
// (zero_cost() of the engine, src/rules_singleton_cols.cpp).
__device__ __forceinline__ bool sgl_takes(const filter_view_t& view,
                                          const int32_t* col_size,
                                          int64_t e)
{
  int32_t col = view.csr.index[e];
  return col_size[col] == 1 && view.cost[col] == 0. && !view.is_integer(col) &&
         bulk::interval_term_readable(
           view.tol, view.csr.value[e], view.col_lower[col], view.col_upper[col]);
}

struct sgl_interval_t {
  int32_t taken;
  double new_lower;
  double new_upper;
};

// zero_cost() of the engine for a row without terms of fixed columns and with two finite
// sides: the columns that leave and the sides that the row keeps. False: nothing leaves.
__device__ __forceinline__ bool sgl_interval_of(const filter_view_t& view,
                                                const int32_t* col_size,
                                                int32_t i,
                                                sgl_interval_t& out)
{
  double lower = view.row_lower[i], upper = view.row_upper[i];
  if (!(lower > -inf && upper < inf)) { return false; }
  const tolerances_t& tol = view.tol;
  dd_t most, least;
  bool most_infinite = false, least_infinite = false;
  int32_t taken = 0;
  int64_t begin = view.csr.start[i], end = view.csr.start[i + 1];
  for (int64_t e = begin; e < end; ++e) {
    if (!sgl_takes(view, col_size, e)) { continue; }
    int32_t col = view.csr.index[e];
    double a    = view.csr.value[e];
    double low = view.col_lower[col], high = view.col_upper[col];
    double at_most = a > 0 ? high : low, at_least = a > 0 ? low : high;
    if (isinf(at_most)) {
      most_infinite = true;
    } else {
      dd_add_product(most, a, at_most);
    }
    if (isinf(at_least)) {
      least_infinite = true;
    } else {
      dd_add_product(least, a, at_least);
    }
    ++taken;
  }
  if (taken == 0 || taken == end - begin) { return false; }
  double new_lower = most_infinite ? -inf : dd_residual(lower, most);
  double new_upper = least_infinite ? inf : dd_residual(upper, least);
  if ((new_lower > -inf && !bulk::free_side_readable(tol, new_lower)) ||
      (new_upper < inf && !bulk::free_side_readable(tol, new_upper)) ||
      !bulk::free_side_readable(tol, lower) || !bulk::free_side_readable(tol, upper)) {
    return false;
  }
  // Two differences that are equal to the last bit can end the other way round.
  if (new_lower > new_upper) { return false; }
  out.taken     = taken;
  out.new_lower = new_lower;
  out.new_upper = new_upper;
  return true;
}

// range_end() of the engine on activities that were just summed: no second attempt.
__device__ __forceinline__ bool sgl_range_end(
  const filter_view_t& view, int32_t row, int64_t e, double side, bool minimum, candidate_t& k)
{
  row_rest_t rest;
  if (!row_rest(view, row, e, minimum, rest)) { return false; }
  k.a     = view.csr.value[e];
  k.side  = side;
  k.rest  = rest.sum;
  k.error = rest.error;
  if (rest_guarded(view.tol, k.error, k.a)) { return false; }
  k.bound = dd_residual(side, k.rest) / k.a;
  return isfinite(k.bound);
}

// pivot() of the engine for the singleton column at slot e of the equation `row` with the
// readable side `side`, in two parts. The first reads no other entry of the row: the cost
// quotient q (the cost over the coefficient) and implied_free.
__device__ __forceinline__ bool sgl_pivot_light(
  const filter_view_t& view, int32_t row, int64_t e, double side, double& q)
{
  const tolerances_t& tol = view.tol;
  int32_t col             = view.csr.index[e];
  double a                = view.csr.value[e];
  if (!bulk::pivot_cost(view.cost[col], a, side, q)) { return false; }
  double lower = view.col_lower[col], upper = view.col_upper[col];
  candidate_t k;
  if (upper < inf) {
    if (!sgl_range_end(view, row, e, side, a > 0, k)) { return false; }
    if (!implied_upper_end(tol, k, upper)) { return false; }
  }
  if (lower > -inf) {
    if (!sgl_range_end(view, row, e, side, a < 0, k)) { return false; }
    if (!implied_lower_end(tol, k, lower)) { return false; }
  }
  return true;
}

// The second part: the growth tests, the integral form of an integer column, and finite new
// costs; the last two read the row.
__device__ __forceinline__ bool sgl_pivot_heavy(const filter_view_t& view,
                                                const double* growth,
                                                double growth_limit,
                                                int32_t row,
                                                int64_t e,
                                                double side,
                                                double largest,
                                                double second,
                                                int64_t largest_slot,
                                                double q)
{
  const tolerances_t& tol = view.tol;
  int32_t col             = view.csr.index[e];
  double a                = view.csr.value[e];
  double lower = view.col_lower[col], upper = view.col_upper[col];
  double largest_other = e == largest_slot ? second : largest;
  bool bounded         = lower > -inf || upper < inf;
  double handed        = 0.;
  if (bulk::pivot_growth(largest_other, a, bounded, growth[col], growth_limit, handed) != 0) {
    return false;
  }
  if (view.is_integer(col)) {
    integral_form_t form = integral_for(view, tol, row, e, side);
    if (!form.integral ||
        !drift_within(tol, tol.integral_drift_share, a, form, drift_units_t::row)) {
      return false;
    }
  }
  if (q != 0.) {
    for (int64_t s = view.csr.start[row]; s < view.csr.start[row + 1]; ++s) {
      if (s != e && !isfinite(view.cost[view.csr.index[s]] - q * view.csr.value[s])) {
        return false;
      }
    }
  }
  return true;
}

// visit() of the engine with its default order, one decision per row: the free singleton
// column with the smallest index that passes, else the zero-cost singleton columns together.
// An inequality with a singleton column that has a cost is left to the engine (its dual
// pivot), and so is a row with a term of a fixed column, and a row of more than long_row
// entries after three columns that failed in the second part of their test. Per row the parts
// of its record: the columns, the saved entries, the costs that move.
__global__ void sgl_find_kernel(filter_view_t view,
                                const int32_t* col_size,
                                const uint8_t* row_has,
                                const double* growth,
                                double growth_limit,
                                bool pivots,
                                bool dual_pivots,
                                bool projects,
                                uint8_t* row_dec,
                                uint8_t* row_flag,
                                int32_t* row_pivot,
                                int32_t* n_cols,
                                int32_t* n_saved,
                                int32_t* n_moves,
                                int32_t* n_gone,
                                unsigned long long* counter)
{
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at > view.nrows) { return; }
  row_flag[at] = 0;
  n_cols[at]   = 0;
  n_saved[at]  = 0;
  n_moves[at]  = 0;
  n_gone[at]   = 0;
  if (at == view.nrows) { return; }
  int32_t i  = (int32_t)at;
  row_dec[i] = sgl_none;
  if (!row_has[i]) { return; }
  count(counter, c_sgl_rows, 1);
  const tolerances_t& tol = view.tol;
  int64_t begin = view.csr.start[i], end = view.csr.start[i + 1];
  int32_t size = (int32_t)(end - begin);
  if (view.row_free_size[i] != size) {
    count(counter, c_sgl_fixed, 1);
    return;
  }
  double lower = view.row_lower[i], upper = view.row_upper[i];
  bool equation  = lower == upper;
  bool dual_row  = size >= 2 && !equation && dual_pivots;
  bool try_pivot = size >= 2 && equation && pivots && side_readable(tol, upper) &&
                   bulk::free_side_readable(tol, upper);
  if (dual_row || try_pivot) {
    double largest = 0., second = 0.;
    int64_t largest_slot = -1;
    int heavy            = 0;
    bool scanned         = false;
    for (int64_t e = begin; e < end; ++e) {
      int32_t col = view.csr.index[e];
      if (col_size[col] != 1) { continue; }
      if (dual_row) {
        if (view.cost[col] != 0.) { return; }
        continue;
      }
      double q;
      if (!sgl_pivot_light(view, i, e, upper, q)) { continue; }
      if (heavy == 3 && size > long_row) { return; }
      // A column without a bound and without a factor from earlier substitutions passes the
      // growth tests whatever the other coefficients are.
      bool grows = view.col_lower[col] > -inf || view.col_upper[col] < inf || growth[col] > 0.;
      if (grows && !scanned) {
        scanned = true;
        for (int64_t k = begin; k < end; ++k) {
          double magnitude = fabs(view.csr.value[k]);
          if (magnitude > largest) {
            second       = largest;
            largest      = magnitude;
            largest_slot = k;
          } else if (magnitude > second) {
            second = magnitude;
          }
        }
      }
      ++heavy;
      if (!sgl_pivot_heavy(
            view, growth, growth_limit, i, e, upper, largest, second, largest_slot, q)) {
        continue;
      }
      row_dec[i]   = sgl_pivot;
      row_flag[i]  = 1;
      row_pivot[i] = (int32_t)(e - begin);
      n_cols[i]    = 1;
      n_saved[i]   = size - 1;
      n_moves[i]   = q != 0. ? size - 1 : 0;
      n_gone[i]    = size;
      return;
    }
  }
  if (!projects) { return; }
  sgl_interval_t z;
  if (!sgl_interval_of(view, col_size, i, z)) { return; }
  row_dec[i]  = z.new_lower > -inf || z.new_upper < inf ? sgl_interval : sgl_whole;
  row_flag[i] = 1;
  n_cols[i]   = z.taken;
  n_saved[i]  = size - z.taken;
  n_gone[i]   = row_dec[i] == sgl_whole ? size : z.taken;
}

// The decisions applied, and their records in the layout of postsolve_t with ranges that
// start at 0 for the sub-step: per row one record, its columns with their coefficients, its
// saved row with the other entries (in the indices of the input model), and the two factors
// of its part of the objective offset. A pivot row leaves, the costs that move are listed
// (column, amount) in the order of the rows, and the growth factors of its other columns rise.
__global__ void sgl_write_kernel(filter_view_t view,
                                 const int32_t* col_size,
                                 const uint8_t* row_dec,
                                 const int32_t* row_pivot,
                                 const int32_t* rec_pos,
                                 const int32_t* cols_pos,
                                 const int32_t* saved_pos,
                                 const int32_t* col_origin,
                                 const int32_t* row_origin,
                                 col_from_rows_record_t* records,
                                 record_col_t* rec_cols,
                                 double* rec_coef,
                                 saved_row_t* saved_rows,
                                 int32_t* saved_col,
                                 double* saved_value,
                                 double* rec_factor,
                                 double* rec_side,
                                 uint8_t* col_gone,
                                 uint8_t* row_alive,
                                 double* row_lower,
                                 double* row_upper,
                                 unsigned long long* counter)
{
  int64_t at = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (at >= view.nrows || row_dec[at] == sgl_none) { return; }
  int32_t i     = (int32_t)at;
  uint8_t dec   = row_dec[i];
  int64_t begin = view.csr.start[i], end = view.csr.start[i + 1];
  int32_t r    = rec_pos[i];
  int32_t c    = cols_pos[i];
  int64_t s    = saved_pos[i];
  double lower = view.row_lower[i], upper = view.row_upper[i];
  col_from_rows_record_t record;
  record.kind = dec == sgl_pivot ? col_from_rows_kind_t::defined : col_from_rows_kind_t::interval;
  record.dual = false;
  record.cols_begin   = c;
  record.rows_begin   = r;
  record.rows_end     = r + 1;
  record.coefficients = c;
  saved_row_t saved;
  saved.row   = row_origin != nullptr ? row_origin[i] : i;
  saved.begin = s;
  saved.lower = lower;
  saved.upper = upper;
  if (dec == sgl_pivot) {
    // The other entries of the row are saved by sgl_pivot_entries_kernel.
    int64_t e   = begin + row_pivot[i];
    int32_t col = view.csr.index[e];
    double a    = view.csr.value[e];
    double low = view.col_lower[col], high = view.col_upper[col];
    rec_cols[c] = record_col_t{
      col_origin != nullptr ? col_origin[col] : col, low, high, bulk::preferred_value(low, high)};
    rec_coef[c] = a;
    ++c;
    s += end - begin - 1;
    col_gone[col] = 1;
    rec_factor[r] = view.cost[col] / a;
    rec_side[r]   = upper;
    row_alive[i]  = 0;
    count(counter, c_rows, 1);
    count(counter, c_from_rows, 1);
  } else {
    sgl_interval_t z;
    sgl_interval_of(view, col_size, i, z);
    for (int64_t k = begin; k < end; ++k) {
      int32_t col = view.csr.index[k];
      double a    = view.csr.value[k];
      if (sgl_takes(view, col_size, k)) {
        double low = view.col_lower[col], high = view.col_upper[col];
        rec_cols[c] = record_col_t{col_origin != nullptr ? col_origin[col] : col,
                                   low,
                                   high,
                                   bulk::preferred_value(low, high)};
        rec_coef[c] = a;
        ++c;
        col_gone[col] = 1;
      } else {
        saved_col[s]   = col_origin != nullptr ? col_origin[col] : col;
        saved_value[s] = a;
        ++s;
      }
    }
    rec_factor[r] = 0.;
    rec_side[r]   = 0.;
    if (dec == sgl_interval) {
      row_lower[i] = z.new_lower;
      row_upper[i] = z.new_upper;
    } else {
      row_alive[i] = 0;
      count(counter, c_rows, 1);
    }
    count(counter, c_from_rows, (unsigned long long)z.taken);
  }
  record.cols_end = c;
  saved.end       = s;
  records[r]      = record;
  saved_rows[r]   = saved;
}

// The other entries of the pivot rows, by a walk: each one saved at its place in the saved
// row, its cost move listed at the same place among the moves of the row, and the growth
// factor of its column raised by what the pivot column hands on.
__global__ void sgl_pivot_entries_kernel(filter_view_t view,
                                         int64_t nnz,
                                         double* growth,
                                         const uint8_t* row_dec,
                                         const int32_t* row_pivot,
                                         const int32_t* saved_pos,
                                         const int32_t* moves_pos,
                                         const int32_t* col_origin,
                                         int32_t* saved_col,
                                         double* saved_value,
                                         uint32_t* move_col,
                                         double* move_value)
{
  const int64_t* start = view.csr.start;
  GPRS_WALK_BEGIN(start, view.nrows, nnz)
  if (row_dec[row] == sgl_pivot) {
    int64_t begin = start[row];
    int64_t pivot = begin + row_pivot[row];
    int32_t col   = view.csr.index[pivot];
    double a      = view.csr.value[pivot];
    double q      = view.cost[col] / a;
    double handed =
      fmax(growth[col], view.col_lower[col] > -inf || view.col_upper[col] < inf ? 1. : 0.);
    for (int64_t k = e; k < part_end; ++k) {
      if (k == pivot) { continue; }
      int64_t place   = k - begin - (k > pivot);
      int32_t other   = view.csr.index[k];
      double v        = view.csr.value[k];
      int64_t to      = saved_pos[row] + place;
      saved_col[to]   = col_origin != nullptr ? col_origin[other] : other;
      saved_value[to] = v;
      if (q != 0.) {
        move_col[moves_pos[row] + place]   = (uint32_t)other;
        move_value[moves_pos[row] + place] = -q * v;
      }
      if (handed > 0.) { atomic_max(&growth[other], handed * (fabs(v) / fabs(a))); }
    }
  }
  GPRS_WALK_END
}

// The costs that the pivots move onto a column, in the order of their rows, added one after
// the other as substitute() of the engine does (src/rules_singleton_cols.cpp).
__global__ void sgl_cost_kernel(int64_t n,
                                tolerances_t tol,
                                const uint32_t* move_col,
                                const double* move_value,
                                double* cost,
                                unsigned* status)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k >= n || (k > 0 && move_col[k - 1] == move_col[k])) { return; }
  uint32_t col = move_col[k];
  double sum   = cost[col];
  for (int64_t j = k; j < n && move_col[j] == col; ++j) {
    double merged;
    if (!bulk::merged_entry(tol, sum, move_value[j], merged)) { merged = 0.; }
    sum = merged;
  }
  if (!isfinite(sum)) {
    atomicOr(status, stop_unsure);
    return;
  }
  cost[col] = sum;
}

__global__ void gather_growth_kernel(int64_t ncols,
                                     const uint8_t* keep,
                                     const int32_t* col_new,
                                     const double* growth,
                                     double* new_growth)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j < ncols && keep[j]) { new_growth[col_new[j]] = growth[j]; }
}

// ---- Parallel rows ----

// Per part of a row with two entries or more: the number of its entries in live columns and
// their part of the hash of the row (parallel_key::core_hash, each coefficient divided by the
// one of the first entry, which is that of the smallest column). A row whose entries are all
// in live columns gets the hash that the engine gives a row without a singleton column; a row
// with a singleton column has no row with the same columns, so it needs no test of its own.
__global__ void par_hash_kernel(filter_view_t view,
                                int64_t nnz,
                                int32_t* key_length,
                                unsigned long long* key_hash)
{
  GPRS_WALK_BEGIN(view.csr.start, view.nrows, nnz)
  int64_t row_begin = view.csr.start[row];
  if (view.row_alive[row] && view.csr.start[row + 1] - row_begin >= 2) {
    parallel_key::core_scan_t scan = parallel_key::scan_core(view, row, e, part_end, false);
    if (scan.length != 0) {
      uint64_t hash = parallel_key::core_hash(view, e, part_end, false, view.csr.value[row_begin]);
      atomicAdd(&key_length[row], scan.length);
      atomicAdd(&key_hash[row], (unsigned long long)hash);
    }
  }
  GPRS_WALK_END
}

// The key of a row for the sort: its hash and its length as one word, 0 for a row without a
// key (dead, fewer than two entries, a term of a fixed column). `partner` comes in as the
// number of the entries in live columns and leaves as "no partner".
__global__ void par_keys_kernel(int64_t nrows,
                                const int64_t* row_start,
                                const uint8_t* row_alive,
                                unsigned long long* key,
                                uint32_t* order,
                                int32_t* partner)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows) { return; }
  int64_t size         = row_start[i + 1] - row_start[i];
  unsigned long long k = 0;
  if (row_alive[i] && size >= 2 && partner[i] == size) {
    k = key[i] + (unsigned long long)parallel_key::mix((uint64_t)size);
    if (k == 0) { k = 1; }
  }
  key[i]     = k;
  order[i]   = (uint32_t)i;
  partner[i] = -1;
}

// A bucket is a run of equal keys, its rows in increasing index (the sort is stable). Its
// first row names itself as the partner of every later row of the bucket.
__global__ void par_groups_kernel(int64_t nrows,
                                  const unsigned long long* key,
                                  const uint32_t* order,
                                  int32_t* partner,
                                  uint8_t* unlike,
                                  unsigned long long* counter)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k >= nrows) { return; }
  unsigned long long own = key[k];
  if (own == 0 || (k > 0 && key[k - 1] == own)) { return; }
  int32_t first              = (int32_t)order[k];
  unsigned long long members = 0;
  for (int64_t j = k + 1; j < nrows && key[j] == own; ++j) {
    partner[order[j]] = first;
    unlike[order[j]]  = 0;
    ++members;
  }
  count(counter, c_par_candidates, members);
}

// A row with a partner is compared with it entry by entry, part by part: the same columns, and
// every coefficient the partner's times the ratio of the two first coefficients, within the
// tolerance as compare() of the engine tests it and exactly (parallel::exact_multiple). A part
// that fails marks its row.
__global__ void par_compare_kernel(int64_t nnz,
                                   int nrows,
                                   tolerances_t tol,
                                   const int64_t* start,
                                   const int32_t* col,
                                   const double* value,
                                   const int32_t* partner,
                                   uint8_t* unlike)
{
  GPRS_WALK_BEGIN(start, nrows, nnz)
  int32_t first = partner[row];
  if (first >= 0) {
    int64_t own_begin = start[row], first_begin = start[first];
    bool like = start[row + 1] - own_begin == start[first + 1] - first_begin;
    if (like) {
      // The partner has the smaller index.
      double af = value[first_begin], bf = value[own_begin];
      double ratio           = parallel::pair_ratio(af, bf);
      parallel::parts_t af_p = parallel::parts_of(af);
      parallel::parts_t bf_p = parallel::parts_of(bf);
      bool identical         = true;
      like                   = parallel::ratio_usable(ratio);
      for (int64_t k = e; k < part_end && like; ++k) {
        int64_t f = first_begin + (k - own_begin);
        double a = value[f], b = value[k];
        double size;
        like =
          col[k] == col[f] && parallel::entry_parallel(tol, a, b, ratio, identical) &&
          parallel::exact_multiple(parallel::parts_of(a), parallel::parts_of(b), af_p, bf_p, size);
      }
    }
    if (!like) { unlike[row] = 1; }
  }
  GPRS_WALK_END
}

// One thread per bucket: the merges of its rows that are multiples of its first row
// (parallel::merge_bucket: the pairs of the engine in index order). Without `apply` they are
// counted; with it the removed rows are dead, the kept row has its sides and the records are
// written by position (records.made was cleared before).
__global__ void par_merge_kernel(int64_t nrows,
                                 tolerances_t tol,
                                 parallel::pair_limits_t limits,
                                 bool apply,
                                 const unsigned long long* key,
                                 const uint32_t* order,
                                 const uint8_t* unlike,
                                 parallel::bucket_rows_t rows,
                                 parallel::bucket_records_t records,
                                 unsigned* status,
                                 unsigned long long* counter)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k >= nrows) { return; }
  unsigned long long own = key[k];
  if (own == 0 || (k > 0 && key[k - 1] == own)) { return; }
  int64_t end                    = k + 1;
  unsigned long long unlike_rows = 0;
  while (end < nrows && key[end] == own) {
    unlike_rows += unlike[order[end]];
    ++end;
  }
  if (end == k + 1) { return; }
  parallel::bucket_result_t result =
    parallel::merge_bucket(tol, limits, order, unlike, k, end, apply, rows, records);
  if (result.infeasible) {
    atomicOr(status, stop_infeasible);
    return;
  }
  if (!apply) {
    count(counter, c_parallel, (unsigned long long)result.merged);
    count(counter, c_par_unlike, unlike_rows);
  }
}

// The records of the merges in the order of their positions, in the indices of the input.
__global__ void par_records_kernel(int64_t nrows,
                                   const uint8_t* made,
                                   const int32_t* position,
                                   const int32_t* removed,
                                   const int32_t* kept,
                                   const double* ratio,
                                   const int32_t* row_origin,
                                   int32_t* rec_removed,
                                   int32_t* rec_kept,
                                   double* rec_ratio)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k >= nrows || !made[k]) { return; }
  int32_t p      = position[k];
  rec_removed[p] = row_origin != nullptr ? row_origin[removed[k]] : removed[k];
  rec_kept[p]    = row_origin != nullptr ? row_origin[kept[k]] : kept[k];
  rec_ratio[p]   = ratio[k];
}

// ---- The phase ----

// Huge pages for the part of a host block that no page exists for yet: the arrays of the
// reduced model are made once and filled by one copy, and a fault per 4 KiB is most of that.
void ask_huge_pages(void* block, size_t bytes)
{
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  uintptr_t begin = ((uintptr_t)block + huge_page_bytes - 1) / huge_page_bytes * huge_page_bytes;
  uintptr_t end   = ((uintptr_t)block + bytes) / huge_page_bytes * huge_page_bytes;
  if (end > begin) { madvise((void*)begin, end - begin, MADV_HUGEPAGE); }
#else
  (void)block;
  (void)bytes;
#endif
}

// Device blocks of the phase (cudaMalloc), with the seconds of the runtime calls.
struct blocks_t {
  std::vector<void*> owned;
  double seconds = 0.;

  template <typename T>
  T* take(size_t n)
  {
    clock_type::time_point begin = clock_type::now();
    void* block                  = nullptr;
    cudaError_t code             = cudaMalloc(&block, std::max<size_t>(n, 1) * sizeof(T));
    seconds += seconds_since(begin);
    if (code != cudaSuccess) {
      cudaGetLastError();
      throw failure_t{rounds_dropped_t::memory};
    }
    owned.push_back(block);
    return (T*)block;
  }

  // The block is no longer the phase's; false when it never was.
  bool release(const void* block)
  {
    auto at = std::find(owned.begin(), owned.end(), block);
    if (at == owned.end()) { return false; }
    owned.erase(at);
    return true;
  }

  void give(const void* block)
  {
    if (block == nullptr || !release(block)) { return; }
    clock_type::time_point begin = clock_type::now();
    CUDA_CHECK(cudaFree((void*)block));
    seconds += seconds_since(begin);
  }

  ~blocks_t()
  {
    for (void* block : owned) {
      cudaFree(block);
    }
  }
};

// A model on the device, with the maps of its rows and columns to the input model (null: the
// identity).
struct device_model_t {
  int32_t nrows       = 0;
  int32_t ncols       = 0;
  int64_t nnz         = 0;
  int64_t* row_start  = nullptr;
  int32_t* col        = nullptr;
  double* value       = nullptr;
  double* row_lower   = nullptr;
  double* row_upper   = nullptr;
  double* col_lower   = nullptr;
  double* col_upper   = nullptr;
  double* cost        = nullptr;
  uint8_t* col_type   = nullptr;
  int32_t* row_origin = nullptr;
  int32_t* col_origin = nullptr;
};

struct activity_blocks_t {
  activity_out_t out;

  void take(blocks_t& blocks, size_t rows)
  {
    out.hi        = blocks.take<double>(rows);
    out.lo        = blocks.take<double>(rows);
    out.inf_count = blocks.take<int32_t>(rows);
    out.inf_slot  = blocks.take<int64_t>(rows);
    out.max_term  = blocks.take<double>(rows);
    out.updates   = blocks.take<uint32_t>(rows);
  }

  filter_view_t::activity_view_t view() const
  {
    filter_view_t::activity_view_t v;
    v.hi        = out.hi;
    v.lo        = out.lo;
    v.inf_count = out.inf_count;
    v.inf_slot  = out.inf_slot;
    v.max_term  = out.max_term;
    v.updates   = out.updates;
    return v;
  }
};

class phase_t {
 public:
  // `reduced_` and `pre_` take the model that the phase leaves and its records (download);
  // they outlive the phase.
  phase_t(context_t& context,
          const model_t& model_,
          const options_t& options_,
          device_rounds_report_t& report_,
          model_t& reduced_,
          pre_reduction_t& pre_)
    : stream((cudaStream_t)context.stream()),
      link(context.transfer()),
      model(model_),
      options(options_),
      report(report_),
      reduced(reduced_),
      pre(pre_),
      huge_pages(options_.state.huge_pages)
  {
  }

  ~phase_t()
  {
    // Nothing is on its way into a block or out of one when the blocks go back.
    link.wait_uploads();
    cudaStreamSynchronize(stream);
    cudaGetLastError();
    link.wait_results();
  }

  // True: the reductions of the phase stand, and `cur` is the model they left. False: the
  // phase is dropped and report.dropped says why.
  bool run()
  {
    upload();
    take_work();
    double share       = options.device_round_share;
    bool row_rules     = options.enabled[rule::row_rules];
    bool propagation   = options.enabled[rule::propagation];
    bool tightening    = options.enabled[rule::tightening];
    bool dual          = options.enabled[rule::dual_fixing] && !options.primal_only;
    int64_t input_nnz  = cur.nnz;
    int32_t input_rows = cur.nrows;
    int32_t input_cols = cur.ncols;
    for (int32_t round = 0; round < options.device_round_limit; ++round) {
      int64_t lines  = (int64_t)cur.nrows + cur.ncols;
      int64_t before = findings;
      int64_t nnz_at = cur.nnz;
      fixed_round    = 0;
      rows_round     = 0;
      bounds_round   = 0;
      edits_round    = 0;
      alias_round    = 0;
      from_round     = 0;
      step(rounds_step::start, [&] { start(); });
      if (!read_cells(rounds_step::start)) { return false; }
      bool fresh = false;
      // The order of a round of the engine: the cascade (row rules, bound propagation, row
      // tightening, dual fixing), the parallel rows, the doubleton equations, the singleton
      // columns. The
      // bounds of continuous columns come last: an explicit bound that another row gave a
      // column keeps the singleton sub-step from taking it.
      if (row_rules) {
        refresh(fresh);
        step(rounds_step::rows, [&] { rows(); });
        if (!read_cells(rounds_step::rows, fresh)) { return false; }
        refresh(fresh);
        step(rounds_step::forcing, [&] { forcing_rows(); });
        if (!read_cells(rounds_step::forcing, fresh)) { return false; }
      }
      if (propagation) {
        refresh(fresh);
        step(rounds_step::propagation, [&] { propagate(true); });
        if (!read_cells(rounds_step::propagation, fresh)) { return false; }
      }
      if (tightening) {
        refresh(fresh);
        step(rounds_step::tightening, [&] { tighten(); });
        if (!read_cells(rounds_step::tightening, fresh)) { return false; }
      }
      if (dual) {
        step(rounds_step::dual_fixing, [&] { dual_fixing(); });
        if (!read_cells(rounds_step::dual_fixing, fresh)) { return false; }
      }
      // The sub-steps that rewrite the model read one without dead rows, and without fixed
      // columns other than those that a row keeps; so do the parallel rows, which come
      // where a round of the engine has them: after the cascade.
      if (parallel_on) {
        if (clean()) { fresh = false; }
        if (!parallel_rows(share * (double)lines, fresh)) { return false; }
      }
      if (doubleton_on) {
        if (clean()) { fresh = false; }
        if (!doubleton(share * (double)lines, fresh)) { return false; }
      }
      if (singletons_on) {
        if (clean()) { fresh = false; }
        if (!singletons(share * (double)cur.nnz, fresh)) { return false; }
      }
      if (propagation && options.device_continuous_bounds) {
        refresh(fresh);
        step(rounds_step::propagation, [&] { propagate(false); });
        if (!read_cells(rounds_step::propagation, fresh)) { return false; }
      }
      ++report.rounds;
      int64_t found = findings - before;
      bool enough   = (double)found >= share * (double)lines && found > 0;
      if (round == 0) {
        // The entries that the findings of the first round take out of the model or make
        // the engine read again, with the mean length of a row and of a column: a deleted
        // row and an edited row its entries, a fixed column its entries, a changed bound the
        // rows of its column, a substituted column its entries and its equation.
        double row_length = (double)input_nnz / (input_rows > 0 ? input_rows : 1);
        double col_length = (double)input_nnz / (input_cols > 0 ? input_cols : 1);
        double work =
          (double)(rows_round + edits_round) * row_length + (double)fixed_round * col_length +
          (double)bounds_round * col_length * row_length +
          (double)alias_round * (col_length + row_length) + (double)from_round * col_length;
        if (!enough || work < options.device_keep_share * (double)input_nnz) {
          report.dropped = rounds_dropped_t::below_share;
          return false;
        }
        release_input();
      }
      if (pending_rows + pending_fixed > 0) { timed_compact(); }
      if (round == 0) { size_results(); }
      // A round goes on as well when few findings took many entries out (a free singleton
      // column of a long row).
      bool lighter =
        found > 0 && (double)(nnz_at - cur.nnz) >= share * (double)nnz_at && cur.nnz < nnz_at;
      if (!enough && !lighter) { break; }
    }
    report.rows_removed      = input_rows - cur.nrows;
    report.cols_removed      = input_cols - cur.ncols;
    report.nnz_removed       = input_nnz - cur.nnz;
    report.fixed_cols        = fixed_count;
    report.aliases           = alias_count;
    report.from_rows_cols    = (int64_t)held.record_cols.size();
    report.from_rows_records = (int64_t)held.from_rows.size();
    report.parallel_rows     = parallel_count;
    report.rows              = cur.nrows;
    report.cols              = cur.ncols;
    report.nnz               = cur.nnz;
    report.dropped           = rounds_dropped_t::none;
    return true;
  }

  // The model that the phase left, the maps and the fixed columns, on the host.
  void download()
  {
    clock_type::time_point begin = clock_type::now();
    wait();
    reduced.nrows = cur.nrows;
    reduced.ncols = cur.ncols;
    size_t rows = (size_t)cur.nrows, cols = (size_t)cur.ncols, entries = (size_t)cur.nnz;
    to_host(reduced.row_start, cur.row_start, rows + 1);
    to_host(reduced.col_index, cur.col, entries);
    to_host(reduced.value, cur.value, entries);
    to_host(reduced.row_lower, cur.row_lower, rows);
    to_host(reduced.row_upper, cur.row_upper, rows);
    to_host(reduced.col_lower, cur.col_lower, cols);
    to_host(reduced.col_upper, cur.col_upper, cols);
    to_host(reduced.cost, cur.cost, cols);
    to_host(reduced.col_type, cur.col_type, cols);
    if (cur.row_origin != nullptr) {
      to_host(pre.row_origin, cur.row_origin, rows);
      to_host(pre.col_origin, cur.col_origin, cols);
    } else {
      size_host(pre.row_origin, rows);
      size_host(pre.col_origin, cols);
      for (size_t i = 0; i < rows; ++i) {
        pre.row_origin[i] = (int32_t)i;
      }
      for (size_t j = 0; j < cols; ++j) {
        pre.col_origin[j] = (int32_t)j;
      }
    }
    to_host(pre.fixed_col, fixed_col, (size_t)fixed_count);
    to_host(pre.fixed_value, fixed_value, (size_t)fixed_count);
    to_host(pre.fixed_cost, fixed_cost, (size_t)fixed_count);
    if (alias_count > 0) {
      to_host(pre.alias_col, alias_col, (size_t)alias_count);
      to_host(pre.alias_rep, alias_rep, (size_t)alias_count);
      to_host(pre.alias_row, alias_row, (size_t)alias_count);
      to_host(pre.alias_scale, rec_scale, (size_t)alias_count);
      to_host(pre.alias_offset, rec_offset, (size_t)alias_count);
      to_host(pre.alias_cost, rec_cost, (size_t)alias_count);
    }
    if (parallel_count > 0) {
      to_host(pre.parallel_removed, par_removed, (size_t)parallel_count);
      to_host(pre.parallel_kept, par_kept, (size_t)parallel_count);
      to_host(pre.parallel_ratio, par_ratio, (size_t)parallel_count);
    }
    pre.batches             = batches;
    pre.from_rows           = std::move(held.from_rows);
    pre.record_cols         = std::move(held.record_cols);
    pre.saved_rows          = std::move(held.saved_rows);
    pre.record_coefficients = std::move(held.record_coefficients);
    pre.saved_entries       = std::move(held.saved_entries);
    pre.from_rows_factor    = std::move(held.from_rows_factor);
    pre.from_rows_side      = std::move(held.from_rows_side);
    pre.dual_findings       = dual_count;
    link.wait_results();
    report.seconds_download += seconds_since(begin);
  }

  // The device blocks of the model that the state build reads next: what the phase left, or
  // after a drop the input model while its blocks are as they were uploaded. False: none.
  bool hand_over(bool kept, device_inputs_t& inputs, std::vector<void*>& out)
  {
    wait();
    if (!kept && !input_intact) { return false; }
    const device_model_t& m = kept ? cur : input;
    inputs.nrows            = m.nrows;
    inputs.ncols            = m.ncols;
    inputs.nnz              = m.nnz;
    inputs.row_start        = m.row_start;
    inputs.col              = m.col;
    inputs.value            = m.value;
    inputs.row_lower        = m.row_lower;
    inputs.row_upper        = m.row_upper;
    inputs.col_lower        = m.col_lower;
    inputs.col_upper        = m.col_upper;
    inputs.cost             = m.cost;
    inputs.col_type         = m.col_type;
    for (const void* block : {(const void*)m.row_start,
                              (const void*)m.col,
                              (const void*)m.value,
                              (const void*)m.row_lower,
                              (const void*)m.row_upper,
                              (const void*)m.col_lower,
                              (const void*)m.col_upper,
                              (const void*)m.cost,
                              (const void*)m.col_type}) {
      if (blocks.release(block)) { out.push_back((void*)block); }
    }
    return true;
  }

  // Everything else of the phase goes back to the device.
  void free_all()
  {
    wait();
    clock_type::time_point begin = clock_type::now();
    for (void* block : blocks.owned) {
      CUDA_CHECK(cudaFree(block));
    }
    blocks.owned.clear();
    blocks.seconds += seconds_since(begin);
    report.seconds_alloc = blocks.seconds;
  }

 private:
  cudaStream_t stream;
  transfer_t& link;
  const model_t& model;
  const options_t& options;
  device_rounds_report_t& report;
  model_t& reduced;
  pre_reduction_t& pre;
  bool huge_pages;
  blocks_t blocks;
  // The arrays of `reduced` and `pre` that a helper thread sizes, with its ticket.
  std::vector<std::pair<const void*, int>> sized_early;

  device_model_t input;  // as uploaded; valid while input_intact
  device_model_t cur;    // what the sub-steps read and write
  bool input_intact = false;
  // Until the first round has decided that the phase is kept, the blocks of the input stay
  // whatever a compaction does: a dropped phase hands them to the state build.
  bool hold_input = true;
  // The last compaction left fixed columns in the model, in rows that cannot take their terms.
  bool holds_fixed   = false;
  bool doubleton_on  = false;
  bool singletons_on = false;
  // The singleton sub-step: the growth factor of every column of the model of the moment
  // (singleton_cols_t::work_t::growth of the engine), the columns that a record took, and
  // the records of the sub-steps so far, on the host.
  double* growth    = nullptr;
  uint8_t* col_gone = nullptr;
  pre_reduction_t held;
  int64_t from_round = 0;  // columns that left by a col_from_rows record in the round
  // The parallel-rows sub-step. Per row of the model of the moment, in one block: the keys
  // and the rows in their order (two buffers each, for the sort), the first row of the bucket
  // of a row, and whether a row is no multiple of that one. The records of the phase so far,
  // in the indices of the input.
  bool parallel_on              = false;
  unsigned long long* par_key_a = nullptr;
  unsigned long long* par_key_b = nullptr;
  uint32_t* par_order_a         = nullptr;
  uint32_t* par_order_b         = nullptr;
  int32_t* par_partner          = nullptr;
  uint8_t* par_unlike           = nullptr;
  void* par_sort_temp           = nullptr;
  size_t par_sort_bytes         = 0;
  int32_t* par_removed          = nullptr;
  int32_t* par_kept             = nullptr;
  double* par_ratio             = nullptr;
  int64_t parallel_count        = 0;  // rows that left by a parallel_row record
  // After its first call the sub-step is called again only when it can reach the share of a
  // round: with the findings since its last call that change entries or sides of rows
  // (row_changes: the edits of row tightening, of the start step and of the row rules, fixed
  // columns, substitutions, columns that left by saved rows) and the merges that it found then and
  // did not make (par_left). A finding can change many rows, so this is no bound: what the
  // sub-step misses by it is left to the engine.
  int64_t row_changes    = 0;
  int64_t par_changes_at = 0;
  int64_t par_left       = 0;
  bool par_called        = false;

  // Work arrays, sized for the input model.
  uint8_t* row_alive              = nullptr;
  int32_t* row_size               = nullptr;
  int32_t* row_free               = nullptr;
  unsigned long long* row_slot    = nullptr;
  uint32_t* row_flags             = nullptr;
  unsigned long long* row_divisor = nullptr;
  uint8_t* row_mark               = nullptr;
  activity_blocks_t min_act, max_act;
  col_status_t* col_status     = nullptr;
  int32_t* down_locks          = nullptr;
  int32_t* up_locks            = nullptr;
  double* cand_lower           = nullptr;
  double* cand_upper           = nullptr;
  unsigned* col_mark           = nullptr;
  void* fold_scratch           = nullptr;
  size_t fold_bytes            = 0;
  unsigned* status_cell        = nullptr;
  unsigned long long* counters = nullptr;
  int32_t* fixed_col           = nullptr;
  double* fixed_value          = nullptr;
  double* fixed_cost           = nullptr;
  // The doubleton sub-step: per column of the model of the moment, and the alias records.
  int32_t* col_size    = nullptr;
  int32_t* col_leave   = nullptr;
  int32_t* col_parent  = nullptr;
  int32_t* next_a      = nullptr;
  int32_t* next_b      = nullptr;
  uint8_t* parity_a    = nullptr;
  uint8_t* parity_b    = nullptr;
  uint8_t* col_alias   = nullptr;
  double* alias_scale  = nullptr;
  double* alias_offset = nullptr;
  int32_t* alias_col   = nullptr;
  int32_t* alias_rep   = nullptr;
  int32_t* alias_row   = nullptr;
  double* rec_scale    = nullptr;
  double* rec_offset   = nullptr;
  double* rec_cost     = nullptr;
  // The records of the phase in application order.
  std::vector<pre_batch_t> batches;

  int64_t findings      = 0;  // of the phase so far
  int64_t pending_rows  = 0;  // rows deleted since the last compaction
  int64_t pending_fixed = 0;  // columns fixed since the last compaction that took them out
  int64_t fixed_round   = 0;  // columns fixed in the round
  int64_t rows_round    = 0;  // rows deleted in the round
  int64_t bounds_round  = 0;  // bounds changed in the round
  int64_t edits_round   = 0;  // rows and sides edited in the round
  int64_t alias_round   = 0;  // columns substituted in the round
  int64_t fixed_count   = 0;  // columns that left the model, in fixed_col
  int64_t alias_count   = 0;  // columns that left by an alias, in the alias records
  int64_t dual_count    = 0;

  void wait()
  {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGetLastError());
  }

  template <typename F>
  void step(int32_t which, F&& f)
  {
    clock_type::time_point begin = clock_type::now();
    f();
    CUDA_CHECK(cudaGetLastError());
    wait();
    report.step_seconds[which] += seconds_since(begin);
  }

  // The device view of an array of the input: a block that the transfer layer fills, or the
  // array itself where host and device share memory (no sub-step writes a block of the input,
  // and the phase gives back only blocks that it took).
  template <typename T>
  T* to_device(const std::vector<T>& host)
  {
    if (host.empty()) { return blocks.take<T>(0); }
    report.bytes_uploaded += (int64_t)(host.size() * sizeof(T));
    return (T*)device_view(link, host.data(), host.size() * sizeof(T), [&](size_t) {
      return (void*)blocks.take<T>(host.size());
    });
  }

  template <typename T>
  T* copy_of(const T* block, size_t n)
  {
    T* copy = blocks.take<T>(n);
    if (n > 0) {
      CUDA_CHECK(cudaMemcpyAsync(copy, block, n * sizeof(T), cudaMemcpyDeviceToDevice, stream));
    }
    return copy;
  }

  // The array with n elements: sized here, or by the helper thread that had it (for at least
  // n elements: a round makes no model larger).
  template <typename T>
  void size_host(std::vector<T>& host, size_t n)
  {
    for (const std::pair<const void*, int>& early : sized_early) {
      if (early.first != (const void*)&host) { continue; }
      link.wait_for(early.second);
      gprs_assert(n <= host.size());
      host.resize(n);
      return;
    }
    host.reserve(n);
    if (huge_pages) { ask_huge_pages(host.data(), n * sizeof(T)); }
    host.resize(n);
  }

  template <typename T>
  void to_host(std::vector<T>& host, const T* block, size_t n)
  {
    size_host(host, n);
    if (n == 0) { return; }
    link.fetch(host.data(), block, n * sizeof(T));
    report.bytes_downloaded += (int64_t)(n * sizeof(T));
  }

  // A large array of the model that the phase leaves is sized by a helper thread (a vector is
  // filled with zeros when it is sized, which is the first touch of its pages) and told to
  // the transfer layer, which locks it beside the kernels.
  template <typename T>
  void size_early(std::vector<T>& host, size_t n)
  {
    if (n * sizeof(T) < transfer_large_bytes) { return; }
    int ticket = link.hand_over([this, &host, n] {
      host.reserve(n);
      if (huge_pages) { ask_huge_pages(host.data(), n * sizeof(T)); }
      host.resize(n);
      link.expect(host.data(), n * sizeof(T), true);
    });
    sized_early.push_back({(const void*)&host, ticket});
  }

  // The phase is kept: the arrays of its result are sized for the model of the moment.
  void size_results()
  {
    if (!link.helps()) { return; }
    size_t rows = (size_t)cur.nrows, cols = (size_t)cur.ncols, entries = (size_t)cur.nnz;
    size_early(reduced.row_start, rows + 1);
    size_early(reduced.col_index, entries);
    size_early(reduced.value, entries);
    size_early(reduced.row_lower, rows);
    size_early(reduced.row_upper, rows);
    size_early(reduced.col_lower, cols);
    size_early(reduced.col_upper, cols);
    size_early(reduced.cost, cols);
    size_early(reduced.col_type, cols);
    size_early(pre.row_origin, rows);
    size_early(pre.col_origin, cols);
  }

  void upload()
  {
    clock_type::time_point begin = clock_type::now();
    double alloc                 = blocks.seconds;
    input.nrows                  = model.nrows;
    input.ncols                  = model.ncols;
    input.nnz                    = model.nnz();
    input.row_start              = to_device(model.row_start);
    input.col                    = to_device(model.col_index);
    input.value                  = to_device(model.value);
    input.row_lower              = to_device(model.row_lower);
    input.row_upper              = to_device(model.row_upper);
    input.col_lower              = to_device(model.col_lower);
    input.col_upper              = to_device(model.col_upper);
    input.cost                   = to_device(model.cost);
    input.col_type               = to_device(model.col_type);
    link.wait_uploads();
    wait();
    report.seconds_upload = seconds_since(begin) - (blocks.seconds - alloc);
    input_intact          = true;
    // The sub-steps write the bounds and the sides of a copy; the coefficients get theirs
    // before row tightening first writes one.
    cur           = input;
    cur.row_lower = copy_of(input.row_lower, (size_t)input.nrows);
    cur.row_upper = copy_of(input.row_upper, (size_t)input.nrows);
    cur.col_lower = copy_of(input.col_lower, (size_t)input.ncols);
    cur.col_upper = copy_of(input.col_upper, (size_t)input.ncols);
  }

  void take_work()
  {
    size_t rows = (size_t)input.nrows, cols = (size_t)input.ncols;
    row_alive   = blocks.take<uint8_t>(rows);
    row_size    = blocks.take<int32_t>(rows);
    row_free    = blocks.take<int32_t>(rows);
    row_slot    = blocks.take<unsigned long long>(rows);
    row_flags   = blocks.take<uint32_t>(rows);
    row_divisor = blocks.take<unsigned long long>(rows);
    row_mark    = blocks.take<uint8_t>(rows);
    min_act.take(blocks, rows);
    max_act.take(blocks, rows);
    col_status = blocks.take<col_status_t>(cols);
    CUDA_CHECK(cudaMemsetAsync(col_status, 0, cols * sizeof(col_status_t), stream));
    down_locks = blocks.take<int32_t>(cols);
    up_locks   = blocks.take<int32_t>(cols);
    cand_lower = blocks.take<double>(cols);
    cand_upper = blocks.take<double>(cols);
    col_mark   = blocks.take<unsigned>(cols);
    build_variants_t variants;
    fold_bytes   = fold_scratch_bytes(input.nrows, variants);
    fold_scratch = blocks.take<int64_t>((fold_bytes + 7) / 8);
    status_cell  = blocks.take<unsigned>(2);
    counters     = blocks.take<unsigned long long>((size_t)c_count * counter_cells);
    fixed_col    = blocks.take<int32_t>(cols);
    fixed_value  = blocks.take<double>(cols);
    fixed_cost   = blocks.take<double>(cols);
    doubleton_on = options.device_doubleton && options.enabled[rule::doubleton];
    if (doubleton_on) {
      col_size     = blocks.take<int32_t>(cols);
      col_leave    = blocks.take<int32_t>(cols);
      col_parent   = blocks.take<int32_t>(cols);
      next_a       = blocks.take<int32_t>(cols);
      next_b       = blocks.take<int32_t>(cols);
      parity_a     = blocks.take<uint8_t>(cols);
      parity_b     = blocks.take<uint8_t>(cols);
      col_alias    = blocks.take<uint8_t>(cols + 1);
      alias_scale  = blocks.take<double>(cols);
      alias_offset = blocks.take<double>(cols);
      alias_col    = blocks.take<int32_t>(cols);
      alias_rep    = blocks.take<int32_t>(cols);
      alias_row    = blocks.take<int32_t>(cols);
      rec_scale    = blocks.take<double>(cols);
      rec_offset   = blocks.take<double>(cols);
      rec_cost     = blocks.take<double>(cols);
    }
    singletons_on = options.device_singleton_cols && options.enabled[rule::singleton_cols] &&
                    options.singleton_order == singleton_order_t::smallest_index &&
                    !options.zero_cost_one_sided && !options.zero_cost_whole_row &&
                    options.growth_ratio == growth_ratio_t::all_columns &&
                    options.interval_start == interval_start_t::lower &&
                    options.side_guard_scale == 1. &&
                    (sub_rule_active(options, sub_rule::free_singleton) ||
                     sub_rule_active(options, sub_rule::zero_cost_singleton));
    if (singletons_on) {
      if (col_size == nullptr) { col_size = blocks.take<int32_t>(cols); }
      growth   = blocks.take<double>(cols);
      col_gone = blocks.take<uint8_t>(cols + 1);
      CUDA_CHECK(cudaMemsetAsync(growth, 0, cols * sizeof(double), stream));
    }
    parallel_on = options.device_parallel_rows && options.enabled[rule::parallel_rows];
    if (parallel_on) {
      // 8 + 8 + 4 + 4 + 4 + 1 bytes per row.
      unsigned long long* block = blocks.take<unsigned long long>(4 * rows);
      par_key_a                 = block;
      par_key_b                 = block + rows;
      par_order_a               = (uint32_t*)(block + 2 * rows);
      par_order_b               = par_order_a + rows;
      par_partner               = (int32_t*)(par_order_b + rows);
      par_unlike                = (uint8_t*)(par_partner + rows);
    }
    CUDA_CHECK(cudaMemsetAsync(status_cell, 0, sizeof(unsigned), stream));
    CUDA_CHECK(cudaMemsetAsync(
      counters, 0, (size_t)c_count * counter_cells * sizeof(unsigned long long), stream));
  }

  filter_view_t view() const
  {
    filter_view_t v;
    v.nrows         = cur.nrows;
    v.ncols         = cur.ncols;
    v.tol           = options.tol;
    v.implied_sides = options.implied_sides;
    v.csr.start     = cur.row_start;
    v.csr.used      = row_size;
    v.csr.size      = row_size;
    v.csr.index     = cur.col;
    v.csr.value     = cur.value;
    v.row_lower     = cur.row_lower;
    v.row_upper     = cur.row_upper;
    v.row_alive     = row_alive;
    v.row_free_size = row_free;
    v.min_act       = min_act.view();
    v.max_act       = max_act.view();
    v.col_lower     = cur.col_lower;
    v.col_upper     = cur.col_upper;
    v.cost          = cur.cost;
    v.col_type      = (const col_type_t*)cur.col_type;
    v.col_status    = col_status;
    v.down_locks    = down_locks;
    v.up_locks      = up_locks;
    return v;
  }

  // The status cell and the counters since the last read. False: the phase is dropped.
  // Findings that change what an activity or a free size holds clear `fresh`.
  bool read_cells(int32_t which)
  {
    bool fresh = false;
    return read_cells(which, fresh);
  }

  bool read_cells(int32_t which, bool& fresh)
  {
    unsigned status = 0;
    std::vector<unsigned long long> cells((size_t)c_count * counter_cells);
    link.read(&status, status_cell, sizeof(status));
    link.read(cells.data(), counters, cells.size() * sizeof(unsigned long long));
    if (status != 0) {
      report.dropped = (status & stop_unsure)       ? rounds_dropped_t::unsure
                       : (status & stop_infeasible) ? rounds_dropped_t::infeasible
                                                    : rounds_dropped_t::unbounded;
      return false;
    }
    int64_t sum[c_count] = {};
    bool any             = false;
    for (int c = 0; c < c_count; ++c) {
      for (int k = 0; k < counter_cells; ++k) {
        sum[c] += (int64_t)cells[(size_t)c * counter_cells + k];
      }
      any = any || sum[c] != 0;
    }
    if (any) {
      CUDA_CHECK(cudaMemsetAsync(counters, 0, cells.size() * sizeof(unsigned long long), stream));
    }
    int64_t found =
      sum[c_rows] + sum[c_bounds] + sum[c_edits] + sum[c_fixed] + sum[c_alias] + sum[c_from_rows];
    from_round += sum[c_from_rows];
    findings += found;
    pending_rows += sum[c_rows];
    pending_fixed += sum[c_fixed];
    row_changes += sum[c_edits] + sum[c_fixed] + sum[c_alias] + sum[c_from_rows];
    alias_round += sum[c_alias];
    fixed_round += sum[c_fixed];
    rows_round += sum[c_rows];
    bounds_round += sum[c_bounds];
    edits_round += sum[c_edits];
    dual_count += sum[c_dual];
    report.step_findings[which] += found;
    report.bound_changes += sum[c_bounds];
    if (found != 0) { fresh = false; }
    return true;
  }

  void start()
  {
    if (cur.ncols > 0) {
      start_cols_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(cur.ncols,
                                                                         options.tol,
                                                                         cur.col_type,
                                                                         cur.col_lower,
                                                                         cur.col_upper,
                                                                         col_status,
                                                                         cand_lower,
                                                                         cand_upper,
                                                                         col_mark,
                                                                         status_cell,
                                                                         counters);
    }
    if (cur.nrows > 0) {
      start_rows_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(cur.nrows,
                                                                         options.tol,
                                                                         cur.row_start,
                                                                         cur.row_lower,
                                                                         cur.row_upper,
                                                                         row_alive,
                                                                         row_size,
                                                                         status_cell,
                                                                         counters);
    }
  }

  void free_sizes()
  {
    if (cur.nrows == 0) { return; }
    row_reset_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(
      cur.nrows, row_free, row_slot, row_flags, row_divisor);
    if (cur.nnz > 0) {
      free_walk_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
        cur.nnz, cur.nrows, cur.row_start, cur.col, col_status, row_alive, row_free, row_slot);
    }
  }

  void fold(const double* lower, const double* upper)
  {
    if (cur.nrows == 0) { return; }
    build_variants_t variants;
    launch_fold(stream,
                cur.nrows,
                cur.nnz,
                cur.row_start,
                cur.col,
                cur.value,
                lower,
                upper,
                options.tol,
                nullptr,
                min_act.out,
                max_act.out,
                nullptr,
                fold_scratch,
                fold_bytes,
                variants);
  }

  // The free sizes and both activities of the state as it is.
  void refresh(bool& fresh)
  {
    if (fresh) { return; }
    step(rounds_step::refresh, [&] {
      free_sizes();
      fold(cur.col_lower, cur.col_upper);
    });
    fresh = true;
  }

  void apply_bounds()
  {
    if (cur.ncols == 0) { return; }
    bounds_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(cur.ncols,
                                                                   options.tol,
                                                                   cur.col_type,
                                                                   cur.col_lower,
                                                                   cur.col_upper,
                                                                   col_status,
                                                                   cand_lower,
                                                                   cand_upper,
                                                                   status_cell,
                                                                   counters);
  }

  void rows()
  {
    if (cur.nrows == 0) { return; }
    rows_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(
      view(), row_alive, row_slot, cand_lower, cand_upper, status_cell, counters);
    apply_bounds();
  }

  void forcing_rows()
  {
    if (cur.nrows == 0 || cur.ncols == 0) { return; }
    forcing_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(
      view(), row_alive, cur.row_lower, cur.row_upper, col_mark, counters);
    forcing_cols_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(
      cur.ncols, cur.col_lower, cur.col_upper, col_status, col_mark, status_cell, counters);
  }

  // Bound propagation for the integer columns, or for the continuous ones.
  void propagate(bool integers)
  {
    if (cur.nnz == 0) { return; }
    // The entries per column, in the block of the up-locks, which dual fixing fills anew.
    int32_t min_entries = integers ? 0 : options.device_continuous_min_entries;
    if (min_entries > 1) {
      CUDA_CHECK(cudaMemsetAsync(up_locks, 0, (size_t)cur.ncols * sizeof(int32_t), stream));
      col_entries_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
        cur.nnz, cur.nrows, cur.row_start, cur.col, row_alive, up_locks);
    }
    propagation_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
      view(),
      cur.nnz,
      integers,
      !integers,
      up_locks,
      min_entries > 1 ? min_entries : 0,
      cand_lower,
      cand_upper);
    apply_bounds();
  }

  void tighten()
  {
    if (cur.nnz == 0) { return; }
    if (input_intact && cur.value == input.value) {
      cur.value = copy_of(input.value, (size_t)input.nnz);
    }
    flags_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
      view(), cur.nnz, row_flags, row_divisor);
    tightening_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(view(),
                                                                       cur.value,
                                                                       cur.row_lower,
                                                                       cur.row_upper,
                                                                       row_flags,
                                                                       row_divisor,
                                                                       status_cell,
                                                                       counters);
  }

  void dual_fixing()
  {
    if (cur.ncols == 0) { return; }
    CUDA_CHECK(cudaMemsetAsync(down_locks, 0, (size_t)cur.ncols * sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(up_locks, 0, (size_t)cur.ncols * sizeof(int32_t), stream));
    if (cur.nnz > 0) {
      locks_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(cur.nnz,
                                                                       cur.nrows,
                                                                       cur.row_start,
                                                                       cur.col,
                                                                       cur.value,
                                                                       cur.row_lower,
                                                                       cur.row_upper,
                                                                       row_alive,
                                                                       col_status,
                                                                       down_locks,
                                                                       up_locks);
    }
    dual_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(cur.ncols,
                                                                 cur.cost,
                                                                 down_locks,
                                                                 up_locks,
                                                                 cur.col_lower,
                                                                 cur.col_upper,
                                                                 col_status,
                                                                 status_cell,
                                                                 counters);
  }

  template <typename in_t>
  int32_t* scan(const in_t* flags, size_t n)
  {
    int32_t* out = blocks.take<int32_t>(n);
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(
      nullptr, bytes, flags, out, plus_i32_t{}, (int32_t)0, (int)n, stream));
    void* temp = blocks.take<char>(bytes);
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(
      temp, bytes, flags, out, plus_i32_t{}, (int32_t)0, (int)n, stream));
    wait();
    blocks.give(temp);
    return out;
  }

  int32_t last_of(const int32_t* block, size_t n)
  {
    int32_t value = 0;
    link.read(&value, block + n - 1, sizeof(value));
    return value;
  }

  // The blocks of the input stay while they are held.
  bool is_input(const void* block) const
  {
    return block == input.row_start || block == input.col || block == input.value ||
           block == input.row_lower || block == input.row_upper || block == input.col_lower ||
           block == input.col_upper || block == input.cost || block == input.col_type;
  }

  bool cur_uses(const void* block) const
  {
    return block == cur.row_start || block == cur.col || block == cur.value ||
           block == cur.row_lower || block == cur.row_upper || block == cur.col_lower ||
           block == cur.col_upper || block == cur.cost || block == cur.col_type;
  }

  void drop(const void* block)
  {
    if (hold_input && input_intact && is_input(block)) { return; }
    blocks.give(block);
  }

  // The phase is kept: the blocks of the input that the model of the moment does not use go
  // back to the device.
  void release_input()
  {
    hold_input = false;
    if (!input_intact) { return; }
    for (const void* block : {(const void*)input.row_start,
                              (const void*)input.col,
                              (const void*)input.value,
                              (const void*)input.row_lower,
                              (const void*)input.row_upper,
                              (const void*)input.col_lower,
                              (const void*)input.col_upper,
                              (const void*)input.cost,
                              (const void*)input.col_type}) {
      if (!cur_uses(block)) { blocks.give(block); }
    }
    input_intact = false;
  }

  void timed_compact()
  {
    clock_type::time_point begin = clock_type::now();
    compact(true, nullptr, nullptr);
    report.seconds_compaction += seconds_since(begin);
  }

  // A model without dead rows and without fixed columns other than those that a row keeps.
  // True when it was compacted for that.
  bool clean()
  {
    if (pending_rows + pending_fixed == 0) { return false; }
    timed_compact();
    return true;
  }

  int64_t take_counter(int which)
  {
    unsigned long long cells[counter_cells];
    unsigned long long* at = counters + (size_t)which * counter_cells;
    link.read(cells, at, sizeof(cells));
    int64_t sum = 0;
    for (unsigned long long cell : cells) {
      sum += (int64_t)cell;
    }
    if (sum != 0) { CUDA_CHECK(cudaMemsetAsync(at, 0, sizeof(cells), stream)); }
    return sum;
  }

  bool status_clear()
  {
    unsigned status = 0;
    link.read(&status, status_cell, sizeof(status));
    if (status == 0) { return true; }
    report.dropped = (status & stop_unsure)       ? rounds_dropped_t::unsure
                     : (status & stop_infeasible) ? rounds_dropped_t::infeasible
                                                  : rounds_dropped_t::unbounded;
    return false;
  }

  void reset_work()
  {
    if (cur.ncols > 0) {
      reset_cols_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(
        cur.ncols, cur.col_lower, cur.col_upper, col_status, cand_lower, cand_upper, col_mark);
    }
    if (cur.nrows > 0) {
      reset_rows_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(
        cur.nrows, cur.row_start, row_alive, row_size);
    }
  }

  template <typename key_t, typename value_t>
  void sort_pairs(cub::DoubleBuffer<key_t>& keys,
                  cub::DoubleBuffer<value_t>& values,
                  int64_t n,
                  int bits)
  {
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, values, n, 0, bits, stream));
    void* temp = blocks.take<char>(bytes);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, keys, values, n, 0, bits, stream));
    wait();
    blocks.give(temp);
  }

  static int bits_for(int64_t n)
  {
    int bits = 1;
    while (((int64_t)1 << bits) < n) {
      ++bits;
    }
    return bits;
  }

  // The doubleton equations of a model without dead rows and fixed columns, when they are at
  // least `least`: the leaving columns are replaced in their rows, the costs, sides and bounds
  // follow, the alias records are written, and the model is built again without the equations
  // and the leaving columns. False: the phase is dropped.
  bool doubleton(double least, bool& fresh)
  {
    if (cur.nrows == 0 || cur.ncols == 0 || cur.nnz == 0) { return true; }
    clock_type::time_point begin = clock_type::now();
    size_t cols = (size_t)cur.ncols, entries = (size_t)cur.nnz;
    filter_view_t v = view();
    CUDA_CHECK(cudaMemsetAsync(col_size, 0, cols * sizeof(int32_t), stream));
    col_entries_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
      cur.nnz, cur.nrows, cur.row_start, cur.col, row_alive, col_size);
    fill_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(cur.ncols, col_leave, no_row);
    dbl_propose_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(v, col_size, col_leave);
    dbl_links_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(
      v, col_size, col_leave, col_parent, next_a, parity_a);
    int32_t* next   = next_a;
    int32_t* next_o = next_b;
    uint8_t* par    = parity_a;
    uint8_t* par_o  = parity_b;
    // A chain of n columns ends after log2(n) steps; the columns of a cycle never do, and
    // the selection leaves them out.
    for (int jump = 0; jump < 34; ++jump) {
      unsigned changed = 0;
      CUDA_CHECK(cudaMemsetAsync(status_cell + 1, 0, sizeof(unsigned), stream));
      dbl_jump_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(
        cur.ncols, next, par, next_o, par_o, status_cell + 1);
      link.read(&changed, status_cell + 1, sizeof(changed));
      std::swap(next, next_o);
      std::swap(par, par_o);
      if (!changed) { break; }
    }
    dbl_select_kernel<<<blocks_for(cur.ncols + 1), block_dim, 0, stream>>>(v,
                                                                           col_size,
                                                                           col_leave,
                                                                           next,
                                                                           par,
                                                                           col_alias,
                                                                           alias_scale,
                                                                           alias_offset,
                                                                           row_alive,
                                                                           cand_lower,
                                                                           cand_upper,
                                                                           status_cell,
                                                                           counters);
    wait();
    int64_t found = take_counter(c_alias);
    if (!status_clear()) { return false; }
    if (found == 0 || (double)found < least) {
      // Nothing is applied: the rows are alive again and the candidates gone.
      if (found > 0) { reset_work(); }
      report.step_seconds[rounds_step::doubleton] += seconds_since(begin);
      return true;
    }

    apply_bounds();
    // The costs: the leaving columns by target, in increasing index within a target.
    if (input_intact && cur.cost == input.cost) { cur.cost = copy_of(input.cost, cols); }
    int32_t* position = scan(col_alias, cols + 1);
    size_t n          = (size_t)found;
    gprs_assert(last_of(position, cols + 1) == (int32_t)n);
    uint32_t* parents   = blocks.take<uint32_t>(n);
    uint32_t* parents_o = blocks.take<uint32_t>(n);
    int32_t* children   = blocks.take<int32_t>(n);
    int32_t* children_o = blocks.take<int32_t>(n);
    dbl_list_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(cur.ncols,
                                                                     col_alias,
                                                                     position,
                                                                     col_parent,
                                                                     col_leave,
                                                                     alias_scale,
                                                                     alias_offset,
                                                                     cur.cost,
                                                                     cur.col_origin,
                                                                     cur.row_origin,
                                                                     parents,
                                                                     children,
                                                                     alias_col + alias_count,
                                                                     alias_rep + alias_count,
                                                                     alias_row + alias_count,
                                                                     rec_scale + alias_count,
                                                                     rec_offset + alias_count,
                                                                     rec_cost + alias_count);
    {
      cub::DoubleBuffer<uint32_t> keys(parents, parents_o);
      cub::DoubleBuffer<int32_t> values(children, children_o);
      sort_pairs(keys, values, (int64_t)n, bits_for(cur.ncols));
      dbl_cost_kernel<<<blocks_for((int64_t)n), block_dim, 0, stream>>>((int64_t)n,
                                                                        options.tol,
                                                                        keys.Current(),
                                                                        values.Current(),
                                                                        alias_scale,
                                                                        cur.cost,
                                                                        status_cell);
    }
    // The sides: the offsets of the leaving columns leave the rows that hold them.
    fold(alias_offset, alias_offset);
    dbl_sides_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(cur.nrows,
                                                                      row_alive,
                                                                      min_act.out.hi,
                                                                      min_act.out.lo,
                                                                      cur.row_lower,
                                                                      cur.row_upper,
                                                                      status_cell);
    // The entries: every one under its row and the column it has now, sorted, and the entries
    // that meet in one column of a row joined.
    int col_bits               = bits_for(cur.ncols);
    unsigned long long* keys_a = blocks.take<unsigned long long>(entries);
    unsigned long long* keys_b = blocks.take<unsigned long long>(entries);
    double* values_a           = blocks.take<double>(entries);
    double* values_b           = blocks.take<double>(entries);
    int32_t* new_col           = blocks.take<int32_t>(entries);
    uint8_t* entry_live        = blocks.take<uint8_t>(entries);
    dbl_keys_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(cur.nnz,
                                                                        cur.nrows,
                                                                        col_bits,
                                                                        cur.row_start,
                                                                        cur.col,
                                                                        cur.value,
                                                                        col_alias,
                                                                        col_parent,
                                                                        alias_scale,
                                                                        keys_a,
                                                                        values_a);
    cub::DoubleBuffer<unsigned long long> keys(keys_a, keys_b);
    cub::DoubleBuffer<double> values(values_a, values_b);
    sort_pairs(keys, values, cur.nnz, col_bits + bits_for(cur.nrows));
    dbl_merge_kernel<<<blocks_for(cur.nnz), block_dim, 0, stream>>>(cur.nnz,
                                                                    options.tol,
                                                                    col_bits,
                                                                    keys.Current(),
                                                                    values.Current(),
                                                                    new_col,
                                                                    entry_live,
                                                                    status_cell);
    wait();
    drop(cur.col);
    drop(cur.value);
    cur.col   = new_col;
    cur.value = values.Current();
    for (const void* block : {(const void*)position,
                              (const void*)parents,
                              (const void*)parents_o,
                              (const void*)children,
                              (const void*)children_o,
                              (const void*)keys_a,
                              (const void*)keys_b,
                              (const void*)values.Alternate()}) {
      blocks.give(block);
    }
    report.step_seconds[rounds_step::doubleton] += seconds_since(begin);
    fresh = false;
    if (!read_cells(rounds_step::doubleton, fresh)) { return false; }
    findings += found;
    alias_round += found;
    row_changes += found;
    report.step_findings[rounds_step::doubleton] += found;
    batches.push_back(pre_batch_t{record_kind_t::alias, found});
    alias_count += found;
    // The model without the equations and the leaving columns; a column that the bounds of a
    // leaving one fixed stays until the next compaction.
    clock_type::time_point rebuild = clock_type::now();
    compact(false, col_alias, entry_live);
    blocks.give(entry_live);
    report.seconds_compaction += seconds_since(rebuild);
    return true;
  }

  // The sort of the keys of the parallel rows; its temporary block stays for the next call.
  void par_sort(cub::DoubleBuffer<unsigned long long>& keys,
                cub::DoubleBuffer<uint32_t>& order,
                int64_t n)
  {
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, order, n, 0, 64, stream));
    if (bytes > par_sort_bytes) {
      blocks.give(par_sort_temp);
      par_sort_temp  = blocks.take<char>(bytes);
      par_sort_bytes = bytes;
    }
    CUDA_CHECK(
      cub::DeviceRadixSort::SortPairs(par_sort_temp, bytes, keys, order, n, 0, 64, stream));
  }

  // The parallel rows of a model without dead rows, when the rows that leave are at least
  // `least`: every row whose entries are all in live columns gets the key of the engine (the
  // hash of its coefficients over the first one, and its length), the rows are sorted by key,
  // every row of a bucket is compared with the first row of the bucket entry by entry, and one
  // thread per bucket merges the rows that are multiples of it, pair by pair in index order,
  // with the decisions of the engine (src/parallel_tests.hpp). The removed rows are dead until
  // the next compaction, the kept rows have their sides, and the records are those of the
  // engine in the order of the buckets. Called in the first round, and later when enough has
  // changed since its last call (row_changes). False: the phase is dropped.
  bool parallel_rows(double least, bool& fresh)
  {
    if (cur.nrows < 2 || cur.nnz == 0) { return true; }
    if (par_called && (double)(row_changes - par_changes_at + par_left) < least) { return true; }
    par_called     = true;
    par_changes_at = row_changes;
    par_left       = 0;
    ++report.parallel_calls;
    clock_type::time_point begin = clock_type::now();
    size_t rows                  = (size_t)cur.nrows;
    CUDA_CHECK(cudaMemsetAsync(par_key_a, 0, rows * sizeof(unsigned long long), stream));
    CUDA_CHECK(cudaMemsetAsync(par_partner, 0, rows * sizeof(int32_t), stream));
    par_hash_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
      view(), cur.nnz, par_partner, par_key_a);
    par_keys_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(
      cur.nrows, cur.row_start, row_alive, par_key_a, par_order_a, par_partner);
    cub::DoubleBuffer<unsigned long long> keys(par_key_a, par_key_b);
    cub::DoubleBuffer<uint32_t> order(par_order_a, par_order_b);
    par_sort(keys, order, cur.nrows);
    par_groups_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(
      cur.nrows, keys.Current(), order.Current(), par_partner, par_unlike, counters);
    wait();
    int64_t candidates = take_counter(c_par_candidates);
    report.parallel_candidates += candidates;
    if (candidates == 0) {
      report.step_seconds[rounds_step::parallel_rows] += seconds_since(begin);
      return true;
    }
    par_compare_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
      cur.nnz, cur.nrows, options.tol, cur.row_start, cur.col, cur.value, par_partner, par_unlike);
    parallel::pair_limits_t limits;
    limits.keep_larger      = options.parallel_keep_larger;
    limits.unequal_sides    = options.parallel_unequal_sides;
    limits.drift            = options.parallel_drift_share * options.tol.feasibility;
    limits.skew             = options.parallel_skew_units * rounding_unit;
    limits.carried.owed     = options.parallel_tolerance_share * options.tol.feasibility;
    limits.carried.side_off = options.parallel_side_share * options.tol.feasibility;
    parallel::bucket_rows_t model_rows;
    model_rows.row_start = cur.row_start;
    model_rows.value     = cur.value;
    model_rows.row_lower = cur.row_lower;
    model_rows.row_upper = cur.row_upper;
    model_rows.row_alive = row_alive;
    parallel::bucket_records_t records;
    par_merge_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(cur.nrows,
                                                                      options.tol,
                                                                      limits,
                                                                      false,
                                                                      keys.Current(),
                                                                      order.Current(),
                                                                      par_unlike,
                                                                      model_rows,
                                                                      records,
                                                                      status_cell,
                                                                      counters);
    wait();
    int64_t found = take_counter(c_parallel);
    report.parallel_unlike += take_counter(c_par_unlike);
    if (!status_clear()) { return false; }
    if (found == 0 || (double)found < least) {
      par_left = found;
      report.step_seconds[rounds_step::parallel_rows] += seconds_since(begin);
      return true;
    }

    // The merges are made: the records by position first, then in their order.
    records.made    = blocks.take<uint8_t>(rows + 1);
    records.removed = blocks.take<int32_t>(rows);
    records.kept    = blocks.take<int32_t>(rows);
    records.ratio   = blocks.take<double>(rows);
    CUDA_CHECK(cudaMemsetAsync(records.made, 0, rows + 1, stream));
    par_merge_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(cur.nrows,
                                                                      options.tol,
                                                                      limits,
                                                                      true,
                                                                      keys.Current(),
                                                                      order.Current(),
                                                                      par_unlike,
                                                                      model_rows,
                                                                      records,
                                                                      status_cell,
                                                                      counters);
    int32_t* position = scan(records.made, rows + 1);
    gprs_assert(last_of(position, rows + 1) == (int32_t)found);
    // A row leaves once: the rows of this model bound the records of this call and of every
    // later one.
    if (par_removed == nullptr) {
      par_removed = blocks.take<int32_t>(rows);
      par_kept    = blocks.take<int32_t>(rows);
      par_ratio   = blocks.take<double>(rows);
    }
    par_records_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(
      cur.nrows,
      records.made,
      position,
      records.removed,
      records.kept,
      records.ratio,
      cur.row_origin,
      par_removed + parallel_count,
      par_kept + parallel_count,
      par_ratio + parallel_count);
    wait();
    for (const void* block : {(const void*)records.made,
                              (const void*)records.removed,
                              (const void*)records.kept,
                              (const void*)records.ratio,
                              (const void*)position}) {
      blocks.give(block);
    }
    batches.push_back(pre_batch_t{record_kind_t::parallel_row, found});
    parallel_count += found;
    findings += found;
    rows_round += found;
    pending_rows += found;
    // A kept row with other sides can take a row that it left before.
    row_changes += found;
    report.step_findings[rounds_step::parallel_rows] += found;
    report.step_seconds[rounds_step::parallel_rows] += seconds_since(begin);
    fresh = false;
    return true;
  }

  // n more elements at the end of a record array, which fetch_tail() writes. With helper
  // threads the large arrays grow side by side; the ticket says when the array is ready.
  template <typename T>
  int grow_host(std::vector<T>& host, size_t n)
  {
    if (n == 0) { return -1; }
    auto grow = [this, &host, n] {
      size_t old = host.size();
      // Room for twice the size, so that neither the next sub-step nor the records of the
      // engine move the array.
      if (host.capacity() < old + n) {
        // The larger array asks for huge pages before the elements move into it.
        std::vector<T> grown;
        grown.reserve(std::max(old + n + (old + n) / 8, 2 * old));
        if (huge_pages) { ask_huge_pages(grown.data(), grown.capacity() * sizeof(T)); }
        grown.insert(grown.end(), host.begin(), host.end());
        host.swap(grown);
      }
      host.resize(old + n);
    };
    if (link.helps() && n * sizeof(T) >= transfer_large_bytes) { return link.hand_over(grow); }
    grow();
    return -1;
  }

  template <typename T>
  void fetch_tail(int ticket, std::vector<T>& host, const T* block, size_t n)
  {
    if (n == 0) { return; }
    link.wait_for(ticket);
    link.fetch(host.data() + (host.size() - n), block, n * sizeof(T));
    report.bytes_downloaded += (int64_t)(n * sizeof(T));
  }

  // The singleton columns of a model without dead rows, when the entries that leave with
  // them are at least `least`: one decision per row (a free singleton column with its equation, or
  // the zero-cost singleton columns of a row with two finite sides), the records with their saved
  // rows, the costs that the pivots move, and the model without those rows and columns.
  // False: the phase is dropped.
  bool singletons(double least, bool& fresh)
  {
    if (cur.nrows == 0 || cur.ncols == 0 || cur.nnz == 0) { return true; }
    refresh(fresh);
    clock_type::time_point begin = clock_type::now();
    size_t rows = (size_t)cur.nrows, cols = (size_t)cur.ncols;
    filter_view_t v = view();
    CUDA_CHECK(cudaMemsetAsync(col_size, 0, cols * sizeof(int32_t), stream));
    col_entries_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
      cur.nnz, cur.nrows, cur.row_start, cur.col, row_alive, col_size);
    // row_mark: the rows with a singleton column; a compaction writes it anew before it reads.
    CUDA_CHECK(cudaMemsetAsync(row_mark, 0, rows, stream));
    sgl_rows_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
      cur.nnz, cur.nrows, cur.row_start, cur.col, col_size, row_mark);
    uint8_t* row_dec   = blocks.take<uint8_t>(rows);
    uint8_t* row_flag  = blocks.take<uint8_t>(rows + 1);
    int32_t* row_pivot = blocks.take<int32_t>(rows);
    int32_t* n_cols    = blocks.take<int32_t>(rows + 1);
    int32_t* n_saved   = blocks.take<int32_t>(rows + 1);
    int32_t* n_moves   = blocks.take<int32_t>(rows + 1);
    int32_t* n_gone    = blocks.take<int32_t>(rows + 1);
    sgl_find_kernel<<<blocks_for(cur.nrows + 1), block_dim, 0, stream>>>(
      v,
      col_size,
      row_mark,
      growth,
      options.pivot_growth_limit,
      sub_rule_active(options, sub_rule::free_singleton),
      sub_rule_active(options, sub_rule::free_singleton_dual),
      sub_rule_active(options, sub_rule::zero_cost_singleton),
      row_dec,
      row_flag,
      row_pivot,
      n_cols,
      n_saved,
      n_moves,
      n_gone,
      counters);
    int32_t* gone_pos = scan(n_gone, rows + 1);
    int32_t* rec_pos  = scan(row_flag, rows + 1);
    report.singleton_rows += take_counter(c_sgl_rows);
    report.singleton_rows_fixed += take_counter(c_sgl_fixed);
    int32_t* cols_pos  = scan(n_cols, rows + 1);
    int32_t* saved_pos = scan(n_saved, rows + 1);
    int32_t* moves_pos = scan(n_moves, rows + 1);
    size_t n_rec       = (size_t)last_of(rec_pos, rows + 1);
    size_t n_col       = (size_t)last_of(cols_pos, rows + 1);
    size_t n_entries   = (size_t)last_of(saved_pos, rows + 1);
    size_t n_move      = (size_t)last_of(moves_pos, rows + 1);
    int64_t gone       = last_of(gone_pos, rows + 1);
    auto give_work     = [&] {
      for (const void* block : {(const void*)row_dec,
                                (const void*)row_flag,
                                (const void*)row_pivot,
                                (const void*)n_cols,
                                (const void*)n_saved,
                                (const void*)n_moves,
                                (const void*)n_gone,
                                (const void*)gone_pos,
                                (const void*)rec_pos,
                                (const void*)cols_pos,
                                (const void*)saved_pos,
                                (const void*)moves_pos}) {
        blocks.give(block);
      }
    };
    // The saved entries of the whole phase stay below what the engine allows its records of
    // rows that stay (options_t::saved_row_factor).
    bool fits = (double)(held.saved_entries.col.size() + n_entries) <=
                options.saved_row_factor * (double)model.nnz();
    if (n_rec == 0 || (double)gone < least || !fits) {
      give_work();
      report.step_seconds[rounds_step::singletons] += seconds_since(begin);
      return true;
    }

    if (input_intact && cur.cost == input.cost) { cur.cost = copy_of(input.cost, cols); }
    CUDA_CHECK(cudaMemsetAsync(col_gone, 0, cols + 1, stream));
    col_from_rows_record_t* records = blocks.take<col_from_rows_record_t>(n_rec);
    record_col_t* rec_cols          = blocks.take<record_col_t>(n_col);
    double* rec_coef                = blocks.take<double>(n_col);
    saved_row_t* saved_rows         = blocks.take<saved_row_t>(n_rec);
    int32_t* saved_col              = blocks.take<int32_t>(n_entries);
    double* saved_value             = blocks.take<double>(n_entries);
    double* rec_factor              = blocks.take<double>(n_rec);
    double* rec_side                = blocks.take<double>(n_rec);
    uint32_t* move_col              = blocks.take<uint32_t>(n_move);
    uint32_t* move_col_o            = blocks.take<uint32_t>(n_move);
    double* move_value              = blocks.take<double>(n_move);
    double* move_value_o            = blocks.take<double>(n_move);
    sgl_pivot_entries_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(v,
                                                                                 cur.nnz,
                                                                                 growth,
                                                                                 row_dec,
                                                                                 row_pivot,
                                                                                 saved_pos,
                                                                                 moves_pos,
                                                                                 cur.col_origin,
                                                                                 saved_col,
                                                                                 saved_value,
                                                                                 move_col,
                                                                                 move_value);
    sgl_write_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(v,
                                                                      col_size,
                                                                      row_dec,
                                                                      row_pivot,
                                                                      rec_pos,
                                                                      cols_pos,
                                                                      saved_pos,
                                                                      cur.col_origin,
                                                                      cur.row_origin,
                                                                      records,
                                                                      rec_cols,
                                                                      rec_coef,
                                                                      saved_rows,
                                                                      saved_col,
                                                                      saved_value,
                                                                      rec_factor,
                                                                      rec_side,
                                                                      col_gone,
                                                                      row_alive,
                                                                      cur.row_lower,
                                                                      cur.row_upper,
                                                                      counters);
    if (n_move > 0) {
      cub::DoubleBuffer<uint32_t> keys(move_col, move_col_o);
      cub::DoubleBuffer<double> values(move_value, move_value_o);
      sort_pairs(keys, values, (int64_t)n_move, bits_for(cur.ncols));
      sgl_cost_kernel<<<blocks_for((int64_t)n_move), block_dim, 0, stream>>>(
        (int64_t)n_move, options.tol, keys.Current(), values.Current(), cur.cost, status_cell);
    }
    wait();
    report.step_seconds[rounds_step::singletons] += seconds_since(begin);
    if (!read_cells(rounds_step::singletons, fresh)) { return false; }

    // The records to the host, their ranges behind those of the sub-steps before.
    clock_type::time_point download = clock_type::now();
    int32_t base_cols               = (int32_t)held.record_cols.size();
    int32_t base_rows               = (int32_t)held.saved_rows.size();
    int64_t base_coef               = (int64_t)held.record_coefficients.size();
    int64_t base_entries            = (int64_t)held.saved_entries.col.size();
    size_t first                    = held.from_rows.size();
    int grown[8]                    = {grow_host(held.from_rows, n_rec),
                                       grow_host(held.record_cols, n_col),
                                       grow_host(held.record_coefficients, n_col),
                                       grow_host(held.saved_rows, n_rec),
                                       grow_host(held.saved_entries.col, n_entries),
                                       grow_host(held.saved_entries.value, n_entries),
                                       grow_host(held.from_rows_factor, n_rec),
                                       grow_host(held.from_rows_side, n_rec)};
    fetch_tail(grown[0], held.from_rows, records, n_rec);
    fetch_tail(grown[1], held.record_cols, rec_cols, n_col);
    fetch_tail(grown[2], held.record_coefficients, rec_coef, n_col);
    fetch_tail(grown[3], held.saved_rows, saved_rows, n_rec);
    fetch_tail(grown[4], held.saved_entries.col, saved_col, n_entries);
    fetch_tail(grown[5], held.saved_entries.value, saved_value, n_entries);
    fetch_tail(grown[6], held.from_rows_factor, rec_factor, n_rec);
    fetch_tail(grown[7], held.from_rows_side, rec_side, n_rec);
    link.wait_results();
    for (size_t k = first; k < held.from_rows.size(); ++k) {
      col_from_rows_record_t& r = held.from_rows[k];
      r.cols_begin += base_cols;
      r.cols_end += base_cols;
      r.rows_begin += base_rows;
      r.rows_end += base_rows;
      r.coefficients += base_coef;
      saved_row_t& row = held.saved_rows[k];
      row.begin += base_entries;
      row.end += base_entries;
    }
    report.seconds_download += seconds_since(download);
    batches.push_back(pre_batch_t{record_kind_t::col_from_rows, (int64_t)n_rec});
    for (const void* block : {(const void*)records,
                              (const void*)rec_cols,
                              (const void*)rec_coef,
                              (const void*)saved_rows,
                              (const void*)saved_col,
                              (const void*)saved_value,
                              (const void*)rec_factor,
                              (const void*)rec_side,
                              (const void*)move_col,
                              (const void*)move_col_o,
                              (const void*)move_value,
                              (const void*)move_value_o}) {
      blocks.give(block);
    }
    give_work();
    // The model without the pivot rows and the columns that left.
    clock_type::time_point rebuild = clock_type::now();
    compact(true, col_gone, nullptr);
    report.seconds_compaction += seconds_since(rebuild);
    fresh = false;
    return true;
  }

  // Rows that are deleted, fixed columns and their entries leave the arrays; the terms of the
  // fixed columns go into the sides. True when fixed columns stay in the model.
  // Without `absorb` the fixed columns stay with their terms. gone: columns that leave without
  // a record of this call; entry_live: the entries that exist, by slot.
  bool compact(bool absorb, const uint8_t* gone, const uint8_t* entry_live)
  {
    size_t rows = (size_t)cur.nrows, cols = (size_t)cur.ncols, entries = (size_t)cur.nnz;
    double* values      = blocks.take<double>(cols);
    uint8_t* row_keep   = blocks.take<uint8_t>(rows + 1);
    uint8_t* col_keep   = blocks.take<uint8_t>(cols + 1);
    uint8_t* leaves     = blocks.take<uint8_t>(cols + 1);
    uint8_t* entry_keep = blocks.take<uint8_t>(entries + 1);
    bool kept_columns   = false;
    if (absorb && (pending_fixed > 0 || holds_fixed) && cur.nrows > 0) {
      // col_mark is 0 everywhere: no column is kept yet.
      free_sizes();
      fixed_values_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(
        cur.ncols, cur.col_lower, col_status, col_mark, values);
      fold(values, values);
      absorb_test_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(cur.nrows,
                                                                          options.tol,
                                                                          row_alive,
                                                                          row_size,
                                                                          row_free,
                                                                          cur.row_lower,
                                                                          cur.row_upper,
                                                                          min_act.out.inf_count,
                                                                          min_act.out.max_term,
                                                                          row_mark,
                                                                          counters);
      wait();
      int64_t kept_rows = take_counter(c_kept_rows);
      if (kept_rows > 0) {
        kept_columns = true;
        if (cur.nnz > 0) {
          keep_walk_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
            cur.nnz, cur.nrows, cur.row_start, cur.col, col_status, row_mark, col_mark);
        }
        fixed_values_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(
          cur.ncols, cur.col_lower, col_status, col_mark, values);
        fold(values, values);
      }
      absorb_sides_kernel<<<blocks_for(cur.nrows), block_dim, 0, stream>>>(cur.nrows,
                                                                           row_alive,
                                                                           row_size,
                                                                           row_free,
                                                                           min_act.out.hi,
                                                                           min_act.out.lo,
                                                                           cur.row_lower,
                                                                           cur.row_upper);
    }
    row_keep_kernel<<<blocks_for(cur.nrows + 1), block_dim, 0, stream>>>(
      cur.nrows, row_alive, row_keep);
    col_keep_kernel<<<blocks_for(cur.ncols + 1), block_dim, 0, stream>>>(
      cur.ncols, absorb, col_status, col_mark, gone, col_keep, leaves);
    if (cur.nnz > 0) {
      entry_keep_kernel<<<walk_blocks_for(cur.nnz), block_dim, 0, stream>>>(
        cur.nnz, cur.nrows, cur.row_start, cur.col, row_alive, col_keep, entry_live, entry_keep);
    } else {
      CUDA_CHECK(cudaMemsetAsync(entry_keep, 0, 1, stream));
    }
    int32_t* row_new   = scan(row_keep, rows + 1);
    int32_t* col_new   = scan(col_keep, cols + 1);
    int32_t* leave_new = scan(leaves, cols + 1);
    int32_t* position  = scan(entry_keep, entries + 1);
    device_model_t next;
    next.nrows      = last_of(row_new, rows + 1);
    next.ncols      = last_of(col_new, cols + 1);
    next.nnz        = last_of(position, entries + 1);
    int32_t left    = last_of(leave_new, cols + 1);
    size_t new_rows = (size_t)next.nrows, new_cols = (size_t)next.ncols;
    next.row_start  = blocks.take<int64_t>(new_rows + 1);
    next.col        = blocks.take<int32_t>((size_t)next.nnz);
    next.value      = blocks.take<double>((size_t)next.nnz);
    next.row_lower  = blocks.take<double>(new_rows);
    next.row_upper  = blocks.take<double>(new_rows);
    next.col_lower  = blocks.take<double>(new_cols);
    next.col_upper  = blocks.take<double>(new_cols);
    next.cost       = blocks.take<double>(new_cols);
    next.col_type   = blocks.take<uint8_t>(new_cols);
    next.row_origin = blocks.take<int32_t>(new_rows);
    next.col_origin = blocks.take<int32_t>(new_cols);
    if (cur.nnz > 0) {
      gather_entries_kernel<<<blocks_for(cur.nnz), block_dim, 0, stream>>>(
        cur.nnz, entry_keep, position, cur.col, cur.value, col_new, next.col, next.value);
    }
    gather_rows_kernel<<<blocks_for(cur.nrows + 1), block_dim, 0, stream>>>(cur.nrows,
                                                                            next.nnz,
                                                                            row_keep,
                                                                            row_new,
                                                                            cur.row_start,
                                                                            position,
                                                                            cur.row_lower,
                                                                            cur.row_upper,
                                                                            cur.row_origin,
                                                                            next.row_start,
                                                                            next.row_lower,
                                                                            next.row_upper,
                                                                            next.row_origin);
    if (cur.ncols > 0) {
      gather_cols_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(cur.ncols,
                                                                          col_keep,
                                                                          leaves,
                                                                          col_new,
                                                                          leave_new,
                                                                          cur.col_lower,
                                                                          cur.col_upper,
                                                                          cur.cost,
                                                                          cur.col_type,
                                                                          cur.col_origin,
                                                                          next.col_lower,
                                                                          next.col_upper,
                                                                          next.cost,
                                                                          next.col_type,
                                                                          next.col_origin,
                                                                          fixed_col + fixed_count,
                                                                          fixed_value + fixed_count,
                                                                          fixed_cost + fixed_count);
    }
    if (growth != nullptr) {
      double* new_growth = blocks.take<double>(new_cols);
      if (cur.ncols > 0) {
        gather_growth_kernel<<<blocks_for(cur.ncols), block_dim, 0, stream>>>(
          cur.ncols, col_keep, col_new, growth, new_growth);
      }
      wait();
      blocks.give(growth);
      growth = new_growth;
    }
    wait();
    if (left > 0) { batches.push_back(pre_batch_t{record_kind_t::fixed_col, left}); }
    fixed_count += left;
    // The blocks of the model before; those of the input stay while they are held.
    for (const void* block : {(const void*)cur.row_start,
                              (const void*)cur.col,
                              (const void*)cur.value,
                              (const void*)cur.row_lower,
                              (const void*)cur.row_upper,
                              (const void*)cur.col_lower,
                              (const void*)cur.col_upper,
                              (const void*)cur.cost,
                              (const void*)cur.col_type,
                              (const void*)cur.row_origin,
                              (const void*)cur.col_origin}) {
      drop(block);
    }
    for (const void* block : {(const void*)values,
                              (const void*)row_keep,
                              (const void*)col_keep,
                              (const void*)leaves,
                              (const void*)entry_keep,
                              (const void*)row_new,
                              (const void*)col_new,
                              (const void*)leave_new,
                              (const void*)position}) {
      blocks.give(block);
    }
    cur = next;
    reset_work();
    pending_rows = 0;
    if (absorb) {
      pending_fixed = 0;
      holds_fixed   = kept_columns;
    }
    return kept_columns;
  }
};

}  // namespace

result_t presolve_rounds(context_t& context,
                         state_source_t& source,
                         const model_t& model,
                         const options_t& options)
{
  clock_type::time_point begin = clock_type::now();
  bool wanted = options.device_rounds && options.device_round_limit > 0 && !options.phase_hashes &&
                options.state.state_build != state_build_t::host &&
                options.state.memory_path != memory_path_t::managed &&
                model.nnz() < (int64_t)INT32_MAX - 1;
  if (!wanted) {
    result_t result              = presolve(model, options, &source);
    result.seconds_engine        = result.seconds;
    result.device_rounds.dropped = rounds_dropped_t::off;
    return result;
  }
  gprs_assert(well_formed(model));
  // The call starts here: the transfer layer of the context serves the phase and the state
  // build, and the engine ends it (state_source_t::settle).
  context.transfer().begin(options.state);
  device_rounds_report_t report;
  report.ran = true;
  model_t reduced;
  pre_reduction_t pre;
  bool kept = false;
  {
    phase_t phase(context, model, options, report, reduced, pre);
    try {
      kept = phase.run();
      if (kept) { phase.download(); }
      device_inputs_t inputs;
      std::vector<void*> blocks;
      if (phase.hand_over(kept, inputs, blocks)) { source.preload(inputs, std::move(blocks)); }
      phase.free_all();
    } catch (const failure_t& failure) {
      kept           = false;
      report.dropped = failure.reason;
      cudaGetLastError();
      source.drop_preload();
    }
  }
  report.seconds = seconds_since(begin);
  if (!kept) {
    result_t result = presolve(model, options, &source);
    source.drop_preload();
    // The phase and the engine: as result_t::seconds of presolve(), without the release of
    // the engine's state, which has ended when the call returns.
    result.seconds_engine = result.seconds;
    result.seconds        = report.seconds + result.seconds_engine;
    result.device_rounds  = report;
    return result;
  }
  reduced.objective_offset = fixed_offset(model, pre);
  if (options.offset_low == offset_low_t::dropped) { pre.offset_low = 0.; }
  report.seconds  = seconds_since(begin);
  result_t result = presolve(reduced, options, &source);
  source.drop_preload();
  clock_type::time_point compose_begin = clock_type::now();
  compose_result(model, std::move(pre), result);
  report.seconds_compose = seconds_since(compose_begin);
  report.seconds += report.seconds_compose;
  result.seconds_engine = result.seconds;
  result.seconds        = report.seconds + result.seconds_engine;
  result.device_rounds  = report;
  return result;
}

}  // namespace device
}  // namespace gprs
