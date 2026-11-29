/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The fold of both activities of a row in the lane order of the host (numerics.hpp; fold_light_row
// and fold_heavy_row of src/state_build.cpp), for the device: the term of one side as a function
// of values, the kernels of the rows up to max_light_row entries and of the longer ones, and the
// kernels that list the rows by length class.
//
// The lane order: entry k of a row of n entries, in storage order, goes to lane
// k mod activity_lanes(n); a lane adds its terms in ascending k with dd_add_product; the lanes are
// merged by  for (off = lanes / 2; off > 0; off /= 2) lane[l] = dd_add(lane[l], lane[l + off]),
// l < off. Which thread sums a lane is free; nothing else is. No kernel here has a floating-point
// atomic or a library reduction.
//
// Until one function of numerics.hpp is the fold of both executors, two things exist twice: the
// term (host add_term of src/state_build.cpp, device fold_term here) and the composition (which
// entry goes to which lane, the tree). The comparison of every array with state_t(model, tol) is
// the tie (test/fold_test.cpp).
//
// The host writes the first term of a lane as hi = 0 + p, lo = 0 + error and leaves out merges
// with lanes that hold no term. Here every lane starts at (+0, +0), takes every term with
// dd_add_product, and every lane is merged. The bits are the same: dd_add_product on (+0, +0)
// gives the host's pair for a product of +0, -0 or a finite value, and dd_add(x, (+0, +0)) is x
// when no part of x is -0, which no part of a lane ever is.

#pragma once

#include "kernels.hpp"

#include <gprs/numerics.hpp>

#include <cmath>
#include <cstdint>

namespace gprs {
namespace device {
namespace fold {

// The length classes of the rows: class c < light_classes holds the rows of activity_lanes == 1 <<
// c (0 to 2, 3 to 4, 5 to 8, 9 to 16, 17 to 32 and 33 to 64 entries), class light_classes the rows
// above max_light_row entries.
constexpr int32_t light_classes = 6;
constexpr int32_t row_classes   = light_classes + 1;

GPRS_HD inline int32_t row_class(int64_t length)
{
  if (length > max_light_row) { return light_classes; }
  int32_t lanes = activity_lanes((int32_t)length);
  int32_t c     = 0;
  while ((1 << c) < lanes) {
    ++c;
  }
  return c;
}

// What a lane, or a group of merged lanes, holds of both sides of a row: side 0 is the minimum
// activity, side 1 the maximum. inf_slot is the sum of the row-store slots of the infinite terms
// in 64 bits. singletons counts the entries whose column has one entry (singletons_t::in_fold).
struct acc_t {
  double hi[2];
  double lo[2];
  double max_term[2];
  int64_t inf_slot[2];
  int32_t inf_count[2];
  int32_t singletons;
  int32_t unused;
};

GPRS_HD inline acc_t zero()
{
  acc_t acc;
  for (int s = 0; s < 2; ++s) {
    acc.hi[s]        = 0.;
    acc.lo[s]        = 0.;
    acc.max_term[s]  = 0.;
    acc.inf_slot[s]  = 0;
    acc.inf_count[s] = 0;
  }
  acc.singletons = 0;
  acc.unused     = 0;
  return acc;
}

// One term of side s into its lane. An infinite term is counted, adds its slot, and enters the
// lane as a * 0, which changes no bit of it.
GPRS_HD inline void fold_term(
  acc_t& acc, int s, double a, double bound, int64_t slot, const tolerances_t& tol)
{
  bool infinite = is_infinite_term(a, bound, tol);
  acc.inf_count[s] += infinite;
  acc.inf_slot[s] += infinite ? slot : 0;
  double finite_bound = infinite ? 0. : bound;
  dd_t lane{acc.hi[s], acc.lo[s]};
  dd_add_product(lane, a, finite_bound);
  acc.hi[s]        = lane.hi;
  acc.lo[s]        = lane.lo;
  double magnitude = std::fabs(a * finite_bound);
  acc.max_term[s]  = magnitude > acc.max_term[s] ? magnitude : acc.max_term[s];
}

// Both terms of the entry at `slot`, with coefficient a in a column with the given bounds.
GPRS_HD inline void fold_entry(
  acc_t& acc, double a, double lower, double upper, int64_t slot, const tolerances_t& tol)
{
  fold_term(acc, 0, a, min_activity_bound(a, lower, upper), slot, tol);
  fold_term(acc, 1, a, max_activity_bound(a, lower, upper), slot, tol);
}

// One step of the tree: a takes b. The maximum is of values that are finite and never -0, the
// rest are integer sums, so only hi and lo depend on which lanes meet.
GPRS_HD inline void merge(acc_t& a, const acc_t& b)
{
  for (int s = 0; s < 2; ++s) {
    dd_t sum      = dd_add(dd_t{a.hi[s], a.lo[s]}, dd_t{b.hi[s], b.lo[s]});
    a.hi[s]       = sum.hi;
    a.lo[s]       = sum.lo;
    a.max_term[s] = b.max_term[s] > a.max_term[s] ? b.max_term[s] : a.max_term[s];
    a.inf_slot[s] += b.inf_slot[s];
    a.inf_count[s] += b.inf_count[s];
  }
  a.singletons += b.singletons;
}

#if defined(__CUDACC__)

// The inputs of the fold. csc_size_d is null unless the fold counts the singleton columns.
struct in_t {
  const int64_t* row_start;
  const int32_t* col;
  const double* value;
  const double* col_lower;
  const double* col_upper;
  const int32_t* csc_size_d;
  tolerances_t tol;
};

// The outputs: side 0 and side 1; row_singletons is null unless the fold counts them.
struct out_t {
  activity_out_t side[2];
  int32_t* row_singletons;
};

__device__ __forceinline__ void add_slot(const in_t& in, acc_t& acc, int64_t slot)
{
  int32_t j = in.col[slot];
  fold_entry(acc, in.value[slot], in.col_lower[j], in.col_upper[j], slot, in.tol);
  if (in.csc_size_d != nullptr) { acc.singletons += in.csc_size_d[j] == 1; }
}

// The row is written once, by the thread that holds its merged lanes. length is its number of
// entries; the finite terms of a side are the entries that are not counted as infinite.
__device__ __forceinline__ void store_row(const out_t& out,
                                          int64_t row,
                                          int64_t length,
                                          const acc_t& acc)
{
  for (int s = 0; s < 2; ++s) {
    out.side[s].hi[row]        = acc.hi[s];
    out.side[s].lo[row]        = acc.lo[s];
    out.side[s].inf_count[row] = acc.inf_count[s];
    out.side[s].inf_slot[row]  = acc.inf_slot[s];
    out.side[s].max_term[row]  = acc.max_term[s];
    out.side[s].updates[row]   = (uint32_t)(length - acc.inf_count[s]);
  }
  if (out.row_singletons != nullptr) { out.row_singletons[row] = acc.singletons; }
}

// ---- The rows by length class ----
//
// list holds the rows of class 0, then those of class 1 and so on, each class in ascending row
// order: the stable sort of the rows by class, done as a counting sort in three levels. A tile is
// tile_rows consecutive rows (one block of the two tile kernels), a group is tiles_per_group
// consecutive tiles. Every count is an integer sum that one thread forms from values no other
// thread writes at that time: no atomic.

constexpr int32_t tile_rows       = 1024;
constexpr int32_t tile_warps      = tile_rows / 32;
constexpr int32_t tiles_per_group = 1024;

// The class of the row of the calling thread (-1 behind the last row), the rows of its class
// before it in its warp, and in warp_count the rows per warp and class of the tile.
__device__ __forceinline__ void tile_classes(const int64_t* row_start,
                                             int64_t nrows,
                                             int32_t warp_count[tile_warps][row_classes],
                                             int64_t& row,
                                             int32_t& row_class_out,
                                             int32_t& rank)
{
  row          = (int64_t)blockIdx.x * tile_rows + threadIdx.x;
  int32_t c    = row < nrows ? row_class(row_start[row + 1] - row_start[row]) : -1;
  int32_t warp = threadIdx.x >> 5;
  int32_t lane = threadIdx.x & 31;
  rank         = 0;
  for (int32_t k = 0; k < row_classes; ++k) {
    uint32_t members = __ballot_sync(0xffffffffu, c == k);
    if (lane == 0) { warp_count[warp][k] = __popc(members); }
    if (c == k) { rank = __popc(members & ((1u << lane) - 1u)); }
  }
  row_class_out = c;
}

// warp_count[w][c] becomes the rows of class c in the warps before w; returns the rows of class c
// in the tile. Called by one thread per class between two barriers.
__device__ __forceinline__ int32_t tile_prefix(int32_t warp_count[tile_warps][row_classes],
                                               int32_t c)
{
  int32_t sum = 0;
  for (int32_t w = 0; w < tile_warps; ++w) {
    int32_t count    = warp_count[w][c];
    warp_count[w][c] = sum;
    sum += count;
  }
  return sum;
}

// tile_count[tile * row_classes + c]: the rows of class c in the tile. One block of tile_rows
// threads per tile.
__global__ void tile_count_kernel(const int64_t* row_start, int64_t nrows, int32_t* tile_count)
{
  __shared__ int32_t warp_count[tile_warps][row_classes];
  int64_t row;
  int32_t c, rank;
  tile_classes(row_start, nrows, warp_count, row, c, rank);
  __syncthreads();
  if (threadIdx.x < row_classes) {
    tile_count[(int64_t)blockIdx.x * row_classes + threadIdx.x] =
      tile_prefix(warp_count, threadIdx.x);
  }
}

// tile_count becomes, per class, the rows in the tiles of the same group before the tile;
// group_count gets the rows of the group. One block per group, one thread per class.
__global__ void tile_prefix_kernel(int64_t ntiles, int32_t* tile_count, int32_t* group_count)
{
  int32_t c     = threadIdx.x;
  int64_t first = (int64_t)blockIdx.x * tiles_per_group;
  int64_t last  = first + tiles_per_group < ntiles ? first + tiles_per_group : ntiles;
  int32_t sum   = 0;
  for (int64_t tile = first; tile < last; ++tile) {
    int32_t count                      = tile_count[tile * row_classes + c];
    tile_count[tile * row_classes + c] = sum;
    sum += count;
  }
  group_count[(int64_t)blockIdx.x * row_classes + c] = sum;
}

// group_count becomes, per class, the rows in the groups before the group; class_count gets the
// rows of every class. One block, one thread per class.
__global__ void group_prefix_kernel(int64_t ngroups, int32_t* group_count, int64_t* class_count)
{
  int32_t c   = threadIdx.x;
  int64_t sum = 0;
  for (int64_t group = 0; group < ngroups; ++group) {
    int32_t count                        = group_count[group * row_classes + c];
    group_count[group * row_classes + c] = (int32_t)sum;
    sum += count;
  }
  class_count[c] = sum;
}

// Where the classes begin in the list; class_begin[row_classes] is the number of rows.
struct class_plan_t {
  int64_t class_begin[row_classes + 1];
};

// The place of a row in the list: the rows of the classes before its own, those of its class in
// the groups, in the tiles and in the warps before its own, and those before it in its warp.
__global__ void class_list_kernel(const int64_t* row_start,
                                  int64_t nrows,
                                  const int32_t* tile_count,
                                  const int32_t* group_count,
                                  class_plan_t plan,
                                  int32_t* list)
{
  __shared__ int32_t warp_count[tile_warps][row_classes];
  int64_t row;
  int32_t c, rank;
  tile_classes(row_start, nrows, warp_count, row, c, rank);
  __syncthreads();
  if (threadIdx.x < row_classes) { tile_prefix(warp_count, threadIdx.x); }
  __syncthreads();
  if (c < 0) { return; }
  int64_t tile  = blockIdx.x;
  int64_t group = tile / tiles_per_group;
  int64_t place = plan.class_begin[c] + group_count[group * row_classes + c] +
                  tile_count[tile * row_classes + c] + warp_count[threadIdx.x >> 5][c] + rank;
  list[place] = (int32_t)row;
}

// ---- Rows up to max_light_row entries ----

// The value that the thread `offset` lanes above the caller holds; every thread of the warp calls
// it at the same place.
template <typename T>
__device__ __forceinline__ T shuffle_down(const T& x, int32_t offset)
{
  T result;
  const uint32_t* from = (const uint32_t*)&x;
  uint32_t* to         = (uint32_t*)&result;
  for (uint32_t i = 0; i < sizeof(T) / sizeof(uint32_t); ++i) {
    to[i] = __shfl_down_sync(0xffffffffu, from[i], offset);
  }
  return result;
}

// The value that the thread at `lane` of the warp holds.
template <typename T>
__device__ __forceinline__ T shuffle_from(const T& x, int32_t lane)
{
  T result;
  const uint32_t* from = (const uint32_t*)&x;
  uint32_t* to         = (uint32_t*)&result;
  for (uint32_t i = 0; i < sizeof(T) / sizeof(uint32_t); ++i) {
    to[i] = __shfl_sync(0xffffffffu, from[i], lane);
  }
  return result;
}

// The warps of the lane groups: class c takes the warps [warp_begin[c], warp_begin[c + 1]), and a
// warp of class c folds 32 >> c rows.
struct light_plan_t {
  class_plan_t classes;
  int64_t warp_begin[light_classes + 1];
};

// light_rows_t::lane_groups. A row of class c is folded by the 1 << c neighbouring threads of one
// warp: thread l of the group is lane l and adds entry l and, if the row has it, entry
// l + lanes; the tree runs over shuffles, thread l taking what thread l + off holds; thread 0
// writes the row. One launch covers the six classes.
__global__ void light_groups_kernel(
  in_t in, out_t out, light_plan_t plan, const int32_t* list, bool chain)
{
  int64_t warp = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= plan.warp_begin[light_classes]) { return; }
  int32_t t = threadIdx.x & 31;
  int32_t c = 0;
  while (c < light_classes - 1 && warp >= plan.warp_begin[c + 1]) {
    ++c;
  }
  int32_t lanes = 1 << c;
  int32_t l     = t & (lanes - 1);
  int64_t place = plan.classes.class_begin[c] + (warp - plan.warp_begin[c]) * (32 >> c) + (t >> c);
  bool active   = place < plan.classes.class_begin[c + 1];
  int64_t row   = 0;
  int64_t begin = 0;
  int32_t n     = 0;
  if (active) {
    row   = list[place];
    begin = in.row_start[row];
    n     = (int32_t)(in.row_start[row + 1] - begin);
  }
  acc_t acc = zero();
  if (l < n) { add_slot(in, acc, begin + l); }
  if (l + lanes < n) { add_slot(in, acc, begin + l + lanes); }
  if (chain) {
    int32_t first = t & ~(lanes - 1);
    for (int32_t k = 1; k < lanes; ++k) {
      acc_t other = shuffle_from(acc, first + k);
      if (l == 0) { merge(acc, other); }
    }
  } else {
    for (int32_t off = lanes >> 1; off > 0; off >>= 1) {
      acc_t other = shuffle_down(acc, off);
      if (l < off) { merge(acc, other); }
    }
  }
  if (active && l == 0) { store_row(out, row, n, acc); }
}

// light_rows_t::one_thread. One thread per row of the model, in row order, with its lanes in its
// own memory; a row above max_light_row entries is left to the block kernel.
__global__ void light_threads_kernel(in_t in, out_t out, int64_t nrows, bool chain)
{
  int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= nrows) { return; }
  int64_t begin  = in.row_start[row];
  int64_t length = in.row_start[row + 1] - begin;
  if (length > max_light_row) { return; }
  int32_t n     = (int32_t)length;
  int32_t lanes = activity_lanes(n);
  acc_t lane[max_light_row / 2];
  for (int32_t l = 0; l < lanes; ++l) {
    lane[l] = zero();
  }
  for (int32_t k = 0; k < n; ++k) {
    add_slot(in, lane[k & (lanes - 1)], begin + k);
  }
  if (chain) {
    for (int32_t l = 1; l < lanes; ++l) {
      merge(lane[0], lane[l]);
    }
  } else {
    for (int32_t off = lanes >> 1; off > 0; off >>= 1) {
      for (int32_t l = 0; l < off; ++l) {
        merge(lane[l], lane[l + off]);
      }
    }
  }
  store_row(out, row, length, lane[0]);
}

// ---- Rows above max_light_row entries ----

// One block of max_activity_lanes threads per row: thread l is lane l and adds the entries l,
// l + 256, l + 512 and so on; the lanes go to shared memory and the tree is walked by the block,
// one level between two barriers, over all lanes, also those without an entry. list[first + b] is
// the row of block b.
//
// tree_counts false (fold_counts_t::atomic_when_nonzero): a thread adds its count of infinite
// terms and their slot sum of a side to two counters of the block with one integer atomic each,
// and only when its count is not zero; the count of singleton columns the same way. Thread 0 reads
// the counters after a barrier that every thread passes after its adds. tree_counts true
// (fold_counts_t::tree): the integers go through the tree with the sums.
template <bool tree_counts>
__global__ void heavy_kernel(in_t in, out_t out, const int32_t* list, int64_t first, bool chain)
{
  enum { count_lanes = tree_counts ? max_activity_lanes : 1 };
  __shared__ double hi[2][max_activity_lanes];
  __shared__ double lo[2][max_activity_lanes];
  __shared__ double max_term[2][max_activity_lanes];
  __shared__ int64_t slot_lane[2][count_lanes];
  __shared__ int32_t count_lane[2][count_lanes];
  __shared__ int32_t singletons_lane[count_lanes];
  __shared__ unsigned long long slot_sum[2];
  __shared__ int32_t count_sum[2];
  __shared__ int32_t singletons_sum;

  int64_t row    = list[first + blockIdx.x];
  int32_t l      = threadIdx.x;
  int64_t begin  = in.row_start[row];
  int64_t length = in.row_start[row + 1] - begin;
  if (!tree_counts) {
    if (l < 2) {
      slot_sum[l]  = 0;
      count_sum[l] = 0;
    }
    if (l == 0) { singletons_sum = 0; }
    __syncthreads();
  }

  acc_t acc = zero();
  for (int64_t k = l; k < length; k += max_activity_lanes) {
    add_slot(in, acc, begin + k);
  }
  for (int s = 0; s < 2; ++s) {
    hi[s][l]       = acc.hi[s];
    lo[s][l]       = acc.lo[s];
    max_term[s][l] = acc.max_term[s];
    if (tree_counts) {
      slot_lane[s][l]  = acc.inf_slot[s];
      count_lane[s][l] = acc.inf_count[s];
    } else if (acc.inf_count[s] != 0) {
      atomicAdd(&count_sum[s], acc.inf_count[s]);
      atomicAdd(&slot_sum[s], (unsigned long long)acc.inf_slot[s]);
    }
  }
  if (tree_counts) {
    singletons_lane[l] = acc.singletons;
  } else if (acc.singletons != 0) {
    atomicAdd(&singletons_sum, acc.singletons);
  }

  // Lane l takes lane `other`; called between two barriers by the threads of disjoint pairs.
  auto take = [&](int32_t other) {
    for (int s = 0; s < 2; ++s) {
      dd_t sum       = dd_add(dd_t{hi[s][l], lo[s][l]}, dd_t{hi[s][other], lo[s][other]});
      hi[s][l]       = sum.hi;
      lo[s][l]       = sum.lo;
      max_term[s][l] = max_term[s][other] > max_term[s][l] ? max_term[s][other] : max_term[s][l];
      if (tree_counts) {
        slot_lane[s][l] += slot_lane[s][other];
        count_lane[s][l] += count_lane[s][other];
      }
    }
    if (tree_counts) { singletons_lane[l] += singletons_lane[other]; }
  };
  if (chain) {
    __syncthreads();
    if (l == 0) {
      for (int32_t other = 1; other < max_activity_lanes; ++other) {
        take(other);
      }
    }
  } else {
    for (int32_t off = max_activity_lanes >> 1; off > 0; off >>= 1) {
      __syncthreads();
      if (l < off) { take(l + off); }
    }
    __syncthreads();
  }
  if (l != 0) { return; }

  acc_t total;
  for (int s = 0; s < 2; ++s) {
    total.hi[s]        = hi[s][0];
    total.lo[s]        = lo[s][0];
    total.max_term[s]  = max_term[s][0];
    total.inf_slot[s]  = tree_counts ? slot_lane[s][0] : (int64_t)slot_sum[s];
    total.inf_count[s] = tree_counts ? count_lane[s][0] : count_sum[s];
  }
  total.singletons = tree_counts ? singletons_lane[0] : singletons_sum;
  total.unused     = 0;
  store_row(out, row, length, total);
}

#endif  // __CUDACC__

}  // namespace fold
}  // namespace device
}  // namespace gprs
