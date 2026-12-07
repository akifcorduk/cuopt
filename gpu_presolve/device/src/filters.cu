/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The start filters of the rule families on the device (gprs/filters.hpp): maps over the rows
// and over the columns of a freshly built state in which a thread evaluates the tests of the
// host for its own row or column (src/filter_tests.hpp of the host project, the one source of
// both sides), and the kernels around the sort of the keys of the parallel rows. No atomic and
// no sum: a thread writes its own elements.

#include "kernels.hpp"

#include "../../src/filter_tests.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace gprs {
namespace device {

namespace {

#define GPRS_FILTERS_CUDA(call)                               \
  do {                                                        \
    cudaError_t cuda_status_ = (call);                        \
    if (cuda_status_ != cudaSuccess) {                        \
      fprintf(stderr,                                         \
              "gprs device filters: %s failed: %s (%s:%d)\n", \
              #call,                                          \
              cudaGetErrorString(cuda_status_),               \
              __FILE__,                                       \
              __LINE__);                                      \
      abort();                                                \
    }                                                         \
  } while (0)

constexpr int32_t block_dim = 256;

unsigned blocks_for(int64_t n) { return (unsigned)((n + block_dim - 1) / block_dim); }

// The walks over the entries: thread t owns the slots [t * walk_chunk, (t + 1) * walk_chunk)
// and visits the rows that hold them, part by part, so the cost does not depend on how the
// entries are distributed over the rows (the walk of the lock kernel of the state build).
constexpr int walk_chunk        = 32;
constexpr int walk_linear_steps = 8;

unsigned walk_blocks_for(int64_t slots)
{
  return blocks_for((slots + walk_chunk - 1) / walk_chunk);
}

// Last line in [lo, hi) whose start is <= slot; start[lo] <= slot < start[hi] on entry.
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

// The line of slot, which is `line` or a later one.
__device__ __forceinline__ int next_line(const int64_t* start, int n_lines, int line, int64_t slot)
{
  for (int step = 0; start[line + 1] <= slot; ++step) {
    if (step == walk_linear_steps) { return line_of(start, line, n_lines, slot); }
    ++line;
  }
  return line;
}

// A row right after the build owns exactly its entries and is alive; what the walks collect
// per row starts empty.
__global__ void row_constants_kernel(int64_t nrows,
                                     const int64_t* row_start,
                                     int32_t* row_size,
                                     uint8_t* row_alive,
                                     uint32_t* row_flags,
                                     unsigned long long* row_divisor,
                                     bool keys,
                                     unsigned long long* key_first,
                                     int32_t* key_length,
                                     unsigned long long* key_hash)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows) { return; }
  row_size[i]    = (int32_t)(row_start[i + 1] - row_start[i]);
  row_alive[i]   = 1;
  row_flags[i]   = 0;
  row_divisor[i] = 0;
  if (keys) {
    key_first[i]  = ~0ull;
    key_length[i] = 0;
    key_hash[i]   = 0;
  }
}

// First walk: per part of a row the flags of its entries (filter_test::entry_flags) and, for
// the keys, the number of its core entries and the first of them. A thread adds what a part
// gives its row once: or, sum and minimum, the same in any order.
__global__ void entry_scan_kernel(filter_view_t view,
                                  uint32_t families,
                                  int64_t nnz,
                                  uint32_t* row_flags,
                                  unsigned long long* row_divisor,
                                  unsigned long long* key_first,
                                  int32_t* key_length)
{
  int64_t e = ((int64_t)blockIdx.x * block_dim + threadIdx.x) * walk_chunk;
  if (e >= nnz) { return; }
  int64_t end             = e + walk_chunk < nnz ? e + walk_chunk : nnz;
  const int64_t* start    = view.csr.start;
  bool keys               = (families >> rule::parallel_rows) & 1;
  uint32_t entry_families = families & ((1u << rule::propagation) | (1u << rule::tightening));
  int row                 = line_of(start, 0, view.nrows, e);
  while (e < end) {
    row              = next_line(start, view.nrows, row, e);
    int64_t part_end = start[row + 1] < end ? start[row + 1] : end;
    if (entry_families != 0) {
      int64_t divisor;
      uint32_t flags = filter_test::entry_flags(view, entry_families, row, e, part_end, divisor);
      if (flags != 0) { atomicOr(&row_flags[row], flags); }
      // The gcd of the row: the cell goes from 0 down the divisors of what the parts give.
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
    }
    if (keys) {
      parallel_key::core_scan_t scan = parallel_key::scan_core(view, row, e, part_end, view.near);
      if (scan.length != 0) {
        atomicAdd(&key_length[row], scan.length);
        atomicMin(&key_first[row], (unsigned long long)scan.first);
      }
    }
    e = part_end;
  }
}

// Second walk, for the keys: the part of the hash of a row that a part of its entries gives,
// normalised by the first core entry of the row. A row without a key gets no sum.
__global__ void entry_hash_kernel(filter_view_t view,
                                  int64_t nnz,
                                  const unsigned long long* key_first,
                                  const int32_t* key_length,
                                  unsigned long long* key_hash)
{
  int64_t e = ((int64_t)blockIdx.x * block_dim + threadIdx.x) * walk_chunk;
  if (e >= nnz) { return; }
  int64_t end          = e + walk_chunk < nnz ? e + walk_chunk : nnz;
  const int64_t* start = view.csr.start;
  int row              = line_of(start, 0, view.nrows, e);
  while (e < end) {
    row              = next_line(start, view.nrows, row, e);
    int64_t part_end = start[row + 1] < end ? start[row + 1] : end;
    if (key_length[row] >= 2) {
      double first_value = parallel_key::first_core_value(view, row, (uint64_t)key_first[row]);
      uint64_t hash      = parallel_key::core_hash(view, e, part_end, view.near, first_value);
      if (hash != 0) { atomicAdd(&key_hash[row], (unsigned long long)hash); }
    }
    e = part_end;
  }
}

__global__ void col_constants_kernel(int64_t ncols, col_status_t* col_status)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j < ncols) { col_status[j] = col_status_t::live; }
}

// One thread per row, after the walks: the lists of the row at the start from the flags of its
// entries, and its key among the parallel rows from the number and the hash of its core
// entries. Only the factor of an integer row that has a coefficient which is no integer is
// still read entry by entry by the thread of the row (tighten_parts::integral_factor).
__global__ void row_filters_kernel(filter_view_t view,
                                   uint32_t families,
                                   const uint32_t* row_flags,
                                   const uint64_t* row_divisor,
                                   list_mask_t* row_lists,
                                   uint64_t* key_hash,
                                   int32_t* key_length)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= view.nrows) { return; }
  int32_t row = (int32_t)i;
  row_lists[row] =
    filter_test::row_start_lists(view, families, row, row_flags[row], (int64_t)row_divisor[row]);
  if ((families >> rule::parallel_rows) & 1) {
    parallel_key::row_key_t key =
      filter_test::start_key_of(view, row, key_length[row], key_hash[row]);
    key_hash[row]   = key.hash;
    key_length[row] = key.length;
  }
}

__global__ void col_filters_kernel(filter_view_t view, uint32_t families, list_mask_t* col_lists)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= view.ncols) { return; }
  col_lists[j] = filter_test::col_start_lists(view, families, (int32_t)j);
}

__global__ void row_positions_kernel(int64_t nrows, uint32_t* position)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i < nrows) { position[i] = (uint32_t)i; }
}

__global__ void gather_hash_kernel(int64_t nrows,
                                   const uint32_t* order,
                                   const uint64_t* key_hash,
                                   uint64_t* gathered)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k < nrows) { gathered[k] = key_hash[order[k]]; }
}

__global__ void set_first_key_kernel(int64_t value, int64_t* first_key) { *first_key = value; }

// Position k of the order by hash, length and row: its key, and the list of the parallel rows
// for a row that has a neighbour in its bucket. The rows without a key (length 0, hash 0) come
// first: the one thread at the first key writes its position.
__global__ void sorted_keys_kernel(int64_t nrows,
                                   const uint64_t* sorted_hash,
                                   const uint32_t* sorted_row,
                                   const int32_t* key_length,
                                   start_key_t* sorted_keys,
                                   int64_t* first_key,
                                   list_mask_t* row_lists)
{
  int64_t k = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (k >= nrows) { return; }
  int32_t row           = (int32_t)sorted_row[k];
  int32_t length        = key_length[row];
  uint64_t hash         = sorted_hash[k];
  sorted_keys[k].hash   = hash;
  sorted_keys[k].length = length;
  sorted_keys[k].row    = row;
  if (length == 0) { return; }
  bool partner = false;
  if (k == 0) {
    *first_key = 0;
  } else {
    int32_t below = key_length[sorted_row[k - 1]];
    if (below == 0) { *first_key = k; }
    partner = below == length && sorted_hash[k - 1] == hash;
  }
  if (k + 1 < nrows) {
    partner = partner || (key_length[sorted_row[k + 1]] == length && sorted_hash[k + 1] == hash);
  }
  if (partner) { row_lists[row] |= list_bit(row_list::parallel_rows); }
}

filter_view_t::activity_view_t view_of(const activity_out_t& act)
{
  filter_view_t::activity_view_t v;
  v.hi        = act.hi;
  v.lo        = act.lo;
  v.inf_count = act.inf_count;
  v.inf_slot  = act.inf_slot;
  v.max_term  = act.max_term;
  v.updates   = act.updates;
  return v;
}

}  // namespace

bool filters_kernel_built() { return true; }

void launch_filter_tests(void* stream_handle,
                         int32_t nrows,
                         int32_t ncols,
                         int64_t nnz,
                         const filter_settings_t& settings,
                         const filter_arrays_t& a)
{
  cudaStream_t stream = (cudaStream_t)stream_handle;
  filter_view_t view;
  view.nrows           = nrows;
  view.ncols           = ncols;
  view.tol             = settings.tol;
  view.probing_balance = settings.probing_balance;
  view.near            = settings.near;
  view.implied_sides   = settings.implied_sides;
  view.csr.start       = a.row_start;
  view.csr.used        = a.row_size;
  view.csr.size        = a.row_size;
  view.csr.index       = a.col;
  view.csr.value       = a.value;
  view.csc.size        = a.csc_size_d;
  view.row_lower       = a.row_lower;
  view.row_upper       = a.row_upper;
  view.row_alive       = a.row_alive;
  view.row_free_size   = a.row_size;
  view.min_act         = view_of(a.min_act);
  view.max_act         = view_of(a.max_act);
  view.col_lower       = a.col_lower;
  view.col_upper       = a.col_upper;
  view.cost            = a.cost;
  view.col_type        = (const col_type_t*)a.col_type;
  view.col_status      = a.col_status;
  view.down_locks      = a.down_locks;
  view.up_locks        = a.up_locks;
  if (ncols > 0) {
    col_constants_kernel<<<blocks_for(ncols), block_dim, 0, stream>>>(ncols, a.col_status);
  }
  bool keys = (settings.families >> rule::parallel_rows) & 1;
  if (nrows > 0) {
    row_constants_kernel<<<blocks_for(nrows), block_dim, 0, stream>>>(
      nrows,
      a.row_start,
      a.row_size,
      a.row_alive,
      a.row_flags,
      (unsigned long long*)a.row_divisor,
      keys,
      (unsigned long long*)a.key_first,
      a.key_length,
      (unsigned long long*)a.key_hash);
    if (nnz > 0) {
      entry_scan_kernel<<<walk_blocks_for(nnz), block_dim, 0, stream>>>(
        view,
        settings.families,
        nnz,
        a.row_flags,
        (unsigned long long*)a.row_divisor,
        (unsigned long long*)a.key_first,
        a.key_length);
      if (keys) {
        entry_hash_kernel<<<walk_blocks_for(nnz), block_dim, 0, stream>>>(
          view,
          nnz,
          (const unsigned long long*)a.key_first,
          a.key_length,
          (unsigned long long*)a.key_hash);
      }
    }
    row_filters_kernel<<<blocks_for(nrows), block_dim, 0, stream>>>(
      view, settings.families, a.row_flags, a.row_divisor, a.row_lists, a.key_hash, a.key_length);
  }
  if (ncols > 0) {
    col_filters_kernel<<<blocks_for(ncols), block_dim, 0, stream>>>(
      view, settings.families, a.col_lists);
  }
  GPRS_FILTERS_CUDA(cudaGetLastError());
}

void launch_row_positions(void* stream_handle, int32_t nrows, uint32_t* position)
{
  if (nrows == 0) { return; }
  row_positions_kernel<<<blocks_for(nrows), block_dim, 0, (cudaStream_t)stream_handle>>>(nrows,
                                                                                         position);
  GPRS_FILTERS_CUDA(cudaGetLastError());
}

void launch_gather_hash(void* stream_handle,
                        int32_t nrows,
                        const uint32_t* order,
                        const uint64_t* key_hash,
                        uint64_t* gathered)
{
  if (nrows == 0) { return; }
  gather_hash_kernel<<<blocks_for(nrows), block_dim, 0, (cudaStream_t)stream_handle>>>(
    nrows, order, key_hash, gathered);
  GPRS_FILTERS_CUDA(cudaGetLastError());
}

void launch_sorted_keys(void* stream_handle,
                        int32_t nrows,
                        const uint64_t* sorted_hash,
                        const uint32_t* sorted_row,
                        const int32_t* key_length,
                        start_key_t* sorted_keys,
                        int64_t* first_key,
                        list_mask_t* row_lists)
{
  cudaStream_t stream = (cudaStream_t)stream_handle;
  set_first_key_kernel<<<1, 1, 0, stream>>>(nrows, first_key);
  if (nrows > 0) {
    sorted_keys_kernel<<<blocks_for(nrows), block_dim, 0, stream>>>(
      nrows, sorted_hash, sorted_row, key_length, sorted_keys, first_key, row_lists);
  }
  GPRS_FILTERS_CUDA(cudaGetLastError());
}

}  // namespace device
}  // namespace gprs
