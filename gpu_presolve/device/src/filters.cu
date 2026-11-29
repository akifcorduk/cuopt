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

// A row right after the build owns exactly its entries and is alive.
__global__ void row_constants_kernel(int64_t nrows,
                                     const int64_t* row_start,
                                     int32_t* row_size,
                                     uint8_t* row_alive)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows) { return; }
  row_size[i]  = (int32_t)(row_start[i + 1] - row_start[i]);
  row_alive[i] = 1;
}

__global__ void col_constants_kernel(int64_t ncols, col_status_t* col_status)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j < ncols) { col_status[j] = col_status_t::live; }
}

// One thread per row: the lists of the row at the start and its key among the parallel rows.
__global__ void row_filters_kernel(filter_view_t view,
                                   uint32_t families,
                                   list_mask_t* row_lists,
                                   uint64_t* key_hash,
                                   int32_t* key_length)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= view.nrows) { return; }
  int32_t row    = (int32_t)i;
  row_lists[row] = filter_test::row_start_lists(view, families, row);
  if ((families >> rule::parallel_rows) & 1) {
    parallel_key::row_key_t key = filter_test::start_key(view, row);
    key_hash[row]               = key.hash;
    key_length[row]             = key.length;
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
  if (nrows > 0) {
    row_constants_kernel<<<blocks_for(nrows), block_dim, 0, stream>>>(
      nrows, a.row_start, a.row_size, a.row_alive);
    row_filters_kernel<<<blocks_for(nrows), block_dim, 0, stream>>>(
      view, settings.families, a.row_lists, a.key_hash, a.key_length);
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
