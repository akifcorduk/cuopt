/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device state build (sections 2.2, 3.6 to 3.8 and 4.1 to 4.8 of the M2 spec): the kernels
// of the column store and of the locks, the size plan of a build, and build_state(), which
// takes every array from the image memory of the context, launches the kernels and lands the
// groups in a built_arrays_t.

#include "kernels.hpp"
#include "runtime.hpp"

#include <gprs/assert.hpp>
#include <gprs/device/state_build.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cub/version.cuh>

#include <cusparse.h>

#include <algorithm>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

namespace gprs {
namespace device {

namespace {

#define CUDA_CHECK(call) GPRS_CUDA_CHECK(call)

#define CUSPARSE_CHECK(call)                            \
  do {                                                  \
    cusparseStatus_t cusparse_status_ = (call);         \
    if (cusparse_status_ != CUSPARSE_STATUS_SUCCESS) {  \
      fprintf(stderr,                                   \
              "gprs device: %s failed: %s (%s:%d)\n",   \
              #call,                                    \
              cusparseGetErrorString(cusparse_status_), \
              __FILE__,                                 \
              __LINE__);                                \
      abort();                                          \
    }                                                   \
  } while (0)

// Thrown where a build cannot go on and caught by build_state(), which gives everything back.
struct build_failure_t {
  fallback_t reason;
};

// A cuSPARSE call that allocates on the device.
#define CUSPARSE_CHECK_MEMORY(call)                                \
  do {                                                             \
    cusparseStatus_t cusparse_memory_status_ = (call);             \
    if (cusparse_memory_status_ == CUSPARSE_STATUS_ALLOC_FAILED) { \
      throw build_failure_t{fallback_t::device_memory};            \
    }                                                              \
    CUSPARSE_CHECK(cusparse_memory_status_);                       \
  } while (0)

constexpr int block_dim         = 256;
constexpr int walk_chunk        = 32;
constexpr int walk_linear_steps = 8;

unsigned blocks_for(int64_t n)
{
  return (unsigned)std::max<int64_t>(1, (n + block_dim - 1) / block_dim);
}

unsigned walk_blocks_for(int64_t slots)
{
  return blocks_for((slots + walk_chunk - 1) / walk_chunk);
}

struct plus_i64_t {
  __host__ __device__ int64_t operator()(int64_t a, int64_t b) const { return a + b; }
};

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

// The line of slot, which is `line` or a later one. A long run of empty lines is skipped by a
// search, not one by one.
__device__ __forceinline__ int next_line(const int64_t* start, int n_lines, int line, int64_t slot)
{
  for (int step = 0; start[line + 1] <= slot; ++step) {
    if (step == walk_linear_steps) { return line_of(start, line, n_lines, slot); }
    ++line;
  }
  return line;
}

// Thread t owns the slots [t * walk_chunk, (t + 1) * walk_chunk) and walks the offsets with
// them, so the cost does not depend on how the entries are distributed over the lines.
__global__ void entry_rows_kernel(const int64_t* row_start,
                                  int nrows,
                                  int64_t nnz,
                                  int32_t* entry_row)
{
  int64_t e = ((int64_t)blockIdx.x * block_dim + threadIdx.x) * walk_chunk;
  if (e >= nnz) { return; }
  int64_t end = e + walk_chunk < nnz ? e + walk_chunk : nnz;
  int row     = line_of(row_start, 0, nrows, e);
  for (; e < end; ++e) {
    row          = next_line(row_start, nrows, row, e);
    entry_row[e] = row;
  }
}

template <typename pos_t>
__global__ void positions_kernel(int64_t n, pos_t* position)
{
  int64_t e = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (e < n) { position[e] = (pos_t)e; }
}

__global__ void narrow_start_kernel(int n, const int64_t* start, int32_t* start32)
{
  int i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) { start32[i] = (int32_t)start[i]; }
}

__global__ void column_counts_kernel(int64_t nnz, const int32_t* col, int32_t* count)
{
  int64_t e = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (e < nnz) { atomicAdd(&count[col[e]], 1); }
}

template <typename pos_t>
__global__ void scatter_positions_kernel(int64_t nnz,
                                         const int32_t* col,
                                         unsigned long long* cursor,
                                         pos_t* position)
{
  int64_t e = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (e < nnz) { position[atomicAdd(&cursor[col[e]], 1ull)] = (pos_t)e; }
}

// perm[p] is the CSR position of the entry in CSC slot p.
template <typename pos_t>
__global__ void gather_kernel(int64_t nnz,
                              const pos_t* __restrict__ perm,
                              const int32_t* __restrict__ entry_row,
                              const double* __restrict__ value,
                              int32_t* __restrict__ csc_index,
                              double* __restrict__ csc_value,
                              int64_t* __restrict__ csc_twin,
                              int64_t* __restrict__ csr_twin)
{
  int64_t p = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (p < nnz) {
    int64_t e    = perm[p];
    csc_index[p] = entry_row[e];
    csc_value[p] = value[e];
    csc_twin[p]  = e;
    csr_twin[e]  = p;
  }
}

// csc_twin holds, as doubles, the CSR positions that cusparseCsr2cscEx2 moved as its values.
__global__ void twins_from_positions_kernel(int64_t nnz,
                                            const double* __restrict__ value,
                                            double* __restrict__ csc_value,
                                            int64_t* csc_twin,
                                            int64_t* csr_twin)
{
  int64_t p = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (p < nnz) {
    int64_t e    = (int64_t)__longlong_as_double(csc_twin[p]);
    csc_twin[p]  = e;
    csr_twin[e]  = p;
    csc_value[p] = value[e];
  }
}

__global__ void column_lines_kernel(int ncols,
                                    const int32_t* col_start32,
                                    int64_t* csc_start,
                                    int32_t* csc_size)
{
  int j = blockIdx.x * block_dim + threadIdx.x;
  if (j > ncols) { return; }
  csc_start[j] = col_start32[j];
  csc_size[j]  = j < ncols ? col_start32[j + 1] - col_start32[j] : 0;
}

// Bit 0: the lower side is finite; bit 1: the upper side is.
__global__ void finite_sides_kernel(int nrows,
                                    const double* row_lower,
                                    const double* row_upper,
                                    uint8_t* finite_sides)
{
  int i = blockIdx.x * block_dim + threadIdx.x;
  if (i < nrows) { finite_sides[i] = (row_lower[i] > -inf) | ((row_upper[i] < inf) << 1); }
}

// The walk of entry_rows_kernel over the columns. A thread adds what its slots give a column
// once, when it leaves the column: integer sums, the same in any order. nonzero_only: the two
// integer atomics are made only for a sum that is not zero (lock_adds_t::when_nonzero).
template <bool nonzero_only>
__global__ void locks_kernel(const int64_t* csc_start,
                             int ncols,
                             int64_t nnz,
                             const int32_t* csc_index,
                             const double* csc_value,
                             const uint8_t* finite_sides,
                             int32_t* down_locks,
                             int32_t* up_locks)
{
  int64_t p = ((int64_t)blockIdx.x * block_dim + threadIdx.x) * walk_chunk;
  if (p >= nnz) { return; }
  int64_t end = p + walk_chunk < nnz ? p + walk_chunk : nnz;
  int col     = line_of(csc_start, 0, ncols, p);
  int down    = 0;
  int up      = 0;
  for (; p < end; ++p) {
    if (csc_start[col + 1] <= p) {
      if (!nonzero_only || down != 0) { atomicAdd(&down_locks[col], down); }
      if (!nonzero_only || up != 0) { atomicAdd(&up_locks[col], up); }
      down = 0;
      up   = 0;
      col  = next_line(csc_start, ncols, col, p);
    }
    int sides        = finite_sides[csc_index[p]];
    int lower_finite = sides & 1;
    int upper_finite = sides >> 1;
    bool positive    = csc_value[p] > 0;
    up += positive ? upper_finite : lower_finite;
    down += positive ? lower_finite : upper_finite;
  }
  if (!nonzero_only || down != 0) { atomicAdd(&down_locks[col], down); }
  if (!nonzero_only || up != 0) { atomicAdd(&up_locks[col], up); }
}

// One thread, after the kernels of the column store and of the locks.
__global__ void fault_kernel(fault_t fault,
                             int ncols,
                             const int64_t* csc_start,
                             int32_t* csc_index,
                             double* csc_value,
                             int64_t* csc_twin,
                             int64_t* csr_twin,
                             int32_t* up_locks)
{
  for (int j = 0; j < ncols; ++j) {
    int64_t p = csc_start[j];
    if (fault == fault_t::reverse_column && csc_start[j + 1] - p >= 2) {
      int32_t index             = csc_index[p];
      double value              = csc_value[p];
      int64_t twin              = csc_twin[p];
      csc_index[p]              = csc_index[p + 1];
      csc_value[p]              = csc_value[p + 1];
      csc_twin[p]               = csc_twin[p + 1];
      csc_index[p + 1]          = index;
      csc_value[p + 1]          = value;
      csc_twin[p + 1]           = twin;
      csr_twin[csc_twin[p]]     = p;
      csr_twin[csc_twin[p + 1]] = p + 1;
      return;
    }
    if (fault == fault_t::drop_lock && up_locks[j] > 0) {
      --up_locks[j];
      return;
    }
  }
}

// One thread, after the launches: the first row has one singleton column more.
__global__ void singleton_fault_kernel(int32_t* row_singletons) { ++row_singletons[0]; }

// implied_lower is 0 everywhere instead of -inf.
__global__ void fill_fault_kernel(int64_t ncols, double* implied_lower)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j < ncols) { implied_lower[j] = 0.; }
}

// ---- The size plan ----

// What an array of the layout table is in one build.
//   input:        uploaded with view_input();
//   output:       a state array of a delivered group that kernels write: attached;
//   copy_target:  a state array of a delivered group that is copied out of another block
//                 (layout source); on the managed path it is attached too, because its pages are
//                 device memory after the copy, but no kernel gets its pointer;
//   device_only:  a block that only the device reads and writes, for the whole build;
//   temporary:    scratch of its phase.
enum class role_t : uint8_t {
  none        = 0,
  input       = 1,
  output      = 2,
  copy_target = 3,
  device_only = 4,
  temporary   = 5
};

// The bounds of the temporary storage that a library call asks for, as functions of the sizes.
// Read on an H200 with nvcc 12.9.86 for CCCL 2.8.2 and CCCL 3.6.0, which ask the same but for
// 256 bytes, and for the cuSPARSE of that toolkit (sizes of 0 to 4.4e9 elements):
//   the exclusive scan of n elements asks about n / 48 bytes plus at most 1,279;
//   the radix sort of n pairs with a 32-bit key asks for one byte up to 4,096 pairs with a
//   32-bit value, and otherwise for n * (4 + bytes of a value) plus at most 2,072,959 at the
//   sizes read then; square47 (27,329,856 pairs, 32-bit values) asks for 4,294,143 beyond the
//   buffers, so the bound allows half a byte per pair on top;
//   the segmented sort of n keys in s segments asks for at most n * bytes of a key + 8 * s +
//   s / 144 plus 16,639;
//   cusparseCsr2cscEx2 asks for at most 16.12 * n + 8 * columns plus 121,343.
// A call that asks for more than its bound ends the build with fallback_t::size_plan.
constexpr size_t mebibyte = (size_t)1 << 20;

size_t scan_bound(size_t elements) { return elements / 32 + 4096; }

size_t radix_sort_bound(size_t nnz, size_t position_bytes)
{
  return nnz * (4 + position_bytes) + nnz / 2 + 4 * mebibyte;
}

size_t segmented_sort_bound(size_t nnz, size_t ncols, size_t position_bytes)
{
  return nnz * position_bytes + ncols * 8 + ncols / 64 + 65536;
}

size_t csr2csc_bound(size_t nnz, size_t ncols) { return nnz * 17 + ncols * 8 + mebibyte; }

// The blocks of the filter phase (the start filters, gprs/filters.hpp), in the order in which
// they are taken: the constants of a fresh state that the tests read, the masks and the keys
// that go to the host, and the buffers of the two sorts of the keys of the parallel rows.
enum filter_block_t : int {
  fb_row_size = 0,
  fb_row_alive,
  fb_col_status,
  fb_row_flags,
  fb_row_divisor,
  fb_row_lists,
  fb_col_lists,
  // From here on: only with the family of the parallel rows.
  fb_key_hash,
  fb_key_length,
  fb_key_first,
  fb_position,
  fb_sorted_length,
  fb_order,
  fb_gathered,
  fb_sorted_hash,
  fb_sorted_keys,
  fb_first_key,
  fb_count
};

void filter_block_bytes(size_t rows, size_t cols, size_t bytes[fb_count])
{
  bytes[fb_row_size]      = rows * sizeof(int32_t);
  bytes[fb_row_alive]     = rows;
  bytes[fb_col_status]    = cols;
  bytes[fb_row_flags]     = rows * sizeof(uint32_t);
  bytes[fb_row_divisor]   = rows * sizeof(uint64_t);
  bytes[fb_row_lists]     = rows * sizeof(list_mask_t);
  bytes[fb_col_lists]     = cols * sizeof(list_mask_t);
  bytes[fb_key_hash]      = rows * sizeof(uint64_t);
  bytes[fb_key_length]    = rows * sizeof(int32_t);
  bytes[fb_key_first]     = rows * sizeof(uint64_t);
  bytes[fb_position]      = rows * sizeof(uint32_t);
  bytes[fb_sorted_length] = rows * sizeof(int32_t);
  bytes[fb_order]         = rows * sizeof(uint32_t);
  bytes[fb_gathered]      = rows * sizeof(uint64_t);
  bytes[fb_sorted_hash]   = rows * sizeof(uint64_t);
  bytes[fb_sorted_keys]   = rows * sizeof(start_key_t);
  bytes[fb_first_key]     = sizeof(int64_t);
}

// The two radix sorts of the keys: pairs of a 32-bit length and a row, then of a 64-bit hash
// and a row. Not read off the library for the second: the buffers of the pairs and a margin.
size_t length_sort_bound(size_t rows) { return radix_sort_bound(rows, sizeof(uint32_t)); }

size_t hash_sort_bound(size_t rows) { return rows * 12 + rows + 16 * mebibyte; }

struct plan_t {
  int32_t nrows = 0;
  int32_t ncols = 0;
  int64_t nnz   = 0;
  memory_path_t path;
  uint32_t groups = 0;  // the delivered groups
  transpose_t transpose;
  bool wide           = false;  // 64-bit entry positions
  bool run_counts     = false;  // csc_size_d and csc_start_d
  bool run_transpose  = false;  // the column store on the device
  bool run_locks      = false;
  bool singleton_map  = false;  // row_singletons by the map over the columns
  bool in_fold        = false;  // row_singletons by the fold
  bool run_fold       = false;
  bool run_fills      = false;
  bool run_filters    = false;  // the start filters, after the fold
  size_t fold_scratch = 0;
  // The blocks of the filter phase, each rounded, and the bounds of its two sorts.
  size_t filter_blocks       = 0;
  size_t length_sort_library = 0;
  size_t hash_sort_library   = 0;
  // The bounds of the library calls of the transpose phase; 0 for a call that is not made.
  size_t scan_library      = 0;
  size_t transpose_library = 0;
  role_t role[image_arrays];

  role_t role_of(image_array_t id) const { return role[(int)id]; }
  bool on_device(image_array_t id) const
  {
    role_t r = role_of(id);
    return r == role_t::input || r == role_t::output || r == role_t::device_only ||
           r == role_t::temporary;
  }
  size_t length(image_array_t id) const
  {
    return image_array_length(layout_of(id), nrows, ncols, nnz, fold_scratch);
  }
  size_t bytes(image_array_t id) const
  {
    return length(id) * image_element_bytes(layout_of(id), wide);
  }
};

plan_t make_plan(int32_t nrows,
                 int32_t ncols,
                 int64_t nnz,
                 memory_path_t path,
                 const build_variants_t& variants,
                 bool filters)
{
  gprs_assert(path == memory_path_t::pinned || path == memory_path_t::managed);
  gprs_assert(nrows >= 0 && ncols >= 0 && nnz >= 0);
  plan_t p;
  p.nrows  = nrows;
  p.ncols  = ncols;
  p.nnz    = nnz;
  p.path   = path;
  p.groups = delivered_groups(path, variants);
  for (role_t& role : p.role) {
    role = role_t::none;
  }
  bool store   = p.groups & built_group::column_store;
  bool locks   = p.groups & built_group::locks;
  bool singles = p.groups & built_group::singletons;
  bool acts    = p.groups & built_group::activities;
  bool derived = p.groups & built_group::derived;
  bool copies  = p.groups & built_group::input_copies;

  p.in_fold       = singles && acts && variants.singletons == singletons_t::in_fold;
  p.singleton_map = singles && !p.in_fold;
  p.run_transpose = store || locks || p.singleton_map;
  p.run_counts    = p.run_transpose || derived || p.in_fold;
  p.run_locks     = locks;
  p.run_fold      = acts;
  p.run_fills     = derived;
  // The tests read the activities, the locks and the column counts on the device.
  p.run_filters = filters && filters_kernel_built() && acts && locks && p.run_counts;
  // Without an entry cuSPARSE has nothing to convert: the counts and the starts come from the
  // scan, as for the radix sort.
  p.transpose = variants.transpose == transpose_t::cusparse && nnz == 0 ? transpose_t::radix_sort
                                                                        : variants.transpose;
  p.wide =
    p.transpose != transpose_t::cusparse && (variants.wide_positions || (uint64_t)nnz > UINT32_MAX);
  p.fold_scratch = acts ? fold_scratch_bytes(nrows, variants) : 0;

  using id_t = image_array_t;
  auto set   = [&p](image_array_t id, role_t role) { p.role[(int)id] = role; };
  if (p.run_transpose || acts || derived || copies) { set(id_t::in_row_start, role_t::input); }
  if (p.run_counts || acts || copies) { set(id_t::in_col, role_t::input); }
  if (p.run_transpose || acts || copies) { set(id_t::in_value, role_t::input); }
  if (locks || copies || p.run_filters) {
    set(id_t::in_row_lower, role_t::input);
    set(id_t::in_row_upper, role_t::input);
  }
  if (acts || copies) {
    set(id_t::in_col_lower, role_t::input);
    set(id_t::in_col_upper, role_t::input);
  }
  if (copies || p.run_filters) {
    set(id_t::in_cost, role_t::input);
    set(id_t::in_col_type, role_t::input);
  }
  if (p.run_counts) {
    set(id_t::csc_start_d, role_t::device_only);
    set(id_t::csc_size_d, role_t::device_only);
  }
  for (int k = first_state_array; k < first_state_array + image_state_arrays; ++k) {
    const array_layout_t& a = image_layout[k];
    if (p.groups & a.group) {
      p.role[k] = a.source != image_array_t::count ? role_t::copy_target : role_t::output;
    } else if (a.group == built_group::column_store && p.run_transpose &&
               a.source == image_array_t::count) {
      // The gather writes all four arrays of the store, and the locks and the singleton counts
      // read two of them.
      p.role[k] = role_t::device_only;
    }
  }
  size_t position_bytes = p.wide ? 8 : 4;
  size_t columns        = ncols;
  size_t entries        = nnz;
  if (p.run_transpose) {
    if (p.transpose == transpose_t::cusparse) {
      set(id_t::row_start32, role_t::temporary);
      set(id_t::col_start32, role_t::temporary);
      p.transpose_library = csr2csc_bound(entries, columns);
    } else {
      set(id_t::entry_row, role_t::temporary);
      set(id_t::perm, role_t::temporary);
      if (p.transpose == transpose_t::radix_sort) {
        set(id_t::position, role_t::temporary);
        set(id_t::sorted_col, role_t::temporary);
        p.transpose_library = radix_sort_bound(entries, position_bytes);
      } else {
        set(id_t::cursor, role_t::temporary);
        set(id_t::unsorted, role_t::temporary);
        p.transpose_library = segmented_sort_bound(entries, columns, position_bytes);
      }
    }
  }
  if (p.run_counts && !(p.run_transpose && p.transpose == transpose_t::cusparse)) {
    p.scan_library = scan_bound(columns + 1);
  }
  if (locks) { set(id_t::finite_sides, role_t::temporary); }
  if (acts) { set(id_t::fold_scratch, role_t::temporary); }
  if (p.run_filters) {
    size_t bytes[fb_count];
    filter_block_bytes((size_t)nrows, columns, bytes);
    for (size_t block : bytes) {
      p.filter_blocks += image_rounded(block);
    }
    p.length_sort_library = length_sort_bound((size_t)nrows);
    p.hash_sort_library   = hash_sort_bound((size_t)nrows);
  }
  if (variants.small_library_bound) {
    p.scan_library      = p.scan_library ? 1 : 0;
    p.transpose_library = p.transpose_library ? 1 : 0;
  }
  return p;
}

state_build_bytes_t bytes_of(const plan_t& p)
{
  state_build_bytes_t b;
  size_t phase_scratch[2] = {0, 0};  // transpose, fold
  for (int k = 0; k < image_arrays; ++k) {
    image_array_t id = (image_array_t)k;
    size_t bytes     = image_rounded(p.bytes(id));
    switch (p.role[k]) {
      case role_t::none: break;
      case role_t::input: b.inputs += bytes; break;
      case role_t::output:
        b.outputs += bytes;
        b.host += p.bytes(id);
        break;
      case role_t::copy_target:
        if (p.path == memory_path_t::managed) { b.outputs += bytes; }
        b.host += p.bytes(id);
        break;
      case role_t::device_only: b.device_only += bytes; break;
      case role_t::temporary:
        phase_scratch[layout_of(id).phase == build_phase_t::fold] += bytes;
        break;
    }
  }
  size_t transpose_library = image_rounded(p.scan_library) + image_rounded(p.transpose_library);
  bool fold_is_larger      = phase_scratch[1] > phase_scratch[0] + transpose_library;
  b.scratch                = phase_scratch[fold_is_larger];
  b.library                = fold_is_larger ? 0 : transpose_library;
  // The filter phase comes after the fold has given its scratch back.
  size_t filter_library = image_rounded(p.length_sort_library) + image_rounded(p.hash_sort_library);
  if (p.run_filters && p.filter_blocks + filter_library > b.scratch + b.library) {
    b.scratch = p.filter_blocks;
    b.library = filter_library;
  }
  b.peak = b.inputs + b.outputs + b.device_only + b.scratch + b.library;
  return b;
}

// ---- The build ----

struct build_t {
  context_t& context;
  image_memory_t& mem;
  transfer_t& link;
  cudaStream_t stream;
  const plan_t& plan;
  void* device[image_arrays];           // the device pointer of every array kernels touch
  shared_array_t shared[image_arrays];  // the attached arrays
  size_t library_bytes = 0;
  // Seconds of waiting for the results of the state to arrive, after their copies were issued.
  double seconds_results = 0.;

  build_t(context_t& context_, image_memory_t& mem_, const plan_t& plan_)
    : context(context_),
      mem(mem_),
      link(context_.transfer()),
      stream((cudaStream_t)context_.stream()),
      plan(plan_)
  {
    for (void*& pointer : device) {
      pointer = nullptr;
    }
  }

  template <typename T>
  T* at(image_array_t id) const
  {
    return (T*)device[(int)id];
  }

  // A device-only block for an array of the table.
  void* allocate(image_array_t id)
  {
    void* block = nullptr;
    if (!mem.allocate_device(plan.bytes(id), block)) {
      throw build_failure_t{fallback_t::device_memory};
    }
    device[(int)id] = block;
    return block;
  }

  // The temporary storage of a library call: at most `bound` bytes, at least one.
  void* library_storage(size_t bytes, size_t bound)
  {
    library_bytes = std::max(library_bytes, bytes);
    if (bytes > bound) {
      // The size plan of the build does not hold: a bound of this file is too small for the
      // library version the code was compiled with.
      gprs_assert(bytes <= bound);
      throw build_failure_t{fallback_t::size_plan};
    }
    void* block = nullptr;
    if (!mem.allocate_device(std::max<size_t>(bytes, 1), block)) {
      throw build_failure_t{fallback_t::device_memory};
    }
    return block;
  }

  void wait()
  {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGetLastError());
  }

  // The copies of the state's results that were issued have arrived.
  void wait_results()
  {
    clock_type::time_point begin = clock_type::now();
    link.wait_results();
    seconds_results += seconds_since(begin);
  }
};

// Runs a CUB algorithm with temporary storage of the image memory: the size is asked first with
// a null pointer, which launches nothing, and is held against the bound of the size plan.
template <typename F>
void cub_call(build_t& b, size_t bound, F&& f)
{
  size_t bytes = 0;
  CUDA_CHECK(f(nullptr, bytes));
  void* temp = b.library_storage(bytes, bound);
  bytes      = std::max<size_t>(bytes, 1);
  CUDA_CHECK(f(temp, bytes));
}

void memset_async(build_t& b, void* block, int value, size_t bytes)
{
  if (bytes > 0) { CUDA_CHECK(cudaMemsetAsync(block, value, bytes, b.stream)); }
}

void count_columns(build_t& b)
{
  using id_t         = image_array_t;
  const plan_t& p    = b.plan;
  int32_t* csc_size  = b.at<int32_t>(id_t::csc_size_d);
  int64_t* csc_start = b.at<int64_t>(id_t::csc_start_d);
  memset_async(b, csc_size, 0, ((size_t)p.ncols + 1) * sizeof(int32_t));
  if (p.nnz > 0) {
    column_counts_kernel<<<blocks_for(p.nnz), block_dim, 0, b.stream>>>(
      p.nnz, b.at<int32_t>(id_t::in_col), csc_size);
  }
  cub_call(b, p.scan_library, [&](void* temp, size_t& bytes) {
    return cub::DeviceScan::ExclusiveScan(
      temp, bytes, csc_size, csc_start, plus_i64_t{}, (int64_t)0, p.ncols + 1, b.stream);
  });
}

void transpose_cusparse(build_t& b)
{
  using id_t      = image_array_t;
  const plan_t& p = b.plan;
  gprs_assert(p.nnz > 0 && p.nnz <= INT32_MAX);
  cusparseHandle_t handle = (cusparseHandle_t)b.context.cusparse_handle();
  int32_t* row_start32    = (int32_t*)b.allocate(id_t::row_start32);
  int32_t* col_start32    = (int32_t*)b.allocate(id_t::col_start32);
  // The positions go in through the memory of csr_twin and come out through that of csc_twin:
  // both are written only after the conversion, and a double holds a position exactly.
  double* position     = b.at<double>(id_t::csr_twin);
  double* csc_position = b.at<double>(id_t::csc_twin);
  narrow_start_kernel<<<blocks_for(p.nrows + 1), block_dim, 0, b.stream>>>(
    p.nrows + 1, b.at<int64_t>(id_t::in_row_start), row_start32);
  positions_kernel<double><<<blocks_for(p.nnz), block_dim, 0, b.stream>>>(p.nnz, position);

  size_t buffer_bytes = 0;
  CUSPARSE_CHECK(cusparseCsr2cscEx2_bufferSize(handle,
                                               p.nrows,
                                               p.ncols,
                                               (int)p.nnz,
                                               position,
                                               row_start32,
                                               b.at<int32_t>(id_t::in_col),
                                               csc_position,
                                               col_start32,
                                               b.at<int32_t>(id_t::csc_index),
                                               CUDA_R_64F,
                                               CUSPARSE_ACTION_NUMERIC,
                                               CUSPARSE_INDEX_BASE_ZERO,
                                               CUSPARSE_CSR2CSC_ALG1,
                                               &buffer_bytes));
  void* buffer = b.library_storage(buffer_bytes, p.transpose_library);
  CUSPARSE_CHECK_MEMORY(cusparseCsr2cscEx2(handle,
                                           p.nrows,
                                           p.ncols,
                                           (int)p.nnz,
                                           position,
                                           row_start32,
                                           b.at<int32_t>(id_t::in_col),
                                           csc_position,
                                           col_start32,
                                           b.at<int32_t>(id_t::csc_index),
                                           CUDA_R_64F,
                                           CUSPARSE_ACTION_NUMERIC,
                                           CUSPARSE_INDEX_BASE_ZERO,
                                           CUSPARSE_CSR2CSC_ALG1,
                                           buffer));
  twins_from_positions_kernel<<<blocks_for(p.nnz), block_dim, 0, b.stream>>>(
    p.nnz,
    b.at<double>(id_t::in_value),
    b.at<double>(id_t::csc_value),
    b.at<int64_t>(id_t::csc_twin),
    b.at<int64_t>(id_t::csr_twin));
  column_lines_kernel<<<blocks_for(p.ncols + 1), block_dim, 0, b.stream>>>(
    p.ncols, col_start32, b.at<int64_t>(id_t::csc_start_d), b.at<int32_t>(id_t::csc_size_d));
}

template <typename pos_t>
void transpose_sort(build_t& b)
{
  using id_t      = image_array_t;
  const plan_t& p = b.plan;
  count_columns(b);
  if (p.nnz == 0) { return; }
  const int32_t* col = b.at<int32_t>(id_t::in_col);
  pos_t* perm        = (pos_t*)b.allocate(id_t::perm);
  if (p.transpose == transpose_t::radix_sort) {
    pos_t* position     = (pos_t*)b.allocate(id_t::position);
    int32_t* sorted_col = (int32_t*)b.allocate(id_t::sorted_col);
    positions_kernel<pos_t><<<blocks_for(p.nnz), block_dim, 0, b.stream>>>(p.nnz, position);
    int end_bit = p.ncols > 1 ? 32 - __builtin_clz(p.ncols - 1) : 1;
    cub_call(b, p.transpose_library, [&](void* temp, size_t& bytes) {
      return cub::DeviceRadixSort::SortPairs(
        temp, bytes, col, sorted_col, position, perm, p.nnz, 0, end_bit, b.stream);
    });
  } else {
    // cub::DeviceSegmentedSort takes int sizes before CCCL 3.
    gprs_assert(CUB_VERSION >= 300000 || p.nnz <= INT32_MAX);
    const int64_t* csc_start   = b.at<int64_t>(id_t::csc_start_d);
    unsigned long long* cursor = (unsigned long long*)b.allocate(id_t::cursor);
    pos_t* unsorted            = (pos_t*)b.allocate(id_t::unsorted);
    CUDA_CHECK(cudaMemcpyAsync(
      cursor, csc_start, (size_t)p.ncols * sizeof(int64_t), cudaMemcpyDeviceToDevice, b.stream));
    scatter_positions_kernel<pos_t>
      <<<blocks_for(p.nnz), block_dim, 0, b.stream>>>(p.nnz, col, cursor, unsorted);
    cub_call(b, p.transpose_library, [&](void* temp, size_t& bytes) {
      return cub::DeviceSegmentedSort::SortKeys(
        temp, bytes, unsorted, perm, p.nnz, (int64_t)p.ncols, csc_start, csc_start + 1, b.stream);
    });
  }
  int32_t* entry_row = (int32_t*)b.allocate(id_t::entry_row);
  entry_rows_kernel<<<walk_blocks_for(p.nnz), block_dim, 0, b.stream>>>(
    b.at<int64_t>(id_t::in_row_start), p.nrows, p.nnz, entry_row);
  gather_kernel<pos_t>
    <<<blocks_for(p.nnz), block_dim, 0, b.stream>>>(p.nnz,
                                                    perm,
                                                    entry_row,
                                                    b.at<double>(id_t::in_value),
                                                    b.at<int32_t>(id_t::csc_index),
                                                    b.at<double>(id_t::csc_value),
                                                    b.at<int64_t>(id_t::csc_twin),
                                                    b.at<int64_t>(id_t::csr_twin));
}

void count_locks(build_t& b, lock_adds_t lock_adds)
{
  using id_t            = image_array_t;
  const plan_t& p       = b.plan;
  uint8_t* finite_sides = (uint8_t*)b.allocate(id_t::finite_sides);
  int32_t* down_locks   = b.at<int32_t>(id_t::down_locks);
  int32_t* up_locks     = b.at<int32_t>(id_t::up_locks);
  if (p.nrows > 0) {
    finite_sides_kernel<<<blocks_for(p.nrows), block_dim, 0, b.stream>>>(
      p.nrows, b.at<double>(id_t::in_row_lower), b.at<double>(id_t::in_row_upper), finite_sides);
  }
  memset_async(b, down_locks, 0, (size_t)p.ncols * sizeof(int32_t));
  memset_async(b, up_locks, 0, (size_t)p.ncols * sizeof(int32_t));
  if (p.nnz == 0) { return; }
  if (lock_adds == lock_adds_t::when_nonzero) {
    locks_kernel<true>
      <<<walk_blocks_for(p.nnz), block_dim, 0, b.stream>>>(b.at<int64_t>(id_t::csc_start_d),
                                                           p.ncols,
                                                           p.nnz,
                                                           b.at<int32_t>(id_t::csc_index),
                                                           b.at<double>(id_t::csc_value),
                                                           finite_sides,
                                                           down_locks,
                                                           up_locks);
  } else {
    locks_kernel<false>
      <<<walk_blocks_for(p.nnz), block_dim, 0, b.stream>>>(b.at<int64_t>(id_t::csc_start_d),
                                                           p.ncols,
                                                           p.nnz,
                                                           b.at<int32_t>(id_t::csc_index),
                                                           b.at<double>(id_t::csc_value),
                                                           finite_sides,
                                                           down_locks,
                                                           up_locks);
  }
}

activity_out_t activity_out(const build_t& b, image_array_t first)
{
  int k = (int)first;
  activity_out_t out;
  out.hi        = (double*)b.device[k];
  out.lo        = (double*)b.device[k + 1];
  out.inf_count = (int32_t*)b.device[k + 2];
  out.inf_slot  = (int64_t*)b.device[k + 3];
  out.max_term  = (double*)b.device[k + 4];
  out.updates   = (uint32_t*)b.device[k + 5];
  return out;
}

derived_out_t derived_out(const build_t& b)
{
  using id_t = image_array_t;
  derived_out_t out;
  out.csr_size              = b.at<int32_t>(id_t::csr_size);
  out.csr_used              = b.at<int32_t>(id_t::csr_used);
  out.csr_capacity          = b.at<int32_t>(id_t::csr_capacity);
  out.csc_used              = b.at<int32_t>(id_t::csc_used);
  out.csc_capacity          = b.at<int32_t>(id_t::csc_capacity);
  out.row_alive             = b.at<uint8_t>(id_t::row_alive);
  out.row_free_size         = b.at<int32_t>(id_t::row_free_size);
  out.row_version           = b.at<uint32_t>(id_t::row_version);
  out.col_status            = b.at<col_status_t>(id_t::col_status);
  out.implied_lower         = b.at<double>(id_t::implied_lower);
  out.implied_upper         = b.at<double>(id_t::implied_upper);
  out.implied_lower_row     = b.at<int32_t>(id_t::implied_lower_row);
  out.implied_upper_row     = b.at<int32_t>(id_t::implied_upper_row);
  out.implied_lower_version = b.at<uint32_t>(id_t::implied_lower_version);
  out.implied_upper_version = b.at<uint32_t>(id_t::implied_upper_version);
  return out;
}

// The seconds of an interval of the build without the calls of the CUDA runtime that allocate
// and free device memory in it, which have columns of their own.
struct interval_t {
  image_memory_t& mem;
  clock_type::time_point begin;
  image_counters_t before;

  explicit interval_t(image_memory_t& mem_)
    : mem(mem_), begin(clock_type::now()), before(mem_.counters())
  {
  }

  double seconds() const
  {
    image_counters_t now = mem.counters();
    double runtime =
      (now.seconds_alloc - before.seconds_alloc) + (now.seconds_free - before.seconds_free);
    return std::max(0., seconds_since(begin) - runtime);
  }
};

// The start filters of the state on the device, after the fold: the maps of the tests, the two
// stable sorts of the keys of the parallel rows (by length, then by hash: the order by hash,
// length and row), and the copies of the masks and keys to the host. Its blocks are taken
// after those of the fold went back and go back before it returns. Without the memory for
// them, or with a sort that asks for more than its bound, nothing is delivered and the build
// goes on.
void run_filters(build_t& b, const tolerances_t& tol, filter_job_t& job)
{
  using id_t                   = image_array_t;
  const plan_t& p              = b.plan;
  image_memory_t& mem          = b.mem;
  clock_type::time_point begin = clock_type::now();
  size_t temporaries           = mem.mark();
  start_filters_t& f           = job.filters;
  f                            = start_filters_t();
  job.delivered                = false;
  filter_settings_t settings;
  settings.tol             = tol;
  settings.probing_balance = job.probing_balance;
  settings.near            = job.near;
  settings.implied_sides   = job.implied_sides;
  for (int32_t r = 0; r < rule::count; ++r) {
    if (job.families[r]) { settings.families |= 1u << r; }
  }
  bool keys   = (settings.families >> rule::parallel_rows) & 1;
  size_t rows = (size_t)p.nrows;
  size_t cols = (size_t)p.ncols;
  // With helper threads the large masks and keys are sized beside the kernels (a vector is
  // filled with zeros when it is sized), the sorted keys for every row.
  bool early     = b.link.helps();
  int tickets[5] = {-1, -1, -1, -1, -1};
  auto sized     = [&](auto& array, size_t n) {
    reserve_for_fill(array, n, job.huge_pages);
    array.resize(n);
  };
  auto size_early = [&](int& ticket, auto& array, size_t n) {
    if (early && n * sizeof(array[0]) >= transfer_large_bytes) {
      ticket = b.link.hand_over([&array, n, &sized] { sized(array, n); });
    }
  };
  try {
    size_t bytes[fb_count];
    void* block[fb_count];
    filter_block_bytes(rows, cols, bytes);
    for (int k = 0; k < fb_count; ++k) {
      block[k] = nullptr;
      if (!keys && k >= fb_key_hash) { continue; }
      if (!mem.allocate_device(bytes[k], block[k])) {
        throw build_failure_t{fallback_t::device_memory};
      }
    }
    filter_arrays_t a;
    a.row_start            = b.at<int64_t>(id_t::in_row_start);
    a.col                  = b.at<int32_t>(id_t::in_col);
    a.value                = b.at<double>(id_t::in_value);
    a.row_lower            = b.at<double>(id_t::in_row_lower);
    a.row_upper            = b.at<double>(id_t::in_row_upper);
    a.col_lower            = b.at<double>(id_t::in_col_lower);
    a.col_upper            = b.at<double>(id_t::in_col_upper);
    a.cost                 = b.at<double>(id_t::in_cost);
    a.col_type             = b.at<uint8_t>(id_t::in_col_type);
    a.csc_size_d           = b.at<int32_t>(id_t::csc_size_d);
    a.min_act              = activity_out(b, id_t::min_hi);
    a.max_act              = activity_out(b, id_t::max_hi);
    a.down_locks           = b.at<int32_t>(id_t::down_locks);
    a.up_locks             = b.at<int32_t>(id_t::up_locks);
    a.row_size             = (int32_t*)block[fb_row_size];
    a.row_alive            = (uint8_t*)block[fb_row_alive];
    a.col_status           = (col_status_t*)block[fb_col_status];
    a.row_flags            = (uint32_t*)block[fb_row_flags];
    a.row_divisor          = (uint64_t*)block[fb_row_divisor];
    a.key_first            = (uint64_t*)block[fb_key_first];
    a.row_lists            = (list_mask_t*)block[fb_row_lists];
    a.col_lists            = (list_mask_t*)block[fb_col_lists];
    a.key_hash             = (uint64_t*)block[fb_key_hash];
    a.key_length           = (int32_t*)block[fb_key_length];
    uint32_t* position     = (uint32_t*)block[fb_position];
    int32_t* sorted_length = (int32_t*)block[fb_sorted_length];
    uint32_t* order        = (uint32_t*)block[fb_order];
    uint64_t* gathered     = (uint64_t*)block[fb_gathered];
    uint64_t* sorted_hash  = (uint64_t*)block[fb_sorted_hash];
    start_key_t* sorted    = (start_key_t*)block[fb_sorted_keys];
    int64_t* first_key     = (int64_t*)block[fb_first_key];
    size_early(tickets[0], f.row_lists, rows);
    size_early(tickets[1], f.col_lists, cols);
    if (keys) {
      size_early(tickets[2], f.key_hash, rows);
      size_early(tickets[3], f.key_length, rows);
      size_early(tickets[4], f.sorted_keys, rows);
    }
    launch_filter_tests(b.stream, p.nrows, p.ncols, p.nnz, settings, a);
    if (keys && p.nrows > 0) {
      launch_row_positions(b.stream, p.nrows, position);
      // A row has at most one entry per column.
      int end_bit = p.ncols > 0 ? 32 - __builtin_clz(p.ncols) : 1;
      cub_call(b, p.length_sort_library, [&](void* temp, size_t& temp_bytes) {
        return cub::DeviceRadixSort::SortPairs(temp,
                                               temp_bytes,
                                               (const int32_t*)a.key_length,
                                               sorted_length,
                                               (const uint32_t*)position,
                                               order,
                                               (int64_t)p.nrows,
                                               0,
                                               end_bit,
                                               b.stream);
      });
      launch_gather_hash(b.stream, p.nrows, order, a.key_hash, gathered);
      // The rows in the order of their keys go back into `position`.
      cub_call(b, p.hash_sort_library, [&](void* temp, size_t& temp_bytes) {
        return cub::DeviceRadixSort::SortPairs(temp,
                                               temp_bytes,
                                               (const uint64_t*)gathered,
                                               sorted_hash,
                                               (const uint32_t*)order,
                                               position,
                                               (int64_t)p.nrows,
                                               0,
                                               64,
                                               b.stream);
      });
      launch_sorted_keys(
        b.stream, p.nrows, sorted_hash, position, a.key_length, sorted, first_key, a.row_lists);
    }
    b.wait();
    f.seconds_device = seconds_since(begin);
    // The results of the state were on their way beside these kernels.
    b.wait_results();

    clock_type::time_point download_begin = clock_type::now();
    int64_t first                         = p.nrows;
    if (keys && p.nrows > 0) { b.link.read(&first, first_key, sizeof(first)); }
    auto to_host = [&](const void* device_block, void* host, size_t n) {
      if (n == 0) { return; }
      b.link.fetch(host, device_block, n);
      f.bytes_downloaded += (int64_t)n;
    };
    auto size_now = [&](int ticket, auto& array, size_t n) {
      if (ticket >= 0) {
        b.link.wait_for(ticket);
        array.resize(n);
      } else {
        sized(array, n);
      }
    };
    size_now(tickets[0], f.row_lists, rows);
    size_now(tickets[1], f.col_lists, cols);
    to_host(a.row_lists, f.row_lists.data(), rows * sizeof(list_mask_t));
    to_host(a.col_lists, f.col_lists.data(), cols * sizeof(list_mask_t));
    if (keys) {
      f.keys = true;
      f.near = job.near;
      size_now(tickets[2], f.key_hash, rows);
      size_now(tickets[3], f.key_length, rows);
      size_now(tickets[4], f.sorted_keys, rows - (size_t)first);
      to_host(a.key_hash, f.key_hash.data(), rows * sizeof(uint64_t));
      to_host(a.key_length, f.key_length.data(), rows * sizeof(int32_t));
      to_host(sorted + first, f.sorted_keys.data(), f.sorted_keys.size() * sizeof(start_key_t));
    }
    b.link.wait_results();
    mem.release_to(temporaries);
    f.filtered         = job.families;
    f.from_device      = true;
    f.seconds_download = seconds_since(download_begin);
    job.delivered      = true;
  } catch (const build_failure_t&) {
    cudaGetLastError();
    CUDA_CHECK(cudaStreamSynchronize(b.stream));
    cudaGetLastError();
    mem.release_to(temporaries);
    for (int ticket : tickets) {
      b.link.wait_for(ticket);
    }
    f = start_filters_t();
  }
}

// The device block of an input array among the blocks that a caller holds.
const void* preloaded_input(const device_inputs_t& inputs, image_array_t id)
{
  using id_t = image_array_t;
  switch (id) {
    case id_t::in_row_start: return inputs.row_start;
    case id_t::in_col: return inputs.col;
    case id_t::in_value: return inputs.value;
    case id_t::in_row_lower: return inputs.row_lower;
    case id_t::in_row_upper: return inputs.row_upper;
    case id_t::in_col_lower: return inputs.col_lower;
    case id_t::in_col_upper: return inputs.col_upper;
    case id_t::in_cost: return inputs.cost;
    case id_t::in_col_type: return inputs.col_type;
    default: break;
  }
  gprs_assert(false && "preloaded_input: not an input");
  return nullptr;
}

// Every array of `out` empty again, on its resource.
void clear(built_arrays_t& out)
{
  memory_resource_t& memory = out.csr.start.memory();
  out                       = built_arrays_t(memory);
}

}  // namespace

const char* name(transpose_t transpose)
{
  switch (transpose) {
    case transpose_t::cusparse: return "cusparse";
    case transpose_t::radix_sort: return "radix_sort";
    case transpose_t::scatter_sort: return "scatter_sort";
  }
  return "";
}

const char* name(memory_path_t path)
{
  switch (path) {
    case memory_path_t::automatic: return "auto";
    case memory_path_t::pinned: return "pinned";
    case memory_path_t::managed: return "managed";
  }
  return "";
}

const char* name(host_arrays_t host_arrays)
{
  switch (host_arrays) {
    case host_arrays_t::zero_filled: return "zero_filled";
    case host_arrays_t::prefault: return "prefault";
    case host_arrays_t::untouched: return "untouched";
    case host_arrays_t::locked: return "locked";
  }
  return "";
}

const char* name(fallback_t fallback)
{
  switch (fallback) {
    case fallback_t::none: return "none";
    case fallback_t::byte_budget: return "byte_budget";
    case fallback_t::device_memory: return "device_memory";
    case fallback_t::host_memory: return "host_memory";
    case fallback_t::size_plan: return "size_plan";
  }
  return "";
}

uint32_t delivered_groups(memory_path_t path, const build_variants_t& variants)
{
  gprs_assert(path == memory_path_t::pinned || path == memory_path_t::managed);
  uint32_t groups = variants.groups & (uint32_t)built_group::all;
  bool host_device =
    variants.host_part == host_part_t::device ||
    (variants.host_part == host_part_t::automatic && path == memory_path_t::managed);
  bool copies = host_device || variants.host_part == host_part_t::copies;
  if (!host_device || !fills_kernel_built()) { groups &= ~(uint32_t)built_group::derived; }
  if (!copies) { groups &= ~(uint32_t)built_group::input_copies; }
  if (!singletons_kernel_built()) { groups &= ~(uint32_t)built_group::singletons; }
  if (!fold_kernel_built()) { groups &= ~(uint32_t)built_group::activities; }
  return groups;
}

state_build_bytes_t state_build_bytes(int32_t nrows,
                                      int32_t ncols,
                                      int64_t nnz,
                                      memory_path_t path,
                                      const build_variants_t& variants,
                                      bool filters)
{
  return bytes_of(make_plan(nrows, ncols, nnz, path, variants, filters));
}

bool build_state(context_t& context,
                 const model_t& model,
                 const tolerances_t& tol,
                 const state_options_t& options,
                 const build_variants_t& variants,
                 built_arrays_t& out,
                 state_build_report_t& report,
                 filter_job_t* filters,
                 const device_inputs_t* inputs)
{
  using id_t         = image_array_t;
  memory_path_t path = context.resolve(options.memory_path);
  bool preloaded     = inputs != nullptr && path == memory_path_t::pinned &&
                   inputs->nrows == model.nrows && inputs->ncols == model.ncols &&
                   inputs->nnz == model.nnz();
  image_memory_t& mem = context.memory(path);
  plan_t plan =
    make_plan(model.nrows, model.ncols, model.nnz(), path, variants, filters != nullptr);
  if (filters != nullptr) { filters->delivered = false; }
  state_build_bytes_t planned = bytes_of(plan);
  gprs_assert(out.groups == 0);
  gprs_assert(path != memory_path_t::managed ||
              strcmp(out.csr.start.memory().name(), "managed") == 0);
  gprs_assert(plan.transpose != transpose_t::cusparse || model.nnz() <= INT32_MAX);

  report.memory_path          = path;
  report.fallback             = fallback_t::none;
  report.device_bytes_planned = planned.peak;
  if (options.byte_budget != 0 && planned.peak > (size_t)options.byte_budget) {
    report.fallback = fallback_t::byte_budget;
    return false;
  }
  // The handle is made at its first use, and its seconds are the context's, not the build's.
  if (plan.run_transpose && plan.transpose == transpose_t::cusparse) { context.cusparse_handle(); }

  // Landing: the host arrays of the delivered groups, made as host_arrays says. The first
  // touch of their pages is in here wherever the host makes the pages.
  clock_type::time_point landing_begin = clock_type::now();
  bool fill = path == memory_path_t::pinned && options.host_arrays == host_arrays_t::zero_filled;
  bool prefault = path == memory_path_t::pinned && options.host_arrays == host_arrays_t::prefault;
  int64_t host_bytes = 0;
  try {
    for_each_built_array(out, [&](image_array_t id, auto& array) {
      role_t role = plan.role_of(id);
      if (role != role_t::output && role != role_t::copy_target) { return; }
      size_t n = plan.length(id);
      gprs_assert(sizeof(array[0]) == layout_of(id).element_bytes);
      if (fill) {
        array.resize(n);
      } else {
        array.resize_for_overwrite(n);
      }
      if (prefault) { create_pages(array.data(), n * sizeof(array[0])); }
      host_bytes += (int64_t)(n * sizeof(array[0]));
    });
  } catch (const std::bad_alloc&) {
    clear(out);
    report.fallback = fallback_t::host_memory;
    return false;
  }
  // The arrays that take the results of the device are known: the transfer layer makes their
  // pages and locks them beside the upload and the kernels.
  if (path == memory_path_t::pinned && options.host_arrays != host_arrays_t::locked) {
    transfer_t& link = context.transfer();
    for_each_built_array(out, [&](image_array_t id, auto& array) {
      role_t role = plan.role_of(id);
      if (role != role_t::output && role != role_t::copy_target) { return; }
      link.expect(array.data(), array.size() * sizeof(array[0]), fill || prefault);
    });
    // Behind them the rest of the block of the state, which the host writes after the build.
    void* block        = nullptr;
    size_t block_bytes = 0;
    if (out.csr.start.memory().hint_block(block, block_bytes)) {
      link.make_pages(block, block_bytes);
    }
  }
  report.seconds_landing = seconds_since(landing_begin);
  report.host_bytes      = host_bytes;

  build_t b(context, mem, plan);
  image_counters_t counters_begin = mem.counters();
  bool begun                      = false;
  // The calls of the runtime that allocate and free for the start filters: their seconds are
  // the filters'.
  double filter_alloc = 0., filter_free = 0.;
  try {
    // The one block of a build holds its device blocks: on the managed path the arrays of the
    // state are counted in the plan and are no part of it.
    size_t block_bytes = planned.peak - (path == memory_path_t::managed ? planned.outputs : 0);
    if (!mem.begin_build(block_bytes, variants.device_blocks)) {
      throw build_failure_t{fallback_t::device_memory};
    }
    begun = true;

    // Upload: the inputs, as copies in device blocks.
    {
      interval_t interval(mem);
      int64_t uploaded = 0;
      for_each_model_input(model, [&](image_array_t id, const auto& host) {
        if (plan.role_of(id) != role_t::input) { return; }
        gprs_assert(host.size() == plan.length(id));
        if (preloaded) {
          b.device[(int)id] = (void*)preloaded_input(*inputs, id);
          return;
        }
        input_view_t view;
        view.host  = host.data();
        view.bytes = host.size() * sizeof(host[0]);
        if (!mem.view_input(b.stream, view)) { throw build_failure_t{fallback_t::device_memory}; }
        b.device[(int)id] = (void*)view.device;
        uploaded += (int64_t)view.bytes;
      });
      b.link.wait_uploads();
      b.wait();
      report.seconds_upload = interval.seconds();
      report.bytes_uploaded = uploaded;
    }

    // The outputs and the blocks that live for the whole build.
    for_each_built_array(out, [&](image_array_t id, auto& array) {
      role_t role = plan.role_of(id);
      if (role == role_t::output ||
          (role == role_t::copy_target && path == memory_path_t::managed)) {
        shared_array_t& shared = b.shared[(int)id];
        shared.host            = array.data();
        shared.bytes           = array.size() * sizeof(array[0]);
        if (!mem.attach(shared)) { throw build_failure_t{fallback_t::device_memory}; }
        if (role == role_t::output) { b.device[(int)id] = shared.device; }
      } else if (role == role_t::device_only) {
        b.allocate(id);
      }
    });
    if (plan.run_counts) {
      b.allocate(id_t::csc_start_d);
      b.allocate(id_t::csc_size_d);
    }
    // The managed arrays need room on the device beside the blocks, those included that the
    // phases still ask the runtime for.
    size_t later =
      variants.device_blocks == device_blocks_t::per_array ? planned.scratch + planned.library : 0;
    if (!mem.attached_fit(later)) { throw build_failure_t{fallback_t::device_memory}; }
    if (variants.poison) {
      // No part of a column of the report: a test aid.
      for (int k = 0; k < image_arrays; ++k) {
        role_t role = plan.role[k];
        if (role == role_t::output || role == role_t::device_only) {
          memset_async(b, b.device[k], 0xff, plan.bytes((image_array_t)k));
        } else if (role == role_t::copy_target && path == memory_path_t::managed) {
          memset_async(b, b.shared[k].device, 0xff, b.shared[k].bytes);
        }
      }
      b.wait();
    }

    // The kernels.
    {
      interval_t interval(mem);
      size_t temporaries = mem.mark();
      if (plan.run_transpose) {
        if (plan.transpose == transpose_t::cusparse) {
          transpose_cusparse(b);
        } else if (plan.wide) {
          transpose_sort<uint64_t>(b);
        } else {
          transpose_sort<uint32_t>(b);
        }
      } else if (plan.run_counts) {
        count_columns(b);
      }
      if (plan.run_locks) { count_locks(b, variants.lock_adds); }
      if (plan.singleton_map) {
        launch_singletons(b.stream,
                          plan.nrows,
                          plan.ncols,
                          b.at<int32_t>(id_t::csc_size_d),
                          b.at<int64_t>(id_t::csc_start_d),
                          b.at<int32_t>(id_t::csc_index),
                          b.at<int32_t>(id_t::row_singletons));
      }
      bool store_fault =
        variants.fault == fault_t::reverse_column && (plan.groups & built_group::column_store);
      bool lock_fault = variants.fault == fault_t::drop_lock && (plan.groups & built_group::locks);
      if ((store_fault || lock_fault) && plan.ncols > 0) {
        fault_kernel<<<1, 1, 0, b.stream>>>(variants.fault,
                                            plan.ncols,
                                            b.at<int64_t>(id_t::csc_start_d),
                                            b.at<int32_t>(id_t::csc_index),
                                            b.at<double>(id_t::csc_value),
                                            b.at<int64_t>(id_t::csc_twin),
                                            b.at<int64_t>(id_t::csr_twin),
                                            b.at<int32_t>(id_t::up_locks));
      }
      // The temporaries of the transpose make room for those of the fold.
      b.wait();
      mem.release_to(temporaries);

      if (plan.run_fold) {
        // The scratch lives until the stream has run the fold: launch_fold() waits only for its
        // read-back of the class counts.
        void* scratch          = b.allocate(id_t::fold_scratch);
        build_variants_t folds = variants;
        folds.singletons       = plan.in_fold ? singletons_t::in_fold : singletons_t::column_map;
        launch_fold(b.stream,
                    plan.nrows,
                    plan.nnz,
                    b.at<int64_t>(id_t::in_row_start),
                    b.at<int32_t>(id_t::in_col),
                    b.at<double>(id_t::in_value),
                    b.at<double>(id_t::in_col_lower),
                    b.at<double>(id_t::in_col_upper),
                    tol,
                    b.at<int32_t>(id_t::csc_size_d),
                    activity_out(b, id_t::min_hi),
                    activity_out(b, id_t::max_hi),
                    plan.in_fold ? b.at<int32_t>(id_t::row_singletons) : nullptr,
                    scratch,
                    plan.fold_scratch,
                    folds);
      }
      if (plan.run_fills) {
        launch_fills(b.stream,
                     plan.nrows,
                     plan.ncols,
                     b.at<int64_t>(id_t::in_row_start),
                     b.at<int32_t>(id_t::csc_size_d),
                     derived_out(b));
      }
      // The two faults whose launch functions take no variants are planted after the launches.
      if (variants.fault == fault_t::singleton_plus_one &&
          (plan.groups & built_group::singletons) && plan.nrows > 0) {
        singleton_fault_kernel<<<1, 1, 0, b.stream>>>(b.at<int32_t>(id_t::row_singletons));
      }
      if (variants.fault == fault_t::fill_wrong_constant && plan.run_fills && plan.ncols > 0) {
        fill_fault_kernel<<<blocks_for(plan.ncols), block_dim, 0, b.stream>>>(
          plan.ncols, b.at<double>(id_t::implied_lower));
      }
      b.wait();
      mem.release_to(temporaries);
      report.seconds_device = interval.seconds();
    }

    // Download. The arrays that no kernel writes are copied out of their blocks: the first
    // ncols elements of the two device-only blocks, and the copies of the input. Then every
    // output is brought to the host: a copy on the pinned path, the wait on the managed path.
    // The copies are issued here, where every array of the state is final, and the kernels of
    // the start filters run beside them where the transfer layer has a stream of its own.
    {
      interval_t interval(mem);
      int64_t downloaded = 0;
      for_each_built_array(out, [&](image_array_t id, auto& array) {
        role_t role  = plan.role_of(id);
        size_t bytes = array.size() * sizeof(array[0]);
        if (role == role_t::copy_target) {
          mem.copy_out(b.stream, b.device[(int)layout_of(id).source], array.data(), bytes);
        } else if (role == role_t::output) {
          mem.host_access(b.stream, b.shared[(int)id], access_t::read);
        } else {
          return;
        }
        if (path == memory_path_t::pinned) { downloaded += (int64_t)bytes; }
      });
      if (variants.managed_prefetch) {
        for (const shared_array_t& shared : b.shared) {
          mem.prefetch_to_host(b.stream, shared);
        }
      }
      report.seconds_download = interval.seconds();
      report.bytes_downloaded = downloaded;
    }

    if (plan.run_filters) {
      image_counters_t before = mem.counters();
      run_filters(b, tol, *filters);
      image_counters_t after = mem.counters();
      filter_alloc           = after.seconds_alloc - before.seconds_alloc;
      filter_free            = after.seconds_free - before.seconds_free;
    }
    b.wait_results();
    b.wait();
    report.seconds_download += b.seconds_results;
  } catch (const build_failure_t& failure) {
    // The failed allocation stays the last error of the thread until it is read; what was
    // launched has to end before its memory goes back, and what was locked is unlocked.
    cudaGetLastError();
    CUDA_CHECK(cudaStreamSynchronize(b.stream));
    cudaGetLastError();
    b.link.wait_results();
    b.link.release_locks(true);
    for (shared_array_t& shared : b.shared) {
      mem.detach(shared);
    }
    if (begun) { mem.end_build(); }
    clear(out);
    if (filters != nullptr) {
      filters->filters   = start_filters_t();
      filters->delivered = false;
    }
    gprs_assert(mem.device_bytes_now() == 0);
    report.fallback          = failure.reason;
    report.library_bytes     = (int64_t)b.library_bytes;
    report.device_bytes_peak = (int64_t)mem.device_bytes_peak();
    return false;
  }

  for (shared_array_t& shared : b.shared) {
    mem.detach(shared);
  }
  mem.end_build();
  gprs_assert(mem.device_bytes_now() == 0);
  image_counters_t counters_end = mem.counters();
  report.seconds_device_alloc =
    counters_end.seconds_alloc - counters_begin.seconds_alloc - filter_alloc;
  report.seconds_device_free =
    counters_end.seconds_free - counters_begin.seconds_free - filter_free;
  report.device_bytes_peak = (int64_t)mem.device_bytes_peak();
  report.library_bytes     = (int64_t)b.library_bytes;
  gprs_assert(mem.device_bytes_peak() <= planned.peak);
  out.groups = plan.groups;
  return true;
}

}  // namespace device
}  // namespace gprs
