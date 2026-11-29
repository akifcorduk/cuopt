/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The fold of both activities in lane order on the device (section 4.6 of the M2 spec): the
// launch function of the kernels of fold.cuh.

#include "fold.cuh"
#include "kernels.hpp"

#include <gprs/assert.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace gprs {
namespace device {

namespace {

#define GPRS_FOLD_CUDA(call)                               \
  do {                                                     \
    cudaError_t cuda_status_ = (call);                     \
    if (cuda_status_ != cudaSuccess) {                     \
      fprintf(stderr,                                      \
              "gprs device fold: %s failed: %s (%s:%d)\n", \
              #call,                                       \
              cudaGetErrorString(cuda_status_),            \
              __FILE__,                                    \
              __LINE__);                                   \
      abort();                                             \
    }                                                      \
  } while (0)

constexpr int32_t block_dim = 256;

int64_t tiles_of(int64_t nrows) { return (nrows + fold::tile_rows - 1) / fold::tile_rows; }

int64_t groups_of(int64_t ntiles)
{
  return (ntiles + fold::tiles_per_group - 1) / fold::tiles_per_group;
}

// The scratch of launch_fold(): the rows per class (int64, row_classes of them, in a slot of 8),
// then as int32 the counts of the groups and of the tiles (row_classes each) and the list of the
// rows by class.
constexpr size_t class_count_slots = 8;

}  // namespace

bool fold_kernel_built() { return true; }

size_t fold_scratch_bytes(int32_t nrows, const build_variants_t&)
{
  if (nrows == 0) { return 0; }
  int64_t ntiles  = tiles_of(nrows);
  int64_t ngroups = groups_of(ntiles);
  return class_count_slots * sizeof(int64_t) +
         ((size_t)(ngroups + ntiles) * fold::row_classes + (size_t)nrows) * sizeof(int32_t);
}

void launch_fold(void* stream_handle,
                 int32_t nrows,
                 int64_t nnz,
                 const int64_t* row_start,
                 const int32_t* col,
                 const double* value,
                 const double* col_lower,
                 const double* col_upper,
                 tolerances_t tol,
                 const int32_t* csc_size_d,
                 activity_out_t min_out,
                 activity_out_t max_out,
                 int32_t* row_singletons,
                 void* scratch,
                 size_t scratch_bytes,
                 const build_variants_t& variants)
{
  bool count_singletons = variants.singletons == singletons_t::in_fold;
  gprs_assert(count_singletons == (row_singletons != nullptr) || nrows == 0);
  gprs_assert(nnz >= 0);
  if (nrows == 0) { return; }
  gprs_assert(scratch_bytes >= fold_scratch_bytes(nrows, variants));
  gprs_assert((uintptr_t)scratch % alignof(int64_t) == 0);
  cudaStream_t stream = (cudaStream_t)stream_handle;

  int64_t ntiles       = tiles_of(nrows);
  int64_t ngroups      = groups_of(ntiles);
  int64_t* class_count = (int64_t*)scratch;
  int32_t* group_count = (int32_t*)(class_count + class_count_slots);
  int32_t* tile_count  = group_count + ngroups * fold::row_classes;
  int32_t* list        = tile_count + ntiles * fold::row_classes;

  // The rows per class, and with them the counts that place a row in the list.
  fold::tile_count_kernel<<<(unsigned)ntiles, fold::tile_rows, 0, stream>>>(
    row_start, nrows, tile_count);
  fold::tile_prefix_kernel<<<(unsigned)ngroups, fold::row_classes, 0, stream>>>(
    ntiles, tile_count, group_count);
  fold::group_prefix_kernel<<<1, fold::row_classes, 0, stream>>>(ngroups, group_count, class_count);
  GPRS_FOLD_CUDA(cudaGetLastError());

  // The one read-back of the fold: the launches below need the sizes of the classes.
  int64_t rows_of_class[fold::row_classes];
  GPRS_FOLD_CUDA(cudaMemcpyAsync(
    rows_of_class, class_count, sizeof(rows_of_class), cudaMemcpyDeviceToHost, stream));
  GPRS_FOLD_CUDA(cudaStreamSynchronize(stream));

  fold::light_plan_t plan;
  plan.classes.class_begin[0] = 0;
  for (int32_t c = 0; c < fold::row_classes; ++c) {
    plan.classes.class_begin[c + 1] = plan.classes.class_begin[c] + rows_of_class[c];
  }
  gprs_assert(plan.classes.class_begin[fold::row_classes] == nrows);
  plan.warp_begin[0] = 0;
  for (int32_t c = 0; c < fold::light_classes; ++c) {
    int64_t rows_per_warp = 32 >> c;
    plan.warp_begin[c + 1] =
      plan.warp_begin[c] + (rows_of_class[c] + rows_per_warp - 1) / rows_per_warp;
  }
  int64_t light_rows = plan.classes.class_begin[fold::light_classes];
  int64_t heavy_rows = rows_of_class[fold::light_classes];

  fold::class_list_kernel<<<(unsigned)ntiles, fold::tile_rows, 0, stream>>>(
    row_start, nrows, tile_count, group_count, plan.classes, list);

  fold::in_t in;
  in.row_start  = row_start;
  in.col        = col;
  in.value      = value;
  in.col_lower  = col_lower;
  in.col_upper  = col_upper;
  in.csc_size_d = count_singletons ? csc_size_d : nullptr;
  in.tol        = tol;
  fold::out_t out;
  out.side[0]        = min_out;
  out.side[1]        = max_out;
  out.row_singletons = count_singletons ? row_singletons : nullptr;
  bool chain         = variants.fault == fault_t::fold_merge_order;

  if (light_rows > 0) {
    if (variants.light_rows == light_rows_t::lane_groups) {
      int64_t warps  = plan.warp_begin[fold::light_classes];
      int64_t blocks = (warps * 32 + block_dim - 1) / block_dim;
      fold::light_groups_kernel<<<(unsigned)blocks, block_dim, 0, stream>>>(
        in, out, plan, list, chain);
    } else {
      int64_t blocks = ((int64_t)nrows + block_dim - 1) / block_dim;
      fold::light_threads_kernel<<<(unsigned)blocks, block_dim, 0, stream>>>(in, out, nrows, chain);
    }
  }
  if (heavy_rows > 0) {
    int64_t first = plan.classes.class_begin[fold::light_classes];
    if (variants.fold_counts == fold_counts_t::tree) {
      fold::heavy_kernel<true>
        <<<(unsigned)heavy_rows, max_activity_lanes, 0, stream>>>(in, out, list, first, chain);
    } else {
      fold::heavy_kernel<false>
        <<<(unsigned)heavy_rows, max_activity_lanes, 0, stream>>>(in, out, list, first, chain);
    }
  }
  GPRS_FOLD_CUDA(cudaGetLastError());
}

}  // namespace device
}  // namespace gprs
