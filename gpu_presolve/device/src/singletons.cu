/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The singleton counts of the rows on the device (section 4.5 of the M2 spec), in the form
// singletons_t::column_map. The form in_fold is a part of the fold (fold.cuh).

#include "kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace gprs {
namespace device {

namespace {

#define GPRS_SINGLETONS_CUDA(call)                               \
  do {                                                           \
    cudaError_t cuda_status_ = (call);                           \
    if (cuda_status_ != cudaSuccess) {                           \
      fprintf(stderr,                                            \
              "gprs device singletons: %s failed: %s (%s:%d)\n", \
              #call,                                             \
              cudaGetErrorString(cuda_status_),                  \
              __FILE__,                                          \
              __LINE__);                                         \
      abort();                                                   \
    }                                                            \
  } while (0)

constexpr int32_t block_dim = 256;

// One thread per column. Only a column with one entry adds, one integer atomic at the row of its
// entry: an integer sum, the same in any order.
__global__ void singletons_kernel(int64_t ncols,
                                  const int32_t* csc_size_d,
                                  const int64_t* csc_start_d,
                                  const int32_t* csc_index,
                                  int32_t* row_singletons)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j < ncols && csc_size_d[j] == 1) { atomicAdd(&row_singletons[csc_index[csc_start_d[j]]], 1); }
}

}  // namespace

bool singletons_kernel_built() { return true; }

void launch_singletons(void* stream_handle,
                       int32_t nrows,
                       int32_t ncols,
                       const int32_t* csc_size_d,
                       const int64_t* csc_start_d,
                       const int32_t* csc_index,
                       int32_t* row_singletons)
{
  if (nrows == 0) { return; }
  cudaStream_t stream = (cudaStream_t)stream_handle;
  GPRS_SINGLETONS_CUDA(cudaMemsetAsync(row_singletons, 0, (size_t)nrows * sizeof(int32_t), stream));
  if (ncols == 0) { return; }
  int64_t blocks = ((int64_t)ncols + block_dim - 1) / block_dim;
  singletons_kernel<<<(unsigned)blocks, block_dim, 0, stream>>>(
    ncols, csc_size_d, csc_start_d, csc_index, row_singletons);
  GPRS_SINGLETONS_CUDA(cudaGetLastError());
}

}  // namespace device
}  // namespace gprs
