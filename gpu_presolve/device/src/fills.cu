/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The constants and the derived sizes of a state on the device (section 4.8 of the M2 spec):
// two maps, one over the rows and one over the columns, in which a thread writes its own
// elements. No atomic and no sum.

#include "kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace gprs {
namespace device {

namespace {

#define GPRS_FILLS_CUDA(call)                               \
  do {                                                      \
    cudaError_t cuda_status_ = (call);                      \
    if (cuda_status_ != cudaSuccess) {                      \
      fprintf(stderr,                                       \
              "gprs device fills: %s failed: %s (%s:%d)\n", \
              #call,                                        \
              cudaGetErrorString(cuda_status_),             \
              __FILE__,                                     \
              __LINE__);                                    \
      abort();                                              \
    }                                                       \
  } while (0)

constexpr int32_t block_dim = 256;

// A row right after the build: it owns exactly its entries, is alive and has not changed.
__global__ void row_fills_kernel(int64_t nrows,
                                 const int64_t* row_start,
                                 int32_t* csr_size,
                                 int32_t* csr_used,
                                 int32_t* csr_capacity,
                                 int32_t* row_free_size,
                                 uint8_t* row_alive,
                                 uint32_t* row_version)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i >= nrows) { return; }
  int32_t size     = (int32_t)(row_start[i + 1] - row_start[i]);
  csr_size[i]      = size;
  csr_used[i]      = size;
  csr_capacity[i]  = size;
  row_free_size[i] = size;
  row_alive[i]     = 1;
  row_version[i]   = 0;
}

// A column right after the build: it owns exactly its entries, is live and has no implied bound.
__global__ void column_fills_kernel(int64_t ncols,
                                    const int32_t* csc_size_d,
                                    int32_t* csc_used,
                                    int32_t* csc_capacity,
                                    col_status_t* col_status,
                                    double* implied_lower,
                                    double* implied_upper,
                                    int32_t* implied_lower_row,
                                    int32_t* implied_upper_row,
                                    uint32_t* implied_lower_version,
                                    uint32_t* implied_upper_version)
{
  int64_t j = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (j >= ncols) { return; }
  int32_t size             = csc_size_d[j];
  csc_used[j]              = size;
  csc_capacity[j]          = size;
  col_status[j]            = col_status_t::live;
  implied_lower[j]         = -inf;
  implied_upper[j]         = inf;
  implied_lower_row[j]     = -1;
  implied_upper_row[j]     = -1;
  implied_lower_version[j] = 0;
  implied_upper_version[j] = 0;
}

}  // namespace

bool fills_kernel_built() { return true; }

void launch_fills(void* stream_handle,
                  int32_t nrows,
                  int32_t ncols,
                  const int64_t* row_start,
                  const int32_t* csc_size_d,
                  const derived_out_t& out)
{
  cudaStream_t stream = (cudaStream_t)stream_handle;
  if (nrows > 0) {
    int64_t blocks = ((int64_t)nrows + block_dim - 1) / block_dim;
    row_fills_kernel<<<(unsigned)blocks, block_dim, 0, stream>>>(nrows,
                                                                 row_start,
                                                                 out.csr_size,
                                                                 out.csr_used,
                                                                 out.csr_capacity,
                                                                 out.row_free_size,
                                                                 out.row_alive,
                                                                 out.row_version);
  }
  if (ncols > 0) {
    int64_t blocks = ((int64_t)ncols + block_dim - 1) / block_dim;
    column_fills_kernel<<<(unsigned)blocks, block_dim, 0, stream>>>(ncols,
                                                                    csc_size_d,
                                                                    out.csc_used,
                                                                    out.csc_capacity,
                                                                    out.col_status,
                                                                    out.implied_lower,
                                                                    out.implied_upper,
                                                                    out.implied_lower_row,
                                                                    out.implied_upper_row,
                                                                    out.implied_lower_version,
                                                                    out.implied_upper_version);
  }
  GPRS_FILLS_CUDA(cudaGetLastError());
}

}  // namespace device
}  // namespace gprs
