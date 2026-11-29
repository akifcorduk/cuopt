/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// y = A * x for x = (1, ..., 1) with cusparseSpMV, as a bench function on the device context:
// plain double sums in the order of the library. It is only timed: cuSPARSE's product cannot
// give the lane fold of the engine and is no replacement for it. Plain C++ on the CUDA runtime
// and cuSPARSE; the device library has no part in it but the stream and the handle of the
// context.

#pragma once

#include <gprs/assert.hpp>
#include <gprs/device/context.hpp>
#include <gprs/state.hpp>

#include <cuda_runtime.h>
#include <cusparse.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace gprs {
namespace device {

struct spmv_timing_t {
  double upload_seconds   = 0;  // the matrix with 32-bit row starts, and the vector of ones
  double setup_seconds    = 0;  // descriptors, buffer, cusparseSpMV_preprocess
  double first_seconds    = 0;
  double min_seconds      = 0;
  double download_seconds = 0;
  size_t buffer_bytes     = 0;
  int repetitions         = 0;
};

namespace spmv_detail {

inline void check(int status, const char* call, const char* text)
{
  if (status == 0) { return; }
  fprintf(stderr, "spmv_ones: %s failed: %s\n", call, text);
  abort();
}

template <typename T>
T* device_copy(const std::vector<T>& host, cudaStream_t stream)
{
  void* block        = nullptr;
  size_t bytes       = (host.size() > 0 ? host.size() : 1) * sizeof(T);
  cudaError_t status = cudaMalloc(&block, bytes);
  check((int)status, "cudaMalloc", cudaGetErrorString(status));
  if (!host.empty()) {
    status =
      cudaMemcpyAsync(block, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream);
    check((int)status, "cudaMemcpyAsync", cudaGetErrorString(status));
  }
  return (T*)block;
}

// The seconds since the last call; the stream is idle when the clock is read.
struct lap_t {
  cudaStream_t stream;
  std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();

  double lap()
  {
    cudaError_t status = cudaStreamSynchronize(stream);
    check((int)status, "cudaStreamSynchronize", cudaGetErrorString(status));
    auto now       = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(now - last).count();
    last           = now;
    return seconds;
  }
};

}  // namespace spmv_detail

// CUSPARSE_SPMV_CSR_ALG2 when deterministic and the default algorithm otherwise. The nonzeros
// must fit an int.
inline void spmv_ones(context_t& context,
                      const model_t& model,
                      int repetitions,
                      bool deterministic,
                      std::vector<double>& y,
                      spmv_timing_t& timing)
{
  using spmv_detail::check;
  gprs_assert(model.nnz() <= INT32_MAX);
  cudaStream_t stream     = (cudaStream_t)context.stream();
  cusparseHandle_t handle = (cusparseHandle_t)context.cusparse_handle();
  size_t nrows = model.nrows, ncols = model.ncols, nnz = model.nnz();
  timing = spmv_timing_t();

  spmv_detail::lap_t lap{stream};
  std::vector<int32_t> row_start32(model.row_start.begin(), model.row_start.end());
  std::vector<double> ones(ncols, 1.);
  std::vector<double> zeros(nrows, 0.);
  int32_t* row_start    = spmv_detail::device_copy(row_start32, stream);
  int32_t* col          = spmv_detail::device_copy(model.col_index, stream);
  double* value         = spmv_detail::device_copy(model.value, stream);
  double* x             = spmv_detail::device_copy(ones, stream);
  double* product       = spmv_detail::device_copy(zeros, stream);
  timing.upload_seconds = lap.lap();

  cusparseSpMatDescr_t matrix;
  cusparseDnVecDescr_t vec_x, vec_y;
  cusparseStatus_t status = cusparseCreateCsr(&matrix,
                                              nrows,
                                              ncols,
                                              nnz,
                                              row_start,
                                              col,
                                              value,
                                              CUSPARSE_INDEX_32I,
                                              CUSPARSE_INDEX_32I,
                                              CUSPARSE_INDEX_BASE_ZERO,
                                              CUDA_R_64F);
  check((int)status, "cusparseCreateCsr", cusparseGetErrorString(status));
  status = cusparseCreateDnVec(&vec_x, ncols, x, CUDA_R_64F);
  check((int)status, "cusparseCreateDnVec", cusparseGetErrorString(status));
  status = cusparseCreateDnVec(&vec_y, nrows, product, CUDA_R_64F);
  check((int)status, "cusparseCreateDnVec", cusparseGetErrorString(status));
  double alpha              = 1.;
  double beta               = 0.;
  cusparseSpMVAlg_t method  = deterministic ? CUSPARSE_SPMV_CSR_ALG2 : CUSPARSE_SPMV_ALG_DEFAULT;
  cusparseOperation_t plain = CUSPARSE_OPERATION_NON_TRANSPOSE;
  status                    = cusparseSpMV_bufferSize(
    handle, plain, &alpha, matrix, vec_x, &beta, vec_y, CUDA_R_64F, method, &timing.buffer_bytes);
  check((int)status, "cusparseSpMV_bufferSize", cusparseGetErrorString(status));
  void* buffer            = nullptr;
  cudaError_t cuda_status = cudaMalloc(&buffer, timing.buffer_bytes > 0 ? timing.buffer_bytes : 1);
  check((int)cuda_status, "cudaMalloc", cudaGetErrorString(cuda_status));
  status = cusparseSpMV_preprocess(
    handle, plain, &alpha, matrix, vec_x, &beta, vec_y, CUDA_R_64F, method, buffer);
  check((int)status, "cusparseSpMV_preprocess", cusparseGetErrorString(status));
  timing.setup_seconds = lap.lap();

  timing.repetitions = repetitions;
  for (int k = 0; k < repetitions; ++k) {
    status =
      cusparseSpMV(handle, plain, &alpha, matrix, vec_x, &beta, vec_y, CUDA_R_64F, method, buffer);
    check((int)status, "cusparseSpMV", cusparseGetErrorString(status));
    double seconds = lap.lap();
    if (k == 0) { timing.first_seconds = seconds; }
    if (k == 0 || seconds < timing.min_seconds) { timing.min_seconds = seconds; }
  }

  y.resize(nrows);
  if (nrows > 0) {
    cuda_status =
      cudaMemcpyAsync(y.data(), product, nrows * sizeof(double), cudaMemcpyDeviceToHost, stream);
    check((int)cuda_status, "cudaMemcpyAsync", cudaGetErrorString(cuda_status));
  }
  timing.download_seconds = lap.lap();

  cusparseDestroySpMat(matrix);
  cusparseDestroyDnVec(vec_x);
  cusparseDestroyDnVec(vec_y);
  cudaFree(buffer);
  cudaFree(product);
  cudaFree(x);
  cudaFree(value);
  cudaFree(col);
  cudaFree(row_start);
}

}  // namespace device
}  // namespace gprs
