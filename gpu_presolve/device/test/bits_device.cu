/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device side of the bit test: the kernels that run the shared value functions. The build
// compiles this file several times with different options (CMakeLists.txt); the host code in
// it does no arithmetic.

#include "../../src/arithmetic_self_test.hpp"
#include "bits_cases.hpp"
#include "bits_sides.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#ifndef GPRS_BITS_DEVICE
#define GPRS_BITS_DEVICE "device"
#endif

namespace gprs {
namespace bits {

namespace {

void check(cudaError_t code, const char* what)
{
  if (code == cudaSuccess) { return; }
  std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(code));
  std::abort();
}

template <typename T>
struct buffer_t {
  T* data      = nullptr;
  size_t count = 0;

  explicit buffer_t(size_t n) : count(n)
  {
    check(cudaMalloc((void**)&data, (n > 0 ? n : 1) * sizeof(T)), "cudaMalloc");
  }
  buffer_t(const buffer_t&)            = delete;
  buffer_t& operator=(const buffer_t&) = delete;
  ~buffer_t() { cudaFree(data); }

  void upload(const T* from)
  {
    if (count > 0) {
      check(cudaMemcpy(data, from, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
  }
  void download(T* to) const
  {
    if (count > 0) {
      check(cudaMemcpy(to, data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    }
  }
};

void finish(const char* what)
{
  check(cudaGetLastError(), what);
  check(cudaDeviceSynchronize(), what);
}

__global__ void eval_kernel(
  int fn, tolerances_t tol, const double* in, int n_in, int n_out, int64_t n, uint64_t* out)
{
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  double x[max_in];
  uint64_t y[max_out];
  for (int k = 0; k < max_in; ++k) {
    x[k] = k < n_in ? in[i * n_in + k] : 0.;
  }
  for (int k = 0; k < max_out; ++k) {
    y[k] = 0;
  }
  eval(fn, tol, x, y);
  for (int k = 0; k < n_out; ++k) {
    out[i * n_out + k] = y[k];
  }
}

__global__ void fold_one_thread_kernel(tolerances_t tol,
                                       int32_t nrows,
                                       const int64_t* row_start,
                                       const int32_t* index,
                                       const double* value,
                                       const double* col_lower,
                                       const double* col_upper,
                                       dd_t* scratch,
                                       fold_out_t* min_out,
                                       fold_out_t* max_out)
{
  int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= nrows) { return; }
  int64_t begin = row_start[row];
  int32_t n     = (int32_t)(row_start[row + 1] - begin);
  fold_side_t min_side, max_side;
  fold_row_one_thread(index + begin,
                      value + begin,
                      n,
                      col_lower,
                      col_upper,
                      tol,
                      scratch + (size_t)row * 2 * max_activity_lanes,
                      min_side,
                      max_side);
  min_out[row] = fold_out(min_side);
  max_out[row] = fold_out(max_side);
}

// Lane `from` into lane `to` of one side of a row.
__device__ inline void merge_lane(double* hi,
                                  double* lo,
                                  double* max_term,
                                  int64_t* inf_rank,
                                  int32_t* inf_count,
                                  uint32_t* terms,
                                  int32_t to,
                                  int32_t from)
{
  dd_t merged   = dd_add(dd_t{hi[to], lo[to]}, dd_t{hi[from], lo[from]});
  hi[to]        = merged.hi;
  lo[to]        = merged.lo;
  max_term[to]  = max_term[from] > max_term[to] ? max_term[from] : max_term[to];
  inf_rank[to]  = inf_rank[to] + inf_rank[from];
  inf_count[to] = inf_count[to] + inf_count[from];
  terms[to]     = terms[to] + terms[from];
}

// One block of max_activity_lanes threads per row. Thread l adds the terms of lane l; the tree
// of numerics.hpp is walked by the block, one level between two barriers. The lanes are kept as
// plain doubles: a shared array of dd_t is refused (its members have initialisers).
__global__ void fold_thread_group_kernel(tolerances_t tol,
                                         const int64_t* row_start,
                                         const int32_t* index,
                                         const double* value,
                                         const double* col_lower,
                                         const double* col_upper,
                                         fold_out_t* min_out,
                                         fold_out_t* max_out)
{
  __shared__ double hi[2][max_activity_lanes];
  __shared__ double lo[2][max_activity_lanes];
  __shared__ double max_term[2][max_activity_lanes];
  __shared__ int64_t inf_rank[2][max_activity_lanes];
  __shared__ int32_t inf_count[2][max_activity_lanes];
  __shared__ uint32_t terms[2][max_activity_lanes];

  int32_t row   = blockIdx.x;
  int32_t l     = threadIdx.x;
  int64_t begin = row_start[row];
  int32_t n     = (int32_t)(row_start[row + 1] - begin);
  int32_t lanes = activity_lanes(n);

  fold_side_t side[2];
  if (l < lanes) {
    for (int32_t k = l; k < n; k += lanes) {
      int32_t j = index[begin + k];
      fold_entry(side[0],
                 side[0].sum,
                 side[1],
                 side[1].sum,
                 value[begin + k],
                 col_lower[j],
                 col_upper[j],
                 k,
                 tol);
    }
  }
  for (int32_t s = 0; s < 2; ++s) {
    hi[s][l]        = side[s].sum.hi;
    lo[s][l]        = side[s].sum.lo;
    max_term[s][l]  = side[s].max_term;
    inf_rank[s][l]  = side[s].inf_rank;
    inf_count[s][l] = side[s].inf_count;
    terms[s][l]     = side[s].terms;
  }
#ifdef GPRS_BITS_WRONG_FOLD
  // The wrong fold (bits_fold.hpp): thread 0 merges the lanes one after the other.
  __syncthreads();
  if (l == 0) {
    for (int32_t from = 1; from < lanes; ++from) {
      for (int32_t s = 0; s < 2; ++s) {
        merge_lane(hi[s], lo[s], max_term[s], inf_rank[s], inf_count[s], terms[s], 0, from);
      }
    }
  }
#else
  for (int32_t off = lanes / 2; off > 0; off /= 2) {
    __syncthreads();
    if (l < off) {
      for (int32_t s = 0; s < 2; ++s) {
        merge_lane(hi[s], lo[s], max_term[s], inf_rank[s], inf_count[s], terms[s], l, l + off);
      }
    }
  }
#endif
  if (l == 0) {
    for (int32_t s = 0; s < 2; ++s) {
      fold_side_t total;
      total.sum                         = dd_t{hi[s][0], lo[s][0]};
      total.max_term                    = max_term[s][0];
      total.inf_rank                    = inf_rank[s][0];
      total.inf_count                   = inf_count[s][0];
      total.terms                       = terms[s][0];
      (s == 0 ? min_out : max_out)[row] = fold_out(total);
    }
  }
}

__global__ void self_test_kernel(const double* in, uint64_t* results, uint32_t* failed)
{
  self_test_compute(in, results);
  *failed = arithmetic_self_test(in);
}

}  // namespace

const char* device_variant() { return GPRS_BITS_DEVICE; }

std::string device_description()
{
  int device = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  cudaDeviceProp prop;
  check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  int runtime = 0;
  check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
  char text[512];
  std::snprintf(text,
                sizeof(text),
                "%s, compute capability %d.%d, CUDA runtime %d, nvcc %d.%d.%d",
                prop.name,
                prop.major,
                prop.minor,
                runtime,
                __CUDACC_VER_MAJOR__,
                __CUDACC_VER_MINOR__,
                __CUDACC_VER_BUILD__);
  return text;
}

void device_eval(int fn, const tolerances_t& tol, const double* in, int64_t n, uint64_t* out)
{
  if (n == 0) { return; }
  int n_in = info(fn).n_in, n_out = info(fn).n_out;
  buffer_t<double> d_in((size_t)n * n_in);
  buffer_t<uint64_t> d_out((size_t)n * n_out);
  d_in.upload(in);
  const int threads = 256;
  eval_kernel<<<(unsigned)((n + threads - 1) / threads), threads>>>(
    fn, tol, d_in.data, n_in, n_out, n, d_out.data);
  finish("eval_kernel");
  d_out.download(out);
}

void device_fold(fold_form_t form,
                 const fold_rows_t& rows,
                 const tolerances_t& tol,
                 fold_out_t* min_out,
                 fold_out_t* max_out)
{
  if (rows.nrows == 0) { return; }
  int64_t nnz = rows.nnz();
  std::vector<int32_t> index(nnz);
  std::iota(index.begin(), index.end(), 0);
  buffer_t<int64_t> d_start((size_t)rows.nrows + 1);
  buffer_t<int32_t> d_index(nnz);
  buffer_t<double> d_value(nnz), d_lower(nnz), d_upper(nnz);
  buffer_t<fold_out_t> d_min(rows.nrows), d_max(rows.nrows);
  d_start.upload(rows.row_start);
  d_index.upload(index.data());
  d_value.upload(rows.value);
  d_lower.upload(rows.col_lower);
  d_upper.upload(rows.col_upper);
  if (form == fold_form_t::one_thread) {
    buffer_t<dd_t> d_scratch((size_t)rows.nrows * 2 * max_activity_lanes);
    const int threads = 64;
    fold_one_thread_kernel<<<(unsigned)((rows.nrows + threads - 1) / threads), threads>>>(
      tol,
      rows.nrows,
      d_start.data,
      d_index.data,
      d_value.data,
      d_lower.data,
      d_upper.data,
      d_scratch.data,
      d_min.data,
      d_max.data);
    finish("fold_one_thread_kernel");
  } else {
    fold_thread_group_kernel<<<(unsigned)rows.nrows, max_activity_lanes>>>(tol,
                                                                           d_start.data,
                                                                           d_index.data,
                                                                           d_value.data,
                                                                           d_lower.data,
                                                                           d_upper.data,
                                                                           d_min.data,
                                                                           d_max.data);
    finish("fold_thread_group_kernel");
  }
  d_min.download(min_out);
  d_max.download(max_out);
}

uint32_t device_self_test(uint64_t* results)
{
  double in[self_test_inputs];
  self_test_fill_inputs(in);
  buffer_t<double> d_in(self_test_inputs);
  buffer_t<uint64_t> d_results(self_test_results);
  buffer_t<uint32_t> d_failed(1);
  d_in.upload(in);
  self_test_kernel<<<1, 1>>>(d_in.data, d_results.data, d_failed.data);
  finish("self_test_kernel");
  d_results.download(results);
  uint32_t failed = 0;
  d_failed.download(&failed);
  return failed;
}

}  // namespace bits
}  // namespace gprs
