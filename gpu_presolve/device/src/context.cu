/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device context (section 3.4 of the M2 spec): the stream, the library handles and the
// memory of both paths.

#include "runtime.hpp"

#include <gprs/assert.hpp>
#include <gprs/device/context.hpp>

#include <cub/version.cuh>

#include <cusparse.h>

#include <memory>

namespace gprs {
namespace device {

namespace {

#define GPRS_CUSPARSE_CHECK(call)                       \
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

}  // namespace

struct context_t::impl_t {
  int device                = 0;
  cudaStream_t stream       = nullptr;
  cusparseHandle_t cusparse = nullptr;
  context_info_t info;
  std::unique_ptr<transfer_t> link;
  std::unique_ptr<image_memory_t> pinned;
  std::unique_ptr<image_memory_t> managed;
};

context_t::context_t(const context_options_t& options) : impl(new impl_t)
{
  clock_type::time_point begin = clock_type::now();
  if (options.device >= 0) { GPRS_CUDA_CHECK(cudaSetDevice(options.device)); }
  GPRS_CUDA_CHECK(cudaGetDevice(&impl->device));
  GPRS_CUDA_CHECK(cudaStreamCreate(&impl->stream));
  GPRS_CUDA_CHECK(cudaStreamSynchronize(impl->stream));
  impl->info.context_seconds = seconds_since(begin);

  cudaDeviceProp properties;
  GPRS_CUDA_CHECK(cudaGetDeviceProperties(&properties, impl->device));
  impl->info.gpu_name         = properties.name;
  impl->info.gpu_memory_bytes = properties.totalGlobalMem;
  GPRS_CUDA_CHECK(cudaRuntimeGetVersion(&impl->info.cuda_runtime_version));
  impl->info.cub_version = CUB_VERSION;
  int direct             = 0;
  GPRS_CUDA_CHECK(
    cudaDeviceGetAttribute(&direct, cudaDevAttrDirectManagedMemAccessFromHost, impl->device));
  impl->info.direct_managed_access = direct != 0;

  impl->info.self_test_ran = arithmetic_self_test();

  impl->link.reset(new_transfer(impl->stream, impl->device));
  impl->pinned.reset(new_image_memory(memory_path_t::pinned, impl->device, *impl->link));
  impl->managed.reset(new_image_memory(memory_path_t::managed, impl->device, *impl->link));
}

context_t::~context_t()
{
  impl->pinned.reset();
  impl->managed.reset();
  impl->link.reset();
  if (impl->cusparse != nullptr) { GPRS_CUSPARSE_CHECK(cusparseDestroy(impl->cusparse)); }
  GPRS_CUDA_CHECK(cudaStreamDestroy(impl->stream));
  delete impl;
}

const context_info_t& context_t::info() const { return impl->info; }

memory_path_t context_t::resolve(memory_path_t path) const
{
  if (path != memory_path_t::automatic) { return path; }
  return impl->info.direct_managed_access ? memory_path_t::managed : memory_path_t::pinned;
}

image_memory_t& context_t::memory(memory_path_t path)
{
  return resolve(path) == memory_path_t::managed ? *impl->managed : *impl->pinned;
}

void* context_t::stream() const { return impl->stream; }

transfer_t& context_t::transfer() { return *impl->link; }

void* context_t::cusparse_handle()
{
  if (impl->cusparse == nullptr) {
    clock_type::time_point begin = clock_type::now();
    GPRS_CUSPARSE_CHECK(cusparseCreate(&impl->cusparse));
    GPRS_CUSPARSE_CHECK(cusparseSetStream(impl->cusparse, impl->stream));
    impl->info.cusparse_seconds = seconds_since(begin);
    GPRS_CUSPARSE_CHECK(cusparseGetVersion(impl->cusparse, &impl->info.cusparse_version));
  }
  return impl->cusparse;
}

size_t context_t::device_used_bytes() const
{
  size_t free_bytes, total_bytes;
  GPRS_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  return total_bytes - free_bytes;
}

}  // namespace device
}  // namespace gprs
