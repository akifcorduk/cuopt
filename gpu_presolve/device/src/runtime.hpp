/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// What the sources of the context, of the image memory and of the build share. Internal to the
// device library.

#pragma once

#include <gprs/device/memory.hpp>
#include <gprs/device/transfer.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

// Every CUDA error other than a failed allocation ends the process with a message.
#define GPRS_CUDA_CHECK(call)                         \
  do {                                                \
    cudaError_t cuda_status_ = (call);                \
    if (cuda_status_ != cudaSuccess) {                \
      fprintf(stderr,                                 \
              "gprs device: %s failed: %s (%s:%d)\n", \
              #call,                                  \
              cudaGetErrorString(cuda_status_),       \
              __FILE__,                               \
              __LINE__);                              \
      abort();                                        \
    }                                                 \
  } while (0)

namespace gprs {
namespace device {

using clock_type = std::chrono::steady_clock;

inline double seconds_since(clock_type::time_point begin)
{
  return std::chrono::duration<double>(clock_type::now() - begin).count();
}

// The bytes that a device block of `bytes` bytes counts: rounded up to memory_alignment, in the
// image memory and in the size plan of a build alike.
inline size_t image_rounded(size_t bytes)
{
  return (bytes + memory_alignment - 1) / memory_alignment * memory_alignment;
}

// The memory of the device image on one path (pinned or managed) for the CUDA device `device`,
// with the page-locked or the managed resource of its host arrays. On the pinned path every
// array crosses between host and device through `link`. Defined in memory.cu; the context
// owns it and deletes it.
image_memory_t* new_image_memory(memory_path_t path, int device, transfer_t& link);

// The transfer layer of a context: staged until a call begins it. `stream` is the stream of
// the context (a cudaStream_t). Defined in transfer.cu; the context owns it and deletes it.
transfer_t* new_transfer(void* stream, int device);

// The call site of the arithmetic self-test at context creation (amendment AM-44 (d) of the
// GPU plan). True when the test ran; it fails hard on a wrong result. Defined in self_test.cu.
bool arithmetic_self_test();

}  // namespace device
}  // namespace gprs
