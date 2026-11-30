/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device context: everything of the device that outlives one presolve call.
// Plain C++: no CUDA type.

#pragma once

#include <gprs/device/memory.hpp>
#include <gprs/device/transfer.hpp>
#include <gprs/presolve.hpp>

#include <cstddef>
#include <string>

namespace gprs {
namespace device {

struct context_options_t {
  int device = -1;  // CUDA device ordinal; -1: the current device of the calling thread
};

struct context_info_t {
  std::string gpu_name;
  size_t gpu_memory_bytes    = 0;
  int cuda_runtime_version   = 0;
  int cub_version            = 0;
  bool direct_managed_access = false;  // the attribute that memory_path_t::automatic reads
  double context_seconds     = 0;      // first CUDA call to a usable stream
  double warm_up_seconds     = 0;      // 0 until a warm-up ran (the device source's task)
  // The arithmetic self-test at context creation; false until that test is in the tree.
  bool self_test_ran = false;
  // 0 until the first use of the cuSPARSE transpose, which makes the handle.
  int cusparse_version    = 0;
  double cusparse_seconds = 0;
};

// The stream, the library handles (made at their first use) and the memory of both paths. An
// object that a caller owns and hands in: no hidden global. One call at a time. Not copyable.
// A state whose arrays are on a resource of this context is destroyed before the context.
class context_t {
 public:
  explicit context_t(const context_options_t& options = context_options_t());
  ~context_t();
  context_t(const context_t&)            = delete;
  context_t& operator=(const context_t&) = delete;

  const context_info_t& info() const;
  // pinned or managed for a value of the option; automatic by the device attribute: managed
  // when the host reaches managed memory of the device directly, pinned otherwise.
  memory_path_t resolve(memory_path_t path) const;
  // The memory of the path resolve(path).
  image_memory_t& memory(memory_path_t path);
  // The stream of the context, a cudaStream_t.
  void* stream() const;
  // The transfer layer: how arrays cross between host and device memory in a call.
  transfer_t& transfer();
  // The cuSPARSE handle on that stream, a cusparseHandle_t; made at its first use.
  void* cusparse_handle();
  // Device memory in use on the GPU, by every process. Callable from another thread.
  size_t device_used_bytes() const;

 private:
  struct impl_t;
  impl_t* impl;
};

}  // namespace device
}  // namespace gprs
