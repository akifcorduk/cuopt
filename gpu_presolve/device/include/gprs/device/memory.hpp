/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The memory of the device image of a state build, on the two memory paths:
//   pinned   the outputs are device memory, and one copy from the device fills the host array;
//   managed  the host arrays of the state are managed memory that the kernels write in place.
// A kernel takes pointers and lengths and never an owner of memory, every array is asked from
// this interface as an input view, as a device-only block or as a shared array, and the host
// touches a shared array only between host_access() and release(). On the pinned path the
// bytes cross through the transfer layer of the context (gprs/device/transfer.hpp): staged,
// locked, or shared, where the view of an input is the host array itself.
// Plain C++: a stream is a cudaStream_t passed as void*.

#pragma once

#include <gprs/device/variants.hpp>
#include <gprs/memory.hpp>
#include <gprs/presolve.hpp>

#include <cstddef>
#include <cstdint>

namespace gprs {
namespace device {

// A state array that the device fills. `bytes` is the length of the host array, and no kernel
// writes behind it. An array that is longer on the device than in the state (csc_start_d,
// csc_size_d) is not a shared array: it is a device-only block, copied out with copy_out().
struct shared_array_t {
  void* host = nullptr;  // the state's array, on host_arrays()
  // What kernels write: a device block of `bytes` bytes on the pinned path, `host` itself on
  // the managed path. Null while the array is not attached, and for an array of length 0.
  void* device = nullptr;
  size_t bytes = 0;
};

// An array of the caller that kernels only read.
struct input_view_t {
  const void* host = nullptr;
  // Pinned and managed path: a device block that holds a copy.
  const void* device = nullptr;
  size_t bytes       = 0;
};

enum class access_t : uint8_t { read = 1, write = 2, read_write = 3 };

// device_blocks_t is declared in gprs/device/variants.hpp.

// Statistics of an image memory since its context was made; a build reads their differences.
struct image_counters_t {
  // Host seconds in the calls of the CUDA runtime that allocate and that free device memory.
  double seconds_alloc = 0.;
  double seconds_free  = 0.;
  // Those calls.
  int64_t runtime_allocations = 0;
  int64_t runtime_frees       = 0;
  // Device blocks that were given back with a changed guard (set_guards).
  int64_t guard_failures = 0;
};

// The memory of the device image on one memory path. Owned by the context. Every function that
// can fail for lack of memory returns false then and leaves what it was to set null; a length
// of 0 gives a null pointer and true and allocates nothing.
// Device bytes are counted with every block rounded up to memory_alignment, the same in both
// forms of the device memory.
class image_memory_t {
 public:
  virtual ~image_memory_t()          = default;
  virtual memory_path_t path() const = 0;  // pinned or managed, never automatic

  // Starts the device memory of one build; nothing of an earlier build is held. one_block: one
  // allocation of `bytes` from the CUDA runtime, from which every later call of this build is
  // served in the order of the calls; nothing else is asked from the runtime until
  // end_build(), and a call that does not fit what is left of the block fails. per_array:
  // nothing is allocated here, and every later call asks the runtime. Starts the peak of the
  // build at 0.
  virtual bool begin_build(size_t bytes, device_blocks_t blocks) = 0;
  // Gives back everything the build holds on the device: device_bytes_now() is 0 afterwards.
  // The stream must have run everything that touches the blocks.
  virtual void end_build() noexcept = 0;

  // Device memory that the host never reads: sort buffers, flags, the list of rows by class,
  // the library's temporary storage, csc_start_d and csc_size_d.
  virtual bool allocate_device(size_t bytes, void*& block) = 0;
  // The device-only blocks are a stack: release_to(m) gives back those allocated since mark()
  // returned m, so that the temporaries of one phase make room for the next.
  virtual size_t mark() const                   = 0;
  virtual void release_to(size_t mark) noexcept = 0;

  // The resource of the host arrays of a state on this path. It lives as long as the context,
  // so a state on it is destroyed before the context.
  //   pinned:  plain_host_memory(), huge_page_host_memory() with options.huge_pages, or
  //            page-locked host memory (cudaHostAlloc) with host_arrays = locked;
  //   managed: managed memory (cudaMallocManaged) with preferred location device and accessed
  //            by the host.
  // The page-locked and the managed resource honour reserve(): the block of the hint (one
  // page-locked allocation, one managed slab) is asked from the runtime when the first array
  // is made, and an allocation fails when that block cannot be had.
  virtual memory_resource_t& host_arrays(const state_options_t& options) = 0;

  // Gives view.device for view.host and, where the path needs a copy, issues it on the stream.
  // The block goes back with end_build().
  virtual bool view_input(void* stream, input_view_t& view) = 0;
  // Gives a.device for a.host.
  virtual bool attach(shared_array_t& a) = 0;
  // Copies `bytes` bytes of a device block into a host array of the state, on the stream.
  //   pinned: device to host; managed: device to device, into the managed array.
  virtual void copy_out(void* stream, const void* device_block, void* host_array, size_t bytes) = 0;
  // The host is about to touch a.host; valid after the stream is synchronised.
  //   pinned:  read copies device to host on the stream; write copies nothing;
  //   managed: no copy (the block is one); the wait is the caller's stream synchronisation.
  virtual void host_access(void* stream, const shared_array_t& a, access_t mode) = 0;
  // The host is done; the device may touch a.device again.
  //   pinned:  write and read_write copy host to device on the stream; managed: nothing.
  virtual void release(void* stream, const shared_array_t& a, access_t mode) = 0;
  // Managed path: asks the runtime to move the array to the host, on the stream, before the
  // host's first read. Pinned: nothing.
  virtual void prefetch_to_host(void* stream, const shared_array_t& a) = 0;
  // Whether the device has room for the attached arrays beside `more` further bytes of device
  // blocks that the build still asks for. Pinned: true, an attached array is a device block
  // already. Managed: the attached arrays live in device memory while kernels write them and
  // are no allocation of the device; when the device has no room for them a kernel that writes
  // them ends the process with an error of the runtime (an illegal memory access), which no
  // build can turn into a fallback. So a build asks here before it launches, and returns false
  // when the answer is no. The free memory of the device is read for it.
  virtual bool attached_fit(size_t more) const = 0;
  // Gives a.device back and sets it null. pinned: the device block. managed: nothing.
  virtual void detach(shared_array_t& a) noexcept = 0;

  // Device bytes of the build: device-only blocks, input copies, output blocks, and on the
  // managed path the attached managed arrays, which live in device memory while kernels write
  // them.
  virtual size_t device_bytes_now() const  = 0;
  virtual size_t device_bytes_peak() const = 0;

  virtual image_counters_t counters() const = 0;
  // Test aid, set between two builds: every device block gets guard bytes behind its last
  // element, which are looked at when the block is given back (image_counters_t::
  // guard_failures). The guard bytes are no part of the device bytes that are counted.
  virtual void set_guards(bool on) = 0;
};

}  // namespace device
}  // namespace gprs
