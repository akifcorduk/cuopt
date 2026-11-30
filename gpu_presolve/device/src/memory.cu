/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The memory of the device image on the pinned and the managed path (section 3.3 of the M2
// spec), and the two host resources that take their blocks from the CUDA runtime: page-locked
// host memory and managed memory. No RMM: the memory comes from the CUDA runtime.

#include "runtime.hpp"

#include <gprs/assert.hpp>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace gprs {
namespace device {

namespace {

constexpr size_t guard_bytes       = 64;
constexpr unsigned char guard_byte = 0xa5;
// With guards the one block of a build has room for the guards of this many blocks.
constexpr size_t guarded_blocks = 4096;

size_t rounded(size_t bytes) { return image_rounded(bytes); }

// A host resource whose blocks come from the CUDA runtime. It honours reserve(): the block of
// a hint is asked from the runtime when the calling thread makes its next array, so that the
// seconds of that call fall into the build that makes the arrays, and an allocation fails when
// the block of its hint cannot be had. May be used by several threads at a time.
class runtime_host_memory_t : public memory_resource_t {
 public:
  void* allocate(size_t bytes) override
  {
    gprs_assert(bytes > 0);
    size_t hint = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto pending = pending_.find(std::this_thread::get_id());
      if (pending != pending_.end()) {
        hint = pending->second;
        pending_.erase(pending);
      }
    }
    if (hint > 0) {
      void* base = obtain(hint);
      if (base == nullptr) { return nullptr; }
      allocations_.fetch_add(1, std::memory_order_relaxed);
      blocks_.open(base, hint);
    }
    void* block = blocks_.take(bytes);
    if (block == nullptr) {
      block = obtain(bytes);
      if (block == nullptr) { return nullptr; }
      allocations_.fetch_add(1, std::memory_order_relaxed);
    }
    size_t now  = bytes_now_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    size_t peak = bytes_peak_.load(std::memory_order_relaxed);
    while (now > peak && !bytes_peak_.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
    return block;
  }

  void deallocate(void* block, size_t bytes) noexcept override
  {
    reserved_blocks_t::block_t whole;
    if (blocks_.give_back(block, whole)) {
      if (whole.base != nullptr) { give(whole.base); }
    } else {
      give(block);
    }
    bytes_now_.fetch_sub(bytes, std::memory_order_relaxed);
  }

  bool reserve(size_t bytes) override
  {
    reserved_blocks_t::block_t old = blocks_.close();
    if (old.base != nullptr) { give(old.base); }
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.erase(std::this_thread::get_id());
    if (bytes > 0) { pending_[std::this_thread::get_id()] = rounded(bytes); }
    return true;
  }

  memory_counters_t counters() const override
  {
    memory_counters_t c;
    c.bytes_now   = bytes_now_.load(std::memory_order_relaxed);
    c.bytes_peak  = bytes_peak_.load(std::memory_order_relaxed);
    c.allocations = allocations_.load(std::memory_order_relaxed);
    return c;
  }

 protected:
  // A block of the runtime, aligned to memory_alignment, or nullptr when it cannot be had.
  virtual void* obtain(size_t bytes)      = 0;
  virtual void give(void* block) noexcept = 0;

 private:
  reserved_blocks_t blocks_;
  std::mutex mutex_;
  std::map<std::thread::id, size_t> pending_;
  std::atomic<size_t> bytes_now_{0};
  std::atomic<size_t> bytes_peak_{0};
  std::atomic<int64_t> allocations_{0};
};

// Page-locked host memory. A failed allocation is no error of the process: the build that
// asked returns false.
class locked_host_memory_t final : public runtime_host_memory_t {
 public:
  const char* name() const override { return "locked"; }

 protected:
  void* obtain(size_t bytes) override
  {
    void* block = nullptr;
    if (cudaHostAlloc(&block, bytes, cudaHostAllocDefault) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    return block;
  }

  void give(void* block) noexcept override { GPRS_CUDA_CHECK(cudaFreeHost(block)); }
};

// Managed memory that host and device both reach, with the two hints of the plan on every
// block: preferred location the device, accessed by the host.
class managed_host_memory_t final : public runtime_host_memory_t {
 public:
  explicit managed_host_memory_t(int device) : device_(device) {}
  const char* name() const override { return "managed"; }

 protected:
  void* obtain(size_t bytes) override
  {
    void* block = nullptr;
    if (cudaMallocManaged(&block, bytes, cudaMemAttachGlobal) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    GPRS_CUDA_CHECK(cudaMemAdvise(block, bytes, cudaMemAdviseSetPreferredLocation, device_));
    GPRS_CUDA_CHECK(cudaMemAdvise(block, bytes, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId));
    return block;
  }

  void give(void* block) noexcept override { GPRS_CUDA_CHECK(cudaFree(block)); }

 private:
  int device_;
};

class image_memory_impl_t final : public image_memory_t {
 public:
  image_memory_impl_t(memory_path_t path, int device, transfer_t& link)
    : path_(path), link_(link), managed_(device)
  {
    gprs_assert(path == memory_path_t::pinned || path == memory_path_t::managed);
  }

  ~image_memory_impl_t() override
  {
    // A build that ended gave everything back.
    gprs_assert(now_ == 0 && stack_.empty() && held_.empty() && slab_ == nullptr);
  }

  memory_path_t path() const override { return path_; }

  bool begin_build(size_t bytes, device_blocks_t blocks) override
  {
    gprs_assert(now_ == 0 && stack_.empty() && held_.empty() && slab_ == nullptr);
    peak_       = 0;
    slab_used_  = 0;
    slab_bytes_ = 0;
    one_block_  = blocks == device_blocks_t::one_block;
    if (one_block_ && bytes > 0) {
      size_t total = rounded(bytes) + (guards_ ? guarded_blocks * guard_bytes : 0);
      slab_        = (char*)runtime_allocate(total);
      if (slab_ == nullptr) { return false; }
      slab_bytes_ = total;
    }
    return true;
  }

  void end_build() noexcept override
  {
    release_to(0);
    while (!held_.empty()) {
      give_block(held_.back());
      held_.pop_back();
    }
    // The managed arrays that are still attached are the caller's memory: only their count ends.
    now_ -= attached_;
    attached_ = 0;
    if (slab_ != nullptr) { runtime_free(slab_); }
    slab_       = nullptr;
    slab_bytes_ = 0;
    slab_used_  = 0;
    gprs_assert(now_ == 0);
  }

  bool allocate_device(size_t bytes, void*& block) override
  {
    block = nullptr;
    if (bytes == 0) { return true; }
    block_t taken;
    if (!take_block(bytes, taken)) { return false; }
    stack_.push_back(taken);
    block = taken.base;
    return true;
  }

  size_t mark() const override { return stack_.size(); }

  void release_to(size_t mark) noexcept override
  {
    while (stack_.size() > mark) {
      give_block(stack_.back());
      stack_.pop_back();
    }
  }

  memory_resource_t& host_arrays(const state_options_t& options) override
  {
    if (path_ == memory_path_t::managed) { return managed_; }
    if (options.host_arrays == host_arrays_t::locked) { return locked_; }
    return options.huge_pages ? huge_page_host_memory() : plain_host_memory();
  }

  bool view_input(void* stream, input_view_t& view) override
  {
    view.device = nullptr;
    if (view.bytes == 0) { return true; }
    if (path_ == memory_path_t::pinned) {
      // The view is the array itself where the device reads host memory, a block that the
      // transfer layer fills otherwise.
      view.device = device_view(link_, view.host, view.bytes, [&](size_t bytes) {
        block_t taken;
        if (!take_block(bytes, taken)) { return (void*)nullptr; }
        held_.push_back(taken);
        return taken.base;
      });
      return view.device != nullptr;
    }
    block_t taken;
    if (!take_block(view.bytes, taken)) { return false; }
    held_.push_back(taken);
    GPRS_CUDA_CHECK(cudaMemcpyAsync(
      taken.base, view.host, view.bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream));
    view.device = taken.base;
    return true;
  }

  bool attach(shared_array_t& a) override
  {
    a.device = nullptr;
    if (a.bytes == 0) { return true; }
    if (path_ == memory_path_t::managed) {
      a.device = a.host;
      attached_ += rounded(a.bytes);
      count(rounded(a.bytes));
      return true;
    }
    // Where host and device share memory, kernels write the host array itself.
    if (link_.same_memory()) {
      a.device = a.host;
      return true;
    }
    block_t taken;
    if (!take_block(a.bytes, taken)) { return false; }
    held_.push_back(taken);
    a.device = taken.base;
    return true;
  }

  void copy_out(void* stream, const void* device_block, void* host_array, size_t bytes) override
  {
    if (bytes == 0) { return; }
    if (path_ == memory_path_t::pinned) {
      link_.fetch(host_array, device_block, bytes);
      return;
    }
    GPRS_CUDA_CHECK(cudaMemcpyAsync(
      host_array, device_block, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream));
  }

  void host_access(void*, const shared_array_t& a, access_t mode) override
  {
    if (path_ == memory_path_t::managed || a.bytes == 0 || a.device == a.host) { return; }
    if ((uint8_t)mode & (uint8_t)access_t::read) { link_.fetch(a.host, a.device, a.bytes); }
  }

  void release(void*, const shared_array_t& a, access_t mode) override
  {
    if (path_ == memory_path_t::managed || a.bytes == 0 || a.device == a.host) { return; }
    if ((uint8_t)mode & (uint8_t)access_t::write) { link_.upload(a.device, a.host, a.bytes); }
  }

  void prefetch_to_host(void* stream, const shared_array_t& a) override
  {
    if (path_ != memory_path_t::managed || a.bytes == 0) { return; }
    GPRS_CUDA_CHECK(cudaMemPrefetchAsync(a.host, a.bytes, cudaCpuDeviceId, (cudaStream_t)stream));
  }

  bool attached_fit(size_t more) const override
  {
    if (path_ != memory_path_t::managed || attached_ == 0) { return true; }
    size_t free_bytes, total_bytes;
    GPRS_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes >= more && free_bytes - more >= attached_;
  }

  void detach(shared_array_t& a) noexcept override
  {
    if (a.device == nullptr) { return; }
    if (path_ == memory_path_t::managed) {
      attached_ -= rounded(a.bytes);
      now_ -= rounded(a.bytes);
    } else {
      for (size_t k = held_.size(); k-- > 0;) {
        if (held_[k].base != a.device) { continue; }
        give_block(held_[k]);
        held_.erase(held_.begin() + k);
        break;
      }
    }
    a.device = nullptr;
  }

  size_t device_bytes_now() const override { return now_; }
  size_t device_bytes_peak() const override { return peak_; }
  image_counters_t counters() const override { return counters_; }

  void set_guards(bool on) override
  {
    gprs_assert(now_ == 0 && slab_ == nullptr);
    guards_ = on;
  }

 private:
  struct block_t {
    void* base   = nullptr;
    size_t bytes = 0;  // rounded, without the guard
  };

  void count(size_t bytes)
  {
    now_ += bytes;
    peak_ = std::max(peak_, now_);
  }

  // Device memory of the CUDA runtime, or nullptr when the device has not the memory.
  void* runtime_allocate(size_t bytes)
  {
    void* block                  = nullptr;
    clock_type::time_point begin = clock_type::now();
    cudaError_t status           = cudaMalloc(&block, bytes);
    counters_.seconds_alloc += seconds_since(begin);
    ++counters_.runtime_allocations;
    if (status == cudaErrorMemoryAllocation) {
      // The failed allocation stays the last error of the thread until it is read.
      cudaGetLastError();
      return nullptr;
    }
    GPRS_CUDA_CHECK(status);
    return block;
  }

  void runtime_free(void* block) noexcept
  {
    clock_type::time_point begin = clock_type::now();
    GPRS_CUDA_CHECK(cudaFree(block));
    counters_.seconds_free += seconds_since(begin);
    ++counters_.runtime_frees;
  }

  // A device block of `bytes` > 0 bytes, from the one block of the build or from the runtime.
  bool take_block(size_t bytes, block_t& taken)
  {
    size_t size  = rounded(bytes);
    size_t whole = size + (guards_ ? guard_bytes : 0);
    char* base;
    if (one_block_) {
      if (whole > slab_bytes_ - slab_used_) { return false; }
      base = slab_ + slab_used_;
      slab_used_ += whole;
    } else {
      base = (char*)runtime_allocate(whole);
      if (base == nullptr) { return false; }
    }
    if (guards_) { GPRS_CUDA_CHECK(cudaMemset(base + size, guard_byte, guard_bytes)); }
    taken.base  = base;
    taken.bytes = size;
    count(size);
    return true;
  }

  void give_block(const block_t& block) noexcept
  {
    char* base   = (char*)block.base;
    size_t whole = block.bytes + (guards_ ? guard_bytes : 0);
    if (guards_) {
      unsigned char guard[guard_bytes];
      link_.read(guard, base + block.bytes, guard_bytes);
      bool intact = true;
      for (size_t k = 0; k < guard_bytes; ++k) {
        intact = intact && guard[k] == guard_byte;
      }
      counters_.guard_failures += !intact;
    }
    if (one_block_) {
      // The last block of the one block makes room again; another one waits for end_build().
      if (base + whole == slab_ + slab_used_) { slab_used_ -= whole; }
    } else {
      runtime_free(base);
    }
    now_ -= block.bytes;
  }

  memory_path_t path_;
  transfer_t& link_;
  locked_host_memory_t locked_;
  managed_host_memory_t managed_;

  std::vector<block_t> stack_;  // the device-only blocks
  std::vector<block_t> held_;   // input copies and output blocks
  size_t attached_   = 0;       // managed path: bytes of the attached arrays
  bool one_block_    = false;
  char* slab_        = nullptr;
  size_t slab_bytes_ = 0;
  size_t slab_used_  = 0;
  size_t now_        = 0;
  size_t peak_       = 0;
  bool guards_       = false;
  image_counters_t counters_;
};

}  // namespace

image_memory_t* new_image_memory(memory_path_t path, int device, transfer_t& link)
{
  return new image_memory_impl_t(path, device, link);
}

}  // namespace device
}  // namespace gprs
