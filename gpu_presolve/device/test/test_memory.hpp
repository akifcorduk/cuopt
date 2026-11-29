/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The host resource of the device tests: it takes its blocks from another resource (plain,
// huge-page, page-locked or managed memory), fills every block it hands out with the byte 0xff
// in every build, so that an element the landing did not write is a NaN or -1 and not the zero
// that new memory of the system holds, and puts a guard word behind every block, which it looks
// at when the block comes back. It can refuse an allocation on purpose.

#pragma once

#include <gprs/memory.hpp>

#include <cstdint>
#include <cstring>

namespace gprs {
namespace device {
namespace test {

class test_memory_t final : public memory_resource_t {
 public:
  static constexpr size_t guard_bytes        = memory_alignment;
  static constexpr unsigned char guard_byte  = 0x5c;
  static constexpr unsigned char poison_byte = 0xff;

  explicit test_memory_t(memory_resource_t& under) : under_(under) {}

  void* allocate(size_t bytes) override
  {
    ++asked_;
    if (refuse_from_ >= 0 && asked_ > refuse_from_) { return nullptr; }
    unsigned char* block = (unsigned char*)under_.allocate(bytes + guard_bytes);
    if (block == nullptr) { return nullptr; }
    std::memset(block, poison_byte, bytes);
    std::memset(block + bytes, guard_byte, guard_bytes);
    ++blocks_out_;
    bytes_now_ += bytes;
    if (bytes_now_ > bytes_peak_) { bytes_peak_ = bytes_now_; }
    return block;
  }

  void deallocate(void* block, size_t bytes) noexcept override
  {
    const unsigned char* guard = (const unsigned char*)block + bytes;
    bool intact                = true;
    for (size_t k = 0; k < guard_bytes; ++k) {
      intact = intact && guard[k] == guard_byte;
    }
    guard_failures_ += !intact;
    under_.deallocate(block, bytes + guard_bytes);
    --blocks_out_;
    bytes_now_ -= bytes;
  }

  // The hint of the resource below, with room for the guard of every array of a state.
  bool reserve(size_t bytes) override
  {
    return under_.reserve(bytes == 0 ? 0 : bytes + 128 * guard_bytes);
  }

  memory_counters_t counters() const override
  {
    memory_counters_t c = under_.counters();
    c.bytes_now         = bytes_now_;
    c.bytes_peak        = bytes_peak_;
    return c;
  }

  // The name of the resource below: what the blocks are.
  const char* name() const override { return under_.name(); }

  // Blocks that came back with a changed guard.
  int64_t guard_failures() const { return guard_failures_; }
  // Blocks that are out, and their bytes without the guards.
  int64_t blocks_out() const { return blocks_out_; }
  size_t bytes_now() const { return bytes_now_; }
  // Allocations asked since the last call of refuse_from().
  int64_t asked() const { return asked_; }
  // From now on the first `granted` allocations are served and every later one is refused;
  // -1: none is refused.
  void refuse_from(int64_t granted)
  {
    refuse_from_ = granted;
    asked_       = 0;
  }

 private:
  memory_resource_t& under_;
  int64_t guard_failures_ = 0;
  int64_t blocks_out_     = 0;
  size_t bytes_now_       = 0;
  size_t bytes_peak_      = 0;
  int64_t asked_          = 0;
  int64_t refuse_from_    = -1;
};

}  // namespace test
}  // namespace device
}  // namespace gprs
