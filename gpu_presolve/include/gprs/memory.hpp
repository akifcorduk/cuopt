/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace gprs {

// Every block of a resource is aligned to this many bytes.
constexpr size_t memory_alignment = 64;

struct memory_counters_t {
  size_t bytes_now    = 0;  // bytes handed out and not given back
  size_t bytes_peak   = 0;
  int64_t allocations = 0;  // calls that reached the system or the CUDA runtime
  // Bytes of mappings for which huge pages were asked, summed since the start of the process.
  size_t huge_bytes_asked = 0;
};

// Where the arrays of a state come from. A block is never written by the resource: there is no
// zero fill.
class memory_resource_t {
 public:
  virtual ~memory_resource_t() = default;
  // `bytes` > 0 bytes aligned to memory_alignment, or nullptr when the memory cannot be had.
  // Never called with 0: an empty array holds no block.
  virtual void* allocate(size_t bytes) = 0;
  // `bytes` as given to allocate().
  virtual void deallocate(void* block, size_t bytes) noexcept = 0;
  // A hint before the arrays of one state are made: the next allocations of the calling thread,
  // up to `bytes` in total with each rounded up to memory_alignment, may be parts of one block
  // (one mapping, one page-locked or one managed allocation). The block goes back when its last
  // part is given back. An allocation that does not fit what is left of the block is a block of
  // its own. reserve(0) ends the hint of the calling thread: its block deals no further part and
  // goes back at once when no part of it is out; a new hint ends the one before it in the same
  // way. A resource may ignore the hint. False only when the resource asked for the block and
  // the memory cannot be had.
  virtual bool reserve(size_t bytes);
  // The block of the open hint of the calling thread, for a caller that creates its pages on
  // other threads before the arrays are written. False: the resource has no such block.
  virtual bool hint_block(void*& base, size_t& bytes) const;
  virtual memory_counters_t counters() const = 0;
  virtual const char* name() const           = 0;  // "plain", "huge", "locked", "managed"
};

// Ordinary host memory (aligned operator new). Ignores reserve(). Lives as long as the process
// and may be used by several threads at a time.
memory_resource_t& plain_host_memory();

constexpr size_t huge_page_bytes = (size_t)2 << 20;

// Host memory with huge pages on request: a block of at least huge_page_bytes, and the block of
// a reserve(), is an anonymous private mapping aligned to huge_page_bytes with
// madvise(MADV_HUGEPAGE); a smaller block comes from plain_host_memory(). Where the system has
// no such call (anything but Linux) the blocks are plain, the block of a reserve() included, and
// huge_bytes_asked stays 0. Lives as long as the process and may be used by several threads at
// a time.
memory_resource_t& huge_page_host_memory();

// Told before huge_page_host_memory() returns a mapping to the system: for a user whose other
// threads still write into mappings of the resource (the helper threads of the transfer layer
// of a device, which create the pages of the block of a state). before_unmap() may wait for
// those threads; the resource holds none of its locks during the call, and the mapping is
// returned when the call has ended. The watchers are called one at a time.
class unmap_watcher_t {
 public:
  virtual void before_unmap(void* base, size_t bytes) noexcept = 0;

 protected:
  ~unmap_watcher_t() = default;
};
void add_unmap_watcher(unmap_watcher_t& watcher);
// Returns when no call of the watcher runs and none will start.
void remove_unmap_watcher(unmap_watcher_t& watcher);

// Writes one byte in every page of the block, so that the system creates the pages now. On
// Linux it uses madvise(MADV_POPULATE_WRITE) where the kernel has it. The content is undefined
// afterwards.
void create_pages(void* block, size_t bytes);

// Asks for huge pages for the whole huge pages inside [block, block + bytes): for a block that
// did not come from huge_page_host_memory() (the storage of a std::vector) and is filled once.
// A request as that of the resource; nothing where the system has no such call.
void prefer_huge_pages(void* block, size_t bytes);

// Capacity for n elements, with prefer_huge_pages() on it when `huge`: for a vector that is
// made once and then filled by appending (insert at the end, push_back), which writes every
// element once. resize() would write it twice.
template <typename T>
void reserve_for_fill(std::vector<T>& v, size_t n, bool huge)
{
  v.reserve(n);
  if (huge) { prefer_huge_pages((void*)v.data(), v.capacity() * sizeof(T)); }
}

// Appends to a vector that has its capacity: single elements through a block that stays in the
// cache, ranges as they are. The elements arrive in the order of the calls.
template <typename T>
struct appender_t {
  static constexpr int32_t block = 1024;
  std::vector<T>& out;
  int32_t held = 0;
  T buffer[block];

  explicit appender_t(std::vector<T>& v) : out(v) {}
  void push(T x)
  {
    buffer[held++] = x;
    if (held == block) { flush(); }
  }
  void flush()
  {
    out.insert(out.end(), buffer, buffer + held);
    held = 0;
  }
  void range(const T* first, const T* last)
  {
    flush();
    out.insert(out.end(), first, last);
  }
  // Room for n <= block further elements, which the caller writes before the next call: a
  // loop over them keeps its position in a register, which push() does not. unused(m) gives
  // the last m of them back.
  T* room(int32_t n)
  {
    if (held + n > block) { flush(); }
    T* at = buffer + held;
    held += n;
    return at;
  }
  void unused(int32_t m) { held -= m; }
};

// Appends first, first + 1, ..., last - 1 to a vector that has its capacity.
inline void append_indices(std::vector<int32_t>& out, int32_t first, int32_t last)
{
  int32_t block[1024];
  while (first < last) {
    int32_t n = last - first < 1024 ? last - first : 1024;
    for (int32_t k = 0; k < n; ++k) {
      block[k] = first + k;
    }
    out.insert(out.end(), block, block + n);
    first += n;
  }
}

// Bytes of the arrays of a state right after its build, each array rounded up to
// memory_alignment: what build_call_state() passes to reserve(). A function of the three sizes.
size_t state_array_bytes(int32_t nrows, int32_t ncols, int64_t nnz);

// For a resource that honours reserve(): the blocks of the hints and their parts. The resource
// asks the system for a block and hands it to open(); take() deals parts of the open block of
// the calling thread, each aligned to memory_alignment, in the order of the calls; give_back()
// tells when the last part of a block came back, and the resource then returns the block to the
// system. A block is tied to the thread that opened it, so that the hints of two presolve calls
// that run at the same time do not mix. Every function may be called from several threads.
class reserved_blocks_t {
 public:
  struct block_t {
    void* base   = nullptr;
    size_t bytes = 0;
  };

  // Ends the hint of the calling thread: its open block deals no further part. Returns that
  // block for the resource to give back when no part of it is out, and a null base otherwise.
  block_t close();
  // Starts a block for the calling thread, which has none open (close() first). `base` is
  // aligned to memory_alignment.
  void open(void* base, size_t bytes);
  // The next part of the open block of the calling thread, or nullptr when the thread has no
  // open block or the part does not fit what is left of it.
  void* take(size_t bytes);
  // True when `part` is a part of one of the blocks. `whole` is then that block when this was
  // its last part, for the resource to give back, and has a null base otherwise.
  bool give_back(void* part, block_t& whole);
  // Blocks that are open or have a part out.
  size_t blocks() const;
  // The open block of the calling thread, or a null base.
  block_t open_block() const;

 private:
  struct entry_t {
    char* base    = nullptr;
    size_t bytes  = 0;
    size_t dealt  = 0;  // bytes dealt, the padding behind every part included
    int64_t parts = 0;  // parts out
    bool open     = false;
    std::thread::id owner;
  };
  mutable std::mutex mutex;
  std::vector<entry_t> entries;
};

}  // namespace gprs
