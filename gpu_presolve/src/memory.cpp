/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/assert.hpp>
#include <gprs/memory.hpp>
#include <gprs/trace.hpp>

#include <algorithm>
#include <atomic>
#include <new>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace gprs {

bool memory_resource_t::reserve(size_t) { return true; }

bool memory_resource_t::hint_block(void*&, size_t&) const { return false; }

namespace {

inline size_t round_up(size_t bytes, size_t unit) { return (bytes + unit - 1) / unit * unit; }

// The counters of a resource that several threads use. They are statistics and no result.
struct shared_counters_t {
  std::atomic<size_t> bytes_now{0};
  std::atomic<size_t> bytes_peak{0};
  std::atomic<int64_t> allocations{0};
  std::atomic<size_t> huge_bytes_asked{0};

  void handed_out(size_t bytes)
  {
    size_t now  = bytes_now.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    size_t peak = bytes_peak.load(std::memory_order_relaxed);
    while (now > peak && !bytes_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {}
  }

  void given_back(size_t bytes) { bytes_now.fetch_sub(bytes, std::memory_order_relaxed); }

  memory_counters_t read() const
  {
    memory_counters_t c;
    c.bytes_now        = bytes_now.load(std::memory_order_relaxed);
    c.bytes_peak       = bytes_peak.load(std::memory_order_relaxed);
    c.allocations      = allocations.load(std::memory_order_relaxed);
    c.huge_bytes_asked = huge_bytes_asked.load(std::memory_order_relaxed);
    return c;
  }
};

class plain_memory_t final : public memory_resource_t {
 public:
  void* allocate(size_t bytes) override
  {
    gprs_assert(bytes > 0);
    void* block = ::operator new(bytes, std::align_val_t(memory_alignment), std::nothrow);
    if (block == nullptr) { return nullptr; }
    counters_.allocations.fetch_add(1, std::memory_order_relaxed);
    counters_.handed_out(bytes);
    return block;
  }

  void deallocate(void* block, size_t bytes) noexcept override
  {
    ::operator delete(block, std::align_val_t(memory_alignment));
    counters_.given_back(bytes);
  }

  memory_counters_t counters() const override { return counters_.read(); }
  const char* name() const override { return "plain"; }

 private:
  shared_counters_t counters_;
};

// A block of the huge-page resource that is not a small one: `bytes` is a multiple of
// huge_page_bytes. Sets `asked` to the bytes for which huge pages were asked.
#if defined(__linux__)

void* map_block(size_t bytes, size_t& asked)
{
  asked = 0;
  // One huge page more than asked, so that an aligned part of `bytes` bytes lies inside; what
  // is in front of it and behind it goes back.
  size_t span = bytes + huge_page_bytes;
  if (span < bytes) { return nullptr; }
  void* raw = mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) { return nullptr; }
  uintptr_t begin = (uintptr_t)raw;
  uintptr_t base  = round_up(begin, huge_page_bytes);
  int result      = 0;
  if (base > begin) { result = munmap(raw, base - begin); }
  gprs_assert(result == 0);
  size_t behind = begin + span - (base + bytes);
  if (behind > 0) { result = munmap((void*)(base + bytes), behind); }
  gprs_assert(result == 0);
#if defined(MADV_HUGEPAGE)
  // A request: the system may refuse it, and the block is then one of small pages.
  result = madvise((void*)base, bytes, MADV_HUGEPAGE);
  asked  = bytes;
#endif
  (void)result;
  return (void*)base;
}

void system_unmap(void* base, size_t bytes) noexcept
{
  int result = munmap(base, bytes);
  gprs_assert(result == 0);
  (void)result;
}

#else

void* map_block(size_t bytes, size_t& asked)
{
  asked = 0;
  return plain_host_memory().allocate(bytes);
}

void system_unmap(void* base, size_t bytes) noexcept
{
  plain_host_memory().deallocate(base, bytes);
}

#endif

// Who is told before a mapping goes back. `count` spares the lock where nobody watches.
struct watchers_t {
  std::mutex mutex;
  std::vector<unmap_watcher_t*> list;
  std::atomic<int> count{0};
};

watchers_t& watchers()
{
  static watchers_t* w = new watchers_t;
  return *w;
}

void unmap_block(void* base, size_t bytes) noexcept
{
  watchers_t& w = watchers();
  if (w.count.load(std::memory_order_acquire) > 0) {
    std::lock_guard<std::mutex> lock(w.mutex);
    for (unmap_watcher_t* watcher : w.list) {
      watcher->before_unmap(base, bytes);
    }
  }
  trace::event(trace::block_unmapped, base, bytes);
  system_unmap(base, bytes);
}

class huge_page_memory_t final : public memory_resource_t {
 public:
  void* allocate(size_t bytes) override
  {
    gprs_assert(bytes > 0);
    void* block = blocks_.take(bytes);
    if (block == nullptr) {
      if (bytes >= huge_page_bytes) {
        // A size that passes the end of the address space when it is rounded up to whole huge
        // pages cannot be had, as in reserve().
        size_t mapped = round_up(bytes, huge_page_bytes);
        if (mapped < bytes) { return nullptr; }
        block = map(mapped);
      } else {
        block = plain_host_memory().allocate(bytes);
      }
      if (block == nullptr) { return nullptr; }
      counters_.allocations.fetch_add(1, std::memory_order_relaxed);
    }
    counters_.handed_out(bytes);
    return block;
  }

  void deallocate(void* block, size_t bytes) noexcept override
  {
    reserved_blocks_t::block_t whole;
    if (blocks_.give_back(block, whole)) {
      if (whole.base != nullptr) { unmap_block(whole.base, whole.bytes); }
    } else if (bytes >= huge_page_bytes) {
      unmap_block(block, round_up(bytes, huge_page_bytes));
    } else {
      plain_host_memory().deallocate(block, bytes);
    }
    counters_.given_back(bytes);
  }

  bool reserve(size_t bytes) override
  {
    reserved_blocks_t::block_t old = blocks_.close();
    if (old.base != nullptr) { unmap_block(old.base, old.bytes); }
    if (bytes == 0) { return true; }
    size_t mapped = round_up(bytes, huge_page_bytes);
    if (mapped < bytes) { return false; }
    void* base = map(mapped);
    if (base == nullptr) { return false; }
    counters_.allocations.fetch_add(1, std::memory_order_relaxed);
    blocks_.open(base, mapped);
    return true;
  }

  bool hint_block(void*& base, size_t& bytes) const override
  {
    reserved_blocks_t::block_t block = blocks_.open_block();
    base                             = block.base;
    bytes                            = block.bytes;
    return block.base != nullptr;
  }

  memory_counters_t counters() const override { return counters_.read(); }
  const char* name() const override { return "huge"; }

 private:
  void* map(size_t bytes)
  {
    size_t asked = 0;
    void* block  = map_block(bytes, asked);
    if (block != nullptr) {
      counters_.huge_bytes_asked.fetch_add(asked, std::memory_order_relaxed);
      trace::event(trace::block_mapped, block, bytes);
    }
    return block;
  }

  shared_counters_t counters_;
  reserved_blocks_t blocks_;
};

size_t page_bytes()
{
#if defined(__unix__) || defined(__APPLE__)
  long page = sysconf(_SC_PAGESIZE);
  if (page > 0) { return page; }
#endif
  return 4096;
}

}  // namespace

// Neither resource is ever destroyed: an array of static storage may give its block back after
// every other static object is gone.
memory_resource_t& plain_host_memory()
{
  static plain_memory_t* memory = new plain_memory_t;
  return *memory;
}

memory_resource_t& huge_page_host_memory()
{
  static huge_page_memory_t* memory = new huge_page_memory_t;
  return *memory;
}

void add_unmap_watcher(unmap_watcher_t& watcher)
{
  watchers_t& w = watchers();
  std::lock_guard<std::mutex> lock(w.mutex);
  w.list.push_back(&watcher);
  w.count.store((int)w.list.size(), std::memory_order_release);
}

void remove_unmap_watcher(unmap_watcher_t& watcher)
{
  watchers_t& w = watchers();
  std::lock_guard<std::mutex> lock(w.mutex);
  w.list.erase(std::remove(w.list.begin(), w.list.end(), &watcher), w.list.end());
  w.count.store((int)w.list.size(), std::memory_order_release);
}

void create_pages(void* block, size_t bytes)
{
  if (bytes == 0) { return; }
  size_t page     = page_bytes();
  uintptr_t first = (uintptr_t)block;
  uintptr_t last  = first + bytes;
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
  // Creates the pages as a write would and changes no byte, so the page that holds the first
  // byte of the block may be named from its start.
  uintptr_t begin = first / page * page;
  if (madvise((void*)begin, last - begin, MADV_POPULATE_WRITE) == 0) { return; }
#endif
  for (uintptr_t p = first; p < last; p = (p / page + 1) * page) {
    *(volatile char*)p = 0;
  }
}

void prefer_huge_pages(void* block, size_t bytes)
{
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  uintptr_t begin = round_up((uintptr_t)block, huge_page_bytes);
  uintptr_t end   = ((uintptr_t)block + bytes) / huge_page_bytes * huge_page_bytes;
  if (end > begin) { madvise((void*)begin, end - begin, MADV_HUGEPAGE); }
#else
  (void)block;
  (void)bytes;
#endif
}

size_t state_array_bytes(int32_t nrows, int32_t ncols, int64_t nnz)
{
  // Element bytes of the arrays of state_t (state.hpp), by their length.
  // Per row: csr.start, used, capacity, size; row_lower, row_upper; row_alive; row_free_size,
  // row_version, row_singletons; of each activity hi, lo, inf_count, inf_slot, max_term, updates.
  constexpr size_t per_row[] = {8, 4, 4, 4, 8, 8, 1, 4, 4, 4, 8, 8, 4, 8, 8, 4, 8, 8, 4, 8, 8, 4};
  // Per column: csc.start, used, capacity, size; col_lower, col_upper, cost; col_type,
  // col_status; down_locks, up_locks; implied_lower, implied_upper; their rows; their versions.
  constexpr size_t per_col[] = {8, 4, 4, 4, 8, 8, 8, 1, 1, 4, 4, 8, 8, 4, 4, 4, 4};
  // Per nonzero: index, value and twin of both stores.
  constexpr size_t per_slot[] = {4, 8, 8, 4, 8, 8};
  size_t bytes                = 0;
  for (size_t element : per_row) {
    bytes += round_up(element * (size_t)nrows, memory_alignment);
  }
  for (size_t element : per_col) {
    bytes += round_up(element * (size_t)ncols, memory_alignment);
  }
  for (size_t element : per_slot) {
    bytes += round_up(element * (size_t)nnz, memory_alignment);
  }
  return bytes;
}

reserved_blocks_t::block_t reserved_blocks_t::close()
{
  std::lock_guard<std::mutex> lock(mutex);
  std::thread::id self = std::this_thread::get_id();
  for (size_t k = 0; k < entries.size(); ++k) {
    entry_t& e = entries[k];
    if (!e.open || e.owner != self) { continue; }
    e.open = false;
    if (e.parts > 0) { return {}; }
    block_t whole{e.base, e.bytes};
    entries[k] = entries.back();
    entries.pop_back();
    return whole;
  }
  return {};
}

void reserved_blocks_t::open(void* base, size_t bytes)
{
  gprs_assert((uintptr_t)base % memory_alignment == 0 && bytes > 0);
  std::lock_guard<std::mutex> lock(mutex);
  entry_t e;
  e.base  = (char*)base;
  e.bytes = bytes;
  e.open  = true;
  e.owner = std::this_thread::get_id();
  entries.push_back(e);
}

void* reserved_blocks_t::take(size_t bytes)
{
  std::lock_guard<std::mutex> lock(mutex);
  std::thread::id self = std::this_thread::get_id();
  for (entry_t& e : entries) {
    if (!e.open || e.owner != self) { continue; }
    if (e.dealt > e.bytes || bytes > e.bytes - e.dealt) { return nullptr; }
    void* part = e.base + e.dealt;
    e.dealt += round_up(bytes, memory_alignment);
    ++e.parts;
    return part;
  }
  return nullptr;
}

bool reserved_blocks_t::give_back(void* part, block_t& whole)
{
  whole = block_t();
  std::lock_guard<std::mutex> lock(mutex);
  uintptr_t p = (uintptr_t)part;
  for (size_t k = 0; k < entries.size(); ++k) {
    entry_t& e = entries[k];
    if (p < (uintptr_t)e.base || p >= (uintptr_t)e.base + e.bytes) { continue; }
    gprs_assert(e.parts > 0);
    if (--e.parts == 0) {
      whole.base  = e.base;
      whole.bytes = e.bytes;
      entries[k]  = entries.back();
      entries.pop_back();
    }
    return true;
  }
  return false;
}

reserved_blocks_t::block_t reserved_blocks_t::open_block() const
{
  std::lock_guard<std::mutex> lock(mutex);
  std::thread::id self = std::this_thread::get_id();
  for (const entry_t& e : entries) {
    if (e.open && e.owner == self) { return {e.base, e.bytes}; }
  }
  return {};
}

size_t reserved_blocks_t::blocks() const
{
  std::lock_guard<std::mutex> lock(mutex);
  return entries.size();
}

}  // namespace gprs
