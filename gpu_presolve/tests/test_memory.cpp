/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "harness.hpp"

#include <gprs/memory.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

using namespace gprs;

namespace {

constexpr size_t mib = (size_t)1 << 20;

size_t rounded(size_t bytes)
{
  return (bytes + memory_alignment - 1) / memory_alignment * memory_alignment;
}

bool aligned(const void* block) { return (uintptr_t)block % memory_alignment == 0; }

// Writes the block and reads it back: every byte is usable and is the block's own.
bool usable(void* block, size_t bytes, unsigned char seed)
{
  unsigned char* p = (unsigned char*)block;
  size_t step      = bytes > 4 * mib ? 4096 : 1;
  for (size_t k = 0; k < bytes; k += step) {
    p[k] = (unsigned char)(seed + k / step);
  }
  p[bytes - 1] = seed;
  for (size_t k = 0; k + step < bytes; k += step) {
    if (p[k] != (unsigned char)(seed + k / step)) { return false; }
  }
  return p[bytes - 1] == seed;
}

#if defined(__linux__) || defined(__APPLE__)
// Pages of [block, block + bytes) that the system holds in memory, and their number.
size_t resident_pages(void* block, size_t bytes, size_t& pages)
{
  size_t page     = sysconf(_SC_PAGESIZE);
  uintptr_t begin = (uintptr_t)block / page * page;
  uintptr_t end   = ((uintptr_t)block + bytes + page - 1) / page * page;
  pages           = (end - begin) / page;
#if defined(__linux__)
  std::vector<unsigned char> seen(pages);
#else
  std::vector<char> seen(pages);
#endif
  if (mincore((void*)begin, end - begin, seen.data()) != 0) { return 0; }
  size_t resident = 0;
  for (size_t k = 0; k < pages; ++k) {
    resident += seen[k] & 1;
  }
  return resident;
}
#endif

}  // namespace

GPRS_TEST(memory_blocks_are_aligned_and_usable)
{
  for (memory_resource_t* memory : {&plain_host_memory(), &huge_page_host_memory()}) {
    std::vector<void*> blocks;
    std::vector<size_t> sizes = {
      1, 7, 63, 64, 65, 4096, 100000, mib, 2 * mib - 1, 2 * mib, 2 * mib + 1, 5 * mib + 13};
    for (size_t k = 0; k < sizes.size(); ++k) {
      void* block = memory->allocate(sizes[k]);
      GPRS_REQUIRE(block != nullptr);
      GPRS_CHECK(aligned(block));
      GPRS_CHECK(usable(block, sizes[k], (unsigned char)(17 * k + 1)));
      blocks.push_back(block);
    }
    // Still the bytes of each block after the others were written.
    for (size_t k = 0; k < sizes.size(); ++k) {
      GPRS_CHECK_EQ(*((unsigned char*)blocks[k] + sizes[k] - 1), (unsigned char)(17 * k + 1));
      memory->deallocate(blocks[k], sizes[k]);
    }
  }
  GPRS_CHECK(std::strcmp(plain_host_memory().name(), "plain") == 0);
  GPRS_CHECK(std::strcmp(huge_page_host_memory().name(), "huge") == 0);
}

GPRS_TEST(memory_counters_follow_allocate_and_deallocate)
{
  for (memory_resource_t* memory : {&plain_host_memory(), &huge_page_host_memory()}) {
    memory_counters_t before = memory->counters();
    void* a                  = memory->allocate(1000);
    void* b                  = memory->allocate(3 * mib);
    memory_counters_t held   = memory->counters();
    GPRS_CHECK_EQ(held.bytes_now, before.bytes_now + 1000 + 3 * mib);
    GPRS_CHECK_EQ(held.allocations, before.allocations + 2);
    GPRS_CHECK(held.bytes_peak >= held.bytes_now);
    memory->deallocate(a, 1000);
    memory_counters_t one = memory->counters();
    GPRS_CHECK_EQ(one.bytes_now, before.bytes_now + 3 * mib);
    GPRS_CHECK_EQ(one.bytes_peak, held.bytes_peak);
    memory->deallocate(b, 3 * mib);
    memory_counters_t after = memory->counters();
    GPRS_CHECK_EQ(after.bytes_now, before.bytes_now);
    GPRS_CHECK_EQ(after.allocations, before.allocations + 2);
    GPRS_CHECK(after.bytes_peak >= before.bytes_now + 1000 + 3 * mib);
  }
  // The hint is ignored by the plain resource.
  memory_counters_t before = plain_host_memory().counters();
  GPRS_CHECK(plain_host_memory().reserve(10 * mib));
  GPRS_CHECK_EQ(plain_host_memory().counters().allocations, before.allocations);
  GPRS_CHECK_EQ(plain_host_memory().counters().bytes_now, before.bytes_now);
}

GPRS_TEST(memory_counters_follow_two_threads)
{
  constexpr int rounds = 2000;
  for (memory_resource_t* memory : {&plain_host_memory(), &huge_page_host_memory()}) {
    memory_counters_t before = memory->counters();
    bool ok[2]               = {true, true};
    auto work                = [memory, &ok](int id) {
      for (int k = 0; k < rounds; ++k) {
        size_t bytes = 64 + 100 * (size_t)id + (size_t)(k % 7) * 1000;
        char* block  = (char*)memory->allocate(bytes);
        if (block == nullptr || !aligned(block)) {
          ok[id] = false;
          return;
        }
        block[0]         = (char)id;
        block[bytes - 1] = (char)k;
        ok[id]           = ok[id] && block[0] == (char)id;
        memory->deallocate(block, bytes);
      }
    };
    std::thread first(work, 0), second(work, 1);
    first.join();
    second.join();
    memory_counters_t after = memory->counters();
    GPRS_CHECK(ok[0] && ok[1]);
    GPRS_CHECK_EQ(after.bytes_now, before.bytes_now);
    GPRS_CHECK_EQ(after.allocations, before.allocations + 2 * rounds);
    GPRS_CHECK(after.bytes_peak <= before.bytes_peak + 2 * (64 + 100 + 6000));
  }
}

GPRS_TEST(memory_reserve_deals_parts_of_one_block)
{
  memory_resource_t& memory = huge_page_host_memory();
  memory_resource_t& plain  = plain_host_memory();
  memory_counters_t before  = memory.counters();
  size_t plain_before       = plain.counters().bytes_now;
  GPRS_REQUIRE(memory.reserve(100 + 5000 + 70000));
  memory_counters_t reserved = memory.counters();
  GPRS_CHECK_EQ(reserved.allocations, before.allocations + 1);
  GPRS_CHECK_EQ(reserved.bytes_now, before.bytes_now);
#if defined(__linux__)
  GPRS_CHECK_EQ(reserved.huge_bytes_asked, before.huge_bytes_asked + huge_page_bytes);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before);
#else
  // Without the system call the block is a plain one.
  GPRS_CHECK_EQ(reserved.huge_bytes_asked, (size_t)0);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before + huge_page_bytes);
#endif

  char* a = (char*)memory.allocate(100);
  char* b = (char*)memory.allocate(5000);
  char* c = (char*)memory.allocate(70000);
  GPRS_REQUIRE(a != nullptr && b != nullptr && c != nullptr);
  GPRS_CHECK(aligned(a));
#if defined(__linux__)
  GPRS_CHECK((uintptr_t)a % huge_page_bytes == 0);
#endif
  GPRS_CHECK(b == a + rounded(100));
  GPRS_CHECK(c == b + rounded(5000));
  GPRS_CHECK(usable(a, 100, 1) && usable(b, 5000, 2) && usable(c, 70000, 3));
  memory_counters_t dealt = memory.counters();
  GPRS_CHECK_EQ(dealt.allocations, reserved.allocations);
  GPRS_CHECK_EQ(dealt.bytes_now, before.bytes_now + 100 + 5000 + 70000);

  // What does not fit the rest of the block is a block of its own: the block has the size of
  // one huge page.
  char* big = (char*)memory.allocate(3 * mib);
  GPRS_REQUIRE(big != nullptr);
  GPRS_CHECK(big + 3 * mib <= a || big >= a + huge_page_bytes);
  GPRS_CHECK_EQ(memory.counters().allocations, reserved.allocations + 1);
  // What fits is still a part.
  char* d = (char*)memory.allocate(64);
  GPRS_CHECK(d == c + rounded(70000));
  GPRS_CHECK(usable(big, 3 * mib, 4));
  GPRS_CHECK_EQ(*a, (char)1);

  memory.deallocate(big, 3 * mib);
  memory.deallocate(b, 5000);
  memory.deallocate(a, 100);
  memory.deallocate(d, 64);
  // One part is out: the block is there.
  GPRS_CHECK(usable(c, 70000, 5));
#if !defined(__linux__)
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before + huge_page_bytes);
#endif
  memory.deallocate(c, 70000);
  // The last part came back, and the block with it.
  GPRS_CHECK_EQ(memory.counters().bytes_now, before.bytes_now);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before);
#if defined(__linux__)
  unsigned char seen = 0;
  errno              = 0;
  int result         = mincore(a, sysconf(_SC_PAGESIZE), &seen);
  GPRS_CHECK(result == -1 && errno == ENOMEM);
#endif
  // The hint is over: an allocation is a block of its own again.
  memory_counters_t over = memory.counters();
  void* e                = memory.allocate(64);
  GPRS_CHECK_EQ(memory.counters().allocations, over.allocations + 1);
  memory.deallocate(e, 64);
}

GPRS_TEST(memory_reserve_ends_and_fails)
{
  memory_resource_t& memory = huge_page_host_memory();
  memory_resource_t& plain  = plain_host_memory();
  size_t plain_before       = plain.counters().bytes_now;
  memory_counters_t before  = memory.counters();
  // Nothing to reserve, nothing asked.
  GPRS_CHECK(memory.reserve(0));
  GPRS_CHECK_EQ(memory.counters().allocations, before.allocations);

  // A hint without an allocation: the next hint, or reserve(0), gives the block back.
  GPRS_REQUIRE(memory.reserve(mib));
  GPRS_REQUIRE(memory.reserve(3 * mib));
  GPRS_CHECK_EQ(memory.counters().allocations, before.allocations + 2);
#if !defined(__linux__)
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before + 4 * mib);
#endif
  char* a = (char*)memory.allocate(mib);
  GPRS_REQUIRE(a != nullptr);
  GPRS_CHECK(memory.reserve(0));
  // The hint has ended with a part out: the block stays for that part and deals no other.
  GPRS_CHECK(usable(a, mib, 9));
  char* b = (char*)memory.allocate(1000);
  GPRS_REQUIRE(b != nullptr);
  GPRS_CHECK(b + 1000 <= a || b >= a + 4 * mib);
  memory.deallocate(b, 1000);
  memory.deallocate(a, mib);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before);
  GPRS_CHECK_EQ(memory.counters().bytes_now, before.bytes_now);

  // Memory that cannot be had: false, and the resource works as before.
  GPRS_CHECK(!memory.reserve((size_t)1 << 60));
  GPRS_CHECK(memory.allocate((size_t)1 << 60) == nullptr);
  GPRS_CHECK(plain.allocate((size_t)1 << 60) == nullptr);
  void* c = memory.allocate(100);
  GPRS_CHECK(c != nullptr);
  memory.deallocate(c, 100);
  GPRS_CHECK_EQ(memory.counters().bytes_now, before.bytes_now);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before);
}

namespace {

struct seen_unmaps_t final : unmap_watcher_t {
  std::vector<std::pair<char*, size_t>> seen;
  // Whether the mapping can still be written when the watcher is told.
  bool writable = true;
  void before_unmap(void* base, size_t bytes) noexcept override
  {
    seen.push_back({(char*)base, bytes});
    writable = writable && usable((char*)base, bytes, 3);
  }
};

}  // namespace

GPRS_TEST(memory_unmap_watcher_is_told_first)
{
  memory_resource_t& memory = huge_page_host_memory();
  seen_unmaps_t watcher;
  add_unmap_watcher(watcher);
  // The block of a hint goes back with its last part, a large array of its own at once, and
  // a small array is no mapping.
  GPRS_REQUIRE(memory.reserve(5 * mib));
  char* a = (char*)memory.allocate(mib);
  char* b = (char*)memory.allocate(mib);
  GPRS_REQUIRE(a != nullptr && b != nullptr);
  GPRS_CHECK(memory.reserve(0));
  memory.deallocate(a, mib);
  GPRS_CHECK_EQ(watcher.seen.size(), (size_t)0);
  memory.deallocate(b, mib);
  GPRS_REQUIRE(watcher.seen.size() == 1);
  GPRS_CHECK(watcher.seen[0].first == a);
  GPRS_CHECK_EQ(watcher.seen[0].second, 6 * mib);
  char* large = (char*)memory.allocate(3 * mib);
  char* small = (char*)memory.allocate(1000);
  GPRS_REQUIRE(large != nullptr && small != nullptr);
  memory.deallocate(small, 1000);
  memory.deallocate(large, 3 * mib);
  GPRS_REQUIRE(watcher.seen.size() == 2);
  GPRS_CHECK(watcher.seen[1].first == large);
  GPRS_CHECK_EQ(watcher.seen[1].second, 4 * mib);
  // A hint that ends without a part.
  GPRS_REQUIRE(memory.reserve(2 * mib));
  GPRS_CHECK(memory.reserve(0));
  GPRS_CHECK_EQ(watcher.seen.size(), (size_t)3);
  GPRS_CHECK(watcher.writable);
  remove_unmap_watcher(watcher);
  large = (char*)memory.allocate(3 * mib);
  GPRS_REQUIRE(large != nullptr);
  memory.deallocate(large, 3 * mib);
  GPRS_CHECK_EQ(watcher.seen.size(), (size_t)3);
}

GPRS_TEST(memory_reserve_is_per_thread)
{
  memory_resource_t& memory = huge_page_host_memory();
  memory_counters_t before  = memory.counters();
  bool ok[2]                = {false, false};
  auto work                 = [&memory, &ok](int id) {
    bool good = true;
    for (int round = 0; round < 50 && good; ++round) {
      good       = memory.reserve(64 * 20);
      char* last = nullptr;
      std::vector<char*> parts;
      for (int k = 0; k < 20 && good; ++k) {
        char* part = (char*)memory.allocate(64);
        good       = part != nullptr && (last == nullptr || part == last + 64);
        if (part != nullptr) {
          *part = (char)id;
          parts.push_back(part);
        }
        last = part;
      }
      for (char* part : parts) {
        good = good && *part == (char)id;
        memory.deallocate(part, 64);
      }
    }
    ok[id] = good;
  };
  std::thread first(work, 0), second(work, 1);
  first.join();
  second.join();
  GPRS_CHECK(ok[0] && ok[1]);
  GPRS_CHECK_EQ(memory.counters().bytes_now, before.bytes_now);
  // One block per hint and no other call of the system.
  GPRS_CHECK_EQ(memory.counters().allocations, before.allocations + 100);
}

GPRS_TEST(memory_reserved_blocks_helper)
{
  reserved_blocks_t blocks;
  alignas(64) static char store[2][1024];
  using block_t = reserved_blocks_t::block_t;
  block_t whole;
  // No open block: nothing is dealt, and a pointer is no part.
  GPRS_CHECK(blocks.take(8) == nullptr);
  GPRS_CHECK(!blocks.give_back(store[0], whole));
  GPRS_CHECK(blocks.close().base == nullptr);

  blocks.open(store[0], 1000);
  GPRS_CHECK_EQ(blocks.blocks(), (size_t)1);
  char* a = (char*)blocks.take(1);
  char* b = (char*)blocks.take(65);
  char* c = (char*)blocks.take(768);
  GPRS_CHECK(a == store[0] && b == store[0] + 64 && c == store[0] + 192);
  // 40 bytes are left behind the 960 dealt: a part of 41 does not fit, one of 40 does.
  GPRS_CHECK(blocks.take(41) == nullptr);
  char* d = (char*)blocks.take(40);
  GPRS_CHECK(d == store[0] + 960);
  GPRS_CHECK(blocks.take(1) == nullptr);

  GPRS_CHECK(blocks.give_back(b, whole) && whole.base == nullptr);
  GPRS_CHECK(blocks.give_back(a, whole) && whole.base == nullptr);
  // A second hint: the first block has parts out and stays, without dealing.
  GPRS_CHECK(blocks.close().base == nullptr);
  blocks.open(store[1], 1024);
  GPRS_CHECK_EQ(blocks.blocks(), (size_t)2);
  char* e = (char*)blocks.take(960);
  GPRS_CHECK(e == store[1]);
  GPRS_CHECK(blocks.take(65) == nullptr);
  char* f = (char*)blocks.take(64);
  GPRS_CHECK(f == store[1] + 960);
  GPRS_CHECK(blocks.take(1) == nullptr);
  GPRS_CHECK(blocks.give_back(d, whole) && whole.base == nullptr);
  GPRS_CHECK(blocks.give_back(c, whole));
  GPRS_CHECK(whole.base == store[0] && whole.bytes == 1000);
  GPRS_CHECK_EQ(blocks.blocks(), (size_t)1);
  // The last part of an open block takes the block with it.
  GPRS_CHECK(blocks.give_back(f, whole) && whole.base == nullptr);
  GPRS_CHECK(blocks.give_back(e, whole));
  GPRS_CHECK(whole.base == store[1] && whole.bytes == 1024);
  GPRS_CHECK_EQ(blocks.blocks(), (size_t)0);
  GPRS_CHECK(blocks.take(1) == nullptr);

  // An open block without a part goes back at close().
  blocks.open(store[0], 512);
  block_t closed = blocks.close();
  GPRS_CHECK(closed.base == store[0] && closed.bytes == 512);
  GPRS_CHECK_EQ(blocks.blocks(), (size_t)0);

  // The open block of another thread deals nothing here.
  blocks.open(store[0], 512);
  void* other = store[0];
  std::thread thread([&blocks, &other]() { other = blocks.take(8); });
  thread.join();
  GPRS_CHECK(other == nullptr);
  GPRS_CHECK(blocks.take(8) == store[0]);
  GPRS_CHECK(blocks.give_back(store[0], whole) && whole.base == store[0]);
}

GPRS_TEST(memory_huge_block_of_64_mib)
{
  memory_resource_t& memory      = huge_page_host_memory();
  memory_resource_t& plain       = plain_host_memory();
  memory_counters_t before       = memory.counters();
  memory_counters_t plain_before = plain.counters();
  size_t bytes                   = 64 * mib;
  void* block                    = memory.allocate(bytes);
  GPRS_REQUIRE(block != nullptr);
  GPRS_CHECK(aligned(block));
  GPRS_CHECK(usable(block, bytes, 3));
#if defined(__linux__)
  GPRS_CHECK((uintptr_t)block % huge_page_bytes == 0);
  GPRS_CHECK_EQ(memory.counters().huge_bytes_asked, before.huge_bytes_asked + bytes);
  GPRS_CHECK_EQ(plain.counters().allocations, plain_before.allocations);
  // Printed, not checked: the system may refuse the pages.
  FILE* rollup = std::fopen("/proc/self/smaps_rollup", "r");
  char line[256];
  bool found = false;
  while (rollup != nullptr && std::fgets(line, sizeof(line), rollup) != nullptr) {
    if (std::strncmp(line, "AnonHugePages:", 14) == 0) {
      std::printf("    after touching 64 MiB of the huge-page resource: %s", line);
      found = true;
    }
  }
  if (rollup != nullptr) { std::fclose(rollup); }
  if (!found) { std::printf("    no AnonHugePages figure in /proc/self/smaps_rollup\n"); }
#else
  // No such call here: the block is plain memory.
  GPRS_CHECK_EQ(memory.counters().huge_bytes_asked, (size_t)0);
  GPRS_CHECK_EQ(plain.counters().allocations, plain_before.allocations + 1);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before.bytes_now + bytes);
#endif
  memory.deallocate(block, bytes);
  GPRS_CHECK_EQ(memory.counters().bytes_now, before.bytes_now);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before.bytes_now);
}

GPRS_TEST(memory_small_block_is_plain)
{
  memory_resource_t& memory      = huge_page_host_memory();
  memory_resource_t& plain       = plain_host_memory();
  memory_counters_t before       = memory.counters();
  memory_counters_t plain_before = plain.counters();
  size_t bytes                   = huge_page_bytes - 1;
  void* block                    = memory.allocate(bytes);
  GPRS_REQUIRE(block != nullptr);
  GPRS_CHECK_EQ(plain.counters().allocations, plain_before.allocations + 1);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before.bytes_now + bytes);
  GPRS_CHECK_EQ(memory.counters().huge_bytes_asked, before.huge_bytes_asked);
  GPRS_CHECK_EQ(memory.counters().bytes_now, before.bytes_now + bytes);
  memory.deallocate(block, bytes);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before.bytes_now);
}

GPRS_TEST(memory_create_pages)
{
  // Bytes outside the block keep their value, whatever its ends.
  std::vector<unsigned char> buffer(200000, 0xa5);
  size_t offsets[] = {0, 1, 4095, 4096, 4097, 12345};
  size_t lengths[] = {0, 1, 2, 4095, 4096, 4097, 8192, 100000};
  for (size_t offset : offsets) {
    for (size_t length : lengths) {
      std::fill(buffer.begin(), buffer.end(), 0xa5);
      create_pages(buffer.data() + offset, length);
      bool kept = true;
      for (size_t k = 0; k < buffer.size(); ++k) {
        kept = kept && ((k >= offset && k < offset + length) || buffer[k] == 0xa5);
      }
      GPRS_CHECK(kept);
    }
  }
  create_pages(nullptr, 0);

#if defined(__linux__) || defined(__APPLE__)
  // A new mapping has no page; afterwards every page of the block is there.
  size_t bytes = 8 * mib;
  void* map    = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  GPRS_REQUIRE(map != MAP_FAILED);
  size_t pages    = 0;
  size_t resident = resident_pages(map, bytes, pages);
  std::printf("    pages of a new mapping of 8 MiB in memory: %zu of %zu before create_pages\n",
              resident,
              pages);
  // An inner part with ragged ends: its pages and no claim on the others.
  char* inner = (char*)map + 3 * mib + 100;
  create_pages(inner, 2 * mib + 77);
  GPRS_CHECK_EQ(resident_pages(inner, 2 * mib + 77, pages), pages);
  create_pages(map, bytes);
  resident = resident_pages(map, bytes, pages);
  GPRS_CHECK_EQ(resident, pages);
  GPRS_CHECK(munmap(map, bytes) == 0);
#endif

  // A block of the resources.
  for (memory_resource_t* memory : {&plain_host_memory(), &huge_page_host_memory()}) {
    void* block = memory->allocate(6 * mib);
    GPRS_REQUIRE(block != nullptr);
    create_pages(block, 6 * mib);
    GPRS_CHECK(usable(block, 6 * mib, 8));
#if defined(__linux__) || defined(__APPLE__)
    size_t block_pages = 0;
    GPRS_CHECK_EQ(resident_pages(block, 6 * mib, block_pages), block_pages);
#endif
    memory->deallocate(block, 6 * mib);
  }
}

GPRS_TEST(memory_state_array_bytes)
{
  GPRS_CHECK_EQ(state_array_bytes(0, 0, 0), (size_t)0);
  // 22 arrays per row, 17 per column and 6 per nonzero, each a multiple of the alignment.
  GPRS_CHECK_EQ(state_array_bytes(1, 0, 0), (size_t)22 * 64);
  GPRS_CHECK_EQ(state_array_bytes(0, 1, 0), (size_t)17 * 64);
  GPRS_CHECK_EQ(state_array_bytes(0, 0, 1), (size_t)6 * 64);
  GPRS_CHECK_EQ(state_array_bytes(1, 1, 1), (size_t)45 * 64);
  // 129 bytes per row, 86 per column and 40 per nonzero where nothing is rounded.
  GPRS_CHECK_EQ(state_array_bytes(64, 0, 0), (size_t)129 * 64);
  GPRS_CHECK_EQ(state_array_bytes(0, 640, 0), (size_t)86 * 640);
  GPRS_CHECK_EQ(state_array_bytes(0, 0, 6400), (size_t)40 * 6400);
  GPRS_CHECK_EQ(state_array_bytes(6400, 640, 64000),
                (size_t)129 * 6400 + (size_t)86 * 640 + (size_t)40 * 64000);
  // Above 32 bits.
  int64_t nnz = (int64_t)3 << 30;
  GPRS_CHECK_EQ(state_array_bytes(0, 0, nnz), (size_t)40 * (size_t)nnz);
  // 17 rows: the array of bytes takes 64 bytes, each of the ten of 4-byte elements 128 and each
  // of the eleven of 8-byte elements 192.
  GPRS_CHECK_EQ(state_array_bytes(17, 0, 0), (size_t)(1 * 64 + 10 * 128 + 11 * 192));
}
