/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Ways to create the pages of fresh host memory on several threads. Usage: pages [GiB]
#include <sys/mman.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

static double now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static size_t n;
static char* fresh(bool huge)
{
  void* p = nullptr;
  if (posix_memalign(&p, (size_t)2 << 20, n) != 0) { exit(2); }
  madvise(p, n, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
  return (char*)p;
}
// f(first byte, bytes) for every piece; dealt in turn, or one range per thread (piece 0).
static void on_threads(int threads, size_t piece, const std::function<void(size_t, size_t)>& f)
{
  std::vector<std::thread> pool;
  if (piece == 0) { piece = (n / threads + 4095) / 4096 * 4096; }
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([=, &f] {
      for (size_t k = t; k * piece < n; k += threads) {
        size_t from = k * piece;
        f(from, from + piece < n ? piece : n - from);
      }
    });
  }
  for (auto& t : pool) {
    t.join();
  }
}

int main(int argc, char** argv)
{
  n                = (size_t)(argc > 1 ? atol(argv[1]) : 4) << 30;
  const size_t mib = (size_t)1 << 20;
  char* source     = fresh(true);
  memset(source, 1, n);
  for (int huge = 1; huge >= 0; --huge) {
    printf("-- %s pages\n", huge ? "2 MiB (madvise)" : "4 KiB");
    struct way_t {
      const char* name;
      size_t piece;
      std::function<void(char*, size_t)> f;
    };
    std::vector<way_t> ways = {
      {"MADV_POPULATE_WRITE, pieces of 16 MiB",
       16 * mib,
       [](char* p, size_t bytes) { madvise(p, bytes, MADV_POPULATE_WRITE); }},
      {"MADV_POPULATE_WRITE, one range per thread",
       0,
       [](char* p, size_t bytes) { madvise(p, bytes, MADV_POPULATE_WRITE); }},
      {"one byte written per 4 KiB, pieces of 16 MiB",
       16 * mib,
       [](char* p, size_t bytes) {
         for (size_t k = 0; k < bytes; k += 4096) {
           *(volatile char*)(p + k) = 0;
         }
       }},
      {"one byte written per 4 KiB, one range per thread",
       0,
       [](char* p, size_t bytes) {
         for (size_t k = 0; k < bytes; k += 4096) {
           *(volatile char*)(p + k) = 0;
         }
       }},
      {"compare and swap of one byte per 4 KiB, pieces of 16 MiB",
       16 * mib,
       [](char* p, size_t bytes) {
         for (size_t k = 0; k < bytes; k += 4096) {
           char seen = 0;
           __atomic_compare_exchange_n(
             p + k, &seen, seen, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
         }
       }},
      {"memcpy from a block that exists, pieces of 4 MiB", 4 * mib, nullptr},
    };
    for (const way_t& way : ways) {
      for (int threads : {1, 4, 8, 12, 16}) {
        char* p  = fresh(huge);
        double t = now();
        on_threads(threads, way.piece, [&](size_t from, size_t bytes) {
          if (way.f) {
            way.f(p + from, bytes);
          } else {
            memcpy(p + from, source + from, bytes);
          }
        });
        double seconds = now() - t;
        printf("%-58s %2d thr %8.3f s %8.1f GiB/s\n",
               way.name,
               threads,
               seconds,
               (double)n / (1 << 30) / seconds);
        fflush(stdout);
        free(p);
      }
    }
  }
  return 0;
}
