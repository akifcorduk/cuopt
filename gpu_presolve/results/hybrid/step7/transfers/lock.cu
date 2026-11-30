/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// What the rate of cudaHostRegister depends on: the border of the range against the huge
// pages, a copy from the device that runs meanwhile, threads that create pages meanwhile,
// and the size of the range. Usage: lock [GiB]
#include <cuda_runtime.h>

#include <sys/mman.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static double now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define CK(x)                                                                 \
  do {                                                                        \
    cudaError_t e_ = (x);                                                     \
    if (e_ != cudaSuccess) {                                                  \
      printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

static size_t n;
static const size_t mib = (size_t)1 << 20;
static char* fresh(size_t bytes)
{
  void* p = nullptr;
  if (posix_memalign(&p, 2 * mib, bytes) != 0) { exit(2); }
  madvise(p, bytes, MADV_HUGEPAGE);
  return (char*)p;
}
static void touch(char* p, size_t bytes, int threads)
{
  std::vector<std::thread> pool;
  size_t part = (bytes / threads + 2 * mib - 1) / (2 * mib) * (2 * mib);
  for (int t = 0; t < threads; ++t) {
    size_t from = (size_t)t * part, to = from + part < bytes ? from + part : bytes;
    if (from >= bytes) { break; }
    pool.emplace_back([=] {
      for (size_t k = from; k < to; k += 4096) {
        char seen = 0;
        __atomic_compare_exchange_n(p + k, &seen, seen, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
      }
    });
  }
  for (auto& t : pool) {
    t.join();
  }
}

int main(int argc, char** argv)
{
  n = (size_t)(argc > 1 ? atol(argv[1]) : 4) << 30;
  CK(cudaSetDevice(0));
  char* dev;
  CK(cudaMalloc(&dev, n));
  CK(cudaMemset(dev, 1, n));
  CK(cudaDeviceSynchronize());
  cudaStream_t stream;
  CK(cudaStreamCreate(&stream));
  struct way_t {
    const char* name;
    size_t shift, chunk;
    bool copy, pages;
  };
  const way_t ways[] = {
    {"ranges of 64 MiB on borders of huge pages", 0, 64 * mib, false, false},
    {"ranges of 64 MiB, 4 KiB behind a border", 4096, 64 * mib, false, false},
    {"ranges of 16 MiB on borders", 0, 16 * mib, false, false},
    {"ranges of 256 MiB on borders", 0, 256 * mib, false, false},
    {"ranges of 64 MiB on borders, each copied to at once", 0, 64 * mib, true, false},
    {"ranges of 64 MiB behind a border, each copied to at once", 4096, 64 * mib, true, false},
    {"ranges of 256 MiB on borders, each copied to at once", 0, 256 * mib, true, false},
    {"ranges of 64 MiB on borders, 8 threads make pages meanwhile", 0, 64 * mib, false, true},
  };
  for (const way_t& way : ways) {
    char* p = fresh(n + 2 * mib);
    touch(p, n + 2 * mib, 8);
    char* other = way.pages ? fresh(8 * n) : nullptr;
    std::thread pages;
    if (way.pages) {
      pages = std::thread([&] { touch(other, 8 * n, 8); });
    }
    double locking = 0., begin = now();
    for (size_t from = 0; from < n; from += way.chunk) {
      double t = now();
      CK(cudaHostRegister(p + way.shift + from, way.chunk, cudaHostRegisterDefault));
      locking += now() - t;
      if (way.copy) {
        CK(cudaMemcpyAsync(
          p + way.shift + from, dev + from, way.chunk, cudaMemcpyDeviceToHost, stream));
      }
    }
    CK(cudaStreamSynchronize(stream));
    double all = now() - begin;
    printf("%-62s lock %6.3f s %6.1f GiB/s, all %6.3f s %6.1f GiB/s\n",
           way.name,
           locking,
           (double)n / (1 << 30) / locking,
           all,
           (double)n / (1 << 30) / all);
    fflush(stdout);
    if (way.pages) { pages.join(); }
    for (size_t from = 0; from < n; from += way.chunk) {
      CK(cudaHostUnregister(p + way.shift + from));
    }
    free(p);
    free(other);
  }
  return 0;
}
