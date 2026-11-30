/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Preparing fresh host memory as a download target: first touch on several threads, then
// page-locking, then the download. Usage: touch [GiB]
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
static void line(const char* what, int threads, double seconds)
{
  printf(
    "%-52s %2d thr %8.3f s %8.1f GiB/s\n", what, threads, seconds, (double)n / (1 << 30) / seconds);
}
static char* fresh(bool huge)
{
  void* p = nullptr;
  if (posix_memalign(&p, (size_t)2 << 20, n) != 0) { exit(2); }
  madvise(p, n, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
  return (char*)p;
}
static void touch(char* p, int threads)
{
  std::vector<std::thread> pool;
  size_t part = (n / threads + ((size_t)2 << 20) - 1) & ~(((size_t)2 << 20) - 1);
  for (int t = 0; t < threads; ++t) {
    size_t from = (size_t)t * part, to = from + part < n ? from + part : n;
    if (from >= n) { break; }
    pool.emplace_back([=] { memset(p + from, 0, to - from); });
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
  for (int huge = 1; huge >= 0; --huge) {
    printf("-- %s pages\n", huge ? "2 MiB (madvise)" : "4 KiB");
    for (int threads : {1, 4, 8, 16}) {
      char* p  = fresh(huge);
      double t = now();
      touch(p, threads);
      line("first touch", threads, now() - t);
      if (threads == 8) {
        t = now();
        CK(cudaHostRegister(p, n, cudaHostRegisterDefault));
        double r = now() - t;
        line("  then cudaHostRegister", 1, r);
        t = now();
        CK(cudaMemcpy(p, dev, n, cudaMemcpyDeviceToHost));
        line("  then device to host", 1, now() - t);
        CK(cudaHostUnregister(p));
      }
      free(p);
    }
    char* p  = fresh(huge);
    double t = now();
    CK(cudaHostRegister(p, n, cudaHostRegisterDefault));
    line("cudaHostRegister of memory never touched", 1, now() - t);
    t = now();
    CK(cudaMemcpy(p, dev, n, cudaMemcpyDeviceToHost));
    line("  then device to host", 1, now() - t);
    CK(cudaHostUnregister(p));
    free(p);
  }
  return 0;
}
