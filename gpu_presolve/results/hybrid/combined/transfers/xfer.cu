/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Transfer rates between host and device memory on one node: pageable, page-locked and
// registered huge-page host memory, both directions, and both directions at once.
// Usage: xfer [GiB]
#include <cuda_runtime.h>

#include <sys/mman.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
static void line(const char* what, double seconds)
{
  printf("%-58s %8.3f s %8.1f GiB/s\n", what, seconds, (double)n / (1 << 30) / seconds);
}
static void* fresh(bool huge)
{
  void* p = nullptr;
  if (posix_memalign(&p, (size_t)2 << 20, n) != 0) { exit(2); }
  madvise(p, n, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
  return p;
}

int main(int argc, char** argv)
{
  n        = (size_t)(argc > 1 ? atol(argv[1]) : 4) << 30;
  double t = now();
  CK(cudaSetDevice(0));
  CK(cudaFree(nullptr));
  printf("%-58s %8.3f s\n", "first CUDA call (context)", now() - t);

  t = now();
  char *dev, *dev2;
  CK(cudaMalloc(&dev, n));
  CK(cudaMalloc(&dev2, n));
  printf("%-58s %8.3f s\n", "cudaMalloc, two blocks", now() - t);
  CK(cudaMemset(dev, 1, n));
  CK(cudaMemset(dev2, 2, n));
  CK(cudaDeviceSynchronize());
  cudaStream_t s1, s2;
  CK(cudaStreamCreate(&s1));
  CK(cudaStreamCreate(&s2));

  for (int huge = 0; huge < 2; ++huge) {
    printf("-- pageable host memory, %s pages\n", huge ? "2 MiB (madvise)" : "4 KiB");
    char* p = (char*)fresh(huge);
    t       = now();
    CK(cudaMemcpy(p, dev, n, cudaMemcpyDeviceToHost));
    line("device to host, memory never touched", now() - t);
    t = now();
    CK(cudaMemcpy(p, dev, n, cudaMemcpyDeviceToHost));
    line("device to host, memory touched before", now() - t);
    t = now();
    CK(cudaMemcpy(dev, p, n, cudaMemcpyHostToDevice));
    line("host to device", now() - t);
    t = now();
    CK(cudaHostRegister(p, n, cudaHostRegisterDefault));
    line("cudaHostRegister (page-lock what exists)", now() - t);
    t = now();
    CK(cudaMemcpy(p, dev, n, cudaMemcpyDeviceToHost));
    line("device to host, registered", now() - t);
    t = now();
    CK(cudaMemcpy(dev, p, n, cudaMemcpyHostToDevice));
    line("host to device, registered", now() - t);
    t = now();
    CK(cudaHostUnregister(p));
    line("cudaHostUnregister", now() - t);
    char* q = (char*)fresh(huge);
    t       = now();
    memset(q, 0, n);
    line("host first touch alone (memset, one thread)", now() - t);
    t = now();
    memcpy(q, p, n);
    line("host memcpy, both touched (one thread)", now() - t);
    free(p);
    free(q);
  }

  printf("-- page-locked host memory from cudaHostAlloc\n");
  char *a, *b;
  t = now();
  CK(cudaHostAlloc(&a, n, cudaHostAllocDefault));
  line("cudaHostAlloc", now() - t);
  CK(cudaHostAlloc(&b, n, cudaHostAllocDefault));
  for (int pass = 0; pass < 2; ++pass) {
    t = now();
    CK(cudaMemcpy(a, dev, n, cudaMemcpyDeviceToHost));
    line(pass ? "device to host, second time" : "device to host", now() - t);
    t = now();
    CK(cudaMemcpy(dev, a, n, cudaMemcpyHostToDevice));
    line(pass ? "host to device, second time" : "host to device", now() - t);
  }
  t = now();
  CK(cudaMemcpyAsync(dev, a, n, cudaMemcpyHostToDevice, s1));
  CK(cudaMemcpyAsync(b, dev2, n, cudaMemcpyDeviceToHost, s2));
  CK(cudaStreamSynchronize(s1));
  CK(cudaStreamSynchronize(s2));
  line("both directions at once (rate of each)", now() - t);
  t = now();
  CK(cudaMemcpyAsync(dev, a, n, cudaMemcpyHostToDevice, s1));
  CK(cudaMemcpyAsync(dev2, b, n, cudaMemcpyHostToDevice, s2));
  CK(cudaStreamSynchronize(s1));
  CK(cudaStreamSynchronize(s2));
  line("two uploads at once (rate of each)", now() - t);
  t = now();
  CK(cudaMemcpyAsync(dev, a, n, cudaMemcpyHostToDevice, s1));
  double queued                   = now() - t;
  volatile unsigned long long sum = 0;
  for (size_t i = 0; i < n; i += 64) {
    sum += (unsigned char)b[i];
  }
  double host_done = now() - t;
  CK(cudaStreamSynchronize(s1));
  printf(
    "%-58s %8.3f s (call returns after %.4f s, host loop over the other block done at %.3f s)\n",
    "upload with host work during it",
    now() - t,
    queued,
    host_done);
  t = now();
  CK(cudaFreeHost(a));
  line("cudaFreeHost", now() - t);
  CK(cudaFreeHost(b));
  t = now();
  CK(cudaFree(dev));
  CK(cudaFree(dev2));
  printf("%-58s %8.3f s\n", "cudaFree, two blocks", now() - t);
  return 0;
}
