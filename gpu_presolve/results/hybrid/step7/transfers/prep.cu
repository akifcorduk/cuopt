/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// What preparing host memory for transfers costs on one node, on several threads: creating
// pages, page-locking disjoint ranges, a staging ring for uploads, a download into fresh
// memory that is prepared piece by piece, and whether page-locking on a helper thread holds
// up kernel launches of the main thread. Usage: prep [GiB]
#include <cuda_runtime.h>

#include <sys/mman.h>

// The headers of the build environment are older than the kernel of the node.
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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
static const size_t chunk = (size_t)64 << 20;
static void line(const char* what, int threads, double seconds, size_t bytes = 0)
{
  printf("%-58s %2d thr %8.3f s %8.1f GiB/s\n",
         what,
         threads,
         seconds,
         (double)(bytes ? bytes : n) / (1 << 30) / seconds);
  fflush(stdout);
}
static char* fresh(bool huge, size_t bytes = 0)
{
  void* p = nullptr;
  if (posix_memalign(&p, (size_t)2 << 20, bytes ? bytes : n) != 0) { exit(2); }
  madvise(p, bytes ? bytes : n, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
  return (char*)p;
}
// f(first byte, bytes) for every chunk, the chunks dealt to `threads` threads in turn.
static void on_threads(int threads, size_t piece, const std::function<void(int, size_t, size_t)>& f)
{
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([=, &f] {
      for (size_t k = t; k * piece < n; k += threads) {
        size_t from = k * piece;
        f(t, from, from + piece < n ? piece : n - from);
      }
    });
  }
  for (auto& t : pool) {
    t.join();
  }
}

__global__ void nothing_kernel(int* cell) { cell[0] = 1; }

int main(int argc, char** argv)
{
  n = (size_t)(argc > 1 ? atol(argv[1]) : 4) << 30;
  CK(cudaSetDevice(0));
  char *dev, *dev2;
  CK(cudaMalloc(&dev, n));
  CK(cudaMalloc(&dev2, n));
  CK(cudaMemset(dev, 1, n));
  CK(cudaMemset(dev2, 2, n));
  CK(cudaDeviceSynchronize());
  cudaStream_t streams[16];
  for (auto& s : streams) {
    CK(cudaStreamCreate(&s));
  }

  for (int huge = 1; huge >= 0; --huge) {
    printf("-- %s pages\n", huge ? "2 MiB (madvise)" : "4 KiB");
    for (int threads : {1, 2, 4, 8, 16}) {
      char* p  = fresh(huge);
      double t = now();
      on_threads(threads, chunk, [&](int, size_t from, size_t bytes) {
        if (madvise(p + from, bytes, MADV_POPULATE_WRITE) != 0) { memset(p + from, 0, bytes); }
      });
      line("create pages (MADV_POPULATE_WRITE)", threads, now() - t);
      t = now();
      on_threads(threads, chunk, [&](int, size_t from, size_t bytes) {
        CK(cudaHostRegister(p + from, bytes, cudaHostRegisterDefault));
      });
      line("  cudaHostRegister by chunks of 64 MiB", threads, now() - t);
      if (threads == 1) {
        // One copy over ranges that were locked by separate calls is refused.
        cudaError_t whole = cudaMemcpy(p, dev, n, cudaMemcpyDeviceToHost);
        printf("  one copy from the device over all chunks: %s\n", cudaGetErrorString(whole));
        cudaGetLastError();
        whole = cudaMemcpy(p + chunk / 2, dev, chunk, cudaMemcpyDeviceToHost);
        printf("  one copy over the border of two chunks: %s\n", cudaGetErrorString(whole));
        cudaGetLastError();
        t = now();
        for (size_t from = 0; from < n; from += chunk) {
          CK(cudaMemcpyAsync(p + from, dev + from, chunk, cudaMemcpyDeviceToHost, streams[0]));
        }
        CK(cudaStreamSynchronize(streams[0]));
        line("  a copy from the device per chunk, one stream", 1, now() - t);
        t = now();
        memset(p, 0, n);
        line("  memset of the locked block (a resize)", 1, now() - t);
      }
      t = now();
      on_threads(
        threads, chunk, [&](int, size_t from, size_t) { CK(cudaHostUnregister(p + from)); });
      line("  cudaHostUnregister by chunks", threads, now() - t);
      t = now();
      free(p);
      line("  free", 1, now() - t);
    }
    // A download into fresh memory, every piece prepared right before its copy.
    for (int threads : {4, 8, 16}) {
      char* p  = fresh(huge);
      double t = now();
      on_threads(threads, chunk, [&](int who, size_t from, size_t bytes) {
        madvise(p + from, bytes, MADV_POPULATE_WRITE);
        CK(cudaHostRegister(p + from, bytes, cudaHostRegisterDefault));
        CK(cudaMemcpyAsync(p + from, dev + from, bytes, cudaMemcpyDeviceToHost, streams[who]));
        CK(cudaStreamSynchronize(streams[who]));
        CK(cudaHostUnregister(p + from));
      });
      line("download: pages, lock, copy, unlock per chunk", threads, now() - t);
      if (memcmp(p + n - chunk, p, chunk) != 0 || p[0] != 1) { printf("WRONG BYTES\n"); }
      free(p);
    }
  }

  {
    char* p = fresh(true);
    madvise(p, n, MADV_POPULATE_WRITE);
    CK(cudaHostRegister(p + chunk, chunk, cudaHostRegisterDefault));
    cudaError_t part = cudaMemcpy(p, dev, 2 * chunk, cudaMemcpyDeviceToHost);
    printf("one copy over pageable and locked memory: %s\n", cudaGetErrorString(part));
    cudaGetLastError();
    part = cudaMemcpy(p + chunk + 4096, dev, chunk - 8192, cudaMemcpyDeviceToHost);
    printf("one copy inside a locked range: %s\n", cudaGetErrorString(part));
    cudaGetLastError();
    // A second lock of pages that hold a locked range, and of a part of one.
    part = cudaHostRegister(p + chunk / 2, chunk, cudaHostRegisterDefault);
    printf("lock over a locked range: %s\n", cudaGetErrorString(part));
    cudaGetLastError();
    part = cudaHostRegister(p + chunk + 4096, 8192, cudaHostRegisterDefault);
    printf("lock inside a locked range: %s\n", cudaGetErrorString(part));
    cudaGetLastError();
    part = cudaHostRegister(p + 100, 5000, cudaHostRegisterDefault);
    printf("lock of a range that is not aligned to pages: %s\n", cudaGetErrorString(part));
    if (part == cudaSuccess) {
      part = cudaMemcpy(p + 100, dev, 5000, cudaMemcpyDeviceToHost);
      printf("  copy into it: %s\n", cudaGetErrorString(part));
      part = cudaMemcpy(p, dev, 4096, cudaMemcpyDeviceToHost);
      printf("  copy into its first page from the page start: %s\n", cudaGetErrorString(part));
      cudaGetLastError();
      CK(cudaHostUnregister(p + 100));
    }
    cudaGetLastError();
    CK(cudaHostUnregister(p + chunk));
    free(p);
  }
  printf("-- uploads from a block on 4 KiB pages that the caller wrote\n");
  char* src = fresh(false);
  for (size_t i = 0; i < n; i += 8) {
    *(unsigned long long*)(src + i) = i * 0x9e3779b97f4a7c15ull;
  }
  char* back = fresh(true);
  memset(back, 0, n);
  auto verify = [&](const char* what) {
    CK(cudaMemcpy(back, dev, n, cudaMemcpyDeviceToHost));
    if (memcmp(back, src, n) != 0) { printf("WRONG BYTES after %s\n", what); }
    CK(cudaMemset(dev, 0, n));
  };
  double t = now();
  CK(cudaMemcpy(dev, src, n, cudaMemcpyHostToDevice));
  line("pageable, one call", 1, now() - t);
  verify("pageable");
  for (int threads : {1, 2, 4, 8}) {
    double begin = now();
    on_threads(threads, chunk, [&](int, size_t from, size_t bytes) {
      CK(cudaHostRegister(src + from, bytes, cudaHostRegisterDefault));
    });
    double locked = now();
    for (size_t from = 0; from < n; from += chunk) {
      CK(cudaMemcpyAsync(dev + from, src + from, chunk, cudaMemcpyHostToDevice, streams[0]));
    }
    CK(cudaStreamSynchronize(streams[0]));
    double copied = now();
    on_threads(
      threads, chunk, [&](int, size_t from, size_t) { CK(cudaHostUnregister(src + from)); });
    double end = now();
    printf("  lock %.3f copy %.3f unlock %.3f\n", locked - begin, copied - locked, end - copied);
    line("in place: lock by chunks, copy, unlock", threads, end - begin);
    verify("in place");
    // The copy of a chunk starts when it is locked; the unlocking follows the copy.
    begin = now();
    on_threads(threads, chunk, [&](int who, size_t from, size_t bytes) {
      CK(cudaHostRegister(src + from, bytes, cudaHostRegisterDefault));
      CK(cudaMemcpyAsync(dev + from, src + from, bytes, cudaMemcpyHostToDevice, streams[who]));
      CK(cudaStreamSynchronize(streams[who]));
      CK(cudaHostUnregister(src + from));
    });
    line("in place: lock, copy, unlock per chunk and thread", threads, now() - begin);
    verify("in place per chunk");
  }
  for (size_t piece : {(size_t)4 << 20, (size_t)16 << 20, (size_t)64 << 20}) {
    for (int threads : {2, 4, 8, 16}) {
      double begin = now();
      // Two blocks per thread: one is filled while the other one is on its way.
      size_t ring_bytes = 2 * piece * threads;
      char* ring        = fresh(true, ring_bytes);
      madvise(ring, ring_bytes, MADV_POPULATE_WRITE);
      CK(cudaHostRegister(ring, ring_bytes, cudaHostRegisterDefault));
      double made = now();
      std::vector<int> turn(threads, 0);
      on_threads(threads, piece, [&](int who, size_t from, size_t bytes) {
        char* block = ring + (2 * who + turn[who]) * piece;
        memcpy(block, src + from, bytes);
        CK(cudaStreamSynchronize(streams[who]));
        CK(cudaMemcpyAsync(dev + from, block, bytes, cudaMemcpyHostToDevice, streams[who]));
        turn[who] ^= 1;
      });
      for (int who = 0; who < threads; ++who) {
        CK(cudaStreamSynchronize(streams[who]));
      }
      double copied = now();
      CK(cudaHostUnregister(ring));
      free(ring);
      double end = now();
      char what[96];
      snprintf(what,
               sizeof(what),
               "staging ring, pieces of %zu MiB (make %.3f, free %.3f)",
               piece >> 20,
               made - begin,
               end - copied);
      line(what, threads, end - begin);
      verify("staging ring");
    }
  }

  printf("-- kernel launches of the main thread while a helper page-locks\n");
  int* cell;
  CK(cudaMalloc(&cell, sizeof(int)));
  auto launches = [&](int count) {
    double begin = now();
    for (int k = 0; k < count; ++k) {
      nothing_kernel<<<1, 1, 0, streams[15]>>>(cell);
      CK(cudaStreamSynchronize(streams[15]));
    }
    return (now() - begin) / count;
  };
  launches(1000);
  printf("launch and wait, alone                    %8.1f us each\n", 1e6 * launches(20000));
  for (int huge = 1; huge >= 0; --huge) {
    char* p = fresh(huge);
    madvise(p, n, MADV_POPULATE_WRITE);
    bool stop      = false;
    double seconds = 0.;
    std::thread helper([&] {
      double begin = now();
      while (!stop) {
        for (size_t from = 0; from < n; from += chunk) {
          CK(cudaHostRegister(p + from, chunk, cudaHostRegisterDefault));
        }
        for (size_t from = 0; from < n; from += chunk) {
          CK(cudaHostUnregister(p + from));
        }
      }
      seconds = now() - begin;
    });
    double each = launches(20000);
    stop        = true;
    helper.join();
    printf("launch and wait, helper locks and unlocks %8.1f us each (%s pages)\n",
           1e6 * each,
           huge ? "2 MiB" : "4 KiB");
    free(p);
  }
  {
    bool stop = false;
    std::thread helper([&] {
      while (!stop) {
        char* p = fresh(true);
        on_threads(8, chunk, [&](int, size_t from, size_t bytes) {
          madvise(p + from, bytes, MADV_POPULATE_WRITE);
        });
        free(p);
      }
    });
    double each = launches(20000);
    stop        = true;
    helper.join();
    printf("launch and wait, 8 helpers create pages   %8.1f us each\n", 1e6 * each);
  }
  return 0;
}
