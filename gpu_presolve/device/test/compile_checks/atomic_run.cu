/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// One integer atomic of CUDA on one integer type: many threads update few cells, and the cells
// must be what a host loop gives. Compiled once per pair by atomics.sh:
//   nvcc -DATOMIC_TYPE_ID=<0 to 7> -DATOMIC_OP=<add|or|min|cas> atomic_run.cu
// It is compiled for a pair only after the one-line kernel of atomics.sh compiled for it.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define OP_add       1
#define OP_or        2
#define OP_min       3
#define OP_cas       4
#define PASTE(a, b)  a##b
#define OP_ID(op)    PASTE(OP_, op)
#define ATOMIC_OP_ID OP_ID(ATOMIC_OP)
#define TEXT_OF(x)   #x
#define TEXT(x)      TEXT_OF(x)

// The types in the order of atomics.sh.
#if ATOMIC_TYPE_ID == 0
#define ATOMIC_TYPE signed char
#elif ATOMIC_TYPE_ID == 1
#define ATOMIC_TYPE unsigned char
#elif ATOMIC_TYPE_ID == 2
#define ATOMIC_TYPE short
#elif ATOMIC_TYPE_ID == 3
#define ATOMIC_TYPE unsigned short
#elif ATOMIC_TYPE_ID == 4
#define ATOMIC_TYPE int
#elif ATOMIC_TYPE_ID == 5
#define ATOMIC_TYPE unsigned int
#elif ATOMIC_TYPE_ID == 6
#define ATOMIC_TYPE long long
#else
#define ATOMIC_TYPE unsigned long long
#endif

typedef ATOMIC_TYPE cell_t;

// A value for unit i: keys spread over the range of the type for the minimum, one bit for the
// or, small numbers for the sums.
__host__ __device__ inline uint64_t mix(uint64_t i)
{
  uint64_t z = (i + 1) * 0x9e3779b97f4a7c15ull;
  z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

__host__ __device__ inline cell_t value_of(int64_t i)
{
#if ATOMIC_OP_ID == OP_or
  return (cell_t)((cell_t)1 << (mix(i) % (8 * sizeof(cell_t) - 1)));
#elif ATOMIC_OP_ID == OP_min
  // The sign bit is cleared for a signed type.
  return (cell_t)(((uint64_t)i * 0x9e3779b97f4a7c15ull + 12345) >> 1);
#else
  return (cell_t)(mix(i) % 7);
#endif
}

__host__ __device__ inline cell_t start_value()
{
#if ATOMIC_OP_ID == OP_min
  return (cell_t)(~(uint64_t)0 >> (64 - 8 * sizeof(cell_t) + ((cell_t)-1 < (cell_t)0 ? 1 : 0)));
#else
  return (cell_t)0;
#endif
}

__global__ void update(cell_t* cells, int m, int64_t n)
{
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  cell_t* cell = cells + (mix(i) >> 20) % m;
  cell_t value = value_of(i);
#if ATOMIC_OP_ID == OP_add
  atomicAdd(cell, value);
#elif ATOMIC_OP_ID == OP_or
  atomicOr(cell, value);
#elif ATOMIC_OP_ID == OP_min
  atomicMin(cell, value);
#else
  cell_t seen = *cell;
  for (;;) {
    cell_t before = seen;
    seen          = atomicCAS(cell, before, (cell_t)(before + value));
    if (seen == before) { break; }
  }
#endif
}

int main(int argc, char** argv)
{
  int64_t n = argc > 1 ? std::atoll(argv[1]) : 10000000;
  int m     = argc > 2 ? std::atoi(argv[2]) : 100000;
  std::vector<cell_t> host(m, start_value()), device(m);
  for (int64_t i = 0; i < n; ++i) {
    cell_t& cell = host[(mix(i) >> 20) % m];
    cell_t value = value_of(i);
#if ATOMIC_OP_ID == OP_or
    cell = (cell_t)(cell | value);
#elif ATOMIC_OP_ID == OP_min
    cell = value < cell ? value : cell;
#else
    cell = (cell_t)(cell + value);
#endif
  }
  cell_t* cells = nullptr;
  bool ok       = cudaMalloc((void**)&cells, m * sizeof(cell_t)) == cudaSuccess;
  ok            = ok && cudaMemcpy(cells,
                        std::vector<cell_t>(m, start_value()).data(),
                        m * sizeof(cell_t),
                        cudaMemcpyHostToDevice) == cudaSuccess;
  if (ok) {
    update<<<(unsigned)((n + 255) / 256), 256>>>(cells, m, n);
    ok = cudaDeviceSynchronize() == cudaSuccess;
  }
  ok = ok &&
       cudaMemcpy(device.data(), cells, m * sizeof(cell_t), cudaMemcpyDeviceToHost) == cudaSuccess;
  int64_t differ = 0;
  for (int k = 0; k < m; ++k) {
    differ += host[k] != device[k];
  }
  std::printf(
    "{\"check\": \"atomic_run\", \"type\": \"%s\", \"op\": \"%s\", \"bits\": %d, "
    "\"units\": %lld, \"cells\": %d, \"cuda_ok\": %s, \"cells_that_differ\": %lld}\n",
    TEXT(ATOMIC_TYPE),
    TEXT(ATOMIC_OP),
    (int)(8 * sizeof(cell_t)),
    (long long)n,
    m,
    ok ? "true" : "false",
    (long long)differ);
  return ok && differ == 0 ? 0 : 1;
}
