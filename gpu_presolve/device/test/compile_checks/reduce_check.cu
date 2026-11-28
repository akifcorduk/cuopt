/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// What a library reduction of doubles gives (Stage 1 GPU plan, section 5 and AM-33): the sum
// of the same numbers by thrust::reduce, cub::DeviceReduce::Sum, thrust::reduce_by_key and
// cub::DeviceSegmentedReduce::Sum, each twice on two uploads of the data, against the host's
// loop in storage order. Prints one JSON line per size and library call.
//
//   nvcc -std=c++17 -O2 reduce_check.cu -o reduce_check && ./reduce_check

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/version.h>
#include <cub/cub.cuh>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

uint64_t image(double x)
{
  uint64_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

uint64_t mix(uint64_t i)
{
  uint64_t z = (i + 1) * 0x9e3779b97f4a7c15ull;
  z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Terms as an activity has them: both signs, 20 binary orders.
double term(uint64_t i)
{
  uint64_t u      = mix(i);
  double mantissa = 1. + (double)(u >> 12) * 0x1p-52;
  int exponent    = (int)(mix(u) % 21) - 10;
  return ((u & 1) ? -1. : 1.) * std::ldexp(mantissa, exponent);
}

struct row_of_t {
  int64_t length;
  __host__ __device__ int64_t operator()(int64_t i) const { return i / length; }
};

double cub_sum(const thrust::device_vector<double>& data)
{
  thrust::device_vector<double> result(1);
  size_t bytes = 0;
  cub::DeviceReduce::Sum(nullptr, bytes, data.data().get(), result.data().get(), data.size());
  thrust::device_vector<char> storage(bytes);
  cub::DeviceReduce::Sum(
    storage.data().get(), bytes, data.data().get(), result.data().get(), data.size());
  return result[0];
}

std::vector<double> by_key(const thrust::device_vector<double>& data, int64_t length)
{
  int64_t rows = (data.size() + length - 1) / length;
  thrust::device_vector<int64_t> keys(rows);
  thrust::device_vector<double> sums(rows);
  auto row =
    thrust::make_transform_iterator(thrust::counting_iterator<int64_t>(0), row_of_t{length});
  thrust::reduce_by_key(row, row + data.size(), data.begin(), keys.begin(), sums.begin());
  std::vector<double> out(rows);
  thrust::copy(sums.begin(), sums.end(), out.begin());
  return out;
}

std::vector<double> segmented(const thrust::device_vector<double>& data, int64_t length)
{
  int64_t rows = (data.size() + length - 1) / length;
  std::vector<int64_t> start(rows + 1);
  for (int64_t r = 0; r <= rows; ++r) {
    start[r] = r * length < (int64_t)data.size() ? r * length : (int64_t)data.size();
  }
  thrust::device_vector<int64_t> offsets(start.begin(), start.end());
  thrust::device_vector<double> sums(rows);
  size_t bytes = 0;
  cub::DeviceSegmentedReduce::Sum(nullptr,
                                  bytes,
                                  data.data().get(),
                                  sums.data().get(),
                                  rows,
                                  offsets.data().get(),
                                  offsets.data().get() + 1);
  thrust::device_vector<char> storage(bytes);
  cub::DeviceSegmentedReduce::Sum(storage.data().get(),
                                  bytes,
                                  data.data().get(),
                                  sums.data().get(),
                                  rows,
                                  offsets.data().get(),
                                  offsets.data().get() + 1);
  std::vector<double> out(rows);
  thrust::copy(sums.begin(), sums.end(), out.begin());
  return out;
}

int64_t rows_that_differ(const std::vector<double>& a, const std::vector<double>& b)
{
  int64_t differ = 0;
  for (size_t r = 0; r < a.size(); ++r) {
    differ += image(a[r]) != image(b[r]);
  }
  return differ;
}

}  // namespace

int main()
{
  std::printf("{\"check\": \"reduce\", \"thrust_version\": %d, \"cub_version\": %d}\n",
              THRUST_VERSION,
              CUB_VERSION);
  const int64_t sizes[] = {1000, 100000, 1000000, 10000000, 100000000};
  for (int64_t n : sizes) {
    std::vector<double> host(n);
    for (int64_t i = 0; i < n; ++i) {
      host[i] = term((uint64_t)i);
    }
    double loop = 0.;
    for (int64_t i = 0; i < n; ++i) {
      loop += host[i];
    }
    // Two uploads: the second run reads other memory.
    thrust::device_vector<double> first(host.begin(), host.end());
    thrust::device_vector<double> second(host.begin(), host.end());

    double thrust_1 = thrust::reduce(thrust::device, first.begin(), first.end(), 0.);
    double thrust_2 = thrust::reduce(thrust::device, second.begin(), second.end(), 0.);
    std::printf(
      "{\"check\": \"reduce\", \"call\": \"thrust::reduce\", \"n\": %lld, "
      "\"host_loop\": \"%016llx\", \"run_1\": \"%016llx\", \"run_2\": \"%016llx\", "
      "\"runs_equal\": %s, \"equals_host_loop\": %s}\n",
      (long long)n,
      (unsigned long long)image(loop),
      (unsigned long long)image(thrust_1),
      (unsigned long long)image(thrust_2),
      image(thrust_1) == image(thrust_2) ? "true" : "false",
      image(thrust_1) == image(loop) ? "true" : "false");

    double cub_1 = cub_sum(first);
    double cub_2 = cub_sum(second);
    std::printf(
      "{\"check\": \"reduce\", \"call\": \"cub::DeviceReduce::Sum\", \"n\": %lld, "
      "\"host_loop\": \"%016llx\", \"run_1\": \"%016llx\", \"run_2\": \"%016llx\", "
      "\"runs_equal\": %s, \"equals_host_loop\": %s}\n",
      (long long)n,
      (unsigned long long)image(loop),
      (unsigned long long)image(cub_1),
      (unsigned long long)image(cub_2),
      image(cub_1) == image(cub_2) ? "true" : "false",
      image(cub_1) == image(loop) ? "true" : "false");

    // Rows of 7, 100 and 1,000 entries: the host loop per row.
    for (int64_t length : {7, 100, 1000}) {
      int64_t rows = (n + length - 1) / length;
      std::vector<double> row_loop(rows, 0.);
      for (int64_t i = 0; i < n; ++i) {
        row_loop[i / length] += host[i];
      }
      std::vector<double> key_1 = by_key(first, length), key_2 = by_key(second, length);
      std::printf(
        "{\"check\": \"reduce\", \"call\": \"thrust::reduce_by_key\", \"n\": %lld, "
        "\"row_length\": %lld, \"rows\": %lld, \"rows_differ_between_runs\": %lld, "
        "\"rows_differ_from_host_loop\": %lld}\n",
        (long long)n,
        (long long)length,
        (long long)rows,
        (long long)rows_that_differ(key_1, key_2),
        (long long)rows_that_differ(key_1, row_loop));
      std::vector<double> seg_1 = segmented(first, length), seg_2 = segmented(second, length);
      std::printf(
        "{\"check\": \"reduce\", \"call\": \"cub::DeviceSegmentedReduce::Sum\", "
        "\"n\": %lld, \"row_length\": %lld, \"rows\": %lld, "
        "\"rows_differ_between_runs\": %lld, \"rows_differ_from_host_loop\": %lld}\n",
        (long long)n,
        (long long)length,
        (long long)rows,
        (long long)rows_that_differ(seg_1, seg_2),
        (long long)rows_that_differ(seg_1, row_loop));
    }
    std::fflush(stdout);
  }
  return 0;
}
