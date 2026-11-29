/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The helper of the kernel tests (singletons_test, fold_test, fills_test): a test uploads a model
// into device blocks that it owns, calls a launch function of src/kernels.hpp on the plain
// device pointers, and compares the outputs with the arrays of state_t(model, tol) bit for bit.
// It needs neither the device context nor the memory interface of the build. Plain C++ on the
// CUDA runtime: no kernel and no CCCL in here.
//
//   gprs::state_t st(model, tol);                 // the reference
//   stream_t stream;
//   device_model_t in(model);                     // the inputs of the build
//   device_column_store_t columns(st);            // what the transpose leaves on the device
//   device_array_t<int32_t> singletons(model.nrows);
//   launch_singletons(stream.get(), in.nrows, in.ncols, columns.csc_size_d.data(),
//                     columns.csc_start_d.data(), columns.csc_index.data(), singletons.data());
//   stream.wait();
//   results_t results;
//   results.push_back(compare_array("row_singletons", singletons, st.row_singletons));
//   int failures = print_differences("the model", results);
//
// What a device array of this helper gives a test beside the memory:
//   - it is filled with the byte 0xff when it is made (poison() does it again), so that an
//     element a kernel did not write is a NaN or -1 and not a zero that happens to be right;
//   - 64 guard bytes lie behind its last element, and compare_array() reports a kernel that
//     wrote there;
//   - an array of length 0 is a null pointer, as in the build: a kernel that touches it fails.
// A host array is anything with data() and size(): a std::vector or the array type of the
// state.

#pragma once

#include "../src/kernels.hpp"

#include <gprs/state.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gprs {
namespace device {
namespace test {

inline void cuda_check(cudaError_t status, const char* call, const char* file, int line)
{
  if (status == cudaSuccess) { return; }
  fprintf(
    stderr, "device test: %s failed: %s (%s:%d)\n", call, cudaGetErrorString(status), file, line);
  abort();
}

#define GPRS_TEST_CUDA(call) ::gprs::device::test::cuda_check((call), #call, __FILE__, __LINE__)

constexpr size_t guard_bytes        = 64;
constexpr unsigned char guard_byte  = 0x5a;
constexpr unsigned char poison_byte = 0xff;

// The stream of a test. get() is the first argument of a launch function.
class stream_t {
 public:
  stream_t() { GPRS_TEST_CUDA(cudaStreamCreate(&stream)); }
  ~stream_t() { cudaStreamDestroy(stream); }
  stream_t(const stream_t&)            = delete;
  stream_t& operator=(const stream_t&) = delete;

  void* get() const { return stream; }
  // Until every kernel launched on the stream has ended. A kernel that failed (an address
  // outside its arrays) ends the test here with the error of the runtime.
  void wait() const { GPRS_TEST_CUDA(cudaStreamSynchronize(stream)); }

 private:
  cudaStream_t stream;
};

// n elements of device memory, poisoned, with guard bytes behind them.
template <typename T>
class device_array_t {
 public:
  device_array_t() = default;
  explicit device_array_t(size_t n) { allocate(n); }
  // A copy of n host elements.
  device_array_t(const T* host, size_t n)
  {
    allocate(n);
    upload(host, n);
  }
  ~device_array_t() { release(); }
  device_array_t(const device_array_t&)            = delete;
  device_array_t& operator=(const device_array_t&) = delete;
  device_array_t(device_array_t&& other) noexcept : block(other.block), count(other.count)
  {
    other.block = nullptr;
    other.count = 0;
  }
  device_array_t& operator=(device_array_t&& other) noexcept
  {
    if (this != &other) {
      release();
      block = std::exchange(other.block, nullptr);
      count = std::exchange(other.count, 0);
    }
    return *this;
  }

  // The device pointer: null when the array has no element.
  T* data() const { return (T*)block; }
  size_t size() const { return count; }
  size_t bytes() const { return count * sizeof(T); }

  void upload(const T* host, size_t n)
  {
    if (n != count) {
      fprintf(stderr, "device test: upload of %zu elements into an array of %zu\n", n, count);
      abort();
    }
    if (n > 0) { GPRS_TEST_CUDA(cudaMemcpy(block, host, bytes(), cudaMemcpyHostToDevice)); }
  }

  // Waits for the kernels of every stream of the test, then copies.
  std::vector<T> download() const
  {
    std::vector<T> host(count);
    if (count > 0) {
      GPRS_TEST_CUDA(cudaDeviceSynchronize());
      GPRS_TEST_CUDA(cudaMemcpy(host.data(), block, bytes(), cudaMemcpyDeviceToHost));
    }
    return host;
  }

  void poison()
  {
    if (count > 0) { GPRS_TEST_CUDA(cudaMemset(block, poison_byte, bytes())); }
  }

  // Every byte of every element is still the poison: nothing wrote the array.
  bool poisoned() const
  {
    std::vector<T> host       = download();
    const unsigned char* byte = (const unsigned char*)host.data();
    for (size_t k = 0; k < bytes(); ++k) {
      if (byte[k] != poison_byte) { return false; }
    }
    return true;
  }

  // Nothing wrote behind the last element.
  bool guard_intact() const
  {
    if (count == 0) { return true; }
    unsigned char guard[guard_bytes];
    GPRS_TEST_CUDA(cudaDeviceSynchronize());
    GPRS_TEST_CUDA(
      cudaMemcpy(guard, (const char*)block + bytes(), guard_bytes, cudaMemcpyDeviceToHost));
    for (size_t k = 0; k < guard_bytes; ++k) {
      if (guard[k] != guard_byte) { return false; }
    }
    return true;
  }

 private:
  void allocate(size_t n)
  {
    count = n;
    if (n == 0) { return; }
    GPRS_TEST_CUDA(cudaMalloc(&block, bytes() + guard_bytes));
    GPRS_TEST_CUDA(cudaMemset(block, poison_byte, bytes()));
    GPRS_TEST_CUDA(cudaMemset((char*)block + bytes(), guard_byte, guard_bytes));
  }

  void release()
  {
    if (block != nullptr) { cudaFree(block); }
    block = nullptr;
    count = 0;
  }

  void* block  = nullptr;
  size_t count = 0;
};

// A device copy of a host array.
template <typename host_array_t>
auto uploaded(const host_array_t& host) -> device_array_t<
  typename std::remove_cv<typename std::remove_reference<decltype(*host.data())>::type>::type>
{
  using element_t =
    typename std::remove_cv<typename std::remove_reference<decltype(*host.data())>::type>::type;
  return device_array_t<element_t>(host.data(), host.size());
}

// One device array against the host array it must equal bit for bit.
struct array_result_t {
  std::string name;
  int64_t different = 0;     // elements whose bits differ, or -1 when the lengths differ
  int64_t first     = -1;    // the first of them
  int64_t nans      = 0;     // NaN elements of the device array: no stored double is a NaN
  bool guard        = true;  // nothing was written behind the device array

  bool equal() const { return different == 0 && nans == 0 && guard; }
};

using results_t = std::vector<array_result_t>;

inline int64_t count_nans(const std::vector<double>& values)
{
  int64_t nans = 0;
  for (double value : values) {
    nans += value != value;
  }
  return nans;
}

template <typename T>
int64_t count_nans(const std::vector<T>&)
{
  return 0;
}

template <typename T, typename host_array_t>
array_result_t compare_array(const std::string& name,
                             const device_array_t<T>& got,
                             const host_array_t& want)
{
  static_assert(sizeof(*want.data()) == sizeof(T), "the element types differ in size");
  array_result_t result;
  result.name  = name;
  result.guard = got.guard_intact();
  if (got.size() != (size_t)want.size()) {
    result.different = -1;
    return result;
  }
  std::vector<T> host = got.download();
  result.nans         = count_nans(host);
  if (host.empty() || memcmp(host.data(), want.data(), host.size() * sizeof(T)) == 0) {
    return result;
  }
  const char* got_bytes  = (const char*)host.data();
  const char* want_bytes = (const char*)want.data();
  for (size_t k = 0; k < host.size(); ++k) {
    if (memcmp(got_bytes + k * sizeof(T), want_bytes + k * sizeof(T), sizeof(T)) != 0) {
      if (result.first < 0) { result.first = k; }
      ++result.different;
    }
  }
  return result;
}

inline bool all_equal(const results_t& results)
{
  for (const array_result_t& result : results) {
    if (!result.equal()) { return false; }
  }
  return true;
}

inline const array_result_t* find_result(const results_t& results, const std::string& name)
{
  for (const array_result_t& result : results) {
    if (result.name == name) { return &result; }
  }
  return nullptr;
}

// One line per array that is not equal to the host's; returns their number.
inline int print_differences(const char* what, const results_t& results)
{
  int failures = 0;
  for (const array_result_t& r : results) {
    if (r.equal()) { continue; }
    ++failures;
    if (r.different < 0) {
      printf("FAIL %s: %s has another length than the host array\n", what, r.name.c_str());
    } else {
      printf("FAIL %s: %s differs in %lld elements (first %lld), %lld NaN, guard %s\n",
             what,
             r.name.c_str(),
             (long long)r.different,
             (long long)r.first,
             (long long)r.nans,
             r.guard ? "intact" : "overwritten");
    }
  }
  return failures;
}

// The inputs of a state build on the device: copies of the arrays of the model.
struct device_model_t {
  int32_t nrows;
  int32_t ncols;
  int64_t nnz;
  device_array_t<int64_t> row_start;  // nrows + 1
  device_array_t<int32_t> col;        // nnz
  device_array_t<double> value;       // nnz
  device_array_t<double> row_lower;
  device_array_t<double> row_upper;
  device_array_t<double> col_lower;
  device_array_t<double> col_upper;
  device_array_t<double> cost;
  device_array_t<uint8_t> col_type;

  explicit device_model_t(const model_t& model)
    : nrows(model.nrows),
      ncols(model.ncols),
      nnz(model.nnz()),
      row_start(uploaded(model.row_start)),
      col(uploaded(model.col_index)),
      value(uploaded(model.value)),
      row_lower(uploaded(model.row_lower)),
      row_upper(uploaded(model.row_upper)),
      col_lower(uploaded(model.col_lower)),
      col_upper(uploaded(model.col_upper)),
      cost(uploaded(model.cost)),
      col_type(uploaded(model.col_type))
  {
    if (model.row_start.size() != (size_t)model.nrows + 1) {
      fprintf(stderr,
              "device test: the model has %zu row starts for %d rows\n",
              model.row_start.size(),
              model.nrows);
      abort();
    }
  }
};

// The part of the column store that the kernels after the transpose read, as the build has it
// on the device, made from a host state right after its build: csc_size_d and csc_start_d are
// one element longer than the arrays of the state (element ncols is 0 and the number of
// nonzeros).
struct device_column_store_t {
  device_array_t<int32_t> csc_size_d;
  device_array_t<int64_t> csc_start_d;
  device_array_t<int32_t> csc_index;

  explicit device_column_store_t(const state_t& st)
  {
    size_t ncols = st.ncols;
    size_t nnz   = st.csc.index.size();
    if (st.csc.size.size() != ncols || st.csc.start.size() != ncols) {
      fprintf(stderr, "device test: the column store of the state is not that of a build\n");
      abort();
    }
    std::vector<int32_t> size_d(st.csc.size.data(), st.csc.size.data() + ncols);
    std::vector<int64_t> start_d(st.csc.start.data(), st.csc.start.data() + ncols);
    size_d.push_back(0);
    start_d.push_back(nnz);
    csc_size_d  = uploaded(size_d);
    csc_start_d = uploaded(start_d);
    csc_index   = device_array_t<int32_t>(st.csc.index.data(), nnz);
  }
};

// The six output arrays of one side of the activities.
struct device_activity_t {
  device_array_t<double> hi;
  device_array_t<double> lo;
  device_array_t<int32_t> inf_count;
  device_array_t<int64_t> inf_slot;
  device_array_t<double> max_term;
  device_array_t<uint32_t> updates;

  explicit device_activity_t(int32_t nrows)
    : hi(nrows), lo(nrows), inf_count(nrows), inf_slot(nrows), max_term(nrows), updates(nrows)
  {
  }

  activity_out_t out() const
  {
    return {
      hi.data(), lo.data(), inf_count.data(), inf_slot.data(), max_term.data(), updates.data()};
  }

  void poison()
  {
    hi.poison();
    lo.poison();
    inf_count.poison();
    inf_slot.poison();
    max_term.poison();
    updates.poison();
  }

  bool poisoned() const
  {
    return hi.poisoned() && lo.poisoned() && inf_count.poisoned() && inf_slot.poisoned() &&
           max_term.poisoned() && updates.poisoned();
  }

  // Against st.min_act or st.max_act; the results are named <side>.hi and so on.
  template <typename host_activity_t>
  void compare(const std::string& side, const host_activity_t& want, results_t& results) const
  {
    results.push_back(compare_array(side + ".hi", hi, want.hi));
    results.push_back(compare_array(side + ".lo", lo, want.lo));
    results.push_back(compare_array(side + ".inf_count", inf_count, want.inf_count));
    results.push_back(compare_array(side + ".inf_slot", inf_slot, want.inf_slot));
    results.push_back(compare_array(side + ".max_term", max_term, want.max_term));
    results.push_back(compare_array(side + ".updates", updates, want.updates));
  }
};

// The 15 output arrays of launch_fills().
struct device_derived_t {
  device_array_t<int32_t> csr_size;
  device_array_t<int32_t> csr_used;
  device_array_t<int32_t> csr_capacity;
  device_array_t<int32_t> csc_used;
  device_array_t<int32_t> csc_capacity;
  device_array_t<uint8_t> row_alive;
  device_array_t<int32_t> row_free_size;
  device_array_t<uint32_t> row_version;
  device_array_t<col_status_t> col_status;
  device_array_t<double> implied_lower;
  device_array_t<double> implied_upper;
  device_array_t<int32_t> implied_lower_row;
  device_array_t<int32_t> implied_upper_row;
  device_array_t<uint32_t> implied_lower_version;
  device_array_t<uint32_t> implied_upper_version;

  device_derived_t(int32_t nrows, int32_t ncols)
    : csr_size(nrows),
      csr_used(nrows),
      csr_capacity(nrows),
      csc_used(ncols),
      csc_capacity(ncols),
      row_alive(nrows),
      row_free_size(nrows),
      row_version(nrows),
      col_status(ncols),
      implied_lower(ncols),
      implied_upper(ncols),
      implied_lower_row(ncols),
      implied_upper_row(ncols),
      implied_lower_version(ncols),
      implied_upper_version(ncols)
  {
  }

  derived_out_t out() const
  {
    derived_out_t o;
    o.csr_size              = csr_size.data();
    o.csr_used              = csr_used.data();
    o.csr_capacity          = csr_capacity.data();
    o.csc_used              = csc_used.data();
    o.csc_capacity          = csc_capacity.data();
    o.row_alive             = row_alive.data();
    o.row_free_size         = row_free_size.data();
    o.row_version           = row_version.data();
    o.col_status            = col_status.data();
    o.implied_lower         = implied_lower.data();
    o.implied_upper         = implied_upper.data();
    o.implied_lower_row     = implied_lower_row.data();
    o.implied_upper_row     = implied_upper_row.data();
    o.implied_lower_version = implied_lower_version.data();
    o.implied_upper_version = implied_upper_version.data();
    return o;
  }

  bool poisoned() const
  {
    return csr_size.poisoned() && csr_used.poisoned() && csr_capacity.poisoned() &&
           csc_used.poisoned() && csc_capacity.poisoned() && row_alive.poisoned() &&
           row_free_size.poisoned() && row_version.poisoned() && col_status.poisoned() &&
           implied_lower.poisoned() && implied_upper.poisoned() && implied_lower_row.poisoned() &&
           implied_upper_row.poisoned() && implied_lower_version.poisoned() &&
           implied_upper_version.poisoned();
  }

  // Against a host state right after its build; the results are named as in state_t.
  void compare(const state_t& st, results_t& results) const
  {
    results.push_back(compare_array("csr.size", csr_size, st.csr.size));
    results.push_back(compare_array("csr.used", csr_used, st.csr.used));
    results.push_back(compare_array("csr.capacity", csr_capacity, st.csr.capacity));
    results.push_back(compare_array("csc.used", csc_used, st.csc.used));
    results.push_back(compare_array("csc.capacity", csc_capacity, st.csc.capacity));
    results.push_back(compare_array("row_alive", row_alive, st.row_alive));
    results.push_back(compare_array("row_free_size", row_free_size, st.row_free_size));
    results.push_back(compare_array("row_version", row_version, st.row_version));
    results.push_back(compare_array("col_status", col_status, st.col_status));
    results.push_back(compare_array("implied_lower", implied_lower, st.implied_lower));
    results.push_back(compare_array("implied_upper", implied_upper, st.implied_upper));
    results.push_back(compare_array("implied_lower_row", implied_lower_row, st.implied_lower_row));
    results.push_back(compare_array("implied_upper_row", implied_upper_row, st.implied_upper_row));
    results.push_back(
      compare_array("implied_lower_version", implied_lower_version, st.implied_lower_version));
    results.push_back(
      compare_array("implied_upper_version", implied_upper_version, st.implied_upper_version));
  }
};

}  // namespace test
}  // namespace device
}  // namespace gprs
