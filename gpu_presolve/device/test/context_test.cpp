/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device context and the image memory on both paths (sections 3.3 and 3.4 of the M2 spec),
// without a state build: a context is made and destroyed twice; on the pinned and on the
// managed path, with both forms of the device memory, blocks are allocated, inputs are viewed,
// arrays are attached, given to the host, written by the host, released and detached, with the
// device bytes counted after every step and nothing left at the end; the page-locked and the
// managed host resource deal the arrays of one hint from one block.
//
//   context_test             the test
//   context_test --warm-up   the warm-up test of section 3.4: the work of the device source
//                            (task T8 of the M2 spec); until then exit code 77, which CTest
//                            reports as skipped
// Returns 0 when everything is as expected, 3 otherwise.

#include <gprs/array.hpp>
#include <gprs/device/context.hpp>
#include <gprs/device/memory.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace gprs::device;

namespace {

int failures = 0;
int checks   = 0;

void expect(bool ok, const std::string& what)
{
  ++checks;
  if (!ok) { printf("FAIL %s\n", what.c_str()); }
  failures += !ok;
}

#define CUDA_CHECK(call)                                                                  \
  do {                                                                                    \
    cudaError_t cuda_status_ = (call);                                                    \
    if (cuda_status_ != cudaSuccess) {                                                    \
      fprintf(stderr, "context_test: %s: %s\n", #call, cudaGetErrorString(cuda_status_)); \
      abort();                                                                            \
    }                                                                                     \
  } while (0)

size_t rounded(size_t bytes)
{
  return (bytes + gprs::memory_alignment - 1) / gprs::memory_alignment * gprs::memory_alignment;
}

bool all_bytes(const void* data, size_t bytes, unsigned char value)
{
  const unsigned char* p = (const unsigned char*)data;
  for (size_t k = 0; k < bytes; ++k) {
    if (p[k] != value) { return false; }
  }
  return true;
}

const char* path_name(gprs::memory_path_t path)
{
  return path == gprs::memory_path_t::managed ? "managed" : "pinned";
}

void check_info(const context_t& context, const std::string& which)
{
  const context_info_t& info = context.info();
  expect(!info.gpu_name.empty() && info.gpu_memory_bytes > 0,
         which + ": the GPU has a name and memory");
  expect(info.cuda_runtime_version > 0 && info.cub_version > 0,
         which + ": the library versions are read");
  expect(info.context_seconds > 0, which + ": the seconds of the context are measured");
  expect(info.warm_up_seconds == 0 && !info.self_test_ran,
         which + ": no warm-up ran and no self-test exists yet");
  expect(info.cusparse_version == 0 && info.cusparse_seconds == 0,
         which + ": no cuSPARSE handle before its first use");
  expect(context.resolve(gprs::memory_path_t::pinned) == gprs::memory_path_t::pinned &&
           context.resolve(gprs::memory_path_t::managed) == gprs::memory_path_t::managed,
         which + ": a path that is named resolves to itself");
  expect(
    context.resolve(gprs::memory_path_t::automatic) ==
      (info.direct_managed_access ? gprs::memory_path_t::managed : gprs::memory_path_t::pinned),
    which + ": automatic resolves by the device attribute");
  expect(context.stream() != nullptr, which + ": the context has a stream");
}

// Every function of the image memory once, with the device bytes after every step.
void check_path(context_t& context, gprs::memory_path_t path, device_blocks_t blocks, bool guards)
{
  std::string where = std::string(path_name(path)) +
                      (blocks == device_blocks_t::one_block ? " one_block" : " per_array") +
                      (guards ? " with guards" : "");
  image_memory_t& mem = context.memory(path);
  cudaStream_t stream = (cudaStream_t)context.stream();
  void* handle        = context.stream();
  expect(mem.path() == path && &context.memory(path) == &mem,
         where + ": the memory is that of its path");
  mem.set_guards(guards);
  image_counters_t before = mem.counters();
  gprs::state_options_t options;
  gprs::memory_resource_t& host = mem.host_arrays(options);
  expect(std::string(host.name()) == (path == gprs::memory_path_t::managed ? "managed" : "plain"),
         where + ": the host arrays come from the resource of the path");

  const size_t n = 1000;  // elements of 8 bytes: 8,000 bytes, 8,000 rounded up is 8,000
  size_t bytes   = n * sizeof(int64_t);
  expect(mem.device_bytes_now() == 0, where + ": nothing is held before the build");
  expect(mem.begin_build(16 * rounded(bytes), blocks), where + ": begin_build");
  expect(mem.device_bytes_peak() == 0, where + ": the peak of a build starts at 0");

  // Length 0: a null pointer, true, nothing allocated.
  void* nothing = (void*)1;
  expect(mem.allocate_device(0, nothing) && nothing == nullptr && mem.device_bytes_now() == 0,
         where + ": a device-only block of length 0 is null and no failure");
  input_view_t no_input;
  shared_array_t no_array;
  expect(mem.view_input(handle, no_input) && no_input.device == nullptr && mem.attach(no_array) &&
           no_array.device == nullptr && mem.device_bytes_now() == 0,
         where + ": an input and a shared array of length 0 are null and no failure");

  // The device-only blocks are a stack.
  void* first  = nullptr;
  void* second = nullptr;
  void* third  = nullptr;
  expect(mem.allocate_device(bytes, first) && first != nullptr, where + ": a device-only block");
  size_t mark = mem.mark();
  expect(mem.allocate_device(100, second) && mem.allocate_device(bytes, third) &&
           second != nullptr && third != nullptr,
         where + ": two more device-only blocks");
  expect(mem.device_bytes_now() == 2 * rounded(bytes) + rounded(100),
         where + ": the device bytes are the blocks rounded up to the alignment");
  mem.release_to(mark);
  expect(mem.mark() == mark && mem.device_bytes_now() == rounded(bytes),
         where + ": release_to gives back the blocks since the mark");
  expect(mem.device_bytes_peak() == 2 * rounded(bytes) + rounded(100), where + ": the peak stays");

  // An input: the device block holds a copy of the host array.
  std::vector<int64_t> input(n);
  for (size_t k = 0; k < n; ++k) {
    input[k] = (int64_t)(k * 2654435761u) - 77;
  }
  input_view_t view;
  view.host  = input.data();
  view.bytes = bytes;
  expect(mem.view_input(handle, view) && view.device != nullptr && view.device != view.host,
         where + ": an input view is a device block");
  expect(mem.device_bytes_now() == 2 * rounded(bytes), where + ": the input copy is counted");

  // A shared array: the device writes it, the host reads it; the host writes it, the device
  // gets it back.
  {
    gprs::array_t<int64_t> array(host);
    gprs::array_t<int64_t> other(host);
    array.resize_for_overwrite(n);
    other.resize_for_overwrite(n);
    shared_array_t shared;
    shared.host  = array.data();
    shared.bytes = bytes;
    expect(mem.attach(shared) && shared.device != nullptr, where + ": attach");
    expect((shared.device == shared.host) == (path == gprs::memory_path_t::managed),
           where + ": the device writes the host array itself on the managed path only");
    expect(mem.device_bytes_now() == 3 * rounded(bytes), where + ": the attached array is counted");

    // The device has room for the attached array, and not beside more blocks than it has
    // memory; on the pinned path the question has one answer, the array is a block already.
    expect(mem.attached_fit(0) &&
             mem.attached_fit((size_t)1 << 50) == (path == gprs::memory_path_t::pinned),
           where + ": attached_fit reads the free memory of the device on the managed path only");

    CUDA_CHECK(cudaMemsetAsync(shared.device, 0x7b, bytes, stream));
    mem.host_access(handle, shared, access_t::read);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    expect(all_bytes(array.data(), bytes, 0x7b),
           where + ": host_access(read) brings what the device wrote");

    // The round trip of a write: nothing is copied for the access, and release() brings the
    // host's elements to the device.
    mem.host_access(handle, shared, access_t::write);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (size_t k = 0; k < n; ++k) {
      array[k] = 5 * (int64_t)k - 3;
    }
    mem.release(handle, shared, access_t::write);
    mem.copy_out(handle, shared.device, other.data(), bytes);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    expect(memcmp(other.data(), array.data(), bytes) == 0,
           where + ": release(write) brings what the host wrote to the device");

    // read_write: both directions.
    CUDA_CHECK(cudaMemsetAsync(shared.device, 0x11, bytes, stream));
    mem.host_access(handle, shared, access_t::read_write);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool read = all_bytes(array.data(), bytes, 0x11);
    array[7]  = 12345;
    mem.release(handle, shared, access_t::read_write);
    mem.copy_out(handle, shared.device, other.data(), bytes);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    expect(read && other[7] == 12345 && other[8] == 0x1111111111111111ll,
           where + ": read_write copies in both directions");

    // copy_out: the first elements of a device block into a host array of the state.
    mem.copy_out(handle, view.device, other.data(), bytes);
    mem.prefetch_to_host(handle, shared);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    expect(memcmp(other.data(), input.data(), bytes) == 0,
           where + ": copy_out lands the copy of the input");

    mem.detach(shared);
    expect(shared.device == nullptr && mem.device_bytes_now() == 2 * rounded(bytes),
           where + ": detach gives the device side back");
    mem.detach(shared);
    expect(mem.device_bytes_now() == 2 * rounded(bytes), where + ": a second detach does nothing");
  }

  // One block: a call that does not fit what is left of the block fails, and asks the runtime
  // for nothing.
  if (blocks == device_blocks_t::one_block) {
    image_counters_t during = mem.counters();
    void* too_much          = (void*)1;
    expect(!mem.allocate_device(64 * rounded(bytes), too_much) && too_much == nullptr,
           where + ": a block that does not fit the one block of the build fails");
    expect(mem.counters().runtime_allocations == during.runtime_allocations &&
             during.runtime_allocations == before.runtime_allocations + 1,
           where + ": one allocation of the runtime for the whole build");
  }

  mem.end_build();
  image_counters_t after = mem.counters();
  expect(mem.device_bytes_now() == 0, where + ": nothing is held after end_build");
  expect(after.runtime_allocations - before.runtime_allocations ==
           after.runtime_frees - before.runtime_frees,
         where + ": every allocation of the runtime was freed");
  expect(after.seconds_alloc > before.seconds_alloc && after.seconds_free > before.seconds_free,
         where + ": the seconds of the runtime calls are counted");
  expect(after.guard_failures == before.guard_failures, where + ": no guard changed");
  mem.set_guards(false);
}

// A write behind a device block is seen by the guards.
void check_guard(context_t& context, gprs::memory_path_t path, device_blocks_t blocks)
{
  std::string where = std::string(path_name(path)) +
                      (blocks == device_blocks_t::one_block ? " one_block" : " per_array");
  image_memory_t& mem = context.memory(path);
  mem.set_guards(true);
  image_counters_t before = mem.counters();
  expect(mem.begin_build(4096, blocks), where + ": begin_build with guards");
  void* block = nullptr;
  expect(mem.allocate_device(100, block), where + ": a guarded block");
  // 100 bytes round up to 128: the byte behind them is the first of the guard.
  CUDA_CHECK(cudaMemset((char*)block + 128, 0, 1));
  mem.end_build();
  expect(mem.counters().guard_failures == before.guard_failures + 1,
         where + ": a write behind a device block is counted as a guard failure");
  mem.set_guards(false);
}

// The page-locked and the managed resource: the arrays of one hint are parts of one block of
// the runtime, an array that does not fit is a block of its own, and everything goes back.
void check_host_resource(context_t& context, gprs::memory_path_t path)
{
  gprs::state_options_t options;
  options.host_arrays           = gprs::host_arrays_t::locked;
  gprs::memory_resource_t& host = context.memory(path).host_arrays(options);
  std::string where             = std::string(host.name()) + " host memory";
  expect(std::string(host.name()) == (path == gprs::memory_path_t::managed ? "managed" : "locked"),
         where + ": the resource of the path");
  gprs::memory_counters_t before = host.counters();
  const size_t n                 = 5000;
  {
    expect(host.reserve(4 * n * sizeof(double)), where + ": the hint is taken");
    expect(host.counters().allocations == before.allocations,
           where + ": the block of a hint is asked only when the first array is made");
    gprs::array_t<double> a(host), b(host), c(host), d(host);
    a.resize_for_overwrite(n);
    b.resize_for_overwrite(n);
    c.resize_for_overwrite(n);
    expect(host.counters().allocations == before.allocations + 1,
           where + ": three arrays of one hint are one block of the runtime");
    expect((char*)b.data() - (char*)a.data() == (ptrdiff_t)(n * sizeof(double)) &&
             (char*)c.data() - (char*)b.data() == (ptrdiff_t)(n * sizeof(double)),
           where + ": the arrays of a hint lie one behind the other");
    d.resize_for_overwrite(8 * n);
    expect(host.counters().allocations == before.allocations + 2,
           where + ": an array that does not fit the block of the hint is a block of its own");
    for (size_t k = 0; k < n; ++k) {
      a[k] = (double)k;
      c[k] = -(double)k;
    }
    d[8 * n - 1] = 1.;
    expect(a[n - 1] == (double)(n - 1) && c[n - 1] == -(double)(n - 1),
           where + ": the blocks hold what is written");
    expect(host.counters().bytes_now == before.bytes_now + 11 * n * sizeof(double),
           where + ": the bytes of the arrays are counted");
    expect(host.reserve(0), where + ": the hint ends");
    gprs::array_t<double> e(host);
    e.resize_for_overwrite(n);
    expect(host.counters().allocations == before.allocations + 3,
           where + ": after the hint an array is a block of its own");
  }
  expect(host.counters().bytes_now == before.bytes_now, where + ": every array went back");
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc > 1 && std::string(argv[1]) == "--warm-up") {
    printf("context_test --warm-up: the warm-up is not written yet (task T8), skipped\n");
    return 77;
  }
  if (argc > 1) {
    fprintf(stderr, "context_test: unknown mode %s\n", argv[1]);
    return 2;
  }

  // A context is made and destroyed twice in one process.
  for (int k = 0; k < 2; ++k) {
    context_t context;
    check_info(context, k == 0 ? "the first context" : "the second context");
    void* handle = context.cusparse_handle();
    expect(handle != nullptr && context.cusparse_handle() == handle &&
             context.info().cusparse_version > 0 && context.info().cusparse_seconds > 0,
           "the cuSPARSE handle is made at its first use and kept");
    for (gprs::memory_path_t path : {gprs::memory_path_t::pinned, gprs::memory_path_t::managed}) {
      for (device_blocks_t blocks : {device_blocks_t::per_array, device_blocks_t::one_block}) {
        check_path(context, path, blocks, false);
        check_path(context, path, blocks, true);
        check_guard(context, path, blocks);
      }
      check_host_resource(context, path);
    }
    expect(context.device_used_bytes() > 0, "the device reports its used memory");
  }

  // Two contexts at a time, each with its own stream and its own memory.
  {
    context_t a;
    std::unique_ptr<context_t> b(new context_t);
    expect(a.stream() != b->stream(), "two contexts have two streams");
    expect(&a.memory(gprs::memory_path_t::pinned) != &b->memory(gprs::memory_path_t::pinned),
           "two contexts have two memories");
    check_path(a, gprs::memory_path_t::pinned, device_blocks_t::per_array, true);
    check_path(*b, gprs::memory_path_t::managed, device_blocks_t::one_block, true);
    b.reset();
    check_path(a, gprs::memory_path_t::managed, device_blocks_t::per_array, false);
  }

  printf("context_test: %d checks, %d failures\n", checks, failures);
  return failures ? 3 : 0;
}
