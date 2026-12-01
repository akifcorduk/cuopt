/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The transfer layer (gprs/device/transfer.hpp): a round trip of an array, host to device and
// back, gives the same bytes in every mode that is built, for arrays without a byte, of sizes
// that are no multiple of a page, of a piece or of a locking unit, and for an array larger
// than the staging ring; with and without the announcement of the target, with a target
// whose pages exist, with a part of an announced target, with the pages of the block around
// the target made by helpers, on one and on several helper threads, and in two calls after
// each other. A block that goes back to the system while the helpers make its pages ends
// their work on it first, and the warm-up of a state source returns no block under them.
// Returns 0 when everything is equal, 3 otherwise.

#include <gprs/device/context.hpp>
#include <gprs/device/state_build.hpp>
#include <gprs/device/transfer.hpp>
#include <gprs/memory.hpp>

#include <cuda_runtime.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace gprs;
using namespace gprs::device;

namespace {

int failures = 0;
int checks   = 0;

void expect_true(bool ok, const char* what, size_t bytes, const char* mode, int threads)
{
  ++checks;
  if (ok) { return; }
  ++failures;
  printf("FAIL %s: %zu bytes, %s, %d threads\n", what, bytes, mode, threads);
}

#define CUDA_OK(call)                                                \
  do {                                                               \
    cudaError_t status_ = (call);                                    \
    if (status_ != cudaSuccess) {                                    \
      printf("%s failed: %s\n", #call, cudaGetErrorString(status_)); \
      exit(3);                                                       \
    }                                                                \
  } while (0)

// The bytes of an array that no other array of the test has.
void fill(std::vector<unsigned char>& a, uint64_t seed)
{
  uint64_t x = seed * 0x9e3779b97f4a7c15ull + 1;
  for (size_t k = 0; k < a.size(); ++k) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    a[k] = (unsigned char)x;
  }
}

enum class target_t { plain, announced, touched, part };

void round_trip(context_t& context,
                transfer_mode_t mode,
                int threads,
                bool huge,
                size_t bytes,
                target_t target,
                bool wait_unlock)
{
  const char* name = mode == transfer_mode_t::staged ? "staged" : "locked";
  transfer_t& link = context.transfer();
  state_options_t options;
  options.transfer         = mode;
  options.transfer_threads = threads;
  options.huge_pages       = huge;
  link.begin(options);
  expect_true(link.mode() == mode, "mode of the call", bytes, name, threads);

  std::vector<unsigned char> source(bytes);
  fill(source, bytes + (size_t)threads);
  void* block = nullptr;
  if (bytes > 0) { CUDA_OK(cudaMalloc(&block, bytes)); }
  int taken          = 0;
  const void* device = device_view(link, source.data(), bytes, [&](size_t) {
    ++taken;
    return block;
  });
  link.wait_uploads();
  expect_true(bytes == 0 ? device == nullptr && taken == 0 : device == block && taken == 1,
              "device view",
              bytes,
              name,
              threads);

  // The target has a border of bytes that no copy may write.
  const size_t border = 64;
  std::unique_ptr<unsigned char[]> back(new unsigned char[bytes + 2 * border]);
  unsigned char* host = back.get() + border;
  memset(back.get(), 0x5a, border);
  memset(host + bytes, 0x5a, border);
  if (target == target_t::touched) { memset(host, 0, bytes); }
  if (target == target_t::announced || target == target_t::part) { link.expect(host, bytes); }
  // The pages of the whole block, borders included: no byte may change.
  if (target == target_t::announced) { link.make_pages(back.get(), bytes + 2 * border); }
  if (target == target_t::touched) { link.expect(host, bytes, true); }
  // Handed-over work runs before its ticket is done.
  int marker = 0;
  int ticket = link.hand_over([&marker] { marker = 7; });
  link.wait_for(ticket);
  expect_true(marker == 7, "handed-over work", bytes, name, threads);

  if (target == target_t::part && bytes > 4096) {
    // Two fetches that meet inside the announced array, away from every border of a page.
    size_t cut = bytes / 2 + 3;
    link.fetch(host, device, cut);
    link.fetch(host + cut, (const unsigned char*)device + cut, bytes - cut);
  } else {
    link.fetch(host, device, bytes);
  }
  link.wait_results();
  expect_true(bytes == 0 || memcmp(host, source.data(), bytes) == 0, "bytes", bytes, name, threads);
  bool intact = true;
  for (size_t k = 0; k < border; ++k) {
    intact = intact && back[k] == 0x5a && host[bytes + k] == 0x5a;
  }
  expect_true(intact, "bytes around the target", bytes, name, threads);
  if (bytes >= 8) {
    unsigned char cells[8];
    link.read(cells, (const unsigned char*)device + bytes - 8, 8);
    expect_true(memcmp(cells, source.data() + bytes - 8, 8) == 0, "read", bytes, name, threads);
  }
  link.release_locks(wait_unlock);
  if (wait_unlock) { back.reset(); }
  transfer_report_t report;
  link.finish(report);
  expect_true(
    report.bytes_up == (int64_t)bytes && report.bytes_down == (int64_t)bytes && report.mode == mode,
    "report",
    bytes,
    name,
    threads);
  expect_true(link.mode() == transfer_mode_t::staged, "mode after the call", bytes, name, threads);
  if (block != nullptr) { CUDA_OK(cudaFree(block)); }
}

// The block of a hint whose pages the helpers make is given back at once, against the rule of
// make_pages(): the resource tells the layer, which ends the work on the block before the
// mapping goes. Without that a helper writes into memory that is gone.
void unmap_under_helpers(context_t& context, int threads)
{
  const size_t block_bytes  = (size_t)1 << 30;
  transfer_t& link          = context.transfer();
  memory_resource_t& memory = huge_page_host_memory();
  state_options_t options;
  options.transfer         = transfer_mode_t::locked;
  options.transfer_threads = threads;
  options.huge_pages       = true;
  int64_t cut = 0, asked = 0;
  for (int round = 0; round < 40; ++round) {
    link.begin(options);
    bool reserved = memory.reserve(block_bytes);
    void* part    = reserved ? memory.allocate(4096) : nullptr;
    void* base    = nullptr;
    size_t bytes  = 0;
    if (part != nullptr && memory.hint_block(base, bytes)) {
      link.make_pages(base, bytes);
      ++asked;
    }
    memory.reserve(0);
    // Every third round the helpers get a moment, so that the unmap meets units in work.
    if (round % 3 == 1) { usleep(200); }
    if (part != nullptr) { memory.deallocate(part, 4096); }
    transfer_report_t report;
    link.finish(report);
    cut += report.units_cut;
  }
  expect_true(asked == 40, "blocks whose pages were asked", block_bytes, "locked", threads);
  expect_true(cut > 0, "units ended by the unmap", block_bytes, "locked", threads);
  printf("locked, %d helper threads: %lld blocks unmapped under the helpers, %lld units ended\n",
         threads,
         (long long)asked,
         (long long)cut);
  fflush(stdout);
}

// The warm-up keeps the rule of make_pages(): the layer ends before the state goes. With slow
// helpers the pages of the block of its state are still in work when the build has ended, and
// a state that went first would be met by them (units_cut).
void warm_up_keeps_its_block(context_t& context)
{
  build_variants_t variants;
  gprs::device::state_source_t source(context, variants);
  state_options_t options;
  options.huge_pages          = true;
  options.host_arrays         = host_arrays_t::untouched;
  options.transfer_page_delay = 200000;
  transfer_report_t report;
  gprs::device::warm_up(source, options, &report);
  expect_true(report.bytes_prepared > 0, "pages of the warm-up's block by helpers", 0, "locked", 8);
  expect_true(report.units_cut == 0, "no unit of the warm-up ended by an unmap", 0, "locked", 8);
  printf(
    "warm-up with slow helpers: %lld bytes of pages by helpers, %lld units ended by an unmap\n",
    (long long)report.bytes_prepared,
    (long long)report.units_cut);
  fflush(stdout);
}

}  // namespace

int main()
{
  context_t context;
  expect_true(!transfer_mode_built(transfer_mode_t::shared), "shared is not built", 0, "", 0);
  const size_t mib         = (size_t)1 << 20;
  const size_t sizes[]     = {0,
                              1,
                              4095,
                              4097,
                              mib + 13,
                              4 * mib,
                              5 * mib + 7,
                              16 * mib + 4096,
                              33 * mib + 1,
                              40 * mib + 3,
                              100 * mib + 5};
  const target_t targets[] = {
    target_t::plain, target_t::announced, target_t::touched, target_t::part};
  for (transfer_mode_t mode : {transfer_mode_t::staged, transfer_mode_t::locked}) {
    if (!transfer_mode_built(mode)) { continue; }
    for (int threads : {1, 2, 8}) {
      if (mode == transfer_mode_t::staged && threads != 1) { continue; }
      int runs = 0;
      for (size_t bytes : sizes) {
        for (target_t target : targets) {
          // Both kinds of pages, and both ways to unlock, in turn.
          round_trip(context, mode, threads, runs % 2 == 0, bytes, target, runs % 3 == 0);
          ++runs;
        }
      }
      printf("%s, %d helper threads: %d round trips\n",
             mode == transfer_mode_t::staged ? "staged" : "locked",
             threads,
             runs);
      fflush(stdout);
    }
  }
  for (int threads : {1, 8}) {
    unmap_under_helpers(context, threads);
  }
  warm_up_keeps_its_block(context);
  printf("transfer_test: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 3;
}
