/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The review driver of the M2 kernels (launch_fold, launch_singletons, launch_fills): its own
// models, its own device blocks and its own comparison. It shares no code with fold_test,
// singletons_test, fills_test, kernel_checks.hpp or device_arrays.hpp; the only things it takes
// from the code under review are the three launch functions of src/kernels.hpp.
//
// Every device array lies between two guards of guard_bytes bytes; outputs, guards and the
// scratch are filled with poison_byte before every launch; every output is compared with the
// array of state_t(model, tol) byte by byte, and the inputs are compared with what was uploaded
// after the last launch of a model.
//
//   kernels_attack models [--limits a,b,...] [--only <text>]   the hand-made models
//   kernels_attack dumps [--runs n] [--limits a,b,...] <file.csr>...
//   kernels_attack repeat <n>          the heavy-row model n times, every launch compared
//   kernels_attack big [<nonzeros> [<pattern>]]   one model above 2^31 nonzeros (default
//                                      2.2e9) against the host state of the whole model
//   kernels_attack fuzz <n> <seed>     n models of random shape
//   kernels_attack burn <seconds>      the fold of the heavy-row model in a loop (a GPU load)
//   kernels_attack selfcheck           the planted fault fold_merge_order must be reported in
//                                      hi and lo and nowhere else
// Exit code 0: nothing differs. 1: a difference. 2: the run itself failed.
//
// It is a target of the device project (kernels_attack) and no CTest. build_kernels_attack.sh
// compiles a copy of it outside the source tree against a finished build directory, with the
// compile and link line that the build tree has for fold_test.

#include "../src/kernels.hpp"

#include <gprs/io.hpp>
#include <gprs/state.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using gprs::inf;
using gprs::model_t;
using gprs::state_t;
using gprs::tolerances_t;
namespace dev = gprs::device;

[[noreturn]] void die(const char* what, const char* detail, int line)
{
  fprintf(stderr, "kernels_attack: %s: %s (line %d)\n", what, detail, line);
  exit(2);
}

#define CU(call)                                                                       \
  do {                                                                                 \
    cudaError_t status_ = (call);                                                      \
    if (status_ != cudaSuccess) { die(#call, cudaGetErrorString(status_), __LINE__); } \
  } while (0)

// 512 unless the environment variable KERNELS_ATTACK_GUARD says otherwise. With 0 an array is an
// allocation of exactly its length, so that the memory checker of the toolkit
// (compute-sanitizer --tool memcheck) sees a read or a write one element behind it.
size_t guard_bytes                  = 512;
constexpr unsigned char poison_byte = 0xA5;

double seconds_now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A device array of `bytes` bytes between two guards. Of length 0 it is a null pointer.
struct block_t {
  unsigned char* base = nullptr;
  size_t bytes        = 0;

  block_t()                          = default;
  block_t(const block_t&)            = delete;
  block_t& operator=(const block_t&) = delete;
  ~block_t() { release(); }

  void release()
  {
    if (base != nullptr) { CU(cudaFree(base)); }
    base  = nullptr;
    bytes = 0;
  }
  void make(size_t n)
  {
    release();
    bytes = n;
    if (n == 0) { return; }
    CU(cudaMalloc((void**)&base, n + 2 * guard_bytes));
    poison();
  }
  void* ptr() const { return bytes == 0 ? nullptr : base + guard_bytes; }
  void poison()
  {
    if (bytes != 0) { CU(cudaMemset(base, poison_byte, bytes + 2 * guard_bytes)); }
  }
  void upload(const void* host)
  {
    if (bytes != 0) { CU(cudaMemcpy(ptr(), host, bytes, cudaMemcpyHostToDevice)); }
  }
  void download(void* host) const
  {
    if (bytes != 0) { CU(cudaMemcpy(host, ptr(), bytes, cudaMemcpyDeviceToHost)); }
  }
  bool guards_intact() const
  {
    if (bytes == 0) { return true; }
    if (guard_bytes == 0) { return true; }
    std::vector<unsigned char> got(2 * guard_bytes);
    CU(cudaMemcpy(got.data(), base, guard_bytes, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(
      got.data() + guard_bytes, base + guard_bytes + bytes, guard_bytes, cudaMemcpyDeviceToHost));
    for (unsigned char byte : got) {
      if (byte != poison_byte) { return false; }
    }
    return true;
  }
};

struct tally_t {
  int64_t models      = 0;
  int64_t launches    = 0;
  int64_t checks      = 0;
  int64_t differ      = 0;  // checks that differ where the host has no NaN
  int64_t nan_states  = 0;  // host states with a NaN (outside the identity)
  int64_t nan_differ  = 0;  // checks that differ on such a state
  int64_t rows_folded = 0;
  int shown           = 0;
  std::map<std::string, int64_t> differ_by_array;
};

// What the next check is about; printed with a difference.
struct context_t {
  std::string what;
  const int64_t* row_start = nullptr;
  int64_t nrows            = 0;
  bool host_nan            = false;
};

std::vector<unsigned char> g_download;

// `host` is a std::vector or an array of a state (gprs::array_t).
template <typename A>
void check(
  tally_t& tally, const context_t& context, const char* name, const block_t& block, const A& host)
{
  typedef typename A::value_type T;
  ++tally.checks;
  size_t bytes  = host.size() * sizeof(T);
  bool equal    = block.bytes == bytes;
  int64_t first = -1, count = 0;
  if (equal && bytes != 0) {
    if (g_download.size() < bytes) { g_download.resize(bytes); }
    block.download(g_download.data());
    if (memcmp(g_download.data(), host.data(), bytes) != 0) {
      equal = false;
      for (size_t i = 0; i < host.size(); ++i) {
        if (memcmp(g_download.data() + i * sizeof(T), &host[i], sizeof(T)) != 0) {
          if (first < 0) { first = (int64_t)i; }
          ++count;
        }
      }
    }
  }
  bool guards = block.guards_intact();
  if (equal && guards) { return; }
  if (context.host_nan) {
    ++tally.nan_differ;
  } else {
    ++tally.differ;
  }
  ++tally.differ_by_array[name];
  if (tally.shown >= 40) { return; }
  ++tally.shown;
  printf("DIFFER %s: %s%s", context.what.c_str(), name, context.host_nan ? " [host NaN]" : "");
  if (!guards) { printf(" guard overwritten"); }
  if (block.bytes != bytes) { printf(" length %zu, host %zu", block.bytes, bytes); }
  if (first >= 0) {
    uint64_t h = 0, d = 0;
    memcpy(&h, &host[first], sizeof(T));
    memcpy(&d, g_download.data() + (size_t)first * sizeof(T), sizeof(T));
    printf(" %lld of %zu elements, first %lld: host %016llx device %016llx",
           (long long)count,
           host.size(),
           (long long)first,
           (unsigned long long)h,
           (unsigned long long)d);
    if (context.row_start != nullptr && (int64_t)host.size() == context.nrows) {
      printf(" (row of %lld entries at slot %lld)",
             (long long)(context.row_start[first + 1] - context.row_start[first]),
             (long long)context.row_start[first]);
    }
  }
  printf("\n");
}

struct fold_variant_t {
  dev::light_rows_t light;
  dev::fold_counts_t counts;
  dev::singletons_t singles;
  const char* name;
};

const fold_variant_t fold_variants[8] = {
  {dev::light_rows_t::lane_groups,
   dev::fold_counts_t::atomic_when_nonzero,
   dev::singletons_t::column_map,
   "groups/atomic/map"},
  {dev::light_rows_t::lane_groups,
   dev::fold_counts_t::tree,
   dev::singletons_t::column_map,
   "groups/tree/map"},
  {dev::light_rows_t::one_thread,
   dev::fold_counts_t::atomic_when_nonzero,
   dev::singletons_t::column_map,
   "thread/atomic/map"},
  {dev::light_rows_t::one_thread,
   dev::fold_counts_t::tree,
   dev::singletons_t::column_map,
   "thread/tree/map"},
  {dev::light_rows_t::lane_groups,
   dev::fold_counts_t::atomic_when_nonzero,
   dev::singletons_t::in_fold,
   "groups/atomic/in_fold"},
  {dev::light_rows_t::lane_groups,
   dev::fold_counts_t::tree,
   dev::singletons_t::in_fold,
   "groups/tree/in_fold"},
  {dev::light_rows_t::one_thread,
   dev::fold_counts_t::atomic_when_nonzero,
   dev::singletons_t::in_fold,
   "thread/atomic/in_fold"},
  {dev::light_rows_t::one_thread,
   dev::fold_counts_t::tree,
   dev::singletons_t::in_fold,
   "thread/tree/in_fold"},
};

// The device image of one model: the inputs of the three launch functions and their outputs.
struct image_t {
  cudaStream_t stream = nullptr;
  int32_t nrows       = 0;
  int32_t ncols       = 0;
  int64_t nnz         = 0;
  std::vector<int32_t> host_csc_size;
  std::vector<int64_t> host_csc_start;
  block_t row_start, col, value, col_lower, col_upper, csc_size, csc_start, csc_index;
  block_t act[2][6];
  block_t row_singletons;
  block_t fills[15];
  block_t scratch;

  void upload(const model_t& model, const state_t& st)
  {
    nrows = model.nrows;
    ncols = model.ncols;
    nnz   = model.nnz();
    host_csc_size.assign(st.csc.size.begin(), st.csc.size.end());
    host_csc_size.push_back(0);
    host_csc_start.assign(st.csc.start.begin(), st.csc.start.end());
    host_csc_start.push_back(nnz);
    // KERNELS_ATTACK_SHORT=1: row_start is one element short on the device, so that a kernel
    // reads behind it. The memory checker must report that; it is the proof that it can.
    size_t short_by = getenv("KERNELS_ATTACK_SHORT") != nullptr ? 1 : 0;
    row_start.make((size_t)(nrows + 1 - short_by) * sizeof(int64_t));
    row_start.upload(model.row_start.data());
    col.make((size_t)nnz * sizeof(int32_t));
    col.upload(model.col_index.data());
    value.make((size_t)nnz * sizeof(double));
    value.upload(model.value.data());
    col_lower.make((size_t)ncols * sizeof(double));
    col_lower.upload(model.col_lower.data());
    col_upper.make((size_t)ncols * sizeof(double));
    col_upper.upload(model.col_upper.data());
    csc_size.make((size_t)(ncols + 1) * sizeof(int32_t));
    csc_size.upload(host_csc_size.data());
    csc_start.make((size_t)(ncols + 1) * sizeof(int64_t));
    csc_start.upload(host_csc_start.data());
    csc_index.make((size_t)nnz * sizeof(int32_t));
    csc_index.upload(st.csc.index.data());
    size_t r = nrows, c = ncols;
    for (int s = 0; s < 2; ++s) {
      act[s][0].make(r * sizeof(double));
      act[s][1].make(r * sizeof(double));
      act[s][2].make(r * sizeof(int32_t));
      act[s][3].make(r * sizeof(int64_t));
      act[s][4].make(r * sizeof(double));
      act[s][5].make(r * sizeof(uint32_t));
    }
    row_singletons.make(r * sizeof(int32_t));
    const size_t fill_bytes[15] = {r * 4,
                                   r * 4,
                                   r * 4,
                                   c * 4,
                                   c * 4,
                                   r,
                                   r * 4,
                                   r * 4,
                                   c,
                                   c * 8,
                                   c * 8,
                                   c * 4,
                                   c * 4,
                                   c * 4,
                                   c * 4};
    for (int k = 0; k < 15; ++k) {
      fills[k].make(fill_bytes[k]);
    }
    dev::build_variants_t variants;
    scratch.make(dev::fold_scratch_bytes(nrows, variants));
  }

  dev::activity_out_t side(int s) const
  {
    dev::activity_out_t out;
    out.hi        = (double*)act[s][0].ptr();
    out.lo        = (double*)act[s][1].ptr();
    out.inf_count = (int32_t*)act[s][2].ptr();
    out.inf_slot  = (int64_t*)act[s][3].ptr();
    out.max_term  = (double*)act[s][4].ptr();
    out.updates   = (uint32_t*)act[s][5].ptr();
    return out;
  }

  // Returns the seconds from the call to the end of the stream's work.
  double fold(const tolerances_t& tol, const fold_variant_t& v, dev::fault_t fault)
  {
    for (int s = 0; s < 2; ++s) {
      for (int k = 0; k < 6; ++k) {
        act[s][k].poison();
      }
    }
    row_singletons.poison();
    scratch.poison();
    dev::build_variants_t variants;
    variants.light_rows  = v.light;
    variants.fold_counts = v.counts;
    variants.singletons  = v.singles;
    variants.fault       = fault;
    bool in_fold         = v.singles == dev::singletons_t::in_fold;
    CU(cudaStreamSynchronize(stream));
    double begin = seconds_now();
    dev::launch_fold(stream,
                     nrows,
                     nnz,
                     (const int64_t*)row_start.ptr(),
                     (const int32_t*)col.ptr(),
                     (const double*)value.ptr(),
                     (const double*)col_lower.ptr(),
                     (const double*)col_upper.ptr(),
                     tol,
                     (const int32_t*)csc_size.ptr(),
                     side(0),
                     side(1),
                     in_fold ? (int32_t*)row_singletons.ptr() : nullptr,
                     scratch.ptr(),
                     scratch.bytes,
                     variants);
    CU(cudaStreamSynchronize(stream));
    double end = seconds_now();
    CU(cudaGetLastError());
    return end - begin;
  }

  void check_fold(tally_t& tally, const context_t& context, const state_t& st, bool in_fold)
  {
    const gprs::activity_t* host[2] = {&st.min_act, &st.max_act};
    const char* names[2][6]         = {
      {"min.hi", "min.lo", "min.inf_count", "min.inf_slot", "min.max_term", "min.updates"},
      {"max.hi", "max.lo", "max.inf_count", "max.inf_slot", "max.max_term", "max.updates"}};
    for (int s = 0; s < 2; ++s) {
      check(tally, context, names[s][0], act[s][0], host[s]->hi);
      check(tally, context, names[s][1], act[s][1], host[s]->lo);
      check(tally, context, names[s][2], act[s][2], host[s]->inf_count);
      check(tally, context, names[s][3], act[s][3], host[s]->inf_slot);
      check(tally, context, names[s][4], act[s][4], host[s]->max_term);
      check(tally, context, names[s][5], act[s][5], host[s]->updates);
    }
    if (in_fold) {
      check(tally, context, "row_singletons(in_fold)", row_singletons, st.row_singletons);
    } else {
      // Not counted by the fold: the array must be as it was poisoned.
      std::vector<unsigned char> untouched(row_singletons.bytes, poison_byte);
      check(tally, context, "row_singletons(untouched)", row_singletons, untouched);
    }
    ++tally.checks;
    if (!scratch.guards_intact()) {
      ++tally.differ;
      ++tally.differ_by_array["scratch guard"];
      printf("DIFFER %s: the guard of the scratch is overwritten\n", context.what.c_str());
    }
  }

  double singletons()
  {
    row_singletons.poison();
    CU(cudaStreamSynchronize(stream));
    double begin = seconds_now();
    dev::launch_singletons(stream,
                           nrows,
                           ncols,
                           (const int32_t*)csc_size.ptr(),
                           (const int64_t*)csc_start.ptr(),
                           (const int32_t*)csc_index.ptr(),
                           (int32_t*)row_singletons.ptr());
    CU(cudaStreamSynchronize(stream));
    double end = seconds_now();
    CU(cudaGetLastError());
    return end - begin;
  }

  double fill()
  {
    for (block_t& block : fills) {
      block.poison();
    }
    dev::derived_out_t out;
    out.csr_size              = (int32_t*)fills[0].ptr();
    out.csr_used              = (int32_t*)fills[1].ptr();
    out.csr_capacity          = (int32_t*)fills[2].ptr();
    out.csc_used              = (int32_t*)fills[3].ptr();
    out.csc_capacity          = (int32_t*)fills[4].ptr();
    out.row_alive             = (uint8_t*)fills[5].ptr();
    out.row_free_size         = (int32_t*)fills[6].ptr();
    out.row_version           = (uint32_t*)fills[7].ptr();
    out.col_status            = (gprs::col_status_t*)fills[8].ptr();
    out.implied_lower         = (double*)fills[9].ptr();
    out.implied_upper         = (double*)fills[10].ptr();
    out.implied_lower_row     = (int32_t*)fills[11].ptr();
    out.implied_upper_row     = (int32_t*)fills[12].ptr();
    out.implied_lower_version = (uint32_t*)fills[13].ptr();
    out.implied_upper_version = (uint32_t*)fills[14].ptr();
    CU(cudaStreamSynchronize(stream));
    double begin = seconds_now();
    dev::launch_fills(
      stream, nrows, ncols, (const int64_t*)row_start.ptr(), (const int32_t*)csc_size.ptr(), out);
    CU(cudaStreamSynchronize(stream));
    double end = seconds_now();
    CU(cudaGetLastError());
    return end - begin;
  }

  void check_fills(tally_t& tally, const context_t& context, const state_t& st)
  {
    check(tally, context, "csr.size", fills[0], st.csr.size);
    check(tally, context, "csr.used", fills[1], st.csr.used);
    check(tally, context, "csr.capacity", fills[2], st.csr.capacity);
    check(tally, context, "csc.used", fills[3], st.csc.used);
    check(tally, context, "csc.capacity", fills[4], st.csc.capacity);
    check(tally, context, "row_alive", fills[5], st.row_alive);
    check(tally, context, "row_free_size", fills[6], st.row_free_size);
    check(tally, context, "row_version", fills[7], st.row_version);
    check(tally, context, "col_status", fills[8], st.col_status);
    check(tally, context, "implied_lower", fills[9], st.implied_lower);
    check(tally, context, "implied_upper", fills[10], st.implied_upper);
    check(tally, context, "implied_lower_row", fills[11], st.implied_lower_row);
    check(tally, context, "implied_upper_row", fills[12], st.implied_upper_row);
    check(tally, context, "implied_lower_version", fills[13], st.implied_lower_version);
    check(tally, context, "implied_upper_version", fills[14], st.implied_upper_version);
  }

  // The inputs are as uploaded and their guards intact.
  void check_inputs(tally_t& tally,
                    const context_t& context,
                    const model_t& model,
                    const state_t& st)
  {
    check(tally, context, "input row_start", row_start, model.row_start);
    check(tally, context, "input col", col, model.col_index);
    check(tally, context, "input value", value, model.value);
    check(tally, context, "input col_lower", col_lower, model.col_lower);
    check(tally, context, "input col_upper", col_upper, model.col_upper);
    check(tally, context, "input csc_size_d", csc_size, host_csc_size);
    check(tally, context, "input csc_start_d", csc_start, host_csc_start);
    check(tally, context, "input csc_index", csc_index, st.csc.index);
  }
};

template <typename A>
bool has_nan(const A& values)
{
  for (double v : values) {
    if (v != v) { return true; }
  }
  return false;
}

struct run_options_t {
  int runs           = 1;
  bool print_stats   = true;
  bool print_times   = false;
  dev::fault_t fault = dev::fault_t::none;
  std::vector<double> limits{1e20, 50., 1e300};
};

cudaStream_t g_stream = nullptr;

void run_model(tally_t& tally,
               const std::string& name,
               const model_t& model,
               const run_options_t& options)
{
  ++tally.models;
  image_t image;
  image.stream = g_stream;
  bool first   = true;
  double best[8];
  double best_singletons = 1e30, best_fills = 1e30;
  for (double& b : best) {
    b = 1e30;
  }
  int64_t differ_before = tally.differ, checks_before = tally.checks;
  for (double limit : options.limits) {
    tolerances_t tol;
    tol.infinite_term = limit;
    state_t st(model, tol);
    context_t context;
    context.row_start = model.row_start.data();
    context.nrows     = model.nrows;
    context.host_nan = has_nan(st.min_act.hi) || has_nan(st.min_act.lo) || has_nan(st.max_act.hi) ||
                       has_nan(st.max_act.lo) || has_nan(st.min_act.max_term) ||
                       has_nan(st.max_act.max_term);
    if (context.host_nan) { ++tally.nan_states; }
    char text[64];
    snprintf(text, sizeof(text), "%g", limit);
    if (first) {
      image.upload(model, st);
      if (options.print_stats) {
        int64_t classes[7] = {0, 0, 0, 0, 0, 0, 0};
        int64_t longest    = 0;
        for (int32_t i = 0; i < model.nrows; ++i) {
          int64_t n = model.row_start[i + 1] - model.row_start[i];
          longest   = std::max(longest, n);
          int c     = n <= 2    ? 0
                      : n <= 4  ? 1
                      : n <= 8  ? 2
                      : n <= 16 ? 3
                      : n <= 32 ? 4
                      : n <= 64 ? 5
                                : 6;
          ++classes[c];
        }
        printf(
          "model %s: %d rows, %d columns, %lld nonzeros, longest row %lld, rows by class "
          "%lld %lld %lld %lld %lld %lld %lld\n",
          name.c_str(),
          model.nrows,
          model.ncols,
          (long long)model.nnz(),
          (long long)longest,
          (long long)classes[0],
          (long long)classes[1],
          (long long)classes[2],
          (long long)classes[3],
          (long long)classes[4],
          (long long)classes[5],
          (long long)classes[6]);
      }
    }
    if (options.print_stats) {
      int64_t rows_inf = 0, wide = 0;
      int32_t largest_count = 0;
      int64_t largest_slot  = 0;
      for (int32_t i = 0; i < model.nrows; ++i) {
        const gprs::activity_t* sides[2] = {&st.min_act, &st.max_act};
        bool any                         = false;
        for (const gprs::activity_t* a : sides) {
          any           = any || a->inf_count[i] != 0;
          largest_count = std::max(largest_count, a->inf_count[i]);
          largest_slot  = std::max(largest_slot, a->inf_slot[i]);
          wide += a->inf_slot[i] > 0xffffffffll;
        }
        rows_inf += any;
      }
      printf(
        "  limit %s: %lld rows with an infinite term, largest count %d, largest slot sum "
        "%lld, sides with a slot sum above 2^32: %lld%s\n",
        text,
        (long long)rows_inf,
        largest_count,
        (long long)largest_slot,
        (long long)wide,
        context.host_nan ? "; THE HOST STATE HAS A NaN (outside the identity)" : "");
    }
    for (int run = 0; run < options.runs; ++run) {
      if (first || run > 0) {
        context.what    = name + " singletons";
        best_singletons = std::min(best_singletons, image.singletons());
        ++tally.launches;
        check(tally, context, "row_singletons", image.row_singletons, st.row_singletons);
        context.what = name + " fills";
        best_fills   = std::min(best_fills, image.fill());
        ++tally.launches;
        image.check_fills(tally, context, st);
      }
      for (int v = 0; v < 8; ++v) {
        context.what = name + " limit " + text + " fold " + fold_variants[v].name;
        best[v]      = std::min(best[v], image.fold(tol, fold_variants[v], options.fault));
        ++tally.launches;
        tally.rows_folded += model.nrows;
        image.check_fold(
          tally, context, st, fold_variants[v].singles == dev::singletons_t::in_fold);
      }
    }
    context.what = name + " after limit " + text;
    image.check_inputs(tally, context, model, st);
    first = false;
  }
  if (options.print_times) {
    printf("times_ms %s %d %d %lld singletons %.4f fills %.4f fold",
           name.c_str(),
           model.nrows,
           model.ncols,
           (long long)model.nnz(),
           1e3 * best_singletons,
           1e3 * best_fills);
    for (int v = 0; v < 8; ++v) {
      printf(" %s %.4f", fold_variants[v].name, 1e3 * best[v]);
    }
    printf("\n");
  }
  printf("  %s: %lld checks, %lld differ\n",
         name.c_str(),
         (long long)(tally.checks - checks_before),
         (long long)(tally.differ - differ_before));
  fflush(stdout);
}

// ---- Models ----

struct rng_t {
  uint64_t state;
  explicit rng_t(uint64_t seed) : state(seed * 0x9e3779b97f4a7c15ull + 0x1234567ull) {}
  uint64_t next()
  {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  uint64_t below(uint64_t n) { return next() % n; }
  double unit() { return (double)(next() >> 11) * 0x1p-53; }
};

struct builder_t {
  model_t m;
  builder_t() { m.row_start.push_back(0); }
  int32_t column(double lower, double upper, int type)
  {
    m.col_lower.push_back(lower);
    m.col_upper.push_back(upper);
    m.col_type.push_back((uint8_t)type);
    m.cost.push_back(0.);
    return m.ncols++;
  }
  void entry(int32_t column, double value)
  {
    m.col_index.push_back(column);
    m.value.push_back(value);
  }
  void end_row(double lower = -1., double upper = 1.)
  {
    m.row_start.push_back((int64_t)m.col_index.size());
    m.row_lower.push_back(lower);
    m.row_upper.push_back(upper);
    ++m.nrows;
  }
};

constexpr double tiny = 4.9406564584124654e-324;

// kind 0: a plain coefficient; kind 1: also extreme, denormal and limit magnitudes.
double coefficient(rng_t& g, int kind)
{
  double sign = g.below(2) != 0 ? 1. : -1.;
  if (kind == 0) { return sign * (0.1 + 9.9 * g.unit()); }
  switch (g.below(16)) {
    case 0: return sign;
    case 1: return sign * std::pow(10., -12. + 24. * g.unit());
    case 2: return sign * 1e-160;
    case 3: return sign * 1e150;
    case 4: return sign * tiny;
    case 5: return sign * 1e19 * (0.5 + 19.5 * g.unit());
    case 6: return sign * (49. + 2. * g.unit());
    case 7: return sign * 1e300 * (0.5 + g.unit());
    case 8: return sign * 1e-310;
    case 9: return sign * (1. + 0x1p-52 * (double)g.below(4096));
    case 10: return sign * 1e20;
    case 11: return sign * 50.;
    case 12: return sign * 1.7976931348623157e308;
    default: return sign * (0.1 + 9.9 * g.unit());
  }
}

// kind 0: finite bounds of moderate size; kind 1: every kind of bounds, with MIP types.
void add_column(builder_t& b, rng_t& g, int kind)
{
  switch (g.below(kind == 0 ? 11 : 20)) {
    case 0: b.column(0., 1., 1); break;
    case 1: b.column(0.5, 2.5, 1); break;
    case 2: b.column(1.2, 1.9999999, 1); break;
    case 3: {
      double v = -5. + 10. * g.unit();
      b.column(v, v, (int)g.below(2));
      break;
    }
    case 4: b.column(5., -5., (int)g.below(2)); break;
    case 5: b.column(0., 0., 0); break;
    case 6: b.column(-0., -0., 1); break;
    case 7:
      if (g.below(2) != 0) {
        b.column(-0., 3., 0);
      } else {
        b.column(-3., -0., 1);
      }
      break;
    case 8: b.column(-tiny, 1e-310, 0); break;
    case 9: b.column(1e-160, 2e-160, 0); break;
    case 10: {
      double u = 100. * g.unit();
      b.column(-u, u, (int)g.below(2));
      break;
    }
    case 11: b.column(-1e300, 1e300, 0); break;
    case 12: b.column(-inf, 3. * g.unit(), 0); break;
    case 13: b.column(-2. * g.unit(), inf, 0); break;
    case 14: b.column(-inf, inf, 0); break;
    case 15: b.column(-inf, inf, 1); break;
    case 16: b.column(-inf, -0., 1); break;
    case 17: b.column(1e19, 1e21, 0); break;
    case 18: b.column(-51., 49.5, 1); break;
    default: b.column(-1.7976931348623157e308, 1.7976931348623157e308, 0); break;
  }
}

// n distinct columns of [0, ncols) in increasing order.
void sample_columns(rng_t& g, int32_t ncols, int32_t n, std::vector<int32_t>& out)
{
  out.clear();
  if (n <= 0) { return; }
  if ((int64_t)n * 8 >= ncols) {
    int32_t need = n;
    for (int32_t j = 0; j < ncols && need > 0; ++j) {
      if ((int64_t)g.below((uint64_t)(ncols - j)) < need) {
        out.push_back(j);
        --need;
      }
    }
    return;
  }
  while ((int32_t)out.size() < n) {
    while ((int32_t)out.size() < n) {
      out.push_back((int32_t)g.below((uint64_t)ncols));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
  }
}

// windows: the columns of a row are consecutive (fast, for models of many rows).
model_t random_model(uint64_t seed,
                     int32_t nrows,
                     int32_t ncols,
                     const std::vector<int32_t>& lengths,
                     int column_kind,
                     int coefficient_kind,
                     bool windows)
{
  rng_t g(seed);
  builder_t b;
  for (int32_t j = 0; j < ncols; ++j) {
    add_column(b, g, column_kind);
  }
  std::vector<int32_t> cols;
  for (int32_t i = 0; i < nrows; ++i) {
    int32_t n = lengths.empty() ? 0 : lengths[g.below(lengths.size())];
    n         = std::min(n, ncols);
    if (windows) {
      int32_t begin = n == ncols ? 0 : (int32_t)g.below((uint64_t)(ncols - n + 1));
      for (int32_t k = 0; k < n; ++k) {
        b.entry(begin + k, coefficient(g, coefficient_kind));
      }
    } else {
      sample_columns(g, ncols, n, cols);
      for (int32_t j : cols) {
        b.entry(j, coefficient(g, coefficient_kind));
      }
    }
    double side = g.unit();
    b.end_row(g.below(3) == 0 ? -inf : -side, g.below(3) == 0 ? inf : side);
  }
  return b.m;
}

const std::vector<int32_t> border_lengths{
  0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 255, 256, 257, 8192, 8193, 65535, 65536, 65537};

// Every border length three times, in a model of 70,000 columns of every kind.
model_t length_sweep(uint64_t seed, int column_kind, int coefficient_kind)
{
  rng_t g(seed);
  builder_t b;
  int32_t ncols = 70000;
  for (int32_t j = 0; j < ncols; ++j) {
    add_column(b, g, column_kind);
  }
  std::vector<int32_t> cols;
  for (int copy = 0; copy < 3; ++copy) {
    for (int32_t n : border_lengths) {
      sample_columns(g, ncols, n, cols);
      for (int32_t j : cols) {
        b.entry(j, coefficient(g, coefficient_kind));
      }
      b.end_row();
    }
  }
  return b.m;
}

// A row of `longest` entries between short rows, and a second long row behind it.
model_t long_rows(uint64_t seed, int32_t longest, int column_kind, int coefficient_kind)
{
  rng_t g(seed);
  builder_t b;
  int32_t ncols = longest + 1000;
  for (int32_t j = 0; j < ncols; ++j) {
    add_column(b, g, column_kind);
  }
  std::vector<int32_t> cols;
  const int32_t lengths[] = {3, 0, 70, longest, 1, 0, 64, longest / 4 + 1, 65, 2};
  for (int32_t n : lengths) {
    sample_columns(g, ncols, n, cols);
    for (int32_t j : cols) {
      b.entry(j, coefficient(g, coefficient_kind));
    }
    b.end_row();
  }
  return b.m;
}

// Rows with a known number of infinite terms per side, behind 300,000 slots of other rows, so
// that the slots are above 2^18 and the slot sums of the larger counts above 2^32. Column j is
// of kind j mod 3: 0 finite [-1, 2] (integer), 1 lower -inf and upper 1, 2 free.
// expected[row] = {count of the minimum, count of the maximum} for a limit of at least 20.
model_t infinite_counts(uint64_t seed, std::vector<std::pair<int32_t, int32_t>>& expected)
{
  rng_t g(seed);
  builder_t b;
  const int32_t per_kind = 300001;
  for (int32_t j = 0; j < 3 * per_kind; ++j) {
    switch (j % 3) {
      case 0: b.column(-1., 2., (int)g.below(2)); break;
      case 1: b.column(-inf, 1., (int)g.below(2)); break;
      default: b.column(-inf, inf, (int)g.below(2)); break;
    }
  }
  expected.clear();
  std::vector<int32_t> picks;
  std::vector<std::pair<int32_t, double>> row;
  // n_min columns of kind 1 with a positive coefficient, n_max with a negative one, n_both
  // free columns, n_finite finite ones.
  auto add_row = [&](int32_t n_min, int32_t n_max, int32_t n_both, int32_t n_finite) {
    row.clear();
    sample_columns(g, per_kind, n_min + n_max, picks);
    // Which of the picked columns get the positive sign: a random subset of size n_min.
    std::vector<char> positive(picks.size(), 0);
    int32_t need = n_min;
    for (size_t k = 0; k < picks.size() && need > 0; ++k) {
      if ((int64_t)g.below(picks.size() - k) < need) {
        positive[k] = 1;
        --need;
      }
    }
    for (size_t k = 0; k < picks.size(); ++k) {
      double a = 0.5 + 9. * g.unit();
      row.push_back({3 * picks[k] + 1, positive[k] != 0 ? a : -a});
    }
    sample_columns(g, per_kind, n_both, picks);
    for (int32_t p : picks) {
      row.push_back({3 * p + 2, coefficient(g, 0)});
    }
    sample_columns(g, per_kind, n_finite, picks);
    for (int32_t p : picks) {
      row.push_back({3 * p, coefficient(g, 0)});
    }
    std::sort(row.begin(), row.end());
    for (const auto& e : row) {
      b.entry(e.first, e.second);
    }
    b.end_row();
    expected.push_back({n_min + n_both, n_max + n_both});
  };
  for (int k = 0; k < 3000; ++k) {
    add_row(0, 0, 0, 100);
  }
  const int32_t counts[] = {0, 1, 2, 65535, 65536, 65537, 100001, 300000};
  const int32_t finite[] = {0, 3, 1000};
  int turn               = 0;
  for (int32_t k : counts) {
    add_row(k, 0, 0, finite[turn++ % 3]);
    add_row(0, k, 0, finite[turn++ % 3]);
    add_row(0, 0, k, finite[turn++ % 3]);
    add_row(k, 0, 0, 0);
    add_row(0, k, 0, 0);
    add_row(0, 0, k, 0);
  }
  add_row(65535, 65537, 0, 7);
  add_row(1, 100001, 2, 0);
  add_row(100001, 1, 65536, 64);
  add_row(150000, 150000, 300000, 300000);
  const int32_t all_infinite[] = {1, 2, 3, 4, 5, 64, 65, 255, 256, 257, 8193, 70000};
  for (int32_t n : all_infinite) {
    add_row(0, 0, n, 0);
    add_row(n / 2, n - n / 2, 0, 0);
  }
  return b.m;
}

// Rows whose terms cancel, are denormal, or differ by 1e300, on fixed columns: lo carries the
// value. Lengths at the borders of the lanes.
model_t cancelling(uint64_t seed)
{
  rng_t g(seed);
  builder_t b;
  const int32_t ncols = 20000;
  std::vector<double> fixed(ncols);
  for (int32_t j = 0; j < ncols; ++j) {
    double v = 0.;
    switch (j % 8) {
      case 0: v = 1. / 3.; break;
      case 1: v = -1. / 3.; break;
      case 2: v = 1e300; break;
      case 3: v = -1e300; break;
      case 4: v = 1e-300; break;
      case 5: v = 1e-160; break;
      case 6: v = 3.141592653589793 * (1. + (double)g.below(1000)); break;
      default: v = -3.141592653589793 * (1. + (double)g.below(1000)); break;
    }
    fixed[j] = v;
    b.column(v, v, (int)g.below(2));
  }
  const int32_t lengths[] = {2,  3,   4,   5,   8,   9,   16,  17,  32,   33,   64,   65,
                             66, 128, 255, 256, 257, 511, 512, 513, 1000, 8192, 8193, 16000};
  std::vector<int32_t> cols;
  for (int pass = 0; pass < 6; ++pass) {
    for (int32_t n : lengths) {
      sample_columns(g, ncols, n, cols);
      for (int32_t j : cols) {
        double a = 0.;
        switch (pass) {
          case 0: a = 1.; break;  // +-1/3, +-1e300, small
          case 1: a = (j % 2 == 0) ? 3. : -3.; break;
          case 2: a = 1e-160 * (1. + g.unit()); break;               // denormal products
          case 3: a = (g.below(2) != 0 ? 1. : -1.) * 1e-200; break;  // underflow to +-0
          case 4: a = 1. + 0x1p-52 * (double)g.below(64); break;
          default: a = coefficient(g, 1); break;
        }
        b.entry(j, a);
      }
      b.end_row();
    }
  }
  return b.m;
}

// Every used column has one entry: row r takes a window of its own. Some columns are fixed,
// some are empty. Column counts above 2^20.
model_t singleton_windows(uint64_t seed)
{
  rng_t g(seed);
  builder_t b;
  const int32_t ncols = (1 << 20) + 1;
  for (int32_t j = 0; j < ncols; ++j) {
    if (j % 5 == 0) {
      b.column(2., 2., (int)g.below(2));
    } else {
      add_column(b, g, 1);
    }
  }
  const int32_t lengths[] = {0, 1, 2, 3, 64, 65, 0, 100000, 257, 1, 0, 300000, 5, 8193};
  int32_t next            = 0;
  for (int32_t n : lengths) {
    next += (int32_t)g.below(50);  // empty columns between the windows
    for (int32_t k = 0; k < n; ++k) {
      b.entry(next + k, coefficient(g, 0));
    }
    next += n;
    b.end_row();
  }
  // Rows over columns of two entries, and rows that mix them with singletons.
  int32_t shared = next + 10;
  for (int r = 0; r < 4; ++r) {
    for (int32_t k = 0; k < 1000; ++k) {
      if (r < 2 || k % 2 == 0) { b.entry(shared + k + (r >= 2 ? 1000 * (r - 1) : 0), 1. + k); }
    }
    b.end_row();
  }
  return b.m;
}

// Many rows: the list of the rows by class over several tiles and groups of tiles.
// pattern 0: every row its own random length; 1: runs of rows of one length (up to 5,000);
// 2: one length per tile of 1,024 rows; 3: rows of one class only, with one other at borders.
model_t many_rows(uint64_t seed, int32_t nrows, int pattern)
{
  rng_t g(seed);
  builder_t b;
  const int32_t ncols = 300;
  for (int32_t j = 0; j < ncols; ++j) {
    add_column(b, g, 1);
  }
  const int32_t lengths[] = {0, 0, 1, 1, 2, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 0, 1, 2, 70};
  const int count         = (int)(sizeof(lengths) / sizeof(lengths[0]));
  int32_t run_left = 0, run_length = 0;
  for (int32_t i = 0; i < nrows; ++i) {
    int32_t n = 0;
    switch (pattern) {
      case 0: n = lengths[g.below((uint64_t)count)]; break;
      case 1:
        if (run_left == 0) {
          run_left   = 1 + (int32_t)g.below(5000);
          run_length = lengths[g.below((uint64_t)count)];
        }
        --run_left;
        n = run_length;
        break;
      case 2:
        if (i % 1024 == 0) { run_length = lengths[g.below((uint64_t)count)]; }
        n = run_length;
        break;
      default: n = (i % 1024 == 1023 || i % (1 << 20) == 0 || i == nrows - 1) ? 65 : 2; break;
    }
    int32_t begin = (int32_t)g.below((uint64_t)(ncols - n + 1));
    for (int32_t k = 0; k < n; ++k) {
      b.entry(begin + k, coefficient(g, pattern == 0 ? 1 : 0));
    }
    b.end_row();
  }
  return b.m;
}

// A model of at least target_nnz nonzeros with rows of every class, for slots above 2^31: the
// reference is the host state of the whole model, which needs about 55 bytes of host memory
// per nonzero.
// pattern 0: every class with the same weight; 1: 49 rows of 50 have 33 entries, so that the
// lane groups of the rows take more than 2^31 threads from about 2.6e9 nonzeros on.
model_t big_model(uint64_t seed, int64_t target_nnz, int pattern)
{
  rng_t g(seed);
  builder_t b;
  const int32_t ncols = 3000;
  for (int32_t j = 0; j < ncols; ++j) {
    add_column(b, g, 1);
  }
  b.m.col_index.reserve((size_t)target_nnz + 4096);
  b.m.value.reserve((size_t)target_nnz + 4096);
  const int32_t lengths[] = {0, 1, 2, 3, 5, 9, 17, 33, 64, 65, 200, 1000, 2000};
  const int count         = (int)(sizeof(lengths) / sizeof(lengths[0]));
  while (b.m.nnz() < target_nnz) {
    int32_t n = lengths[g.below((uint64_t)count)];
    if (pattern == 1 && g.below(50) != 0) { n = 33; }
    int32_t begin = (int32_t)g.below((uint64_t)(ncols - n + 1));
    for (int32_t k = 0; k < n; ++k) {
      b.entry(begin + k, coefficient(g, 1));
    }
    b.end_row();
  }
  return b.m;
}

// Rows above 64 entries only, many of them with infinite terms: the block kernel.
model_t heavy_rows(uint64_t seed, int32_t nrows, int32_t max_length)
{
  rng_t g(seed);
  builder_t b;
  const int32_t ncols = max_length + 5000;
  for (int32_t j = 0; j < ncols; ++j) {
    add_column(b, g, 1);
  }
  std::vector<int32_t> cols;
  for (int32_t i = 0; i < nrows; ++i) {
    int32_t n     = i % 97 == 0 ? max_length : 65 + (int32_t)g.below(2000);
    int32_t begin = (int32_t)g.below((uint64_t)(ncols - n + 1));
    for (int32_t k = 0; k < n; ++k) {
      b.entry(begin + k, coefficient(g, 1));
    }
    b.end_row();
  }
  return b.m;
}

// Rows whose products underflow to -0 or +0, alone and next to one ordinary term: the host
// forms hi + a * b in two steps, and (+0) + (-0) is +0. A kernel that fuses the product and
// the sum gets -0 from a negative product that underflows, so this model is where a device
// source compiled without --fmad=false can show in an array.
// part 0: every term underflows to -0; 1: to +0; 2: both signs; 3: -0 and one ordinary term;
// 4: products that are the smallest denormal or half of it.
model_t underflowing(uint64_t seed)
{
  rng_t g(seed);
  builder_t b;
  const int32_t ncols = 4000;
  for (int32_t j = 0; j < ncols; ++j) {
    switch (j % 4) {
      case 0: b.column(1e-200, 1e-200, (int)g.below(2)); break;
      case 1: b.column(-1e-200, -1e-200, 0); break;
      case 2: b.column(1e-200, 3e-200, 0); break;
      default: b.column(0.25, 0.5, 1); break;
    }
  }
  const int32_t lengths[] = {
    1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 255, 256, 257, 513, 999};
  for (int part = 0; part < 5; ++part) {
    for (int32_t n : lengths) {
      int32_t begin = (int32_t)g.below((uint64_t)(ncols / 4 - n + 1));
      for (int32_t k = 0; k < n; ++k) {
        // Columns of kind 0 (fixed at 1e-200) unless said otherwise.
        int32_t column = 4 * (begin + k);
        double a       = -1e-200;
        switch (part) {
          case 0: break;
          case 1: a = 1e-200; break;
          case 2:
            a = g.below(2) != 0 ? 1e-200 : -1e-200;
            column += (int32_t)g.below(3);
            break;
          case 3:
            if (k == n / 2) {
              column += 3;
              a = g.below(2) != 0 ? 3. : -3.;
            }
            break;
          default:
            column += 3;
            a = (g.below(2) != 0 ? 1. : -1.) * (g.below(2) != 0 ? tiny : 2. * tiny);
            break;
        }
        b.entry(column, a);
      }
      b.end_row();
    }
  }
  return b.m;
}

// A sum that overflows with the limit at the largest double: the host state has a NaN.
model_t overflowing()
{
  builder_t b;
  for (int j = 0; j < 400; ++j) {
    b.column(1e308, 1e308, 0);
  }
  for (int n : {2, 3, 5, 64, 65, 300}) {
    for (int k = 0; k < n; ++k) {
      b.entry(k, k % 3 == 2 ? -1.5 : 1.5);
    }
    b.end_row();
  }
  return b.m;
}

// Outside the contract (release build only). kind 0: the entries of every row in random order;
// 1: duplicate entries; 2: explicit zeros, also in columns with infinite bounds; 3: all three.
[[maybe_unused]] model_t outside_contract(uint64_t seed, int kind)
{
  model_t m = random_model(seed, 3000, 2500, border_lengths, 1, 1, false);
  rng_t g(seed + 77);
  for (int32_t i = 0; i < m.nrows; ++i) {
    int64_t begin = m.row_start[i], end = m.row_start[i + 1];
    if (end - begin < 2) { continue; }
    if (kind == 0 || kind == 3) {
      for (int64_t e = end - 1; e > begin; --e) {
        int64_t other = begin + (int64_t)g.below((uint64_t)(e - begin + 1));
        std::swap(m.col_index[e], m.col_index[other]);
        std::swap(m.value[e], m.value[other]);
      }
    }
    if (kind == 1 || kind == 3) {
      for (int64_t e = begin + 1; e < end; ++e) {
        if (g.below(4) == 0) { m.col_index[e] = m.col_index[e - 1]; }
      }
    }
    if (kind == 2 || kind == 3) {
      for (int64_t e = begin; e < end; ++e) {
        if (g.below(4) == 0) { m.value[e] = g.below(2) != 0 ? 0. : -0.; }
      }
    }
  }
  return m;
}

// --only <text>: a model whose name holds the text, or every model of the group the text names.
bool wanted(const std::string& only, const std::string& name)
{
  return only.empty() || name.find(only) != std::string::npos || only.find(name) == 0;
}

void hand_made(tally_t& tally, const run_options_t& options, const std::string& only)
{
  auto run = [&](const std::string& name, const model_t& model) {
    if (wanted(only, name)) { run_model(tally, name, model, options); }
  };
  // Without rows, columns, entries; one entry; one dense row; one dense column.
  {
    model_t empty;
    empty.row_start.push_back(0);
    run("empty/no_rows_no_columns", empty);
    run("empty/no_rows_5_columns", random_model(1, 0, 5, {}, 1, 1, false));
    run("empty/5_rows_no_columns", random_model(2, 5, 0, {}, 1, 1, false));
    run("empty/5_rows_5_columns_no_entries", random_model(3, 5, 5, {}, 1, 1, false));
    run("empty/5000_empty_rows", random_model(4, 5000, 3, {}, 1, 1, false));
    run("empty/one_entry", random_model(5, 1, 1, {1}, 1, 1, false));
    run("dense/one_row_5000", random_model(6, 1, 5000, {5000}, 1, 1, false));
    run("dense/one_column_5000", random_model(7, 5000, 1, {1}, 1, 1, false));
    run("dense/300x300", random_model(8, 300, 300, {300}, 1, 1, false));
    run("dense/heavy_only_300",
        random_model(9, 300, 400, {65, 66, 255, 256, 257, 300}, 1, 1, false));
  }
  if (wanted(only, "lengths")) {
    run("lengths/all_kinds", length_sweep(11, 1, 1));
    run("lengths/finite_plain", length_sweep(12, 0, 0));
    run("lengths/finite_wild", length_sweep(13, 0, 1));
    run("lengths/row_of_4194305", long_rows(14, 4194305, 1, 1));
    run("lengths/row_of_3000001_finite", long_rows(15, 3000001, 0, 0));
  }
  if (wanted(only, "infinite")) {
    std::vector<std::pair<int32_t, int32_t>> expected;
    model_t model = infinite_counts(21, expected);
    // The model is what it is meant to be: the host counts are the planned counts.
    tolerances_t tol;
    state_t st(model, tol);
    int64_t wrong = 0;
    for (int32_t i = 0; i < model.nrows; ++i) {
      wrong += st.min_act.inf_count[i] != expected[i].first ||
               st.max_act.inf_count[i] != expected[i].second;
    }
    printf("infinite/counts: %lld rows whose host counts are not the planned ones\n",
           (long long)wrong);
    if (wrong != 0) { ++tally.differ; }
    run("infinite/counts", model);
  }
  if (wanted(only, "cancel")) { run("cancel/fixed_columns", cancelling(31)); }
  if (wanted(only, "singleton")) {
    run("singleton/windows", singleton_windows(41));
    run("singleton/sparse_columns",
        random_model(42, 2000, 200000, {0, 1, 2, 5, 40, 70, 300}, 1, 0, false));
  }
  if (wanted(only, "border")) {
    const int32_t borders[] = {511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097};
    const std::vector<int32_t> lengths{
      0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 255, 256, 257};
    uint64_t seed = 100;
    for (int32_t r : borders) {
      for (int32_t c : borders) {
        run("border/" + std::to_string(r) + "x" + std::to_string(c),
            random_model(++seed, r, c, lengths, 1, 1, false));
      }
    }
    // Counts for which 4 C and 8 C are multiples of 4,096 and of 2 MiB, and one off.
    for (int32_t n : {524287, 524288, 524289, 262144, 2097152}) {
      run("border/rows_" + std::to_string(n),
          random_model(++seed, n, 600, {0, 1, 2, 3, 5, 9}, 1, 1, true));
      run("border/columns_" + std::to_string(n),
          random_model(++seed, 700, n, {0, 1, 2, 3, 70, 3000}, 1, 1, false));
    }
  }
  if (wanted(only, "many")) {
    uint64_t seed = 200;
    for (int32_t n : {1048575, 1048576, 1048577, 2097153, 3300000}) {
      for (int pattern = 0; pattern < 4; ++pattern) {
        if (n > 1048577 && pattern == 2) { continue; }
        run("many/rows_" + std::to_string(n) + "_pattern_" + std::to_string(pattern),
            many_rows(++seed, n, pattern));
      }
    }
  }
  if (wanted(only, "heavy")) { run("heavy/4000_rows", heavy_rows(51, 4000, 70001)); }
  if (wanted(only, "underflow")) { run("underflow/zero_products", underflowing(55)); }
  if (wanted(only, "overflow")) {
    run_options_t wide = options;
    wide.limits        = {1.7976931348623157e308};
    run_model(tally, "overflow/limit_at_largest_double", overflowing(), wide);
  }
#if defined(GPRS_ASSERT) && GPRS_ASSERT
  printf("outside the contract: not run in an assertion build (state_t asserts well_formed)\n");
#else
  if (wanted(only, "outside")) {
    run("outside/unsorted_rows", outside_contract(61, 0));
    run("outside/duplicate_entries", outside_contract(62, 1));
    run("outside/explicit_zeros", outside_contract(63, 2));
    run("outside/all_three", outside_contract(64, 3));
  }
#endif
}

void summary(const tally_t& tally, const char* mode)
{
  printf(
    "%s: %lld models, %lld launches, %lld rows folded, %lld checks, %lld differ; host "
    "states with a NaN %lld, checks that differ there %lld\n",
    mode,
    (long long)tally.models,
    (long long)tally.launches,
    (long long)tally.rows_folded,
    (long long)tally.checks,
    (long long)tally.differ,
    (long long)tally.nan_states,
    (long long)tally.nan_differ);
  for (const auto& entry : tally.differ_by_array) {
    printf("  differ in %s: %lld checks\n", entry.first.c_str(), (long long)entry.second);
  }
}

std::vector<double> parse_limits(const char* text)
{
  std::vector<double> limits;
  const char* p = text;
  while (*p != 0) {
    char* end = nullptr;
    limits.push_back(strtod(p, &end));
    if (end == p) { die("--limits", text, __LINE__); }
    p = *end == ',' ? end + 1 : end;
  }
  return limits;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 2) {
    fprintf(stderr, "usage: kernels_attack models|dumps|repeat|big|fuzz|burn|selfcheck ...\n");
    return 2;
  }
  std::string mode = argv[1];
  if (const char* guard = getenv("KERNELS_ATTACK_GUARD")) { guard_bytes = (size_t)atoll(guard); }
  CU(cudaStreamCreate(&g_stream));
  size_t free_bytes = 0, total_bytes = 0;
  CU(cudaMemGetInfo(&free_bytes, &total_bytes));
  printf(
    "kernels_attack %s: guards of %zu bytes, device memory free %.1f GB of %.1f GB, "
    "assertions %s\n",
    mode.c_str(),
    guard_bytes,
    (double)free_bytes / 1e9,
    (double)total_bytes / 1e9,
#if defined(GPRS_ASSERT) && GPRS_ASSERT
    "on"
#else
    "off"
#endif
  );
  tally_t tally;
  run_options_t options;
  if (mode == "models") {
    std::string only;
    for (int k = 2; k < argc; ++k) {
      if (!strcmp(argv[k], "--limits") && k + 1 < argc) {
        options.limits = parse_limits(argv[++k]);
      } else if (!strcmp(argv[k], "--only") && k + 1 < argc) {
        only = argv[++k];
      } else if (!strcmp(argv[k], "--runs") && k + 1 < argc) {
        options.runs = atoi(argv[++k]);
      }
    }
    hand_made(tally, options, only);
  } else if (mode == "dumps") {
    options.runs        = 3;
    options.limits      = {1e20};
    options.print_times = true;
    for (int k = 2; k < argc; ++k) {
      if (!strcmp(argv[k], "--limits") && k + 1 < argc) {
        options.limits = parse_limits(argv[++k]);
      } else if (!strcmp(argv[k], "--runs") && k + 1 < argc) {
        options.runs = atoi(argv[++k]);
      } else {
        model_t model;
        std::string error;
        if (!gprs::read_csr_dump(argv[k], model, error)) { die(argv[k], error.c_str(), __LINE__); }
        std::string name = argv[k];
        size_t slash     = name.find_last_of('/');
        if (slash != std::string::npos) { name = name.substr(slash + 1); }
        run_model(tally, name, model, options);
      }
    }
  } else if (mode == "repeat") {
    int n               = argc > 2 ? atoi(argv[2]) : 100;
    options.runs        = n;
    options.limits      = {1e20};
    options.print_times = true;
    run_model(tally, "heavy/repeat_20000_rows", heavy_rows(71, 20000, 70001), options);
    options.limits = {50.};
    run_model(
      tally,
      "infinite/repeat_counts",
      [] {
        std::vector<std::pair<int32_t, int32_t>> expected;
        return infinite_counts(72, expected);
      }(),
      options);
  } else if (mode == "big") {
    int64_t target = argc > 2 ? atoll(argv[2]) : 2200000000ll;
    options.limits = {1e20};
    double begin   = seconds_now();
    int pattern    = argc > 3 ? atoi(argv[3]) : 0;
    model_t model  = big_model(91, target, pattern);
    printf("big: the model of %lld nonzeros was made in %.0f s\n",
           (long long)model.nnz(),
           seconds_now() - begin);
    fflush(stdout);
    int64_t above = 0;
    for (int32_t i = 0; i < model.nrows; ++i) {
      above += model.row_start[i] >= (1ll << 31);
    }
    int64_t rows_of[6] = {0, 0, 0, 0, 0, 0};
    for (int32_t i = 0; i < model.nrows; ++i) {
      int64_t n = model.row_start[i + 1] - model.row_start[i];
      if (n <= 64) {
        ++rows_of[n <= 2 ? 0 : n <= 4 ? 1 : n <= 8 ? 2 : n <= 16 ? 3 : n <= 32 ? 4 : 5];
      }
    }
    int64_t threads = 0;
    for (int c = 0; c < 6; ++c) {
      threads += 32 * ((rows_of[c] + (32 >> c) - 1) / (32 >> c));
    }
    printf(
      "big: %lld rows begin at a slot of 2^31 or above; the lane groups of the rows up to "
      "64 entries take %lld threads (2^31 is 2147483648)\n",
      (long long)above,
      (long long)threads);
    run_model(tally, "big/" + std::to_string(model.nnz()), model, options);
    CU(cudaMemGetInfo(&free_bytes, &total_bytes));
    printf("big: device memory free at the end %.1f GB; host and device compared in %.0f s\n",
           (double)free_bytes / 1e9,
           seconds_now() - begin);
  } else if (mode == "fuzz") {
    // Random shapes: row and column counts, the lengths of the rows, the kinds of bounds and
    // coefficients and the way the columns of a row are drawn all come from the seed.
    int count           = argc > 2 ? atoi(argv[2]) : 200;
    uint64_t seed       = argc > 3 ? strtoull(argv[3], nullptr, 10) : 1;
    options.print_stats = false;
    rng_t g(seed);
    const int32_t sizes[] = {1, 2, 7, 33, 70, 300, 1100, 5000};
    for (int k = 0; k < count; ++k) {
      int32_t nrows = 1 + (int32_t)g.below((uint64_t)sizes[g.below(8)]);
      int32_t ncols = 1 + (int32_t)g.below((uint64_t)sizes[g.below(8)]);
      std::vector<int32_t> lengths;
      int kinds = 1 + (int)g.below(6);
      for (int l = 0; l < kinds; ++l) {
        int32_t n = g.below(3) == 0 ? (int32_t)g.below(600) : border_lengths[g.below(17)];
        lengths.push_back(n);
      }
      model_t model = random_model(seed * 1000003ull + (uint64_t)k,
                                   nrows,
                                   ncols,
                                   lengths,
                                   g.below(4) == 0 ? 0 : 1,
                                   g.below(3) == 0 ? 0 : 1,
                                   g.below(2) != 0);
      run_model(tally, "fuzz/" + std::to_string(seed) + "/" + std::to_string(k), model, options);
    }
  } else if (mode == "burn") {
    double seconds = argc > 2 ? atof(argv[2]) : 60.;
    model_t model  = heavy_rows(81, 20000, 70001);
    tolerances_t tol;
    state_t st(model, tol);
    image_t image;
    image.stream = g_stream;
    image.upload(model, st);
    double end     = seconds_now() + seconds;
    int64_t rounds = 0;
    while (seconds_now() < end) {
      for (int v = 0; v < 8; ++v) {
        image.fold(tol, fold_variants[v], dev::fault_t::none);
      }
      ++rounds;
    }
    printf("burn: %lld rounds of 8 folds of %lld nonzeros in %.0f s\n",
           (long long)rounds,
           (long long)model.nnz(),
           seconds);
    return 0;
  } else if (mode == "selfcheck") {
    options.fault       = dev::fault_t::fold_merge_order;
    options.print_stats = false;
    options.limits      = {1e20};
    run_model(tally, "selfcheck/lengths_finite_wild", length_sweep(13, 0, 1), options);
    summary(tally, "selfcheck");
    int64_t in_sums = 0, elsewhere = 0;
    for (const auto& entry : tally.differ_by_array) {
      bool sum = entry.first == "min.hi" || entry.first == "min.lo" || entry.first == "max.hi" ||
                 entry.first == "max.lo";
      (sum ? in_sums : elsewhere) += entry.second;
    }
    bool seen =
      tally.differ_by_array.count("min.hi") != 0 && tally.differ_by_array.count("min.lo") != 0 &&
      tally.differ_by_array.count("max.hi") != 0 && tally.differ_by_array.count("max.lo") != 0;
    printf(
      "selfcheck: the planted fault differs in hi and lo %lld times, elsewhere %lld times: %s\n",
      (long long)in_sums,
      (long long)elsewhere,
      seen && elsewhere == 0 ? "the driver sees a wrong fold" : "THE DRIVER IS BLIND");
    return seen && elsewhere == 0 ? 0 : 1;
  } else {
    fprintf(stderr, "kernels_attack: unknown mode %s\n", mode.c_str());
    return 2;
  }
  summary(tally, mode.c_str());
  return tally.differ == 0 ? 0 : 1;
}
