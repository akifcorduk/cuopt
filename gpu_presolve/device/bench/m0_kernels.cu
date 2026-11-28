/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// m0_kernels <model.csr | --special [size scale]> --json <file> [--name <text>]
//            [--parts 1,2,...] [--min-reps n] [--max-reps n] [--budget seconds]
//            [--heavy-checks 0|1]
//
// Stage 1 GPU plan, milestone M0, amendment AM-33 (b) and (e): one real kernel per family kind
// and the parts whose cost grows with the model, on the device state of PLAN.md section 6 (line
// stores in index order, scheduling lists by length class), built from the input matrix of one
// instance. The column store comes from the device state build (state_builder_t).
//   part 1  the activity fold of all rows in the host's lane order, per length class, the
//           longest row alone, and long rows in an order by chunks of 8,192 entries
//   part 2  the fold of a marked subset of rows
//   part 3  the scan of row tightening
//   part 4  parallel rows: keys, sort, bucket bounds, one leader round
//   part 5  compaction of a mask, the reductions of a status record, the partition by length
//           class, the merge of new entries into the column store, a rebuild of both stores
//   part 6  the stable radix sort of the state build on unique 64-bit keys, three times
// Every device result is compared with a host result; the activities with the engine's state,
// bit for bit. A time is the wall clock from before the first launch of a step to the return
// of cudaDeviceSynchronize after its last one, read-backs included. The exit code is 1 when a
// comparison found a difference.

#include "m0_host.hpp"

#include <gprs/device/state_build.hpp>
#include <gprs/io.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/version.cuh>

#include <thrust/iterator/counting_iterator.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace gprs;
using namespace gprs::m0;

namespace {

#define CUDA_CHECK(call)                             \
  do {                                               \
    cudaError_t cuda_status_ = (call);               \
    if (cuda_status_ != cudaSuccess) {               \
      fprintf(stderr,                                \
              "m0_kernels: %s failed: %s (%s:%d)\n", \
              #call,                                 \
              cudaGetErrorString(cuda_status_),      \
              __FILE__,                              \
              __LINE__);                             \
      abort();                                       \
    }                                                \
  } while (0)

constexpr int block_dim  = 256;
constexpr int walk_chunk = 32;

size_t g_device_bytes = 0, g_device_peak = 0;

template <typename T>
struct dvec_t {
  T* p     = nullptr;
  size_t n = 0;

  dvec_t() = default;
  explicit dvec_t(size_t count) { resize(count); }
  dvec_t(const dvec_t&)            = delete;
  dvec_t& operator=(const dvec_t&) = delete;
  ~dvec_t() { release(); }

  void resize(size_t count)
  {
    release();
    n = count;
    CUDA_CHECK(cudaMalloc((void**)&p, (n > 0 ? n : 1) * sizeof(T)));
    g_device_bytes += n * sizeof(T);
    g_device_peak = std::max(g_device_peak, g_device_bytes);
  }
  void release()
  {
    if (p) {
      CUDA_CHECK(cudaFree(p));
      g_device_bytes -= n * sizeof(T);
    }
    p = nullptr;
    n = 0;
  }
  void upload(const T* from, size_t count)
  {
    if (count > 0) { CUDA_CHECK(cudaMemcpy(p, from, count * sizeof(T), cudaMemcpyHostToDevice)); }
  }
  void upload(const std::vector<T>& from)
  {
    if (n < from.size()) { resize(from.size()); }
    upload(from.data(), from.size());
  }
  void download(std::vector<T>& to, size_t count) const
  {
    to.resize(count);
    if (count > 0) {
      CUDA_CHECK(cudaMemcpy(to.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
  }
  void fill(int byte) { CUDA_CHECK(cudaMemset(p, byte, n * sizeof(T))); }
  void copy_from(const dvec_t& other, size_t count)
  {
    if (count > 0) {
      CUDA_CHECK(cudaMemcpyAsync(p, other.p, count * sizeof(T), cudaMemcpyDeviceToDevice, 0));
    }
  }
};

// Temporary storage of the CUB calls: it grows in the warm-up run of a measurement and is
// reused by the timed runs.
void* g_temp        = nullptr;
size_t g_temp_bytes = 0;

template <typename F>
void cub_call(F&& f)
{
  size_t bytes = 0;
  CUDA_CHECK(f(nullptr, bytes));
  if (bytes > g_temp_bytes) {
    if (g_temp) { CUDA_CHECK(cudaFree(g_temp)); }
    CUDA_CHECK(cudaMalloc(&g_temp, bytes));
    g_temp_bytes = bytes;
  }
  CUDA_CHECK(f(g_temp, bytes));
}

void sync_device()
{
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaGetLastError());
}

unsigned blocks_for(int64_t n, int64_t per = block_dim)
{
  return (unsigned)std::max<int64_t>(1, (n + per - 1) / per);
}

// ---- Records ----

struct record_t {
  std::string part, name, variant, unit;
  double units = 0.;
  int reps     = 0;
  double min_s = 0., med_s = 0., max_s = 0.;
  std::string extra;
};

struct check_t {
  std::string name;
  long long compared = 0, differ = 0, first = -1;
  bool required = true;
  std::string note;
};

std::vector<record_t> g_records;
std::vector<check_t> g_checks;
int g_min_reps = 5, g_max_reps = 40;
double g_budget = 0.05;
bool g_failed   = false;

template <typename Prepare, typename Run>
record_t& measure(const char* part,
                  const std::string& name,
                  const std::string& variant,
                  const char* unit,
                  double units,
                  Prepare&& prepare,
                  Run&& run)
{
  prepare();
  run();
  sync_device();
  std::vector<double> seconds;
  double spent = 0.;
  while ((int)seconds.size() < g_max_reps &&
         ((int)seconds.size() < g_min_reps || spent < g_budget)) {
    prepare();
    sync_device();
    double begin = now_seconds();
    run();
    sync_device();
    seconds.push_back(now_seconds() - begin);
    spent += seconds.back();
  }
  std::sort(seconds.begin(), seconds.end());
  record_t r;
  r.part    = part;
  r.name    = name;
  r.variant = variant;
  r.unit    = unit;
  r.units   = units;
  r.reps    = seconds.size();
  r.min_s   = seconds.front();
  r.med_s   = seconds[seconds.size() / 2];
  r.max_s   = seconds.back();
  g_records.push_back(r);
  return g_records.back();
}

template <typename Run>
record_t& measure(const char* part,
                  const std::string& name,
                  const std::string& variant,
                  const char* unit,
                  double units,
                  Run&& run)
{
  return measure(part, name, variant, unit, units, [] {}, run);
}

// One host thread: up to three runs, fewer when a run is long.
template <typename Run>
record_t& measure_host(
  const char* part, const std::string& name, const char* unit, double units, Run&& run)
{
  std::vector<double> seconds;
  double spent = 0.;
  while (seconds.empty() || (seconds.size() < 3 && spent < 1.)) {
    double begin = now_seconds();
    run();
    seconds.push_back(now_seconds() - begin);
    spent += seconds.back();
  }
  std::sort(seconds.begin(), seconds.end());
  record_t r;
  r.part    = part;
  r.name    = name;
  r.variant = "host";
  r.unit    = unit;
  r.units   = units;
  r.reps    = seconds.size();
  r.min_s   = seconds.front();
  r.med_s   = seconds[seconds.size() / 2];
  r.max_s   = seconds.back();
  g_records.push_back(r);
  return g_records.back();
}

void add_check(const std::string& name,
               long long compared,
               long long differ,
               long long first         = -1,
               bool required           = true,
               const std::string& note = "")
{
  g_checks.push_back(check_t{name, compared, differ, first, required, note});
  if (required && differ != 0) {
    g_failed = true;
    fprintf(stderr,
            "CHECK FAILED %s: %lld of %lld differ, first %lld\n",
            name.c_str(),
            differ,
            compared,
            first);
  }
}

void add_check(const std::string& name, const mismatch_t& m, bool required = true)
{
  add_check(name, m.compared, m.differ, m.first, required);
}

template <typename T>
long long count_differences(const std::vector<T>& a, const std::vector<T>& b, long long& first)
{
  long long differ = a.size() != b.size();
  first            = differ ? 0 : -1;
  size_t n         = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    if (memcmp(&a[i], &b[i], sizeof(T)) != 0) {
      if (first < 0) { first = i; }
      ++differ;
    }
  }
  return differ;
}

template <typename T>
void check_equal(const std::string& name, const std::vector<T>& a, const std::vector<T>& b)
{
  long long first;
  long long differ = count_differences(a, b, first);
  add_check(name, std::max(a.size(), b.size()), differ, first);
}

// ---- Device state ----

struct dfold_t {
  dvec_t<double> hi[2], lo[2], max_term[2];
  dvec_t<uint16_t> count[2];
  dvec_t<int32_t> rank[2];

  void resize(size_t n)
  {
    for (int s = 0; s < 2; ++s) {
      hi[s].resize(n);
      lo[s].resize(n);
      max_term[s].resize(n);
      count[s].resize(n);
      rank[s].resize(n);
    }
  }
  void fill(int byte)
  {
    for (int s = 0; s < 2; ++s) {
      hi[s].fill(byte);
      lo[s].fill(byte);
      max_term[s].fill(byte);
      count[s].fill(byte);
      rank[s].fill(byte);
    }
  }
  fold_out_t out()
  {
    fold_out_t o;
    for (int s = 0; s < 2; ++s) {
      o.hi[s]       = hi[s].p;
      o.lo[s]       = lo[s].p;
      o.max_term[s] = max_term[s].p;
      o.count[s]    = count[s].p;
      o.rank[s]     = rank[s].p;
    }
    return o;
  }
  void download(fold_arrays_t& a, size_t n) const
  {
    for (int s = 0; s < 2; ++s) {
      hi[s].download(a.hi[s], n);
      lo[s].download(a.lo[s], n);
      max_term[s].download(a.max_term[s], n);
      count[s].download(a.count[s], n);
      rank[s].download(a.rank[s], n);
    }
  }
};

struct dscan_t {
  dvec_t<int32_t> free_entries, scale;
  dvec_t<uint16_t> flags;
  dvec_t<int64_t> divisor;
  dvec_t<double> fixed_hi, fixed_lo, fixed_size, drift, low_value, up_value;

  void resize(size_t n)
  {
    free_entries.resize(n);
    scale.resize(n);
    flags.resize(n);
    divisor.resize(n);
    fixed_hi.resize(n);
    fixed_lo.resize(n);
    fixed_size.resize(n);
    drift.resize(n);
    low_value.resize(n);
    up_value.resize(n);
  }
  scan_out_t out()
  {
    return scan_out_t{free_entries.p,
                      flags.p,
                      scale.p,
                      divisor.p,
                      fixed_hi.p,
                      fixed_lo.p,
                      fixed_size.p,
                      drift.p,
                      low_value.p,
                      up_value.p};
  }
  void download(scan_arrays_t& a, size_t n) const
  {
    free_entries.download(a.free_entries, n);
    flags.download(a.flags, n);
    scale.download(a.scale, n);
    divisor.download(a.divisor, n);
    fixed_hi.download(a.fixed_hi, n);
    fixed_lo.download(a.fixed_lo, n);
    fixed_size.download(a.fixed_size, n);
    drift.download(a.drift, n);
    low_value.download(a.low_value, n);
    up_value.download(a.up_value, n);
  }
};

struct dkey_t {
  dvec_t<uint64_t> hash;
  dvec_t<int32_t> length;
  dvec_t<double> first_value;

  void resize(size_t n)
  {
    hash.resize(n);
    length.resize(n);
    first_value.resize(n);
  }
  key_out_t out() { return key_out_t{hash.p, length.p, first_value.p}; }
  void fill(int byte)
  {
    hash.fill(byte);
    length.fill(byte);
    first_value.fill(byte);
  }
  void download(key_arrays_t& a, size_t n) const
  {
    hash.download(a.hash, n);
    length.download(a.length, n);
    first_value.download(a.first_value, n);
  }
};

struct dstate_t {
  int32_t nrows = 0, ncols = 0;
  int64_t nnz = 0;
  dvec_t<int64_t> row_start;
  dvec_t<int32_t> row_size, index;
  dvec_t<double> value;
  dvec_t<int64_t> csr_twin;
  dvec_t<int64_t> col_start;
  dvec_t<int32_t> col_size, csc_index;
  dvec_t<double> csc_value;
  dvec_t<int64_t> csc_twin;
  dvec_t<double> row_lower, row_upper, col_lower, col_upper;
  dvec_t<uint8_t> col_type, col_status;
  dvec_t<int32_t> row_list, col_list;
  view_t view;
};

// A scheduling list on the device with its class bounds on the host.
struct sched_t {
  const int32_t* list;
  int32_t class_begin[n_classes + 1];
};

// ---- The executors of a row map ----

struct light_plan_t {
  int32_t class_begin[light_classes + 1];
  int32_t warp_begin[light_classes + 1];
};

// The classes [first, last) of the list; the others are taken as empty.
light_plan_t make_plan(const sched_t& s, int first = 0, int last = light_classes)
{
  light_plan_t plan;
  for (int c = 0; c <= light_classes; ++c) {
    int clamped         = std::min(std::max(c, first), last);
    plan.class_begin[c] = s.class_begin[clamped];
  }
  plan.warp_begin[0] = 0;
  for (int c = 0; c < light_classes; ++c) {
    int32_t rows           = plan.class_begin[c + 1] - plan.class_begin[c];
    int32_t per_warp       = 32 >> c;
    plan.warp_begin[c + 1] = plan.warp_begin[c] + (rows + per_warp - 1) / per_warp;
  }
  return plan;
}

template <typename T>
__device__ __forceinline__ T shuffle_down(const T& x, int offset)
{
  T result;
  const uint32_t* from = (const uint32_t*)&x;
  uint32_t* to         = (uint32_t*)&result;
  for (unsigned i = 0; i < sizeof(T) / 4; ++i) {
    to[i] = __shfl_down_sync(0xffffffffu, from[i], offset);
  }
  return result;
}

template <typename T>
__device__ __forceinline__ T shuffle_from(const T& x, int lane)
{
  T result;
  const uint32_t* from = (const uint32_t*)&x;
  uint32_t* to         = (uint32_t*)&result;
  for (unsigned i = 0; i < sizeof(T) / 4; ++i) {
    to[i] = __shfl_sync(0xffffffffu, from[i], lane);
  }
  return result;
}

// Lines of up to 64 entries as lane groups of a warp: a row of class c is folded by 1 << c
// neighbouring threads, each with at most two entries, and the tree runs over shuffles. One
// launch covers the six classes. A row whose mask byte is zero is skipped.
template <typename Op>
__global__ void light_groups_kernel(Op op,
                                    light_plan_t plan,
                                    const int32_t* list,
                                    const uint8_t* mask)
{
  int32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= plan.warp_begin[light_classes]) { return; }
  int32_t t = threadIdx.x & 31;
  int32_t c = 0;
  while (c < light_classes - 1 && warp >= plan.warp_begin[c + 1]) {
    ++c;
  }
  int32_t lanes = 1 << c;
  int32_t l     = t & (lanes - 1);
  int32_t p     = plan.class_begin[c] + (warp - plan.warp_begin[c]) * (32 >> c) + (t >> c);
  bool active   = p < plan.class_begin[c + 1];
  int32_t row   = active ? list[p] : 0;
  if (active && mask != nullptr && mask[row] == 0) { active = false; }
  int64_t begin = 0;
  int32_t n     = 0;
  if (active) {
    begin = op.v.row_start[row];
    n     = op.v.row_size[row];
  }
  typename Op::ctx_t ctx;
  memset(&ctx, 0, sizeof(ctx));
  for (int phase = 0; phase < Op::phases; ++phase) {
    typename Op::acc_t acc = Op::zero(phase);
    if (active && Op::runs(phase, ctx)) {
      if (l < n) { op.entry(phase, ctx, acc, row, begin + l, l); }
      if (l + lanes < n) { op.entry(phase, ctx, acc, row, begin + l + lanes, l + lanes); }
    }
    for (int32_t off = lanes >> 1; off > 0; off >>= 1) {
      typename Op::acc_t other = shuffle_down(acc, off);
      if (l < off) { Op::merge(phase, acc, other); }
    }
    if (active && l == 0) { op.finish(phase, row, begin, n, acc, ctx); }
    if (phase + 1 < Op::phases) { ctx = shuffle_from(ctx, t & ~(lanes - 1)); }
  }
}

// The same lines with one thread per row: the variant the lane groups are measured against.
template <typename Op>
__global__ void light_threads_kernel(
  Op op, int32_t first, int32_t last, const int32_t* list, const uint8_t* mask)
{
  int32_t p = first + blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= last) { return; }
  int32_t row = list[p];
  if (mask != nullptr && mask[row] == 0) { return; }
  int64_t begin = op.v.row_start[row];
  int32_t n     = op.v.row_size[row];
  int32_t count = activity_lanes(n);
  typename Op::acc_t lanes[max_light_row / 2];
  typename Op::ctx_t ctx;
  memset(&ctx, 0, sizeof(ctx));
  for (int phase = 0; phase < Op::phases; ++phase) {
    typename Op::acc_t total = Op::zero(phase);
    if (Op::runs(phase, ctx)) {
      for (int32_t l = 0; l < count; ++l) {
        lanes[l] = Op::zero(phase);
      }
      for (int32_t k = 0; k < n; ++k) {
        op.entry(phase, ctx, lanes[k & (count - 1)], row, begin + k, k);
      }
      for (int32_t off = count >> 1; off > 0; off >>= 1) {
        for (int32_t l = 0; l < off; ++l) {
          Op::merge(phase, lanes[l], lanes[l + off]);
        }
      }
      total = lanes[0];
    }
    op.finish(phase, row, begin, n, total, ctx);
  }
}

// Lines of more than 64 entries: one block of max_activity_lanes threads per row, thread l is
// lane l, and the tree is walked by the block, one level between two barriers.
template <typename Op>
__global__ void block_kernel(Op op, int32_t first, const int32_t* list, const uint8_t* mask)
{
  enum {
    acc_words = (sizeof(typename Op::acc_t) + 7) / 8,
    ctx_words = (sizeof(typename Op::ctx_t) + 7) / 8
  };
  __shared__ double lane_storage[max_activity_lanes * acc_words];
  __shared__ double ctx_storage[ctx_words];
  typename Op::acc_t* lanes = (typename Op::acc_t*)lane_storage;
  typename Op::ctx_t* ctx   = (typename Op::ctx_t*)ctx_storage;

  int32_t row = list[first + blockIdx.x];
  if (mask != nullptr && mask[row] == 0) { return; }
  int32_t l     = threadIdx.x;
  int64_t begin = op.v.row_start[row];
  int32_t n     = op.v.row_size[row];
  if (l == 0) { memset(ctx, 0, sizeof(typename Op::ctx_t)); }
  __syncthreads();
  for (int phase = 0; phase < Op::phases; ++phase) {
    if (Op::runs(phase, *ctx)) {
      typename Op::acc_t acc = Op::zero(phase);
      for (int32_t k = l; k < n; k += max_activity_lanes) {
        op.entry(phase, *ctx, acc, row, begin + k, k);
      }
      lanes[l] = acc;
      for (int32_t off = max_activity_lanes >> 1; off > 0; off >>= 1) {
        __syncthreads();
        if (l < off) { Op::merge(phase, lanes[l], lanes[l + off]); }
      }
    } else if (l == 0) {
      lanes[0] = Op::zero(phase);
    }
    if (l == 0) { op.finish(phase, row, begin, n, lanes[0], *ctx); }
    __syncthreads();
  }
}

// The fold of block_kernel with the counts of infinite terms as the review of cuOpt PR 2372
// asks: each thread counts during its scan and makes one integer atomic add on a counter of
// the block only when its count is not zero. The sums go through the tree.
__global__ void fold_block_atomic_kernel(fold_op_t op, int32_t first, const int32_t* list)
{
  __shared__ double hi[2][max_activity_lanes];
  __shared__ double lo[2][max_activity_lanes];
  __shared__ double max_term[2][max_activity_lanes];
  __shared__ int count[2];
  __shared__ unsigned rank[2];

  int32_t row   = list[first + blockIdx.x];
  int32_t l     = threadIdx.x;
  int64_t begin = op.v.row_start[row];
  int32_t n     = op.v.row_size[row];
  if (l < 2) {
    count[l] = 0;
    rank[l]  = 0;
  }
  __syncthreads();
  no_ctx_t ctx{0};
  fold_acc_t acc = fold_op_t::zero(0);
  for (int32_t k = l; k < n; k += max_activity_lanes) {
    op.entry(0, ctx, acc, row, begin + k, k);
  }
  for (int s = 0; s < 2; ++s) {
    hi[s][l]       = acc.hi[s];
    lo[s][l]       = acc.lo[s];
    max_term[s][l] = acc.max_term[s];
    if (acc.count[s] != 0) {
      atomicAdd(&count[s], acc.count[s]);
      atomicAdd(&rank[s], acc.rank[s]);
    }
  }
  for (int32_t off = max_activity_lanes >> 1; off > 0; off >>= 1) {
    __syncthreads();
    if (l < off) {
      for (int s = 0; s < 2; ++s) {
        dd_t merged = dd_add(dd_t{hi[s][l], lo[s][l]}, dd_t{hi[s][l + off], lo[s][l + off]});
        hi[s][l]    = merged.hi;
        lo[s][l]    = merged.lo;
        max_term[s][l] =
          max_term[s][l + off] > max_term[s][l] ? max_term[s][l + off] : max_term[s][l];
      }
    }
  }
  __syncthreads();
  if (l == 0) {
    fold_acc_t total;
    for (int s = 0; s < 2; ++s) {
      total.hi[s]       = hi[s][0];
      total.lo[s]       = lo[s][0];
      total.max_term[s] = max_term[s][0];
      total.count[s]    = count[s];
      total.rank[s]     = rank[s];
    }
    op.finish(0, row, begin, n, total, ctx);
  }
}

// Another order for long rows, to price it: a chunk of 8,192 entries is folded by one block
// (entry k of the chunk in lane k mod 256, the tree), then the chunks of a row are folded by
// one block (chunk j in lane j mod 256, the tree). Not the host's order.
__global__ void fold_chunk_kernel(fold_op_t op,
                                  const int32_t* chunk_row,
                                  const int32_t* chunk_number,
                                  fold_acc_t* partial)
{
  __shared__ double lane_storage[max_activity_lanes * (sizeof(fold_acc_t) / 8)];
  fold_acc_t* lanes = (fold_acc_t*)lane_storage;
  int32_t row       = chunk_row[blockIdx.x];
  int32_t first     = chunk_number[blockIdx.x] * max_block_row;
  int32_t l         = threadIdx.x;
  int64_t begin     = op.v.row_start[row];
  int32_t n         = op.v.row_size[row];
  int32_t end       = first + max_block_row < n ? first + max_block_row : n;
  no_ctx_t ctx{0};
  fold_acc_t acc = fold_op_t::zero(0);
  for (int32_t k = first + l; k < end; k += max_activity_lanes) {
    op.entry(0, ctx, acc, row, begin + k, k);
  }
  lanes[l] = acc;
  for (int32_t off = max_activity_lanes >> 1; off > 0; off >>= 1) {
    __syncthreads();
    if (l < off) { fold_op_t::merge(0, lanes[l], lanes[l + off]); }
  }
  if (l == 0) { partial[blockIdx.x] = lanes[0]; }
}

__global__ void fold_chunk_merge_kernel(fold_op_t op,
                                        const int32_t* rows,
                                        const int32_t* chunk_begin,
                                        const fold_acc_t* partial)
{
  __shared__ double lane_storage[max_activity_lanes * (sizeof(fold_acc_t) / 8)];
  fold_acc_t* lanes = (fold_acc_t*)lane_storage;
  int32_t row       = rows[blockIdx.x];
  int32_t l         = threadIdx.x;
  no_ctx_t ctx{0};
  fold_acc_t acc = fold_op_t::zero(0);
  for (int32_t j = chunk_begin[blockIdx.x] + l; j < chunk_begin[blockIdx.x + 1];
       j += max_activity_lanes) {
    fold_op_t::merge(0, acc, partial[j]);
  }
  lanes[l] = acc;
  for (int32_t off = max_activity_lanes >> 1; off > 0; off >>= 1) {
    __syncthreads();
    if (l < off) { fold_op_t::merge(0, lanes[l], lanes[l + off]); }
  }
  if (l == 0) { op.finish(0, row, op.v.row_start[row], op.v.row_size[row], lanes[0], ctx); }
}

// One phase of the key of the parallel rows over the chunks of the long rows, and over the
// partial results of a row. Phase 1 reads what phase 0 stored.
__global__ void key_chunk_kernel(
  key_op_t op, int phase, const int32_t* chunk_row, const int32_t* chunk_number, key_acc_t* partial)
{
  __shared__ double lane_storage[max_activity_lanes * (sizeof(key_acc_t) / 8)];
  key_acc_t* lanes = (key_acc_t*)lane_storage;
  int32_t row      = chunk_row[blockIdx.x];
  int32_t first    = chunk_number[blockIdx.x] * max_block_row;
  int32_t l        = threadIdx.x;
  int64_t begin    = op.v.row_start[row];
  int32_t n        = op.v.row_size[row];
  int32_t end      = first + max_block_row < n ? first + max_block_row : n;
  key_ctx_t ctx;
  memset(&ctx, 0, sizeof(ctx));
  if (phase == 1) { ctx = op.stored_ctx(row); }
  key_acc_t acc = key_op_t::zero(phase);
  if (key_op_t::runs(phase, ctx)) {
    for (int32_t k = first + l; k < end; k += max_activity_lanes) {
      op.entry(phase, ctx, acc, row, begin + k, k);
    }
  }
  lanes[l] = acc;
  for (int32_t off = max_activity_lanes >> 1; off > 0; off >>= 1) {
    __syncthreads();
    if (l < off) { key_op_t::merge(phase, lanes[l], lanes[l + off]); }
  }
  if (l == 0) { partial[blockIdx.x] = lanes[0]; }
}

__global__ void key_chunk_merge_kernel(
  key_op_t op, int phase, const int32_t* rows, const int32_t* chunk_begin, const key_acc_t* partial)
{
  __shared__ double lane_storage[max_activity_lanes * (sizeof(key_acc_t) / 8)];
  key_acc_t* lanes = (key_acc_t*)lane_storage;
  int32_t row      = rows[blockIdx.x];
  int32_t l        = threadIdx.x;
  key_acc_t acc    = key_op_t::zero(phase);
  for (int32_t j = chunk_begin[blockIdx.x] + l; j < chunk_begin[blockIdx.x + 1];
       j += max_activity_lanes) {
    key_op_t::merge(phase, acc, partial[j]);
  }
  lanes[l] = acc;
  for (int32_t off = max_activity_lanes >> 1; off > 0; off >>= 1) {
    __syncthreads();
    if (l < off) { key_op_t::merge(phase, lanes[l], lanes[l + off]); }
  }
  if (l == 0) {
    key_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    if (phase == 1) { ctx = op.stored_ctx(row); }
    op.finish(phase, row, op.v.row_start[row], op.v.row_size[row], lanes[0], ctx);
  }
}

template <typename Op>
void launch_light_groups(
  const Op& op, const sched_t& s, const uint8_t* mask, int first = 0, int last = light_classes)
{
  light_plan_t plan = make_plan(s, first, last);
  int32_t warps     = plan.warp_begin[light_classes];
  if (warps == 0) { return; }
  light_groups_kernel<Op><<<blocks_for(warps, block_dim / 32), block_dim>>>(op, plan, s.list, mask);
}

template <typename Op>
void launch_light_threads(
  const Op& op, const sched_t& s, const uint8_t* mask, int first = 0, int last = light_classes)
{
  int32_t begin = s.class_begin[first], end = s.class_begin[last];
  if (end == begin) { return; }
  light_threads_kernel<Op><<<blocks_for(end - begin), block_dim>>>(op, begin, end, s.list, mask);
}

template <typename Op>
void launch_block(const Op& op,
                  const sched_t& s,
                  const uint8_t* mask,
                  int first = block_class,
                  int last  = n_classes)
{
  int32_t begin = s.class_begin[first], end = s.class_begin[last];
  if (end == begin) { return; }
  block_kernel<Op><<<end - begin, max_activity_lanes>>>(op, begin, s.list, mask);
}

void launch_fold_block_atomic(const fold_op_t& op,
                              const sched_t& s,
                              int first = block_class,
                              int last  = n_classes)
{
  int32_t begin = s.class_begin[first], end = s.class_begin[last];
  if (end == begin) { return; }
  fold_block_atomic_kernel<<<end - begin, max_activity_lanes>>>(op, begin, s.list);
}

// ---- Small kernels ----

__device__ __forceinline__ int line_of(const int64_t* start, int lo, int hi, int64_t slot)
{
  while (hi - lo > 1) {
    int mid = lo + (hi - lo) / 2;
    if (start[mid] <= slot) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// Thread t owns the slots [t * walk_chunk, (t + 1) * walk_chunk) and walks the offsets.
__global__ void entry_rows_kernel(const int64_t* row_start,
                                  int nrows,
                                  int64_t nnz,
                                  int32_t* entry_row)
{
  int64_t e = ((int64_t)blockIdx.x * block_dim + threadIdx.x) * walk_chunk;
  if (e >= nnz) { return; }
  int64_t end = e + walk_chunk < nnz ? e + walk_chunk : nnz;
  int row     = line_of(row_start, 0, nrows, e);
  for (; e < end; ++e) {
    while (row_start[row + 1] <= e) {
      ++row;
    }
    entry_row[e] = row;
  }
}

__global__ void iota_kernel(int64_t n, uint32_t* position)
{
  int64_t i = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (i < n) { position[i] = (uint32_t)i; }
}

// flag[i] says whether line list[i] is marked; n threads.
__global__ void list_flags_kernel(int32_t n,
                                  const int32_t* list,
                                  const uint8_t* mask,
                                  int32_t* flag)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) { flag[i] = mask[list[i]] != 0; }
}

struct class_bounds_t {
  int32_t begin[n_classes + 1];
};

// The marked lines of the list in the order of the list, and the class bounds of that list.
__global__ void list_scatter_kernel(int32_t n,
                                    const int32_t* list,
                                    const int32_t* flag,
                                    const int32_t* offset,
                                    int32_t* out,
                                    class_bounds_t bounds,
                                    int32_t* out_bounds)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i <= n_classes) { out_bounds[i] = offset[bounds.begin[i]]; }
  if (i < n && flag[i] != 0) { out[offset[i]] = list[i]; }
}

// The class of every line, its position, and the number of lines per class.
__global__ void class_kernel(
  int32_t n, const int32_t* size, uint8_t* line_class, int32_t* position, int32_t* histogram)
{
  __shared__ int local[n_classes];
  if (threadIdx.x < n_classes) { local[threadIdx.x] = 0; }
  __syncthreads();
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) {
    int32_t c     = length_class(size[i]);
    line_class[i] = (uint8_t)c;
    position[i]   = i;
    atomicAdd(&local[c], 1);
  }
  __syncthreads();
  if (threadIdx.x < n_classes && local[threadIdx.x] != 0) {
    atomicAdd(&histogram[threadIdx.x], local[threadIdx.x]);
  }
}

constexpr int status_words = 34;
constexpr int status_chunk = 16;

__global__ void status_init_kernel(unsigned long long* record, unsigned long long n)
{
  int i = threadIdx.x;
  if (i < status_words) { record[i] = i == status_words - 1 ? n : 0; }
}

// The reductions behind one status record over all lines: per list the number of listed lines
// and their work, the findings, the smallest index with an outcome. A thread takes
// status_chunk lines, a block adds its sums to the record once.
__global__ void status_kernel(int32_t n,
                              int32_t lists,
                              const uint32_t* mask,
                              const int32_t* size,
                              const int32_t* findings,
                              const uint8_t* outcome,
                              unsigned long long* record)
{
  __shared__ unsigned int block_count[16];
  __shared__ unsigned long long block_work[16];
  __shared__ unsigned long long block_findings;
  __shared__ unsigned int block_first;
  if (threadIdx.x < 16) {
    block_count[threadIdx.x] = 0;
    block_work[threadIdx.x]  = 0;
  }
  if (threadIdx.x == 0) {
    block_findings = 0;
    block_first    = 0xffffffffu;
  }
  __syncthreads();
  int64_t begin = ((int64_t)blockIdx.x * block_dim + threadIdx.x) * status_chunk;
  if (begin < n) {
    int64_t end = begin + status_chunk < n ? begin + status_chunk : n;
    unsigned int count[16];
    unsigned long long work[16];
    for (int l = 0; l < lists; ++l) {
      count[l] = 0;
      work[l]  = 0;
    }
    unsigned long long found = 0;
    unsigned int first       = 0xffffffffu;
    for (int64_t i = begin; i < end; ++i) {
      uint32_t bits = mask[i];
      while (bits != 0) {
        int l = __ffs(bits) - 1;
        bits &= bits - 1;
        ++count[l];
        work[l] += 8 + size[i];
      }
      found += findings[i];
      if (outcome[i] != 0 && (unsigned int)i < first) { first = (unsigned int)i; }
    }
    for (int l = 0; l < lists; ++l) {
      if (count[l] != 0) {
        atomicAdd(&block_count[l], count[l]);
        atomicAdd(&block_work[l], work[l]);
      }
    }
    if (found != 0) { atomicAdd(&block_findings, found); }
    if (first != 0xffffffffu) { atomicMin(&block_first, first); }
  }
  __syncthreads();
  int l = threadIdx.x;
  if (l < lists && block_count[l] != 0) {
    atomicAdd(&record[l], (unsigned long long)block_count[l]);
    atomicAdd(&record[16 + l], block_work[l]);
  }
  if (l == 0) {
    if (block_findings != 0) { atomicAdd(&record[32], block_findings); }
    if (block_first != 0xffffffffu) { atomicMin(&record[33], (unsigned long long)block_first); }
  }
}

// The same reductions without atomics inside a block: a warp reduces its sums by shuffles and
// its first thread adds them to the record.
__global__ void status_warp_kernel(int32_t n,
                                   int32_t lists,
                                   const uint32_t* mask,
                                   const int32_t* size,
                                   const int32_t* findings,
                                   const uint8_t* outcome,
                                   unsigned long long* record)
{
  int64_t begin = ((int64_t)blockIdx.x * block_dim + threadIdx.x) * status_chunk;
  unsigned int count[16];
  unsigned long long work[16];
  for (int l = 0; l < lists; ++l) {
    count[l] = 0;
    work[l]  = 0;
  }
  unsigned long long found = 0;
  unsigned int first       = 0xffffffffu;
  if (begin < n) {
    int64_t end = begin + status_chunk < n ? begin + status_chunk : n;
    for (int64_t i = begin; i < end; ++i) {
      uint32_t bits = mask[i];
      while (bits != 0) {
        int l = __ffs(bits) - 1;
        bits &= bits - 1;
        ++count[l];
        work[l] += 8 + size[i];
      }
      found += findings[i];
      if (outcome[i] != 0 && (unsigned int)i < first) { first = (unsigned int)i; }
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    for (int l = 0; l < lists; ++l) {
      count[l] += __shfl_down_sync(0xffffffffu, count[l], off);
      work[l] += __shfl_down_sync(0xffffffffu, work[l], off);
    }
    found += __shfl_down_sync(0xffffffffu, found, off);
    unsigned int other = __shfl_down_sync(0xffffffffu, first, off);
    first              = other < first ? other : first;
  }
  if ((threadIdx.x & 31) != 0) { return; }
  for (int l = 0; l < lists; ++l) {
    if (count[l] != 0) {
      atomicAdd(&record[l], (unsigned long long)count[l]);
      atomicAdd(&record[16 + l], work[l]);
    }
  }
  if (found != 0) { atomicAdd(&record[32], found); }
  if (first != 0xffffffffu) { atomicMin(&record[33], (unsigned long long)first); }
}

// ---- Parallel rows ----

__global__ void gather_length_kernel(int32_t n,
                                     const int32_t* rows,
                                     const int32_t* length,
                                     int32_t* out)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) { out[i] = length[rows[i]]; }
}

// After the sort by length: the hash of each row as the next sort key, and (length, row) as
// its value.
__global__ void pack_kernel(int32_t n,
                            const int32_t* rows,
                            const int32_t* length,
                            const uint64_t* hash,
                            uint64_t* key,
                            uint64_t* value)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) {
    key[i]   = hash[rows[i]];
    value[i] = ((uint64_t)(uint32_t)length[i] << 32) | (uint32_t)rows[i];
  }
}

// head[i] is i where position i opens a bucket (another hash or another length than the
// position before), else 0: its running maximum is the leader of every position.
__global__ void heads_kernel(int32_t n, const uint64_t* hash, const uint64_t* value, int32_t* head)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) {
    bool opens = i == 0 || hash[i] != hash[i - 1] || (value[i] >> 32) != (value[i - 1] >> 32);
    head[i]    = opens ? i : 0;
  }
}

struct max_i32_t {
  __host__ __device__ int32_t operator()(int32_t a, int32_t b) const { return a > b ? a : b; }
};

struct plus_i64_t {
  __host__ __device__ int64_t operator()(int64_t a, int64_t b) const { return a + b; }
};

// A pair is a keyed row that is not the leader of its bucket; light when the row has up to 64
// entries.
__global__ void pair_flags_kernel(int32_t n,
                                  const int32_t* leader,
                                  const uint64_t* value,
                                  const int32_t* row_size,
                                  uint8_t* light,
                                  uint8_t* heavy)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) {
    bool pair  = leader[i] != i;
    bool small = row_size[(uint32_t)value[i]] <= max_light_row;
    light[i]   = pair && small;
    heavy[i]   = pair && !small;
  }
}

// The exact comparison of a row with its leader, one thread per pair.
__global__ void pair_threads_kernel(view_t v,
                                    int32_t pairs,
                                    const int32_t* pair_pos,
                                    const int32_t* leader,
                                    const uint64_t* value,
                                    const double* first_value,
                                    uint8_t* parallel,
                                    int32_t* counter)
{
  int32_t p = blockIdx.x * block_dim + threadIdx.x;
  if (p >= pairs) { return; }
  int32_t pos       = pair_pos[p];
  int32_t row       = (int32_t)(uint32_t)value[pos];
  int32_t lead      = (int32_t)(uint32_t)value[leader[pos]];
  double ratio      = first_value[row] / first_value[lead];
  int64_t begin     = v.row_start[row];
  int32_t n         = v.row_size[row];
  int64_t lead_from = v.row_start[lead];
  int32_t lead_n    = v.row_size[lead];
  bool same         = pair_ratio_usable(ratio);
  for (int32_t k = 0; k < n && same; ++k) {
    int32_t col = v.index[begin + k];
    if (!core_column(v, col)) { continue; }
    same = pair_entry(v, lead_from, lead_n, ratio, col, v.value[begin + k]);
  }
  parallel[p] = same;
  if (same) { atomicAdd(counter, 1); }
}

// The same with one block per pair, for rows of more than 64 entries.
__global__ void pair_block_kernel(view_t v,
                                  const int32_t* pair_pos,
                                  const int32_t* leader,
                                  const uint64_t* value,
                                  const double* first_value,
                                  uint8_t* parallel,
                                  int32_t* counter)
{
  __shared__ int unlike;
  int32_t p         = blockIdx.x;
  int32_t pos       = pair_pos[p];
  int32_t row       = (int32_t)(uint32_t)value[pos];
  int32_t lead      = (int32_t)(uint32_t)value[leader[pos]];
  double ratio      = first_value[row] / first_value[lead];
  int64_t begin     = v.row_start[row];
  int32_t n         = v.row_size[row];
  int64_t lead_from = v.row_start[lead];
  int32_t lead_n    = v.row_size[lead];
  if (threadIdx.x == 0) { unlike = !pair_ratio_usable(ratio); }
  __syncthreads();
  bool same = true;
  for (int32_t k = threadIdx.x; k < n && same; k += block_dim) {
    int32_t col = v.index[begin + k];
    if (!core_column(v, col)) { continue; }
    same = pair_entry(v, lead_from, lead_n, ratio, col, v.value[begin + k]);
  }
  if (!same) { atomicOr(&unlike, 1); }
  __syncthreads();
  if (threadIdx.x == 0) {
    parallel[p] = unlike == 0;
    if (unlike == 0) { atomicAdd(counter, 1); }
  }
}

// ---- Transposition of a row store (the way of the state build: stable radix sort of the
// entry positions by column) ----

__global__ void column_counts_kernel(int64_t nnz, const int32_t* col, int32_t* count)
{
  int64_t e = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (e < nnz) { atomicAdd(&count[col[e]], 1); }
}

__global__ void gather_kernel(int64_t nnz,
                              const uint32_t* __restrict__ perm,
                              const int32_t* __restrict__ entry_row,
                              const double* __restrict__ value,
                              int32_t* __restrict__ csc_index,
                              double* __restrict__ csc_value,
                              int64_t* __restrict__ csc_twin,
                              int64_t* __restrict__ csr_twin)
{
  int64_t p = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (p < nnz) {
    int64_t e    = perm[p];
    csc_index[p] = entry_row[e];
    csc_value[p] = value[e];
    csc_twin[p]  = e;
    csr_twin[e]  = p;
  }
}

struct transpose_buffers_t {
  dvec_t<int32_t> sorted_col, entry_row;
  dvec_t<uint32_t> position, perm;
  void resize(size_t nnz)
  {
    sorted_col.resize(nnz);
    entry_row.resize(nnz);
    position.resize(nnz);
    perm.resize(nnz);
  }
  void release()
  {
    sorted_col.release();
    entry_row.release();
    position.release();
    perm.release();
  }
};

// col_count has ncols + 1 elements, col_start as well.
void device_transpose(int32_t nrows,
                      int32_t ncols,
                      int64_t nnz,
                      const int64_t* row_start,
                      const int32_t* col,
                      const double* value,
                      int32_t* col_count,
                      int64_t* col_start,
                      int32_t* csc_index,
                      double* csc_value,
                      int64_t* csc_twin,
                      int64_t* csr_twin,
                      transpose_buffers_t& b)
{
  CUDA_CHECK(cudaMemsetAsync(col_count, 0, ((size_t)ncols + 1) * sizeof(int32_t), 0));
  if (nnz > 0) { column_counts_kernel<<<blocks_for(nnz), block_dim>>>(nnz, col, col_count); }
  cub_call([&](void* temp, size_t& bytes) {
    return cub::DeviceScan::ExclusiveScan(
      temp, bytes, col_count, col_start, plus_i64_t{}, (int64_t)0, ncols + 1);
  });
  if (nnz == 0) { return; }
  iota_kernel<<<blocks_for(nnz), block_dim>>>(nnz, b.position.p);
  int end_bit = ncols > 1 ? 32 - __builtin_clz(ncols - 1) : 1;
  cub_call([&](void* temp, size_t& bytes) {
    return cub::DeviceRadixSort::SortPairs(
      temp, bytes, col, b.sorted_col.p, b.position.p, b.perm.p, nnz, 0, end_bit);
  });
  entry_rows_kernel<<<blocks_for((nnz + walk_chunk - 1) / walk_chunk), block_dim>>>(
    row_start, nrows, nnz, b.entry_row.p);
  gather_kernel<<<blocks_for(nnz), block_dim>>>(
    nnz, b.perm.p, b.entry_row.p, value, csc_index, csc_value, csc_twin, csr_twin);
}

// ---- Partition of the lines by length class ----

struct partition_buffers_t {
  dvec_t<uint8_t> line_class, sorted_class;
  dvec_t<int32_t> position, histogram;
  void resize(size_t n)
  {
    line_class.resize(n);
    sorted_class.resize(n);
    position.resize(n);
    histogram.resize(n_classes);
  }
};

void device_partition(
  int32_t n, const int32_t* size, int32_t* list, int32_t* class_begin, partition_buffers_t& b)
{
  CUDA_CHECK(cudaMemsetAsync(b.histogram.p, 0, n_classes * sizeof(int32_t), 0));
  if (n > 0) {
    class_kernel<<<blocks_for(n), block_dim>>>(
      n, size, b.line_class.p, b.position.p, b.histogram.p);
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceRadixSort::SortPairs(
        temp, bytes, b.line_class.p, b.sorted_class.p, b.position.p, list, n, 0, 3);
    });
  }
  int32_t histogram[n_classes];
  CUDA_CHECK(cudaMemcpy(histogram, b.histogram.p, sizeof(histogram), cudaMemcpyDeviceToHost));
  class_begin[0] = 0;
  for (int c = 0; c < n_classes; ++c) {
    class_begin[c + 1] = class_begin[c] + histogram[c];
  }
}

// ---- Merge of new entries into the column store ----

// The entry in row-store slot slot[i] moves to column new_col[i]: its old entry in the column
// store dies and the row store gets the new column.
__global__ void rename_kernel(int32_t k,
                              const int64_t* slot,
                              const int32_t* new_col,
                              int32_t* index,
                              const int64_t* csr_twin,
                              int32_t* csc_index,
                              int32_t* col_size)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i >= k) { return; }
  int64_t e = slot[i];
  if (csc_index != nullptr) {
    csc_index[csr_twin[e]] = -1;
    atomicAdd(&col_size[index[e]], -1);
  }
  index[e] = new_col[i];
}

__global__ void merge_keys_kernel(
  int32_t k, const int32_t* new_col, const int32_t* new_row, uint64_t* key, uint32_t* position)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < k) {
    key[i]      = ((uint64_t)(uint32_t)new_col[i] << 32) | (uint32_t)new_row[i];
    position[i] = i;
  }
}

// The new entries in (column, row) order, and head[i] = 1 where a column begins.
__global__ void merge_heads_kernel(int32_t k,
                                   const uint64_t* key,
                                   const uint32_t* position,
                                   const int64_t* slot,
                                   int32_t* sorted_row,
                                   int64_t* sorted_slot,
                                   int32_t* head)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < k) {
    sorted_row[i]  = (int32_t)(uint32_t)key[i];
    sorted_slot[i] = slot[position[i]];
    head[i]        = i == 0 || (key[i] >> 32) != (key[i - 1] >> 32);
  }
}

// Per touched column t (segment_first[t] is its first new entry): the column and the slots it
// uses now. Thread t == touched writes the closing zero of the scan.
__global__ void merge_touched_kernel(int32_t touched,
                                     const int32_t* segment_first,
                                     const uint64_t* key,
                                     const int32_t* col_used,
                                     int32_t* touched_col,
                                     int32_t* used)
{
  int32_t t = blockIdx.x * block_dim + threadIdx.x;
  if (t < touched) {
    int32_t col    = (int32_t)(key[segment_first[t]] >> 32);
    touched_col[t] = col;
    used[t]        = col_used[col];
  } else if (t == touched) {
    used[t] = 0;
  }
}

__device__ __forceinline__ int32_t owner_of(const int32_t* offset, int32_t count, int32_t m)
{
  int32_t lo = 0, hi = count;
  while (hi - lo > 1) {
    int32_t mid = lo + (hi - lo) / 2;
    if (offset[mid] <= m) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// m runs over the used slots of the touched columns; live[m] says whether slot m holds an
// entry. Thread m == total writes the closing zero.
__global__ void merge_live_kernel(int32_t total,
                                  int32_t touched,
                                  const int32_t* move_offset,
                                  const int32_t* touched_col,
                                  const int64_t* col_start,
                                  const int32_t* csc_index,
                                  int32_t* live)
{
  int32_t m = blockIdx.x * block_dim + threadIdx.x;
  if (m < total) {
    int32_t t = owner_of(move_offset, touched, m);
    live[m]   = csc_index[col_start[touched_col[t]] + (m - move_offset[t])] != -1;
  } else if (m == total) {
    live[m] = 0;
  }
}

// The live entries of the touched columns, compacted: row and old slot.
__global__ void merge_collect_kernel(int32_t total,
                                     int32_t touched,
                                     const int32_t* move_offset,
                                     const int32_t* touched_col,
                                     const int64_t* col_start,
                                     const int32_t* csc_index,
                                     const int32_t* live,
                                     const int32_t* live_rank,
                                     int32_t* old_row,
                                     int64_t* old_slot)
{
  int32_t m = blockIdx.x * block_dim + threadIdx.x;
  if (m < total && live[m] != 0) {
    int32_t t              = owner_of(move_offset, touched, m);
    int64_t p              = col_start[touched_col[t]] + (m - move_offset[t]);
    old_row[live_rank[m]]  = csc_index[p];
    old_slot[live_rank[m]] = p;
  }
}

__device__ __forceinline__ int32_t rows_below(const int32_t* rows, int32_t count, int32_t row)
{
  int32_t lo = 0, hi = count;
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (rows[mid] < row) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

struct merge_arrays_t {
  int32_t k;
  int32_t touched;
  int64_t tail;  // first free slot of the column store
  const int32_t* segment_first;
  const int32_t* segment_id;  // number of column heads before entry i, its own included, less 1
  const int32_t* head;
  const int32_t* move_offset;
  const int32_t* live_rank;
  const int32_t* touched_col;
  const int32_t* sorted_row;
  const int64_t* sorted_slot;
  const int32_t* old_row;
  const int64_t* old_slot;
};

__device__ __forceinline__ int32_t segment_end(const merge_arrays_t& a, int32_t t)
{
  return t + 1 < a.touched ? a.segment_first[t + 1] : a.k;
}

// An old entry j of a touched column goes to the tail: its rank among the old entries plus the
// new entries of its column with a smaller row.
__global__ void merge_old_kernel(merge_arrays_t a,
                                 int32_t total_live,
                                 int32_t* csc_index,
                                 double* csc_value,
                                 int64_t* csc_twin,
                                 int64_t* csr_twin)
{
  int32_t j = blockIdx.x * block_dim + threadIdx.x;
  if (j >= total_live) { return; }
  // The last touched column whose first live entry is at or before j.
  int32_t lo = 0, hi = a.touched;
  while (hi - lo > 1) {
    int32_t mid = lo + (hi - lo) / 2;
    if (a.live_rank[a.move_offset[mid]] <= j) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  int32_t t      = lo;
  int32_t first  = a.segment_first[t];
  int32_t below  = rows_below(a.sorted_row + first, segment_end(a, t) - first, a.old_row[j]);
  int64_t to     = a.tail + j + first + below;
  int64_t from   = a.old_slot[j];
  int64_t twin   = csc_twin[from];
  csc_index[to]  = a.old_row[j];
  csc_value[to]  = csc_value[from];
  csc_twin[to]   = twin;
  csr_twin[twin] = to;
}

// A new entry i goes behind the old entries of its column with a smaller row.
__global__ void merge_new_kernel(merge_arrays_t a,
                                 const double* value,
                                 int32_t* csc_index,
                                 double* csc_value,
                                 int64_t* csc_twin,
                                 int64_t* csr_twin)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i >= a.k) { return; }
  int32_t t     = a.segment_id[i] + a.head[i] - 1;
  int32_t base  = a.live_rank[a.move_offset[t]];
  int32_t live  = a.live_rank[a.move_offset[t + 1]] - base;
  int32_t below = rows_below(a.old_row + base, live, a.sorted_row[i]);
  int64_t to    = a.tail + base + i + below;
  int64_t e     = a.sorted_slot[i];
  csc_index[to] = a.sorted_row[i];
  csc_value[to] = value[e];
  csc_twin[to]  = e;
  csr_twin[e]   = to;
}

__global__ void merge_lines_kernel(merge_arrays_t a,
                                   int64_t* col_start,
                                   int32_t* col_used,
                                   int32_t* col_size)
{
  int32_t t = blockIdx.x * block_dim + threadIdx.x;
  if (t >= a.touched) { return; }
  int32_t col    = a.touched_col[t];
  int32_t base   = a.live_rank[a.move_offset[t]];
  int32_t live   = a.live_rank[a.move_offset[t + 1]] - base;
  int32_t first  = a.segment_first[t];
  col_start[col] = a.tail + base + first;
  col_used[col]  = live + (segment_end(a, t) - first);
  col_size[col]  = col_used[col];
}

// ---- Rebuild ----

__global__ void alive_kernel(int32_t n, const uint8_t* dead, int32_t* alive)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) {
    alive[i] = dead[i] == 0;
  } else if (i == n) {
    alive[i] = 0;
  }
}

__global__ void keep_kernel(int64_t nnz,
                            const int32_t* entry_row,
                            const int32_t* col,
                            const int32_t* row_alive,
                            const int32_t* col_alive,
                            int32_t* keep)
{
  int64_t e = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (e < nnz) {
    keep[e] = row_alive[entry_row[e]] & col_alive[col[e]];
  } else if (e == nnz) {
    keep[e] = 0;
  }
}

__global__ void compact_entries_kernel(int64_t nnz,
                                       const int32_t* keep,
                                       const int32_t* to,
                                       const int32_t* col,
                                       const double* value,
                                       const int32_t* new_col,
                                       int32_t* out_col,
                                       double* out_value)
{
  int64_t e = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (e < nnz && keep[e] != 0) {
    out_col[to[e]]   = new_col[col[e]];
    out_value[to[e]] = value[e];
  }
}

// The starts of the live rows in the compacted store; thread nrows writes the closing one and
// the three new sizes.
__global__ void compact_rows_kernel(int32_t nrows,
                                    int32_t ncols,
                                    const int32_t* row_alive,
                                    const int32_t* new_row,
                                    const int32_t* new_col,
                                    const int64_t* row_start,
                                    const int32_t* to,
                                    int64_t* out_start,
                                    int64_t* sizes)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < nrows) {
    if (row_alive[i] != 0) { out_start[new_row[i]] = to[row_start[i]]; }
  } else if (i == nrows) {
    out_start[new_row[i]] = to[row_start[i]];
    sizes[0]              = new_row[i];
    sizes[1]              = new_col[ncols];
    sizes[2]              = to[row_start[i]];
  }
}

__global__ void line_sizes_kernel(int32_t n, const int64_t* start, int32_t* size)
{
  int32_t i = blockIdx.x * block_dim + threadIdx.x;
  if (i < n) { size[i] = (int32_t)(start[i + 1] - start[i]); }
}

// ---- Sort check ----

__global__ void unique_keys_kernel(int64_t nnz,
                                   const int32_t* entry_row,
                                   const int32_t* col,
                                   uint64_t* key)
{
  int64_t e = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (e < nnz) { key[e] = ((uint64_t)(uint32_t)col[e] << 32) | (uint32_t)entry_row[e]; }
}

// Positions where two outputs of a sort differ, or where the output is not the entry position
// that the column store names.
__global__ void sort_compare_kernel(int64_t nnz,
                                    const uint32_t* a,
                                    const uint32_t* b,
                                    const int64_t* twin,
                                    unsigned long long* differ)
{
  int64_t p = (int64_t)blockIdx.x * block_dim + threadIdx.x;
  if (p >= nnz) { return; }
  if (b != nullptr && a[p] != b[p]) { atomicAdd(&differ[0], 1ull); }
  if (twin != nullptr && (int64_t)a[p] != twin[p]) { atomicAdd(&differ[1], 1ull); }
}

// ---- The run ----

struct run_t {
  const model_t& model;
  host_model_t& h;
  dstate_t& d;
  sched_t rows;
  sched_t cols;
  bool heavy_checks;
  bool special;
};

std::vector<int32_t> random_rows(int32_t nrows,
                                 int64_t k,
                                 uint64_t seed,
                                 std::vector<uint8_t>& mask)
{
  rng_t rng{seed};
  mask.assign(nrows, 0);
  std::vector<int32_t> rows;
  while ((int64_t)rows.size() < k) {
    int32_t row = (int32_t)rng.below(nrows);
    if (mask[row]) { continue; }
    mask[row] = 1;
    rows.push_back(row);
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

std::string json_number(const char* key, double value)
{
  char text[96];
  snprintf(text, sizeof(text), "\"%s\": %.17g", key, value);
  return text;
}

void part_fold(run_t& r)
{
  const char* part = "1_fold";
  dstate_t& d      = r.d;
  int32_t nrows    = d.nrows;
  double nnz       = (double)d.nnz;
  dfold_t out;
  out.resize(nrows);
  fold_op_t op{d.view, out.out()};
  fold_arrays_t result;

  auto verify = [&](const std::string& name) {
    out.download(result, nrows);
    add_check("fold " + name + " against the engine (bits)",
              compare_fold_with_engine(r.h, result, nullptr));
  };
  auto poison = [&] { out.fill(0xa5); };

  // All rows, the variants.
  poison();
  measure(part, "all_rows", "groups+block", "nnz", nnz, [&] {
    launch_light_groups(op, r.rows, nullptr);
    launch_block(op, r.rows, nullptr);
  });
  verify("groups+block");
  poison();
  measure(part, "all_rows", "threads+block", "nnz", nnz, [&] {
    launch_light_threads(op, r.rows, nullptr);
    launch_block(op, r.rows, nullptr);
  });
  verify("threads+block");
  poison();
  measure(part, "all_rows", "groups+block_atomic", "nnz", nnz, [&] {
    launch_light_groups(op, r.rows, nullptr);
    launch_fold_block_atomic(op, r.rows);
  });
  verify("groups+block_atomic");

  // Per length class.
  for (int c = 0; c < n_classes; ++c) {
    int32_t rows = r.rows.class_begin[c + 1] - r.rows.class_begin[c];
    if (rows == 0) { continue; }
    double units      = (double)r.h.row_class_nnz[c];
    std::string name  = "class_" + std::to_string(c);
    std::string extra = json_number("rows", rows);
    if (c < light_classes) {
      measure(part, name, "groups", "nnz", units, [&] {
        launch_light_groups(op, r.rows, nullptr, c, c + 1);
      }).extra = extra;
      measure(part, name, "threads", "nnz", units, [&] {
        launch_light_threads(op, r.rows, nullptr, c, c + 1);
      }).extra = extra;
    } else {
      measure(part, name, "block", "nnz", units, [&] {
        launch_block(op, r.rows, nullptr, c, c + 1);
      }).extra = extra;
      measure(part, name, "block_atomic", "nnz", units, [&] {
        launch_fold_block_atomic(op, r.rows, c, c + 1);
      }).extra = extra;
    }
  }

  // Fixed cost: one row per launch.
  {
    dvec_t<int32_t> one(1);
    auto single = [&](int32_t row, const std::string& name) {
      one.upload(&row, 1);
      int32_t n = r.h.row_size[row];
      int c     = length_class(n);
      sched_t s;
      s.list = one.p;
      for (int k = 0; k <= n_classes; ++k) {
        s.class_begin[k] = k > c ? 1 : 0;
      }
      std::string extra = json_number("entries", n);
      if (c < light_classes) {
        measure(part, name, "groups", "row", 1, [&] {
          launch_light_groups(op, s, nullptr);
        }).extra = extra;
        measure(part, name, "threads", "row", 1, [&] {
          launch_light_threads(op, s, nullptr);
        }).extra = extra;
      } else {
        measure(part, name, "block", "nnz", n, [&] { launch_block(op, s, nullptr); }).extra = extra;
        measure(part, name, "block_atomic", "nnz", n, [&] {
          launch_fold_block_atomic(op, s);
        }).extra                                                                            = extra;
      }
    };
    if (r.rows.class_begin[light_classes] > 0) {
      std::vector<int32_t> first;
      d.row_list.download(first, 1);
      single(first[0], "one_light_row");
    }
    if (r.h.longest_row >= 0 && r.h.row_size[r.h.longest_row] > max_light_row) {
      single(r.h.longest_row, "longest_row");
    }
    if (r.special) {
      for (int32_t target : {100000, 1000000}) {
        for (int32_t row = 0; row < nrows; ++row) {
          if (r.h.row_size[row] == target) {
            single(row, "row_of_" + std::to_string(target));
            break;
          }
        }
      }
    }
  }

  // Long rows in the order by chunks.
  int32_t long_rows = r.rows.class_begin[n_classes] - r.rows.class_begin[long_class];
  if (long_rows > 0) {
    std::vector<int32_t> list(r.h.row_list.begin() + r.rows.class_begin[long_class],
                              r.h.row_list.end());
    std::vector<int32_t> chunk_row, chunk_number, chunk_begin(1, 0);
    for (int32_t row : list) {
      int32_t chunks = (r.h.row_size[row] + max_block_row - 1) / max_block_row;
      for (int32_t j = 0; j < chunks; ++j) {
        chunk_row.push_back(row);
        chunk_number.push_back(j);
      }
      chunk_begin.push_back(chunk_row.size());
    }
    dvec_t<int32_t> d_list, d_chunk_row, d_chunk_number, d_chunk_begin;
    d_list.upload(list);
    d_chunk_row.upload(chunk_row);
    d_chunk_number.upload(chunk_number);
    d_chunk_begin.upload(chunk_begin);
    dvec_t<fold_acc_t> partial(chunk_row.size());
    poison();
    measure(part, "class_7", "chunks_of_8192", "nnz", (double)r.h.row_class_nnz[long_class], [&] {
      fold_chunk_kernel<<<(unsigned)chunk_row.size(), max_activity_lanes>>>(
        op, d_chunk_row.p, d_chunk_number.p, partial.p);
      fold_chunk_merge_kernel<<<(unsigned)list.size(), max_activity_lanes>>>(
        op, d_list.p, d_chunk_begin.p, partial.p);
    }).extra = json_number("rows", long_rows) + ", " + json_number("chunks", chunk_row.size());
    out.download(result, nrows);
    double largest  = 0.;
    mismatch_t diff = compare_fold_values(r.h, result, list, largest);
    add_check("fold of long rows by chunks: hi + lo against the engine (another order)",
              diff.compared,
              diff.differ,
              diff.first,
              false,
              "largest difference over the largest term of the row " +
                json_number("is", largest).substr(6));
    mismatch_t bits = compare_fold_with_engine(r.h, result, &list);
    add_check("fold of long rows by chunks: bits against the engine (another order)",
              bits.compared,
              bits.differ,
              bits.first,
              false);
    // The single longest row.
    int32_t longest = r.h.longest_row;
    int32_t chunks  = (r.h.row_size[longest] + max_block_row - 1) / max_block_row;
    std::vector<int32_t> one_row(chunks, longest), one_number(chunks), one_begin = {0, chunks};
    for (int32_t j = 0; j < chunks; ++j) {
      one_number[j] = j;
    }
    d_list.upload(&longest, 1);
    d_chunk_row.upload(one_row);
    d_chunk_number.upload(one_number);
    d_chunk_begin.upload(one_begin);
    measure(part, "longest_row", "chunks_of_8192", "nnz", r.h.row_size[longest], [&] {
      fold_chunk_kernel<<<(unsigned)chunks, max_activity_lanes>>>(
        op, d_chunk_row.p, d_chunk_number.p, partial.p);
      fold_chunk_merge_kernel<<<1, max_activity_lanes>>>(op, d_list.p, d_chunk_begin.p, partial.p);
    }).extra = json_number("entries", r.h.row_size[longest]);
  }

  // The host: the engine's fold of every row.
  double checksum = 0.;
  measure_host(part, "all_rows", "nnz", nnz, [&] { checksum += engine_fold(r.h, nullptr); });
  if (checksum != checksum) { fprintf(stderr, "(the checksum of the host fold is a NaN)\n"); }
}

// The marked lines of a scheduling list as a list of the same kind: flags in list order, a
// scan, a scatter, one read-back of the class bounds.
struct compactor_t {
  dvec_t<int32_t> flag, offset, out, bounds;
  void resize(size_t n)
  {
    flag.resize(n + 1);
    flag.fill(0);
    offset.resize(n + 1);
    out.resize(n);
    bounds.resize(n_classes + 1);
  }
  sched_t run(const sched_t& s, int32_t n, const uint8_t* mask)
  {
    list_flags_kernel<<<blocks_for(n), block_dim>>>(n, s.list, mask, flag.p);
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceScan::ExclusiveSum(temp, bytes, flag.p, offset.p, n + 1);
    });
    class_bounds_t bounds_in;
    memcpy(bounds_in.begin, s.class_begin, sizeof(bounds_in.begin));
    list_scatter_kernel<<<blocks_for(std::max(n, n_classes + 1)), block_dim>>>(
      n, s.list, flag.p, offset.p, out.p, bounds_in, bounds.p);
    sched_t result;
    result.list = out.p;
    CUDA_CHECK(
      cudaMemcpy(result.class_begin, bounds.p, sizeof(result.class_begin), cudaMemcpyDeviceToHost));
    return result;
  }
};

void part_subset(run_t& r)
{
  const char* part = "2_subset_fold";
  dstate_t& d      = r.d;
  int32_t nrows    = d.nrows;
  dfold_t out;
  out.resize(nrows);
  fold_op_t op{d.view, out.out()};
  fold_arrays_t result;
  compactor_t compactor;
  compactor.resize(nrows);
  dvec_t<uint8_t> d_mask(nrows);
  for (int64_t k : {100, 1000, 10000, 100000, 1000000}) {
    if (2 * k > nrows) { break; }
    std::vector<uint8_t> mask;
    std::vector<int32_t> rows = random_rows(nrows, k, 1000 + k, mask);
    int64_t entries           = 0;
    for (int32_t row : rows) {
      entries += r.h.row_size[row];
    }
    d_mask.upload(mask);
    std::string name  = "rows_" + std::to_string(k);
    std::string extra = json_number("entries", (double)entries);
    auto verify       = [&](const std::string& variant) {
      out.download(result, nrows);
      add_check("subset fold " + name + " " + variant + ": marked rows against the engine (bits)",
                compare_fold_with_engine(r.h, result, &rows));
      add_check("subset fold " + name + " " + variant + ": other rows untouched",
                untouched_fold(result, mask, 0xa5));
    };
    out.fill(0xa5);
    measure(part, name, "compact+lists", "rows", (double)k, [&] {
      sched_t listed = compactor.run(r.rows, nrows, d_mask.p);
      launch_light_groups(op, listed, nullptr);
      launch_block(op, listed, nullptr);
    }).extra = extra;
    verify("compact+lists");
    out.fill(0xa5);
    measure(part, name, "compact+thread_lists", "rows", (double)k, [&] {
      sched_t listed = compactor.run(r.rows, nrows, d_mask.p);
      launch_light_threads(op, listed, nullptr);
      launch_block(op, listed, nullptr);
    }).extra = extra;
    verify("compact+thread_lists");
    out.fill(0xa5);
    measure(part, name, "flag_test", "rows", (double)k, [&] {
      launch_light_groups(op, r.rows, d_mask.p);
      launch_block(op, r.rows, d_mask.p);
    }).extra = extra;
    verify("flag_test");
    measure(part, name, "compaction_only", "rows", (double)k, [&] {
      compactor.run(r.rows, nrows, d_mask.p);
    }).extra        = extra;
    double checksum = 0.;
    measure_host(part, name, "rows", (double)k, [&] {
      checksum += engine_fold(r.h, &rows);
    }).extra        = extra;
  }
}

void part_scan(run_t& r)
{
  const char* part = "3_tightening_scan";
  dstate_t& d      = r.d;
  int32_t nrows    = d.nrows;
  double nnz       = (double)d.nnz;
  dscan_t out;
  out.resize(nrows);
  scan_op_t op{d.view, out.out()};
  scan_arrays_t host, result;
  measure_host(part, "all_rows_map", "nnz", nnz, [&] { host_scan(r.h.view, host); });
  scan_today_t today;
  measure_host(
    part, "all_rows_today", "nnz", nnz, [&] { today = host_scan_today(r.h.view, host); });
  add_check(
    "scan: rows with a factor, map against today's search (scale, divisor)",
    today.integer_rows,
    today.factor_differs,
    -1,
    false,
    "today " + std::to_string(today.factor_today) + ", map " + std::to_string(today.factor_lcm));
  add_check("scan: rounded sides, lane sums against today's running sums",
            today.factor_today,
            today.sides_differ,
            -1,
            false);

  auto verify = [&](const std::string& variant) {
    out.download(result, nrows);
    scan_mismatch_t m = compare_scan(result, host);
    add_check("scan " + variant + ": scale and divisor against the host map",
              m.rows,
              m.scale_divisor,
              m.first);
    add_check("scan " + variant + ": every output against the host map (bits)",
              m.rows,
              m.any,
              m.first,
              false,
              "flags " + std::to_string(m.flags) + ", sides " + std::to_string(m.sides) +
                ", sums " + std::to_string(m.sums));
  };
  // The outputs are overwritten before each variant, so that a variant that writes nothing is
  // seen.
  auto poison = [&] {
    out.scale.fill(0x5a);
    out.divisor.fill(0x5a);
    out.flags.fill(0x5a);
  };
  poison();
  measure(part, "all_rows", "groups+block", "nnz", nnz, [&] {
    launch_light_groups(op, r.rows, nullptr);
    launch_block(op, r.rows, nullptr);
  });
  verify("groups+block");
  poison();
  measure(part, "all_rows", "threads+block", "nnz", nnz, [&] {
    launch_light_threads(op, r.rows, nullptr);
    launch_block(op, r.rows, nullptr);
  });
  verify("threads+block");
  int64_t light_nnz = 0;
  for (int c = 0; c < light_classes; ++c) {
    light_nnz += r.h.row_class_nnz[c];
  }
  if (r.rows.class_begin[light_classes] > 0) {
    std::string extra = json_number("rows", r.rows.class_begin[light_classes]);
    measure(part, "classes_0_5", "groups", "nnz", (double)light_nnz, [&] {
      launch_light_groups(op, r.rows, nullptr);
    }).extra          = extra;
    measure(part, "classes_0_5", "threads", "nnz", (double)light_nnz, [&] {
      launch_light_threads(op, r.rows, nullptr);
    }).extra          = extra;
  }
  for (int c = block_class; c < n_classes; ++c) {
    int32_t rows = r.rows.class_begin[c + 1] - r.rows.class_begin[c];
    if (rows == 0) { continue; }
    measure(part, "class_" + std::to_string(c), "block", "nnz", (double)r.h.row_class_nnz[c], [&] {
      launch_block(op, r.rows, nullptr, c, c + 1);
    }).extra = json_number("rows", rows);
  }
}

void part_parallel(run_t& r)
{
  const char* part = "4_parallel_rows";
  dstate_t& d      = r.d;
  int32_t nrows    = d.nrows;
  double nnz       = (double)d.nnz;
  dkey_t keys;
  keys.resize(nrows);
  key_op_t op{d.view, keys.out()};

  // Host: keys, sort, buckets, leader round.
  key_arrays_t host_key, device_key;
  buckets_t host;
  measure_host(part, "keys", "nnz", nnz, [&] { host_keys(r.h.view, host_key); });
  measure_host(part, "sort", "keys", 0., [&] { host_sort_keys(host_key, host); }).units =
    (double)host.row.size();
  measure_host(part, "buckets", "keys", (double)host.row.size(), [&] { host_buckets(host); });
  measure_host(part, "leader_round", "pairs", 0., [&] {
    host_leader_round(r.h.view, host_key, host);
  }).units = (double)host.pair_pos.size();

  int32_t max_keyed = nrows;
  dvec_t<int32_t> keyed_rows(max_keyed), keyed_length(max_keyed), sorted_length(max_keyed),
    sorted_rows(max_keyed), head(max_keyed), leader(max_keyed), light_pos(max_keyed),
    heavy_pos(max_keyed), counts(4);
  dvec_t<uint64_t> hash_in(max_keyed), value_in(max_keyed), hash_out(max_keyed),
    value_out(max_keyed);
  dvec_t<uint8_t> light_flag(max_keyed), heavy_flag(max_keyed), light_parallel(max_keyed),
    heavy_parallel(max_keyed);
  int32_t keyed = 0, light_pairs = 0, heavy_pairs = 0, parallel = 0;
  int longest     = r.h.longest_row >= 0 ? r.h.row_size[r.h.longest_row] : 0;
  int length_bits = longest > 1 ? 32 - __builtin_clz(longest) : 1;

  auto step_keys = [&](bool groups) {
    if (groups) {
      launch_light_groups(op, r.rows, nullptr);
    } else {
      launch_light_threads(op, r.rows, nullptr);
    }
    launch_block(op, r.rows, nullptr);
  };
  auto step_select = [&] {
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceSelect::Flagged(temp,
                                        bytes,
                                        thrust::counting_iterator<int32_t>(0),
                                        keys.length.p,
                                        keyed_rows.p,
                                        counts.p,
                                        nrows);
    });
    CUDA_CHECK(cudaMemcpy(&keyed, counts.p, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (keyed > 0) {
      gather_length_kernel<<<blocks_for(keyed), block_dim>>>(
        keyed, keyed_rows.p, keys.length.p, keyed_length.p);
    }
  };
  auto step_sort = [&] {
    if (keyed == 0) { return; }
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceRadixSort::SortPairs(temp,
                                             bytes,
                                             keyed_length.p,
                                             sorted_length.p,
                                             keyed_rows.p,
                                             sorted_rows.p,
                                             keyed,
                                             0,
                                             length_bits);
    });
    pack_kernel<<<blocks_for(keyed), block_dim>>>(
      keyed, sorted_rows.p, sorted_length.p, keys.hash.p, hash_in.p, value_in.p);
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceRadixSort::SortPairs(
        temp, bytes, hash_in.p, hash_out.p, value_in.p, value_out.p, keyed);
    });
  };
  auto step_buckets = [&] {
    light_pairs = heavy_pairs = 0;
    if (keyed == 0) { return; }
    heads_kernel<<<blocks_for(keyed), block_dim>>>(keyed, hash_out.p, value_out.p, head.p);
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceScan::InclusiveScan(temp, bytes, head.p, leader.p, max_i32_t{}, keyed);
    });
    pair_flags_kernel<<<blocks_for(keyed), block_dim>>>(
      keyed, leader.p, value_out.p, d.row_size.p, light_flag.p, heavy_flag.p);
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceSelect::Flagged(temp,
                                        bytes,
                                        thrust::counting_iterator<int32_t>(0),
                                        light_flag.p,
                                        light_pos.p,
                                        counts.p,
                                        keyed);
    });
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceSelect::Flagged(temp,
                                        bytes,
                                        thrust::counting_iterator<int32_t>(0),
                                        heavy_flag.p,
                                        heavy_pos.p,
                                        counts.p + 1,
                                        keyed);
    });
    int32_t both[2];
    CUDA_CHECK(cudaMemcpy(both, counts.p, sizeof(both), cudaMemcpyDeviceToHost));
    light_pairs = both[0];
    heavy_pairs = both[1];
  };
  auto step_leader = [&] {
    CUDA_CHECK(cudaMemsetAsync(counts.p + 2, 0, 2 * sizeof(int32_t), 0));
    if (light_pairs > 0) {
      pair_threads_kernel<<<blocks_for(light_pairs), block_dim>>>(d.view,
                                                                  light_pairs,
                                                                  light_pos.p,
                                                                  leader.p,
                                                                  value_out.p,
                                                                  keys.first_value.p,
                                                                  light_parallel.p,
                                                                  counts.p + 2);
    }
    if (heavy_pairs > 0) {
      pair_block_kernel<<<heavy_pairs, block_dim>>>(d.view,
                                                    heavy_pos.p,
                                                    leader.p,
                                                    value_out.p,
                                                    keys.first_value.p,
                                                    heavy_parallel.p,
                                                    counts.p + 3);
    }
    int32_t both[2];
    CUDA_CHECK(cudaMemcpy(both, counts.p + 2, sizeof(both), cudaMemcpyDeviceToHost));
    parallel = both[0] + both[1];
  };

  keys.fill(0x5a);
  measure(part, "keys", "threads+block", "nnz", nnz, [&] { step_keys(false); });
  keys.download(device_key, nrows);
  add_check("keys threads+block against the host map", compare_keys(device_key, host_key));

  // Rows above 8,192 entries in chunks: every reduction of the key is an integer one, so a
  // chunk of 8,192 entries can be reduced by its own block and the chunks of a row by one
  // more, with the bits of the lane form.
  int32_t long_rows = r.rows.class_begin[n_classes] - r.rows.class_begin[long_class];
  if (long_rows > 0) {
    std::vector<int32_t> list(r.h.row_list.begin() + r.rows.class_begin[long_class],
                              r.h.row_list.end());
    std::vector<int32_t> chunk_row, chunk_number, chunk_begin(1, 0);
    for (int32_t row : list) {
      int32_t chunks = (r.h.row_size[row] + max_block_row - 1) / max_block_row;
      for (int32_t j = 0; j < chunks; ++j) {
        chunk_row.push_back(row);
        chunk_number.push_back(j);
      }
      chunk_begin.push_back(chunk_row.size());
    }
    dvec_t<int32_t> d_list, d_chunk_row, d_chunk_number, d_chunk_begin;
    d_list.upload(list);
    d_chunk_row.upload(chunk_row);
    d_chunk_number.upload(chunk_number);
    d_chunk_begin.upload(chunk_begin);
    dvec_t<key_acc_t> partial(chunk_row.size());
    auto long_keys = [&] {
      for (int phase = 0; phase < 2; ++phase) {
        key_chunk_kernel<<<(unsigned)chunk_row.size(), max_activity_lanes>>>(
          op, phase, d_chunk_row.p, d_chunk_number.p, partial.p);
        key_chunk_merge_kernel<<<(unsigned)list.size(), max_activity_lanes>>>(
          op, phase, d_list.p, d_chunk_begin.p, partial.p);
      }
    };
    keys.fill(0x5a);
    measure(part, "keys", "groups+block+chunks", "nnz", nnz, [&] {
      launch_light_groups(op, r.rows, nullptr);
      launch_block(op, r.rows, nullptr, block_class, long_class);
      long_keys();
    });
    keys.download(device_key, nrows);
    add_check("keys groups+block+chunks against the host map", compare_keys(device_key, host_key));
    std::string extra =
      json_number("rows", long_rows) + ", " + json_number("chunks", (double)chunk_row.size());
    double long_nnz = (double)r.h.row_class_nnz[long_class];
    measure(part, "keys_class_7", "block", "nnz", long_nnz, [&] {
      launch_block(op, r.rows, nullptr, long_class, n_classes);
    }).extra        = extra;
    measure(part, "keys_class_7", "chunks", "nnz", long_nnz, long_keys).extra = extra;
  }

  keys.fill(0x5a);
  measure(part, "keys", "groups+block", "nnz", nnz, [&] { step_keys(true); });
  keys.download(device_key, nrows);
  add_check("keys groups+block against the host map", compare_keys(device_key, host_key));
  measure(part, "select_keyed", "device", "rows", nrows, step_select);
  measure(part, "sort", "device", "keys", keyed, step_sort);
  measure(part, "buckets", "device", "keys", keyed, step_buckets);
  measure(part, "leader_round", "device", "pairs", light_pairs + heavy_pairs, step_leader).extra =
    json_number("light_pairs", light_pairs) + ", " + json_number("heavy_pairs", heavy_pairs);
  measure(part,
          "step_total",
          "device",
          "nnz",
          nnz,
          [&] {
            step_keys(true);
            step_select();
            step_sort();
            step_buckets();
            step_leader();
          })
    .extra = json_number("keyed_rows", keyed) + ", " + json_number("buckets", host.buckets) + ", " +
             json_number("pairs", light_pairs + heavy_pairs) + ", " +
             json_number("parallel_pairs", parallel);

  // Against the host.
  add_check("parallel rows: keyed rows", 1, keyed != (int32_t)host.row.size());
  if (keyed == (int32_t)host.row.size()) {
    std::vector<uint64_t> hash, value;
    std::vector<int32_t> device_leader;
    hash_out.download(hash, keyed);
    value_out.download(value, keyed);
    leader.download(device_leader, keyed);
    long long differ = 0, first = -1;
    for (int32_t i = 0; i < keyed; ++i) {
      if (hash[i] != host.hash[i] || (int32_t)(value[i] >> 32) != host.length[i] ||
          (int32_t)(uint32_t)value[i] != host.row[i] || device_leader[i] != host.leader_pos[i]) {
        ++differ;
        if (first < 0) { first = i; }
      }
    }
    add_check("parallel rows: sorted (hash, length, row) and leaders against the host",
              keyed,
              differ,
              first);
    std::vector<int32_t> light, heavy;
    std::vector<uint8_t> light_same, heavy_same;
    light_pos.download(light, light_pairs);
    heavy_pos.download(heavy, heavy_pairs);
    light_parallel.download(light_same, light_pairs);
    heavy_parallel.download(heavy_same, heavy_pairs);
    std::vector<uint8_t> device_same(keyed, 2), host_same(keyed, 2);
    for (int32_t p = 0; p < light_pairs; ++p) {
      device_same[light[p]] = light_same[p];
    }
    for (int32_t p = 0; p < heavy_pairs; ++p) {
      device_same[heavy[p]] = heavy_same[p];
    }
    for (size_t p = 0; p < host.pair_pos.size(); ++p) {
      host_same[host.pair_pos[p]] = host.pair_parallel[p];
    }
    check_equal(
      "parallel rows: pairs and their exact comparison against the host", device_same, host_same);
    add_check("parallel rows: number of parallel pairs", 1, parallel != host.parallel);
  }
}

void part_model(run_t& r)
{
  const char* part   = "5_model_size";
  dstate_t& d        = r.d;
  const model_t& mdl = r.model;
  int32_t nrows = d.nrows, ncols = d.ncols;
  int64_t nnz = d.nnz;

  // (a) Compaction of a mask over all lines.
  for (int lines = 0; lines < 2; ++lines) {
    int32_t n            = lines == 0 ? nrows : ncols;
    const char* what     = lines == 0 ? "rows" : "cols";
    const sched_t& sched = lines == 0 ? r.rows : r.cols;
    dvec_t<uint8_t> d_mask(n);
    dvec_t<int32_t> out(n), count(1);
    compactor_t compactor;
    compactor.resize(n);
    for (int64_t k : {(int64_t)100, (int64_t)10000, (int64_t)1000000, (int64_t)n}) {
      if (k > n || (k != n && 2 * k > n)) { continue; }
      std::vector<uint8_t> mask;
      std::vector<int32_t> marked;
      if (k == n) {
        mask.assign(n, 1);
        marked.resize(n);
        for (int32_t i = 0; i < n; ++i) {
          marked[i] = i;
        }
      } else {
        marked = random_rows(n, k, 2000 + k + lines, mask);
      }
      d_mask.upload(mask);
      std::string name = std::string("compact_mask_") + what + "_" +
                         (k == n ? std::string("all") : std::to_string(k));
      int32_t selected = 0;
      measure(part, name, "select_flagged", "lines", n, [&] {
        cub_call([&](void* temp, size_t& bytes) {
          return cub::DeviceSelect::Flagged(
            temp, bytes, thrust::counting_iterator<int32_t>(0), d_mask.p, out.p, count.p, n);
        });
        CUDA_CHECK(cudaMemcpy(&selected, count.p, sizeof(int32_t), cudaMemcpyDeviceToHost));
      }).extra         = json_number("marked", (double)k);
      std::vector<int32_t> result;
      out.download(result, selected);
      check_equal(name + " select_flagged against the host", result, marked);
      sched_t listed;
      measure(part, name, "by_class", "lines", n, [&] {
        listed = compactor.run(sched, n, d_mask.p);
      }).extra = json_number("marked", (double)k);
      add_check(name + " by_class: number of lines", 1, listed.class_begin[n_classes] != k);
      std::vector<int32_t> host_out;
      measure_host(part, name, "lines", n, [&] {
        host_out.clear();
        for (int32_t i = 0; i < n; ++i) {
          if (mask[i]) { host_out.push_back(i); }
        }
      });
    }
  }

  // (b) The reductions behind one status record.
  {
    rng_t rng{31};
    std::vector<uint32_t> row_mask(nrows), col_mask(ncols);
    std::vector<int32_t> row_findings(nrows), col_findings(ncols);
    std::vector<uint8_t> row_outcome(nrows, 0), col_outcome(ncols, 0);
    for (int32_t i = 0; i < nrows; ++i) {
      row_mask[i]     = (uint32_t)(rng.next() & rng.next()) & 0x7ff;
      row_findings[i] = (int32_t)rng.below(3);
    }
    for (int32_t j = 0; j < ncols; ++j) {
      col_mask[j]     = (uint32_t)(rng.next() & rng.next()) & 0x1f;
      col_findings[j] = (int32_t)rng.below(3);
    }
    if (nrows > 0) { row_outcome[rng.below(nrows)] = 1, row_outcome[nrows - 1] = 1; }
    if (ncols > 0) { col_outcome[rng.below(ncols)] = 1; }
    dvec_t<uint32_t> d_row_mask, d_col_mask;
    dvec_t<int32_t> d_row_findings, d_col_findings;
    dvec_t<uint8_t> d_row_outcome, d_col_outcome;
    dvec_t<unsigned long long> record(2 * status_words);
    d_row_mask.upload(row_mask);
    d_col_mask.upload(col_mask);
    d_row_findings.upload(row_findings);
    d_col_findings.upload(col_findings);
    d_row_outcome.upload(row_outcome);
    d_col_outcome.upload(col_outcome);
    unsigned long long device_record[2 * status_words];
    status_record_t host_rows, host_cols;
    measure_host(part, "status_record", "lines", (double)nrows + ncols, [&] {
      host_status(row_mask, r.h.row_size, row_findings, row_outcome, host_rows);
      host_status(col_mask, r.h.col_size, col_findings, col_outcome, host_cols);
    });
    unsigned row_blocks = blocks_for(nrows, block_dim * status_chunk);
    unsigned col_blocks = blocks_for(ncols, block_dim * status_chunk);
    for (int variant = 0; variant < 2; ++variant) {
      const char* name = variant == 0 ? "block_atomics" : "warp_shuffles";
      measure(part, "status_record", name, "lines", (double)nrows + ncols, [&] {
        status_init_kernel<<<1, 64>>>(record.p, nrows);
        status_init_kernel<<<1, 64>>>(record.p + status_words, ncols);
        if (variant == 0) {
          status_kernel<<<row_blocks, block_dim>>>(
            nrows, 11, d_row_mask.p, d.row_size.p, d_row_findings.p, d_row_outcome.p, record.p);
          status_kernel<<<col_blocks, block_dim>>>(ncols,
                                                   5,
                                                   d_col_mask.p,
                                                   d.col_size.p,
                                                   d_col_findings.p,
                                                   d_col_outcome.p,
                                                   record.p + status_words);
        } else {
          status_warp_kernel<<<row_blocks, block_dim>>>(
            nrows, 11, d_row_mask.p, d.row_size.p, d_row_findings.p, d_row_outcome.p, record.p);
          status_warp_kernel<<<col_blocks, block_dim>>>(ncols,
                                                        5,
                                                        d_col_mask.p,
                                                        d.col_size.p,
                                                        d_col_findings.p,
                                                        d_col_outcome.p,
                                                        record.p + status_words);
        }
        CUDA_CHECK(
          cudaMemcpy(device_record, record.p, sizeof(device_record), cudaMemcpyDeviceToHost));
      });
      add_check(std::string("status record ") + name + " against the host",
                2 * status_words,
                (memcmp(device_record, &host_rows, sizeof(host_rows)) != 0) +
                  (memcmp(device_record + status_words, &host_cols, sizeof(host_cols)) != 0));
    }
  }

  // (c) The partition of the lines by length class.
  partition_buffers_t row_partition, col_partition;
  row_partition.resize(nrows);
  col_partition.resize(ncols);
  {
    dvec_t<int32_t> list(nrows);
    int32_t begin[n_classes + 1];
    measure(part, "partition_rows", "device", "lines", nrows, [&] {
      device_partition(nrows, d.row_size.p, list.p, begin, row_partition);
    });
    std::vector<int32_t> result;
    list.download(result, nrows);
    check_equal("partition of the rows against the host", result, r.h.row_list);
    add_check("partition of the rows: class bounds",
              n_classes + 1,
              memcmp(begin, r.h.row_class_begin, sizeof(begin)) != 0);
  }
  {
    dvec_t<int32_t> list(ncols);
    int32_t begin[n_classes + 1];
    measure(part, "partition_cols", "device", "lines", ncols, [&] {
      device_partition(ncols, d.col_size.p, list.p, begin, col_partition);
    });
    std::vector<int32_t> result;
    list.download(result, ncols);
    check_equal("partition of the columns against the host", result, r.h.col_list);
    add_check("partition of the columns: class bounds",
              n_classes + 1,
              memcmp(begin, r.h.col_class_begin, sizeof(begin)) != 0);
  }

  transpose_buffers_t transpose;
  transpose.resize(nnz);

  // (d) k entries get a new column: per-column merge into the column store, and the whole
  // store by the radix sort.
  {
    size_t capacity = 2 * (size_t)nnz + 1000000;
    dvec_t<int32_t> index_base(nnz), csc_index_base(nnz), col_size_base(ncols), col_used(ncols),
      col_size(ncols), merged_index(capacity);
    dvec_t<int64_t> csr_twin_base(nnz), col_start_base(ncols), col_start(ncols),
      merged_twin(capacity), csr_twin(nnz);
    dvec_t<double> merged_value(capacity);
    index_base.copy_from(d.index, nnz);
    csc_index_base.copy_from(d.csc_index, nnz);
    csr_twin_base.copy_from(d.csr_twin, nnz);
    col_size_base.copy_from(d.col_size, ncols);
    col_start_base.copy_from(d.col_start, ncols);
    merged_value.copy_from(d.csc_value, nnz);
    merged_twin.copy_from(d.csc_twin, nnz);
    sync_device();
    // The whole-store variant writes a second store.
    dvec_t<int32_t> whole_count((size_t)ncols + 1), whole_index(nnz);
    dvec_t<int64_t> whole_start((size_t)ncols + 1), whole_twin(nnz), whole_csr_twin(nnz);
    dvec_t<double> whole_value(nnz);
    dvec_t<int32_t> col_list(ncols);

    for (int64_t k : {100, 1000, 10000, 100000, 1000000}) {
      if (8 * k > nnz) { break; }
      renames_t renames;
      make_renames(mdl, k, 3000 + k, renames);
      int32_t count = renames.slot.size();
      if (count == 0) { continue; }
      dvec_t<int64_t> d_slot, sorted_slot(count), old_slot;
      dvec_t<int32_t> d_new_col, d_new_row, sorted_row(count), head((size_t)count + 1),
        segment_id((size_t)count + 1), segment_first((size_t)count + 1),
        touched_col((size_t)count + 1), used((size_t)count + 1), move_offset((size_t)count + 1),
        live, live_rank, old_row, counts(1);
      dvec_t<uint64_t> key(count), sorted_key(count);
      dvec_t<uint32_t> position(count), sorted_position(count);
      d_slot.upload(renames.slot);
      d_new_col.upload(renames.new_col);
      d_new_row.upload(renames.row);
      head.fill(0);
      // The buffers over the slots of the touched columns are sized for the largest case.
      size_t move_capacity = (size_t)nnz + 1;
      live.resize(move_capacity);
      live_rank.resize(move_capacity);
      old_row.resize(move_capacity);
      old_slot.resize(move_capacity);

      auto restore = [&] {
        d.index.copy_from(index_base, nnz);
        merged_index.copy_from(csc_index_base, nnz);
        csr_twin.copy_from(csr_twin_base, nnz);
        col_size.copy_from(col_size_base, ncols);
        col_used.copy_from(col_size_base, ncols);
        col_start.copy_from(col_start_base, ncols);
      };
      int32_t touched = 0, total_move = 0, total_live = 0;
      int col_bits = ncols > 1 ? 32 - __builtin_clz(ncols - 1) : 1;
      auto merge   = [&] {
        rename_kernel<<<blocks_for(count), block_dim>>>(
          count, d_slot.p, d_new_col.p, d.index.p, csr_twin.p, merged_index.p, col_size.p);
        merge_keys_kernel<<<blocks_for(count), block_dim>>>(
          count, d_new_col.p, d_new_row.p, key.p, position.p);
        cub_call([&](void* temp, size_t& bytes) {
          return cub::DeviceRadixSort::SortPairs(temp,
                                                 bytes,
                                                 key.p,
                                                 sorted_key.p,
                                                 position.p,
                                                 sorted_position.p,
                                                 count,
                                                 0,
                                                 32 + col_bits);
        });
        merge_heads_kernel<<<blocks_for(count), block_dim>>>(
          count, sorted_key.p, sorted_position.p, d_slot.p, sorted_row.p, sorted_slot.p, head.p);
        cub_call([&](void* temp, size_t& bytes) {
          return cub::DeviceScan::ExclusiveSum(temp, bytes, head.p, segment_id.p, count + 1);
        });
        cub_call([&](void* temp, size_t& bytes) {
          return cub::DeviceSelect::Flagged(temp,
                                            bytes,
                                            thrust::counting_iterator<int32_t>(0),
                                            head.p,
                                            segment_first.p,
                                            counts.p,
                                            count);
        });
        CUDA_CHECK(cudaMemcpy(&touched, counts.p, sizeof(int32_t), cudaMemcpyDeviceToHost));
        merge_touched_kernel<<<blocks_for(touched + 1), block_dim>>>(
          touched, segment_first.p, sorted_key.p, col_used.p, touched_col.p, used.p);
        cub_call([&](void* temp, size_t& bytes) {
          return cub::DeviceScan::ExclusiveSum(temp, bytes, used.p, move_offset.p, touched + 1);
        });
        CUDA_CHECK(cudaMemcpy(
          &total_move, move_offset.p + touched, sizeof(int32_t), cudaMemcpyDeviceToHost));
        merge_live_kernel<<<blocks_for(total_move + 1), block_dim>>>(
          total_move, touched, move_offset.p, touched_col.p, col_start.p, merged_index.p, live.p);
        cub_call([&](void* temp, size_t& bytes) {
          return cub::DeviceScan::ExclusiveSum(temp, bytes, live.p, live_rank.p, total_move + 1);
        });
        CUDA_CHECK(cudaMemcpy(
          &total_live, live_rank.p + total_move, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (total_move > 0) {
          merge_collect_kernel<<<blocks_for(total_move), block_dim>>>(total_move,
                                                                      touched,
                                                                      move_offset.p,
                                                                      touched_col.p,
                                                                      col_start.p,
                                                                      merged_index.p,
                                                                      live.p,
                                                                      live_rank.p,
                                                                      old_row.p,
                                                                      old_slot.p);
        }
        merge_arrays_t a{count,
                         touched,
                         nnz,
                         segment_first.p,
                         segment_id.p,
                         head.p,
                         move_offset.p,
                         live_rank.p,
                         touched_col.p,
                         sorted_row.p,
                         sorted_slot.p,
                         old_row.p,
                         old_slot.p};
        if (total_live > 0) {
          merge_old_kernel<<<blocks_for(total_live), block_dim>>>(
            a, total_live, merged_index.p, merged_value.p, merged_twin.p, csr_twin.p);
        }
        merge_new_kernel<<<blocks_for(count), block_dim>>>(
          a, d.value.p, merged_index.p, merged_value.p, merged_twin.p, csr_twin.p);
        merge_lines_kernel<<<blocks_for(touched), block_dim>>>(
          a, col_start.p, col_used.p, col_size.p);
      };
      std::string name = "merge_" + std::to_string(count);
      record_t& rec    = measure(part, name, "per_column", "new_entries", count, restore, merge);
      rec.extra        = json_number("touched_columns", touched) + ", " +
                  json_number("slots_of_touched_columns", total_move) + ", " +
                  json_number("moved_entries", total_live);
      if ((size_t)nnz + total_live + count > capacity) {
        fprintf(stderr, "column store capacity exceeded\n");
        abort();
      }
      int32_t begin[n_classes + 1];
      measure(part, name, "per_column+partition", "new_entries", count, restore, [&] {
        merge();
        device_partition(ncols, col_size.p, col_list.p, begin, col_partition);
      });

      columns_t expected;
      bool compare = r.heavy_checks || nnz <= 20000000;
      if (compare) {
        host_columns(mdl, &renames, expected);
        std::vector<int64_t> start, twin, row_twin;
        std::vector<int32_t> used_now, index;
        std::vector<double> value;
        size_t slots = (size_t)nnz + total_live + count;
        col_start.download(start, ncols);
        col_used.download(used_now, ncols);
        merged_index.download(index, slots);
        merged_twin.download(twin, slots);
        merged_value.download(value, slots);
        csr_twin.download(row_twin, nnz);
        long long differ = 0, first = -1;
        for (int32_t j = 0; j < ncols; ++j) {
          int64_t at = expected.start[j], end = expected.start[j + 1];
          bool same = true;
          for (int64_t p = start[j]; p < start[j] + used_now[j] && same; ++p) {
            if (index[p] == -1) { continue; }
            same = at < end && index[p] == expected.row[at] && twin[p] == expected.twin[at] &&
                   row_twin[twin[p]] == p &&
                   memcmp(&value[p], &mdl.value[twin[p]], sizeof(double)) == 0;
            ++at;
          }
          if (!same || at != end) {
            ++differ;
            if (first < 0) { first = j; }
          }
        }
        add_check(name + " per_column: every column against the host", ncols, differ, first);
      }

      // The whole store by the sort of the state build.
      auto whole = [&] {
        rename_kernel<<<blocks_for(count), block_dim>>>(
          count, d_slot.p, d_new_col.p, d.index.p, nullptr, nullptr, nullptr);
        device_transpose(nrows,
                         ncols,
                         nnz,
                         d.row_start.p,
                         d.index.p,
                         d.value.p,
                         whole_count.p,
                         whole_start.p,
                         whole_index.p,
                         whole_value.p,
                         whole_twin.p,
                         whole_csr_twin.p,
                         transpose);
      };
      measure(part, name, "whole_store_sort", "new_entries", count, restore, whole);
      measure(part, name, "whole_store_sort+partition", "new_entries", count, restore, [&] {
        whole();
        device_partition(ncols, whole_count.p, col_list.p, begin, col_partition);
      });
      if (compare) {
        std::vector<int64_t> start, twin;
        std::vector<int32_t> index;
        whole_start.download(start, (size_t)ncols + 1);
        whole_index.download(index, nnz);
        whole_twin.download(twin, nnz);
        check_equal(name + " whole_store_sort: column starts", start, expected.start);
        check_equal(name + " whole_store_sort: rows", index, expected.row);
        check_equal(name + " whole_store_sort: twins", twin, expected.twin);
      }
      restore();
      sync_device();
    }
    d.index.copy_from(index_base, nnz);
    sync_device();
  }

  // (e) A rebuild of both stores: 20% of the rows and 20% of the columns are dead.
  {
    rng_t rng{41};
    std::vector<uint8_t> row_dead(nrows), col_dead(ncols);
    for (auto& dead : row_dead) {
      dead = rng.below(5) == 0;
    }
    for (auto& dead : col_dead) {
      dead = rng.below(5) == 0;
    }
    dvec_t<uint8_t> d_row_dead, d_col_dead;
    d_row_dead.upload(row_dead);
    d_col_dead.upload(col_dead);
    dvec_t<int32_t> row_alive((size_t)nrows + 1), col_alive((size_t)ncols + 1),
      new_row((size_t)nrows + 1), new_col((size_t)ncols + 1), keep((size_t)nnz + 1),
      to((size_t)nnz + 1), out_col(nnz), out_count((size_t)ncols + 1), out_index(nnz),
      out_row_size(nrows), row_list(nrows), col_list(ncols);
    dvec_t<int64_t> out_start((size_t)nrows + 1), sizes(3), out_col_start((size_t)ncols + 1),
      out_twin(nnz), out_csr_twin(nnz);
    dvec_t<double> out_value(nnz), out_col_value(nnz);
    int64_t new_sizes[3] = {0, 0, 0};
    auto compact         = [&] {
      alive_kernel<<<blocks_for(nrows + 1), block_dim>>>(nrows, d_row_dead.p, row_alive.p);
      alive_kernel<<<blocks_for(ncols + 1), block_dim>>>(ncols, d_col_dead.p, col_alive.p);
      cub_call([&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, row_alive.p, new_row.p, nrows + 1);
      });
      cub_call([&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, col_alive.p, new_col.p, ncols + 1);
      });
      entry_rows_kernel<<<blocks_for((nnz + walk_chunk - 1) / walk_chunk), block_dim>>>(
        d.row_start.p, nrows, nnz, transpose.entry_row.p);
      keep_kernel<<<blocks_for(nnz + 1), block_dim>>>(
        nnz, transpose.entry_row.p, d.index.p, row_alive.p, col_alive.p, keep.p);
      cub_call([&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, keep.p, to.p, nnz + 1);
      });
      compact_entries_kernel<<<blocks_for(nnz), block_dim>>>(
        nnz, keep.p, to.p, d.index.p, d.value.p, new_col.p, out_col.p, out_value.p);
      compact_rows_kernel<<<blocks_for(nrows + 1), block_dim>>>(
        nrows, ncols, row_alive.p, new_row.p, new_col.p, d.row_start.p, to.p, out_start.p, sizes.p);
      CUDA_CHECK(cudaMemcpy(new_sizes, sizes.p, sizeof(new_sizes), cudaMemcpyDeviceToHost));
    };
    auto columns = [&] {
      device_transpose((int32_t)new_sizes[0],
                       (int32_t)new_sizes[1],
                       new_sizes[2],
                       out_start.p,
                       out_col.p,
                       out_value.p,
                       out_count.p,
                       out_col_start.p,
                       out_index.p,
                       out_col_value.p,
                       out_twin.p,
                       out_csr_twin.p,
                       transpose);
    };
    int32_t row_begin[n_classes + 1], col_begin[n_classes + 1];
    auto lists = [&] {
      if (new_sizes[0] > 0) {
        line_sizes_kernel<<<blocks_for(new_sizes[0]), block_dim>>>(
          (int32_t)new_sizes[0], out_start.p, out_row_size.p);
      }
      device_partition((int32_t)new_sizes[0], out_row_size.p, row_list.p, row_begin, row_partition);
      device_partition((int32_t)new_sizes[1], out_count.p, col_list.p, col_begin, col_partition);
    };
    measure(part, "rebuild_compact_rows", "device", "nnz", (double)nnz, compact);
    measure(part, "rebuild_column_store", "device", "nnz", (double)nnz, columns).extra =
      json_number("kept_nnz", (double)new_sizes[2]);
    measure(part, "rebuild_partitions", "device", "lines", (double)nrows + ncols, lists);
    measure(part,
            "rebuild_total",
            "device",
            "nnz",
            (double)nnz,
            [&] {
              compact();
              columns();
              lists();
            })
      .extra = json_number("kept_nnz", (double)new_sizes[2]) + ", " +
               json_number("kept_rows", (double)new_sizes[0]) + ", " +
               json_number("kept_cols", (double)new_sizes[1]);
    if (r.heavy_checks || nnz <= 20000000) {
      rebuilt_t expected;
      host_rebuild(mdl, row_dead, col_dead, expected);
      bool sizes_equal = new_sizes[0] == expected.nrows && new_sizes[1] == expected.ncols &&
                         new_sizes[2] == (int64_t)expected.col_index.size();
      add_check("rebuild: sizes against the host", 3, !sizes_equal);
      if (sizes_equal) {
        size_t kept = new_sizes[2];
        std::vector<int64_t> start, col_start, twin, csr_twin;
        std::vector<int32_t> col, index;
        std::vector<double> value, col_value;
        out_start.download(start, (size_t)expected.nrows + 1);
        out_col.download(col, kept);
        out_value.download(value, kept);
        out_col_start.download(col_start, (size_t)expected.ncols + 1);
        out_index.download(index, kept);
        out_col_value.download(col_value, kept);
        out_twin.download(twin, kept);
        out_csr_twin.download(csr_twin, kept);
        check_equal("rebuild: row starts", start, expected.row_start);
        check_equal("rebuild: row store columns", col, expected.col_index);
        check_equal("rebuild: row store values", value, expected.value);
        check_equal("rebuild: column starts", col_start, expected.col_start);
        check_equal("rebuild: column store rows", index, expected.row_index);
        check_equal("rebuild: column store values", col_value, expected.col_value);
        check_equal("rebuild: column store twins", twin, expected.col_twin);
        check_equal("rebuild: row store twins", csr_twin, expected.row_twin);
      }
    }
  }
}

void part_sort(run_t& r)
{
  const char* part = "6_sort";
  dstate_t& d      = r.d;
  int64_t nnz      = d.nnz;
  if (nnz == 0) { return; }
  dvec_t<int32_t> entry_row(nnz), sorted_col(nnz);
  dvec_t<uint64_t> key(nnz), sorted_key(nnz);
  dvec_t<uint32_t> position(nnz), out[3];
  dvec_t<unsigned long long> differ(2);
  for (auto& o : out) {
    o.resize(nnz);
  }
  entry_rows_kernel<<<blocks_for((nnz + walk_chunk - 1) / walk_chunk), block_dim>>>(
    d.row_start.p, d.nrows, nnz, entry_row.p);
  unique_keys_kernel<<<blocks_for(nnz), block_dim>>>(nnz, entry_row.p, d.index.p, key.p);
  iota_kernel<<<blocks_for(nnz), block_dim>>>(nnz, position.p);
  sync_device();
  auto compare = [&](const std::string& name) {
    unsigned long long counts[2];
    long long runs_differ = 0, expected_differ = 0;
    for (int k = 0; k < 3; ++k) {
      differ.fill(0);
      sort_compare_kernel<<<blocks_for(nnz), block_dim>>>(
        nnz, out[k].p, k > 0 ? out[0].p : nullptr, d.csc_twin.p, differ.p);
      CUDA_CHECK(cudaMemcpy(counts, differ.p, sizeof(counts), cudaMemcpyDeviceToHost));
      runs_differ += counts[0];
      expected_differ += counts[1];
    }
    add_check(name + ": runs 2 and 3 against run 1 (positions that differ)", 2 * nnz, runs_differ);
    add_check(name + ": the three runs against the column store of the state build",
              3 * nnz,
              expected_differ);
  };
  int run = 0;
  measure(part, "sort_pairs_unique_64_bit_keys", "device", "nnz", (double)nnz, [&] {
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceRadixSort::SortPairs(
        temp, bytes, key.p, sorted_key.p, position.p, out[run % 3].p, nnz);
    });
    ++run;
  });
  compare("radix sort on unique 64-bit keys (column, row)");
  int end_bit = d.ncols > 1 ? 32 - __builtin_clz(d.ncols - 1) : 1;
  run         = 0;
  measure(part, "sort_pairs_column_keys", "device", "nnz", (double)nnz, [&] {
    cub_call([&](void* temp, size_t& bytes) {
      return cub::DeviceRadixSort::SortPairs(
        temp, bytes, d.index.p, sorted_col.p, position.p, out[run % 3].p, nnz, 0, end_bit);
    });
    ++run;
  });
  compare("stable radix sort on the column index, as the state build calls it");
}

void write_json(const std::string& path,
                const std::string& name,
                const run_t& r,
                const std::string& machine_begin,
                const std::string& gpu,
                const device::build_timing_t& timing)
{
  std::string tmp = path + ".tmp";
  FILE* out       = fopen(tmp.c_str(), "w");
  if (!out) {
    fprintf(stderr, "cannot write %s\n", path.c_str());
    exit(2);
  }
  fprintf(out, "{\n  \"tool\": \"m0_kernels\",\n  \"instance\": \"%s\",\n", name.c_str());
  fprintf(out,
          "  \"rows\": %d, \"cols\": %d, \"nnz\": %lld,\n",
          r.d.nrows,
          r.d.ncols,
          (long long)r.d.nnz);
  fprintf(out,
          "  \"machine_begin\": %s,\n  \"machine_end\": %s,\n",
          machine_begin.c_str(),
          machine_json().c_str());
  fprintf(out, "  \"gpu\": \"%s\",\n", gpu.c_str());
  fprintf(out,
          "  \"harness\": {\"min_reps\": %d, \"max_reps\": %d, \"budget_seconds\": %g},\n",
          g_min_reps,
          g_max_reps,
          g_budget);
  fprintf(out,
          "  \"longest_row\": %d, \"longest_col\": %d,\n",
          r.h.longest_row < 0 ? 0 : r.h.row_size[r.h.longest_row],
          r.h.longest_col < 0 ? 0 : r.h.col_size[r.h.longest_col]);
  for (int lines = 0; lines < 2; ++lines) {
    const int32_t* begin = lines == 0 ? r.h.row_class_begin : r.h.col_class_begin;
    const int64_t* nnz   = lines == 0 ? r.h.row_class_nnz : r.h.col_class_nnz;
    fprintf(out, "  \"%s\": [", lines == 0 ? "row_classes" : "col_classes");
    for (int c = 0; c < n_classes; ++c) {
      fprintf(out, "%s[%d, %lld]", c > 0 ? ", " : "", begin[c + 1] - begin[c], (long long)nnz[c]);
    }
    fprintf(out, "],\n");
  }
  fprintf(out,
          "  \"state_build\": {\"host_state_seconds\": %.6f, \"device_alloc_seconds\": %.6f, "
          "\"device_upload_seconds\": %.6f, \"device_seconds\": %.6f, "
          "\"device_download_seconds\": %.6f},\n",
          r.h.state_seconds,
          timing.alloc_seconds,
          timing.upload_seconds,
          timing.device_seconds,
          timing.download_seconds);
  fprintf(out, "  \"device_bytes_peak\": %zu,\n", g_device_peak);
  fprintf(out, "  \"records\": [\n");
  for (size_t i = 0; i < g_records.size(); ++i) {
    const record_t& rec = g_records[i];
    fprintf(out,
            "    {\"part\": \"%s\", \"name\": \"%s\", \"variant\": \"%s\", \"unit\": \"%s\", "
            "\"units\": %.17g, \"reps\": %d, \"min_s\": %.9g, \"med_s\": %.9g, \"max_s\": %.9g%s%s}"
            "%s\n",
            rec.part.c_str(),
            rec.name.c_str(),
            rec.variant.c_str(),
            rec.unit.c_str(),
            rec.units,
            rec.reps,
            rec.min_s,
            rec.med_s,
            rec.max_s,
            rec.extra.empty() ? "" : ", ",
            rec.extra.c_str(),
            i + 1 < g_records.size() ? "," : "");
  }
  fprintf(out, "  ],\n  \"checks\": [\n");
  for (size_t i = 0; i < g_checks.size(); ++i) {
    const check_t& c = g_checks[i];
    fprintf(out,
            "    {\"name\": \"%s\", \"compared\": %lld, \"differ\": %lld, \"first\": %lld, "
            "\"required\": %s, \"note\": \"%s\"}%s\n",
            c.name.c_str(),
            c.compared,
            c.differ,
            c.first,
            c.required ? "true" : "false",
            c.note.c_str(),
            i + 1 < g_checks.size() ? "," : "");
  }
  fprintf(out, "  ],\n  \"failed\": %s\n}\n", g_failed ? "true" : "false");
  if (fclose(out) != 0 || rename(tmp.c_str(), path.c_str()) != 0) {
    fprintf(stderr, "cannot write %s\n", path.c_str());
    exit(2);
  }
}

}  // namespace

int main(int argc, char** argv)
{
  std::string input, json_path, name, parts = "1,2,3,4,5,6";
  double special_scale = 1.;
  bool heavy_checks    = true;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    } else if (arg == "--name" && i + 1 < argc) {
      name = argv[++i];
    } else if (arg == "--parts" && i + 1 < argc) {
      parts = argv[++i];
    } else if (arg == "--min-reps" && i + 1 < argc) {
      g_min_reps = atoi(argv[++i]);
    } else if (arg == "--max-reps" && i + 1 < argc) {
      g_max_reps = atoi(argv[++i]);
    } else if (arg == "--budget" && i + 1 < argc) {
      g_budget = atof(argv[++i]);
    } else if (arg == "--heavy-checks" && i + 1 < argc) {
      heavy_checks = atoi(argv[++i]) != 0;
    } else if (arg == "--special") {
      input = arg;
      if (i + 1 < argc && argv[i + 1][0] != '-') { special_scale = atof(argv[++i]); }
    } else if (input.empty()) {
      input = arg;
    } else {
      input.clear();
      break;
    }
  }
  if (input.empty() || json_path.empty()) {
    fprintf(stderr,
            "usage: m0_kernels <model.csr | --special [size scale]> --json <file> [--name <text>] "
            "[--parts 1,2,...] [--min-reps n] [--max-reps n] [--budget seconds] "
            "[--heavy-checks 0|1]\n");
    return 2;
  }
  std::string machine_begin = machine_json();
  model_t model;
  bool special = input == "--special";
  if (special) {
    model = special_model(special_scale, 20261128);
    if (name.empty()) { name = "special"; }
  } else {
    std::string error;
    if (!read_csr_dump(input, model, error)) {
      fprintf(stderr, "%s\n", error.c_str());
      return 2;
    }
    if (name.empty()) {
      size_t slash = input.find_last_of('/');
      name         = input.substr(slash == std::string::npos ? 0 : slash + 1);
      if (name.size() > 4 && name.compare(name.size() - 4, 4, ".csr") == 0) {
        name.resize(name.size() - 4);
      }
    }
  }
  if (model.nnz() >= INT32_MAX) {
    fprintf(stderr, "the benchmark takes fewer than 2^31 - 1 nonzeros\n");
    return 2;
  }
  fprintf(stderr,
          "%s: %d rows, %d columns, %lld nonzeros\n",
          name.c_str(),
          model.nrows,
          model.ncols,
          (long long)model.nnz());

  host_model_t h;
  host_prepare(model, h);

  // The column store from the device state build.
  device::state_builder_t builder;
  device::state_arrays_t arrays;
  device::build_timing_t timing;
  device::build_options_t options;
  if (!builder.build(model, options, arrays, timing)) {
    fprintf(stderr, "the device state build had no memory\n");
    return 2;
  }
  check_equal(
    "device state build: column starts against the engine", arrays.csc_start, h.state->csc.start);
  check_equal(
    "device state build: column sizes against the engine", arrays.csc_size, h.state->csc.size);
  check_equal("device state build: column store rows against the engine",
              arrays.csc_index,
              h.state->csc.index);
  check_equal("device state build: column store values against the engine",
              arrays.csc_value,
              h.state->csc.value);
  check_equal("device state build: column store twins against the engine",
              arrays.csc_twin,
              h.state->csc.twin);
  check_equal(
    "device state build: row store twins against the engine", arrays.csr_twin, h.state->csr.twin);

  int device_number = 0;
  cudaDeviceProp properties;
  CUDA_CHECK(cudaGetDevice(&device_number));
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device_number));
  char gpu[256];
  snprintf(gpu,
           sizeof(gpu),
           "%s, %zu MiB, nvcc %d.%d.%d, CUB %d",
           properties.name,
           (size_t)(properties.totalGlobalMem >> 20),
           __CUDACC_VER_MAJOR__,
           __CUDACC_VER_MINOR__,
           __CUDACC_VER_BUILD__,
           CUB_VERSION);

  dstate_t d;
  d.nrows = model.nrows;
  d.ncols = model.ncols;
  d.nnz   = model.nnz();
  d.row_start.upload(model.row_start);
  d.row_size.upload(h.row_size);
  d.index.upload(model.col_index);
  d.value.upload(model.value);
  d.csr_twin.upload(arrays.csr_twin);
  std::vector<int64_t> col_start(arrays.csc_start);
  col_start.push_back(d.nnz);
  d.col_start.upload(col_start);
  d.col_size.upload(arrays.csc_size);
  d.csc_index.upload(arrays.csc_index);
  d.csc_value.upload(arrays.csc_value);
  d.csc_twin.upload(arrays.csc_twin);
  d.row_lower.upload(model.row_lower);
  d.row_upper.upload(model.row_upper);
  d.col_lower.upload(model.col_lower);
  d.col_upper.upload(model.col_upper);
  d.col_type.upload(model.col_type);
  d.col_status.upload(h.col_status);
  d.row_list.upload(h.row_list);
  d.col_list.upload(h.col_list);
  d.view = view_t{d.nrows,
                  d.ncols,
                  d.row_start.p,
                  d.row_size.p,
                  d.index.p,
                  d.value.p,
                  d.col_size.p,
                  d.row_lower.p,
                  d.row_upper.p,
                  d.col_lower.p,
                  d.col_upper.p,
                  d.col_type.p,
                  d.col_status.p,
                  tolerances_t()};
  arrays = device::state_arrays_t();

  run_t r{model, h, d, sched_t(), sched_t(), heavy_checks, special};
  r.rows.list = d.row_list.p;
  r.cols.list = d.col_list.p;
  memcpy(r.rows.class_begin, h.row_class_begin, sizeof(r.rows.class_begin));
  memcpy(r.cols.class_begin, h.col_class_begin, sizeof(r.cols.class_begin));

  auto wanted = [&](char part) { return parts.find(part) != std::string::npos; };
  if (wanted('1')) { part_fold(r); }
  if (wanted('2')) { part_subset(r); }
  if (wanted('3')) { part_scan(r); }
  if (wanted('4')) { part_parallel(r); }
  if (wanted('5')) { part_model(r); }
  if (wanted('6')) { part_sort(r); }

  write_json(json_path, name, r, machine_begin, gpu, timing);
  for (const record_t& rec : g_records) {
    printf("%-18s %-34s %-28s %12.3f us %10.3f ns/%s  (%d reps)\n",
           rec.part.c_str(),
           rec.name.c_str(),
           rec.variant.c_str(),
           rec.min_s * 1e6,
           rec.units > 0 ? rec.min_s * 1e9 / rec.units : 0.,
           rec.unit.c_str(),
           rec.reps);
  }
  long long failed = 0;
  for (const check_t& c : g_checks) {
    if (c.differ != 0) {
      printf("%s %s: %lld of %lld differ %s\n",
             c.required ? "DIFFERS" : "note",
             c.name.c_str(),
             c.differ,
             c.compared,
             c.note.c_str());
      failed += c.required;
    }
  }
  printf("%zu checks, %lld failed\n", g_checks.size(), failed);
  host_release(h);
  return g_failed ? 1 : 0;
}
