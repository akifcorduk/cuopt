/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The CUDA executor of the device steps (steps_driver.hpp): the kernels over thread groups, the
// library calls (CUB selection, scan and radix sort), the buffers of a state and the timing.
// Compiled with --fmad=false, as every CUDA source that includes the engine's headers.
//
// Thread groups (the layout of cuOpt's load-balanced kernels, nothing else of them): the lines
// of a list come by class. A line of class c < 6 has at most 2 << c slots and is served by
// 1 << c neighbouring lanes of a warp, two slots each; the lanes are merged by shuffles in the
// tree lane[l] (+)= lane[l + off], off = lanes / 2, ..., 1, which is the tree of the activity
// fold. A longer line gets a block of 256 threads and the same tree over shared memory when the
// kernel reduces over the line (the fold, the reduction of the candidates of a column); a kernel
// that only maps over the entries splits it over 1, 4, 16, ... blocks by its length class
// (line_class of steps_core.hpp), because one block walks a line of n entries in n / 256 rounds
// of about 3 to 13 microseconds each, whatever else the device does (measured: one row of
// 137,000 entries, 7 ms).

#include "steps_device.hpp"

#include <cuda_runtime.h>
#include <thrust/iterator/transform_iterator.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gprs {
namespace dsteps {

namespace {

void check(cudaError_t code, const char* what)
{
  if (code == cudaSuccess) { return; }
  std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(code));
  std::abort();
}

double now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- Kernels ----

template <typename T>
__device__ __forceinline__ void shfl_down_pod(T& out, const T& in, int off)
{
  static_assert(sizeof(T) % 4 == 0, "a lane accumulator is a whole number of 32-bit words");
  uint32_t a[sizeof(T) / 4], b[sizeof(T) / 4];
  memcpy(a, &in, sizeof(T));
  for (unsigned i = 0; i < sizeof(T) / 4; ++i) {
    b[i] = __shfl_down_sync(0xffffffffu, a[i], off);
  }
  memcpy(&out, b, sizeof(T));
}

template <typename T>
__device__ __forceinline__ void shfl_from_pod(T& out, const T& in, int lane)
{
  static_assert(sizeof(T) % 4 == 0, "a result is a whole number of 32-bit words");
  uint32_t a[sizeof(T) / 4], b[sizeof(T) / 4];
  memcpy(a, &in, sizeof(T));
  for (unsigned i = 0; i < sizeof(T) / 4; ++i) {
    b[i] = __shfl_sync(0xffffffffu, a[i], lane);
  }
  memcpy(&out, b, sizeof(T));
}

// The record that the threads of a block count into, and its end: thread 0 adds it to the
// record of the step.
#define GPRS_BLOCK_RECORD_BEGIN()                                           \
  __shared__ step_status_t block_record;                                    \
  if (threadIdx.x == 0) { memset(&block_record, 0, sizeof(block_record)); } \
  __syncthreads();
// The record of the step is status_stripes records on the device: block b adds into record
// b mod status_stripes, and the read-back sums them. With one record every block of a kernel
// adds to the same few words, and a kernel of many small blocks spends its time there (the
// candidate marks of square47, 27 million entries: 0.2 ms with 7,000 blocks, 2.5 ms with
// 28,000 blocks, measured before the stripes).
#define GPRS_BLOCK_RECORD_END(status) \
  __syncthreads();                    \
  if (threadIdx.x == 0) { add_status(status + (blockIdx.x % status_stripes), &block_record); }

// Lines of class c: thread t is lane t mod 2^c of line t / 2^c. A block holds whole warps and a
// warp whole groups, so a group never crosses a warp.
template <class F>
__global__ void light_kernel(F f, const int32_t* list, int64_t first, int64_t count, int c)
{
  GPRS_BLOCK_RECORD_BEGIN()
  const int lanes = 1 << c;
  int64_t t       = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t g       = t >> c;
  int l           = (int)(t & (lanes - 1));
  bool valid      = g < count;
  int32_t line    = valid ? list[first + g] : 0;
  int32_t n       = 0;
  typename F::acc_t acc;
  f.init(acc);
  if (valid) {
    n = f.length(line);
    f.gather(line, first + g, l, lanes, n, acc, &block_record);
  }
  if (F::has_reduce) {
    for (int off = lanes >> 1; off > 0; off >>= 1) {
      typename F::acc_t other;
      shfl_down_pod(other, acc, off);
      if (l < off) { F::merge(acc, other); }
    }
    typename F::res_t res;
    memset(&res, 0, sizeof(res));
    if (valid && l == 0) { f.finish(line, first + g, acc, res, &block_record); }
    if (F::has_post) {
      typename F::res_t all;
      shfl_from_pod(all, res, (int)(threadIdx.x & 31) - l);
      if (valid) { f.post(line, first + g, l, lanes, n, all, &block_record); }
    }
  }
  GPRS_BLOCK_RECORD_END(f.s.status)
}

// A long line of a kernel without a reduction: `split` blocks of 256 threads per line, thread
// l of block part is lane part * 256 + l of split * 256 lanes.
template <class F>
__global__ void split_kernel(F f, const int32_t* list, int64_t first, int split)
{
  int64_t g    = blockIdx.x / split;
  int part     = blockIdx.x % split;
  int32_t line = list[first + g];
  if (!f.active(line)) { return; }
  GPRS_BLOCK_RECORD_BEGIN()
  int32_t n = f.length(line);
  int lanes = split * group_threads;
  int l     = part * group_threads + threadIdx.x;
  if (l < n) {
    typename F::acc_t acc;
    f.init(acc);
    f.gather(line, first + g, l, lanes, n, acc, &block_record);
  }
  GPRS_BLOCK_RECORD_END(f.s.status)
}

// One block of 256 threads per line.
template <class F>
__global__ void heavy_kernel(F f, const int32_t* list, int64_t first)
{
  __shared__ typename F::acc_t lane[group_threads];
  __shared__ typename F::res_t shared_res;
  if (!f.active(list[first + blockIdx.x])) { return; }
  GPRS_BLOCK_RECORD_BEGIN()
  int64_t g    = blockIdx.x;
  int l        = threadIdx.x;
  int32_t line = list[first + g];
  int32_t n    = f.length(line);
  typename F::acc_t acc;
  f.init(acc);
  f.gather(line, first + g, l, group_threads, n, acc, &block_record);
  if (F::has_reduce) {
    lane[l] = acc;
    for (int off = group_threads >> 1; off > 0; off >>= 1) {
      __syncthreads();
      if (l < off) { F::merge(lane[l], lane[l + off]); }
    }
    __syncthreads();
    if (l == 0) {
      typename F::res_t res;
      memset(&res, 0, sizeof(res));
      f.finish(line, first + g, lane[0], res, &block_record);
      shared_res = res;
    }
    if (F::has_post) {
      __syncthreads();
      typename F::res_t res = shared_res;
      f.post(line, first + g, l, group_threads, n, res, &block_record);
    }
  }
  GPRS_BLOCK_RECORD_END(f.s.status)
}

// The fold of a row with a dead slot: thread 0 walks the row and deals its live entries to the
// lanes, the block merges them.
__global__ void fold_serial_kernel(fold_f f, const int32_t* list, int64_t first)
{
  __shared__ fold_acc_t lane[group_threads];
  int l         = threadIdx.x;
  int32_t row   = list[first + blockIdx.x];
  int32_t lanes = f.serial_lanes(row);
  if (l < lanes) { f.init(lane[l]); }
  __syncthreads();
  if (l == 0) { f.gather_serial(row, lane, lanes); }
  for (int off = lanes >> 1; off > 0; off >>= 1) {
    __syncthreads();
    if (l < off) { fold_f::merge(lane[l], lane[l + off]); }
  }
  __syncthreads();
  if (l == 0) {
    fold_f::res_t res;
    f.finish(row, first + blockIdx.x, lane[0], res, f.s.status);
  }
}

// One thread per line: for a list of few lines, in one launch whatever their classes.
template <class F>
__global__ void line_kernel(F f, const int32_t* list, int64_t first, int64_t count)
{
  GPRS_BLOCK_RECORD_BEGIN()
  int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g < count) {
    int32_t line = list[first + g];
    int32_t n    = f.length(line);
    typename F::acc_t acc;
    f.init(acc);
    f.gather(line, first + g, 0, 1, n, acc, &block_record);
    if (F::has_reduce) {
      typename F::res_t res;
      memset(&res, 0, sizeof(res));
      f.finish(line, first + g, acc, res, &block_record);
      if (F::has_post) { f.post(line, first + g, 0, 1, n, res, &block_record); }
    }
  }
  GPRS_BLOCK_RECORD_END(f.s.status)
}

template <class F>
__global__ void thread_kernel(F f, int64_t n)
{
  GPRS_BLOCK_RECORD_BEGIN()
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { f(i, &block_record); }
  GPRS_BLOCK_RECORD_END(f.s.status)
}

struct mask_pred_t {
  const uint32_t* mask;
  uint32_t bits;
  __host__ __device__ bool operator()(int32_t row) const { return (mask[row] & bits) != 0; }
};

struct touch_pred_t {
  const int32_t* touch;
  int32_t step;
  __host__ __device__ bool operator()(int32_t col) const { return touch[col] == step; }
};

struct twice_used_t {
  const int32_t* used;
  const uint8_t* alive;
  __host__ __device__ int64_t operator()(int32_t row) const
  {
    return alive[row] ? 2 * (int64_t)used[row] : 0;
  }
};

__global__ void mock_kernel(int* cell, int value)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) { *cell = value; }
}

__global__ void resident_kernel(volatile int* command, volatile int* done, long long spins)
{
  int last = 0;
  for (long long i = 0; i < spins; ++i) {
    int c = *command;
    if (c == last) { continue; }
    if (c < 0) { break; }
    last  = c;
    *done = c;
  }
}

// ---- Buffers ----

template <typename T>
T* device_alloc(size_t n)
{
  T* p = nullptr;
  check(cudaMalloc((void**)&p, (n > 0 ? n : 1) * sizeof(T)), "cudaMalloc");
  return p;
}

struct array_t {
  const char* label;
  void* live;      // the array of the state
  void* pristine;  // the copy that a repetition starts from (not for the stores)
  size_t bytes;
  int role;  // the last column of GPRS_STEP_ARRAYS
};

}  // namespace

struct device_run_t {
  image_t const* im = nullptr;
  std::vector<array_t> arrays;
  state_view_t view;
  scratch_view_t scratch;
  step_status_t* status              = nullptr;  // status_stripes records
  std::vector<step_status_t> stripes = std::vector<step_status_t>(status_stripes);
  int32_t* sched_rows                = nullptr;
  int32_t* sched_cols                = nullptr;
  int* selected                      = nullptr;
  uint32_t* iota                     = nullptr;
  void* temp                         = nullptr;
  size_t temp_bytes                  = 0;
  int64_t cand_slots                 = 0;
  int64_t slots                      = 0;
  int32_t next_step                  = 1;
  int64_t small_lines                = 0;
};

namespace {

// The executor of steps_driver.hpp.
struct cuda_exec_t {
  device_run_t* run;
  bool profile = false;
  double part_time[n_parts];
  double last   = 0.;
  int launches  = 0;
  int readbacks = 0;

  cuda_exec_t(device_run_t* r) : run(r)
  {
    for (int k = 0; k < n_parts; ++k) {
      part_time[k] = 0.;
    }
  }

  void begin()
  {
    launches  = 0;
    readbacks = 0;
    last      = now();
  }

  void part(int id)
  {
    if (!profile) { return; }
    check(cudaDeviceSynchronize(), "wait after a part");
    double t = now();
    part_time[id] += t - last;
    last = t;
  }

  void reset_status()
  {
    check(cudaMemsetAsync(run->status, 0, status_stripes * sizeof(step_status_t), 0),
          "reset of the status record");
    ++launches;
  }

  void read_status(step_status_t& out)
  {
    step_status_t* stripes = run->stripes.data();
    check(cudaMemcpy(
            stripes, run->status, status_stripes * sizeof(step_status_t), cudaMemcpyDeviceToHost),
          "read-back of the status record");
    std::memset(&out, 0, sizeof(out));
    for (int k = 0; k < status_stripes; ++k) {
      add_status(&out, &stripes[k]);
      out.infeasible_row_key = std::max(out.infeasible_row_key, stripes[k].infeasible_row_key);
      out.infeasible_col_key = std::max(out.infeasible_col_key, stripes[k].infeasible_col_key);
    }
    ++readbacks;
  }

  void select_rows(uint32_t mask, int32_t* out)
  {
    size_t bytes = run->temp_bytes;
    check(cub::DeviceSelect::If(run->temp,
                                bytes,
                                run->sched_rows,
                                out,
                                run->selected,
                                (int)run->view.nrows,
                                mask_pred_t{run->view.row_mask, mask}),
          "selection of rows");
    ++launches;
  }

  void select_cols(int32_t step, int32_t* out)
  {
    size_t bytes = run->temp_bytes;
    check(cub::DeviceSelect::If(run->temp,
                                bytes,
                                run->sched_cols,
                                out,
                                run->selected,
                                (int)run->view.ncols,
                                touch_pred_t{run->view.col_touch, step}),
          "selection of columns");
    ++launches;
  }

  void scan_offsets(const int32_t* list, int64_t n, int64_t* out)
  {
    if (n == 0) { return; }
    size_t bytes = run->temp_bytes;
    auto in =
      thrust::make_transform_iterator(list, twice_used_t{run->view.csr.used, run->view.row_alive});
    check(cub::DeviceScan::ExclusiveSum(run->temp, bytes, in, out, (int)n), "scan of the offsets");
    ++launches;
  }

  void sort(const uint32_t* key, int64_t n, int bits, uint32_t* skey, uint32_t* perm)
  {
    if (n == 0) { return; }
    size_t bytes = run->temp_bytes;
    check(cub::DeviceRadixSort::SortPairs(run->temp, bytes, key, skey, run->iota, perm, n, 0, bits),
          "sort of the candidates");
    ++launches;
  }

  template <class F>
  void threads(const F& f, int64_t n)
  {
    if (n == 0) { return; }
    thread_kernel<F><<<(unsigned)((n + group_threads - 1) / group_threads), group_threads>>>(f, n);
    ++launches;
  }

  template <class F>
  void groups(const F& f, const int32_t* list, const int64_t* counts, int classes)
  {
    int64_t first = 0, all = 0;
    for (int c = 0; c < classes; ++c) {
      all += counts[c];
    }
    if (all == 0) { return; }
    // One thread per line for a short list without a long line.
    bool long_line = false;
    for (int c = heavy_class; c < classes; ++c) {
      long_line = long_line || (c != serial_class && counts[c] > 0);
    }
    if (!F::lane_order && all <= run->small_lines && !long_line) {
      line_kernel<F>
        <<<(unsigned)((all + group_threads - 1) / group_threads), group_threads>>>(f, list, 0, all);
      ++launches;
      return;
    }
    for (int c = 0; c < classes; ++c) {
      int64_t count = counts[c];
      if (count == 0) { continue; }
      if (c < heavy_class) {
        int64_t all = count << c;
        light_kernel<F><<<(unsigned)((all + group_threads - 1) / group_threads), group_threads>>>(
          f, list, first, count, c);
      } else if (c == serial_class) {
        line_kernel<F><<<(unsigned)((count + group_threads - 1) / group_threads), group_threads>>>(
          f, list, first, count);
      } else if (c < serial_class && !F::has_reduce && !F::lane_order) {
        // A long line of a kernel without a reduction is split over blocks.
        int split = long_split(c);
        split_kernel<F><<<(unsigned)(count * split), group_threads>>>(f, list, first, split);
      } else {
        heavy_kernel<F><<<(unsigned)count, group_threads>>>(f, list, first);
      }
      ++launches;
      first += count;
    }
  }

  template <class F>
  void fold_serial(const F& f, const int32_t* list, int64_t first, int64_t count)
  {
    if (count == 0) { return; }
    fold_serial_kernel<<<(unsigned)count, group_threads>>>(f, list, first);
    ++launches;
  }
};

void restore(device_run_t* run, bool scratch_too)
{
  for (const array_t& a : run->arrays) {
    if (a.role == 2 || (scratch_too && a.role == 0)) {
      check(cudaMemcpy(a.live, a.pristine, a.bytes, cudaMemcpyDeviceToDevice), "restore");
    }
  }
  check(cudaDeviceSynchronize(), "restore");
}

void ensure_candidates(device_run_t* run)
{
  if (run->cand_slots != 0) { return; }
  int64_t n         = 2 * run->slots;
  run->cand_slots   = n;
  run->scratch.key  = device_alloc<uint32_t>(n);
  run->scratch.skey = device_alloc<uint32_t>(n);
  run->scratch.perm = device_alloc<uint32_t>(n);
  run->scratch.val  = device_alloc<double>(n);
  run->scratch.raw  = device_alloc<double>(n);
  run->scratch.src  = device_alloc<int32_t>(n);
  run->iota         = device_alloc<uint32_t>(n);
  std::vector<uint32_t> host(n);
  for (int64_t i = 0; i < n; ++i) {
    host[i] = (uint32_t)i;
  }
  check(cudaMemcpy(run->iota, host.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice), "iota");
  size_t need = 0;
  check(
    cub::DeviceRadixSort::SortPairs(
      nullptr, need, run->scratch.key, run->scratch.skey, run->iota, run->scratch.perm, n, 0, 32),
    "size of the sort");
  if (need > run->temp_bytes) {
    cudaFree(run->temp);
    check(cudaMalloc(&run->temp, need), "cudaMalloc");
    run->temp_bytes = need;
  }
}

void run_form(cuda_exec_t& x,
              device_run_t* run,
              form_t form,
              const step_params_t& p,
              const step_input_t& in,
              bool keep_raw,
              step_status_t& status)
{
  const state_view_t& s   = run->view;
  const scratch_view_t& w = run->scratch;
  switch (form) {
    case form_t::prop_cols: prop_step_cols(x, s, w, p, in, status); break;
    case form_t::prop_sweep: prop_step_sweep(x, s, w, p, run->im->col_class_count, status); break;
    case form_t::prop_rows:
      prop_step_rows(x, s, w, p, in, run->im->col_class_count, keep_raw, status);
      break;
    case form_t::rows_cols:
      rows_step(x, s, w, p, in, false, run->im->col_class_count, status);
      break;
    case form_t::rows_sweep:
      rows_step(x, s, w, p, in, true, run->im->col_class_count, status);
      break;
    default: break;
  }
}

void download(device_run_t* run, image_t& out)
{
  int at = 0;
#define X(type, name, path, kind)                                                                  \
  if (kind != 1) {                                                                                 \
    out.name.resize(run->arrays[at].bytes / sizeof(type));                                         \
    check(cudaMemcpy(                                                                              \
            out.name.data(), run->arrays[at].live, run->arrays[at].bytes, cudaMemcpyDeviceToHost), \
          "download");                                                                             \
  }                                                                                                \
  ++at;
  GPRS_STEP_ARRAYS(X)
#undef X
}

void two(std::vector<double> v, double* out)
{
  if (v.empty()) { return; }
  std::sort(v.begin(), v.end());
  out[0] = v.front();
  out[1] = v[v.size() / 2];
}

}  // namespace

std::string device_description()
{
  int device = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  cudaDeviceProp prop;
  check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  int runtime = 0;
  check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
  char text[512];
  std::snprintf(text,
                sizeof(text),
                "%s, compute capability %d.%d, CUDA runtime %d, nvcc %d.%d.%d",
                prop.name,
                prop.major,
                prop.minor,
                runtime,
                __CUDACC_VER_MAJOR__,
                __CUDACC_VER_MINOR__,
                __CUDACC_VER_BUILD__);
  return text;
}

device_run_t* device_create(const image_t& im, double& seconds_upload)
{
  device_run_t* run = new device_run_t;
  run->im           = &im;
  run->slots        = im.csr_index.size();
  state_view_t& v   = run->view;
  v.nrows           = im.nrows;
  v.ncols           = im.ncols;
  v.tol             = im.tol;
  // Buffers first, then the upload, which is what is timed.
#define X(type, name, path, kind)                                                 \
  {                                                                               \
    array_t a;                                                                    \
    a.label    = #name;                                                           \
    a.bytes    = im.name.size() * sizeof(type);                                   \
    a.role     = kind;                                                            \
    a.live     = device_alloc<type>(im.name.size());                              \
    a.pristine = kind != 1 ? (void*)device_alloc<type>(im.name.size()) : nullptr; \
    v.path     = (type*)a.live;                                                   \
    run->arrays.push_back(a);                                                     \
  }
  GPRS_STEP_ARRAYS(X)
#undef X
  run->status             = device_alloc<step_status_t>(status_stripes);
  v.status                = run->status;
  run->sched_rows         = device_alloc<int32_t>(im.nrows);
  run->sched_cols         = device_alloc<int32_t>(im.ncols);
  run->selected           = device_alloc<int>(1);
  run->scratch.sched_rows = run->sched_rows;
  run->scratch.sched_cols = run->sched_cols;
  run->scratch.row_list   = device_alloc<int32_t>(im.nrows);
  run->scratch.col_list   = device_alloc<int32_t>(im.ncols);
  run->scratch.dirty_list = device_alloc<int32_t>(im.nrows);
  run->scratch.offset     = device_alloc<int64_t>((size_t)im.nrows + 1);
  run->scratch.key        = nullptr;
  run->scratch.val        = nullptr;
  run->scratch.src        = nullptr;
  run->scratch.raw        = nullptr;
  run->scratch.skey       = nullptr;
  run->scratch.perm       = nullptr;
  // Temporary storage of the library calls, for the largest input of each.
  size_t need = 0, most = 1 << 20;
  check(cub::DeviceSelect::If(nullptr,
                              need,
                              run->sched_rows,
                              run->scratch.row_list,
                              run->selected,
                              (int)im.nrows,
                              mask_pred_t{v.row_mask, 1}),
        "size of the selection");
  most = std::max(most, need);
  check(cub::DeviceSelect::If(nullptr,
                              need,
                              run->sched_cols,
                              run->scratch.col_list,
                              run->selected,
                              (int)im.ncols,
                              touch_pred_t{v.col_touch, 1}),
        "size of the selection");
  most = std::max(most, need);
  auto in =
    thrust::make_transform_iterator(run->scratch.row_list, twice_used_t{v.csr.used, v.row_alive});
  check(cub::DeviceScan::ExclusiveSum(nullptr, need, in, run->scratch.offset, (int)im.nrows),
        "size of the scan");
  most            = std::max(most, need);
  run->temp_bytes = 2 * most;
  check(cudaMalloc(&run->temp, run->temp_bytes), "cudaMalloc");
  check(cudaDeviceSynchronize(), "create");

  double begin = now();
  int at       = 0;
#define X(type, name, path, kind)                                                               \
  check(cudaMemcpy(                                                                             \
          run->arrays[at].live, im.name.data(), run->arrays[at].bytes, cudaMemcpyHostToDevice), \
        "upload");                                                                              \
  ++at;
  GPRS_STEP_ARRAYS(X)
#undef X
  check(
    cudaMemcpy(
      run->sched_rows, im.sched_rows.data(), im.nrows * sizeof(int32_t), cudaMemcpyHostToDevice),
    "upload");
  check(
    cudaMemcpy(
      run->sched_cols, im.sched_cols.data(), im.ncols * sizeof(int32_t), cudaMemcpyHostToDevice),
    "upload");
  check(cudaDeviceSynchronize(), "upload");
  seconds_upload = now() - begin;
  for (const array_t& a : run->arrays) {
    if (a.pristine) {
      check(cudaMemcpy(a.pristine, a.live, a.bytes, cudaMemcpyDeviceToDevice), "second copy");
    }
  }
  check(cudaDeviceSynchronize(), "second copy");
  return run;
}

void device_destroy(device_run_t* run)
{
  for (const array_t& a : run->arrays) {
    cudaFree(a.live);
    cudaFree(a.pristine);
  }
  cudaFree(run->status);
  cudaFree(run->sched_rows);
  cudaFree(run->sched_cols);
  cudaFree(run->selected);
  cudaFree(run->scratch.row_list);
  cudaFree(run->scratch.col_list);
  cudaFree(run->scratch.dirty_list);
  cudaFree(run->scratch.offset);
  cudaFree(run->scratch.key);
  cudaFree(run->scratch.skey);
  cudaFree(run->scratch.perm);
  cudaFree(run->scratch.val);
  cudaFree(run->scratch.raw);
  cudaFree(run->scratch.src);
  cudaFree(run->iota);
  cudaFree(run->temp);
  delete run;
}

void device_step(device_run_t* run,
                 form_t form,
                 int64_t small_lines,
                 const step_params_t& p,
                 const step_input_t& in,
                 step_status_t& status,
                 image_t& after_step,
                 image_t& after_fold)
{
  run->small_lines = small_lines;
  if (form == form_t::prop_rows) { ensure_candidates(run); }
  restore(run, true);
  cuda_exec_t x(run);
  x.begin();
  run_form(x, run, form, p, in, true, status);
  check(cudaDeviceSynchronize(), "step");
  check(cudaGetLastError(), "step");
  download(run, after_step);
  if (form == form_t::prop_rows) {
    int64_t n = 2 * in.listed_slots;
    after_step.key.resize(n);
    after_step.val.resize(n);
    after_step.raw.resize(n);
    after_step.src.resize(n);
    if (n > 0) {
      check(
        cudaMemcpy(
          after_step.key.data(), run->scratch.key, n * sizeof(uint32_t), cudaMemcpyDeviceToHost),
        "download");
      check(cudaMemcpy(
              after_step.val.data(), run->scratch.val, n * sizeof(double), cudaMemcpyDeviceToHost),
            "download");
      check(cudaMemcpy(
              after_step.raw.data(), run->scratch.raw, n * sizeof(double), cudaMemcpyDeviceToHost),
            "download");
      check(cudaMemcpy(
              after_step.src.data(), run->scratch.src, n * sizeof(int32_t), cudaMemcpyDeviceToHost),
            "download");
    }
  }
  bool ok = status.infeasible_row_key == 0 && status.infeasible_col_key == 0;
  if (ok) {
    fold_step(x, run->view, run->scratch, status.dirty_class);
    check(cudaDeviceSynchronize(), "fold");
    check(cudaGetLastError(), "fold");
  }
  after_fold = after_step;
  download(run, after_fold);
}

void device_time(device_run_t* run,
                 form_t form,
                 int64_t small_lines,
                 const step_params_t& p0,
                 const step_input_t& in,
                 int reps,
                 int profile_reps,
                 device_times_t& times)
{
  run->small_lines = small_lines;
  if (form == form_t::prop_rows) { ensure_candidates(run); }
  step_status_t first;
  bool have_first = false;
  for (int rep = 0; rep < reps + profile_reps; ++rep) {
    bool profile = rep >= reps;
    // Only the state is restored: the scratch of a step is valid for its step number alone.
    restore(run, false);
    step_params_t p = p0;
    p.step          = 16 + run->next_step++;
    cuda_exec_t x(run);
    x.profile = profile;
    step_status_t status;
    x.begin();
    double t0 = now();
    run_form(x, run, form, p, in, false, status);
    double t1       = now();
    times.launches  = x.launches;
    times.readbacks = x.readbacks;
    int before_fold = x.launches;
    bool ok         = status.infeasible_row_key == 0 && status.infeasible_col_key == 0;
    x.last          = now();
    double t2       = x.last;
    if (ok) { fold_step(x, run->view, run->scratch, status.dirty_class); }
    check(cudaDeviceSynchronize(), "fold");
    double t3           = now();
    times.fold_launches = x.launches - before_fold;
    check(cudaGetLastError(), "timed step");
    if (!have_first) {
      first      = status;
      have_first = true;
    } else if (std::memcmp(&first, &status, sizeof(step_status_t)) != 0) {
      std::fprintf(stderr,
                   "%s: the status record of repetition %d differs from the first\n",
                   form_name(form),
                   rep);
      std::abort();
    }
    if (profile) {
      for (int k = 0; k < n_parts; ++k) {
        times.part[k] += x.part_time[k];
      }
      ++times.profile_reps;
    } else {
      times.step.push_back(t1 - t0);
      times.fold.push_back(t3 - t2);
    }
  }
}

void device_handover(device_run_t* run, int reps, handover_t& out)
{
  out      = handover_t();
  out.reps = reps;
  std::vector<const array_t*> state;
  for (const array_t& a : run->arrays) {
    if (a.role != 0) {
      state.push_back(&a);
      out.bytes += a.bytes;
    }
  }
  out.arrays = state.size();
  std::vector<void*> pageable(state.size()), pinned(state.size());
  for (size_t k = 0; k < state.size(); ++k) {
    pageable[k] = std::malloc(state[k]->bytes + 1);
    std::memset(pageable[k], 0, state[k]->bytes + 1);
    check(cudaHostAlloc(&pinned[k], state[k]->bytes + 1, cudaHostAllocDefault), "cudaHostAlloc");
    std::memset(pinned[k], 0, state[k]->bytes + 1);
  }
  std::vector<double> down_pg, up_pg, down_pin, up_pin, down_pg_new, down_pin_new;
  for (int rep = 0; rep < reps; ++rep) {
    double t = now();
    for (size_t k = 0; k < state.size(); ++k) {
      check(cudaMemcpy(pageable[k], state[k]->live, state[k]->bytes, cudaMemcpyDeviceToHost),
            "down");
    }
    down_pg.push_back(now() - t);
    t = now();
    for (size_t k = 0; k < state.size(); ++k) {
      check(cudaMemcpy(state[k]->live, pageable[k], state[k]->bytes, cudaMemcpyHostToDevice), "up");
    }
    check(cudaDeviceSynchronize(), "up");
    up_pg.push_back(now() - t);
    t = now();
    for (size_t k = 0; k < state.size(); ++k) {
      check(cudaMemcpy(pinned[k], state[k]->live, state[k]->bytes, cudaMemcpyDeviceToHost), "down");
    }
    down_pin.push_back(now() - t);
    t = now();
    for (size_t k = 0; k < state.size(); ++k) {
      check(cudaMemcpy(state[k]->live, pinned[k], state[k]->bytes, cudaMemcpyHostToDevice), "up");
    }
    check(cudaDeviceSynchronize(), "up");
    up_pin.push_back(now() - t);
    // The host copy created inside the measured time.
    std::vector<void*> fresh(state.size());
    t = now();
    for (size_t k = 0; k < state.size(); ++k) {
      fresh[k] = std::malloc(state[k]->bytes + 1);
      check(cudaMemcpy(fresh[k], state[k]->live, state[k]->bytes, cudaMemcpyDeviceToHost), "down");
    }
    down_pg_new.push_back(now() - t);
    for (void* q : fresh) {
      std::free(q);
    }
    t = now();
    for (size_t k = 0; k < state.size(); ++k) {
      check(cudaHostAlloc(&fresh[k], state[k]->bytes + 1, cudaHostAllocDefault), "cudaHostAlloc");
      check(cudaMemcpy(fresh[k], state[k]->live, state[k]->bytes, cudaMemcpyDeviceToHost), "down");
    }
    down_pin_new.push_back(now() - t);
    for (void* q : fresh) {
      cudaFreeHost(q);
    }
  }
  for (size_t k = 0; k < state.size(); ++k) {
    std::free(pageable[k]);
    cudaFreeHost(pinned[k]);
  }
  two(down_pg, out.down_pageable);
  two(up_pg, out.up_pageable);
  two(down_pin, out.down_pinned);
  two(up_pin, out.up_pinned);
  two(down_pg_new, out.down_pageable_create);
  two(down_pin_new, out.down_pinned_create);
}

void device_mocks(int kernels, int reps, mocks_t& out)
{
  out         = mocks_t();
  out.kernels = kernels;
  out.reps    = reps;
  int* cells  = device_alloc<int>(kernels + 1);
  // The read-back of a step: all the stripes of its record.
  const size_t record_bytes = status_stripes * sizeof(step_status_t);
  step_status_t* record     = device_alloc<step_status_t>(status_stripes);
  check(cudaMemset(record, 0, record_bytes), "cudaMemset");
  step_status_t* landing = nullptr;
  check(cudaHostAlloc((void**)&landing, record_bytes, cudaHostAllocDefault), "cudaHostAlloc");
  std::vector<step_status_t> host_stripes(status_stripes);
  step_status_t* host_record = host_stripes.data();
  cudaStream_t stream;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");
  std::vector<double> launch_sync, launch_readback, step_launches, step_graph, step_params,
    instantiate, round_trip;
  for (int rep = 0; rep < reps + 5; ++rep) {
    double t = now();
    mock_kernel<<<1, group_threads, 0, stream>>>(cells, rep);
    check(cudaStreamSynchronize(stream), "mock");
    if (rep >= 5) { launch_sync.push_back(now() - t); }
    t = now();
    mock_kernel<<<1, group_threads, 0, stream>>>(cells, rep);
    check(cudaMemcpyAsync(host_record, record, record_bytes, cudaMemcpyDeviceToHost, stream),
          "mock");
    check(cudaStreamSynchronize(stream), "mock");
    if (rep >= 5) { launch_readback.push_back(now() - t); }
    t = now();
    for (int k = 0; k < kernels; ++k) {
      mock_kernel<<<1, group_threads, 0, stream>>>(cells + k, rep + k);
    }
    check(cudaMemcpyAsync(host_record, record, record_bytes, cudaMemcpyDeviceToHost, stream),
          "mock");
    check(cudaStreamSynchronize(stream), "mock");
    if (rep >= 5) { step_launches.push_back(now() - t); }
  }

  // The same step as a graph: the kernels in a chain and the copy of the record at its end.
  for (int build = 0; build < 3; ++build) {
    double t0 = now();
    cudaGraph_t graph;
    check(cudaGraphCreate(&graph, 0), "cudaGraphCreate");
    std::vector<cudaGraphNode_t> nodes(kernels);
    std::vector<int*> cell_arg(kernels);
    std::vector<int> value_arg(kernels);
    std::vector<void*> args(2 * kernels);
    for (int k = 0; k < kernels; ++k) {
      cell_arg[k]     = cells + k;
      value_arg[k]    = k;
      args[2 * k]     = &cell_arg[k];
      args[2 * k + 1] = &value_arg[k];
      cudaKernelNodeParams params;
      std::memset(&params, 0, sizeof(params));
      params.func           = (void*)mock_kernel;
      params.gridDim        = dim3(1, 1, 1);
      params.blockDim       = dim3(group_threads, 1, 1);
      params.sharedMemBytes = 0;
      params.kernelParams   = &args[2 * k];
      params.extra          = nullptr;
      check(cudaGraphAddKernelNode(
              &nodes[k], graph, k > 0 ? &nodes[k - 1] : nullptr, k > 0 ? 1 : 0, &params),
            "cudaGraphAddKernelNode");
    }
    cudaGraphNode_t copy;
    check(cudaGraphAddMemcpyNode1D(&copy,
                                   graph,
                                   &nodes[kernels - 1],
                                   1,
                                   landing,
                                   record,
                                   record_bytes,
                                   cudaMemcpyDeviceToHost),
          "cudaGraphAddMemcpyNode1D");
    cudaGraphExec_t exec;
    check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
    instantiate.push_back(now() - t0);
    if (build == 2) {
      for (int rep = 0; rep < reps + 5; ++rep) {
        double t = now();
        check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
        check(cudaStreamSynchronize(stream), "graph");
        if (rep >= 5) { step_graph.push_back(now() - t); }
      }
      for (int rep = 0; rep < reps + 5; ++rep) {
        double t = now();
        for (int k = 0; k < kernels; ++k) {
          value_arg[k] = rep + k;
          cudaKernelNodeParams params;
          std::memset(&params, 0, sizeof(params));
          params.func           = (void*)mock_kernel;
          params.gridDim        = dim3(1 + (rep & 1), 1, 1);
          params.blockDim       = dim3(group_threads, 1, 1);
          params.sharedMemBytes = 0;
          params.kernelParams   = &args[2 * k];
          params.extra          = nullptr;
          check(cudaGraphExecKernelNodeSetParams(exec, nodes[k], &params), "new node parameters");
        }
        check(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
        check(cudaStreamSynchronize(stream), "graph");
        if (rep >= 5) { step_params.push_back(now() - t); }
      }
    }
    check(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy");
    check(cudaGraphDestroy(graph), "cudaGraphDestroy");
  }

  // A kernel that stays resident and takes commands from memory that host and device share.
  volatile int* words = nullptr;
  int* device_words   = nullptr;
  check(cudaHostAlloc((void**)&words, 2 * sizeof(int), cudaHostAllocMapped), "cudaHostAlloc");
  check(cudaHostGetDevicePointer((void**)&device_words, (void*)words, 0),
        "cudaHostGetDevicePointer");
  words[0] = 0;
  words[1] = 0;
  resident_kernel<<<1, 1, 0, stream>>>(device_words, device_words + 1, 200000000ll);
  out.persistent_ok = true;
  for (int rep = 1; rep <= reps + 5 && out.persistent_ok; ++rep) {
    double t = now();
    words[0] = rep;
    while (words[1] != rep) {
      if (now() - t > 2.) {
        out.persistent_ok = false;
        break;
      }
    }
    if (rep > 5 && out.persistent_ok) { round_trip.push_back(now() - t); }
  }
  words[0] = -1;
  check(cudaStreamSynchronize(stream), "resident kernel");
  cudaFreeHost((void*)words);
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");

  two(launch_sync, out.launch_sync);
  two(launch_readback, out.launch_readback);
  two(step_launches, out.step_launches);
  two(step_graph, out.step_graph);
  two(step_params, out.step_graph_params);
  two(instantiate, out.graph_instantiate);
  two(round_trip, out.persistent_round_trip);
  cudaFree(cells);
  cudaFree(record);
  cudaFreeHost(landing);
}

}  // namespace dsteps
}  // namespace gprs
