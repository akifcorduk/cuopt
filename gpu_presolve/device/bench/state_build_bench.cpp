/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Times the device state build (build_state on a device context) against the host constructor
// and compares every array of every device run with the host state bit for bit. By default the
// device builds the eight arrays it has built since M1 (the column store and the locks);
// --groups takes any set of the groups of built_group. Also times one cusparseSpMV against a
// host loop.
//
// usage: state_build_bench <model.csr> <out.json> [options]
//   --reps n            timed device runs per variant (default 5 below 5e7 nonzeros, else 3)
//   --host-reps n       host runs (default 5)
//   --transposes a,b    of cusparse, radix_sort, scatter_sort (default all)
//   --host-arrays a,b   of zero_filled, prefault, untouched, locked (default all): how the host
//                       arrays of the pinned path are made
//   --memory-path p     pinned (default) or managed
//   --huge-pages        the host arrays on huge pages on request (not with locked)
//   --groups mask       the groups the device delivers (default 3: the eight arrays)
//   --one-block         one device allocation per build
//   --wide              64-bit positions in the two sorts
//   --reverse-rows      check only: the entries of every row in decreasing column order, the
//                       eight arrays against the host loop of reference.hpp, nothing is timed
//   --fault kind        reverse_column, drop_lock, singleton_plus_one, fold_merge_order or
//                       fill_wrong_constant: the device result is made wrong on purpose
//                       (fault_t), so the tool must report a difference and return 3
//   --fault-run k       the fault in one run only: -1 the untimed run, 0.. a timed run
//   --no-spmv
// Every device variant runs once untimed first (outputs poisoned, device memory sampled), then
// the timed runs. A run is the columns of the build report (section 3.7 of the M2 spec):
// upload, device allocation, device, device freeing, download and landing, their sum, and
// beside it the seconds of giving the host arrays back. "best" is the run with the smallest
// sum. These are the times of a build in a process that has built before: what the first build
// of a process costs, which is the one a presolve call gets, is measured by the two modes below.
// The seconds of the context are reported once and are in no run.
//
//   --cold              one variant (--transposes x --host-arrays y), nothing before it but the
//                       context and one small allocation and transfer each way: the first
//                       build of the process, then a second one.
//   --cold-host         the host loop of the derived arrays as the first work of the process,
//                       then --host-reps - 1 more runs
// Both print one JSON line to stdout; <out.json> is not written (pass "-").

#include "reference.hpp"
#include "spmv_ones.hpp"

#include <gprs/device/state_build.hpp>
#include <gprs/io.hpp>
#include <gprs/state.hpp>

#include <cuda_runtime.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace gprs::device;

namespace {

double seconds_since(std::chrono::steady_clock::time_point start)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

struct memory_sampler_t {
  std::atomic<bool> stop{false};
  size_t peak     = 0;
  int64_t samples = 0;
  std::thread thread;

  void start(const context_t& context)
  {
    thread = std::thread([this, &context] {
      while (!stop) {
        peak = std::max(peak, context.device_used_bytes());
        ++samples;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    });
  }

  void finish()
  {
    stop = true;
    thread.join();
  }
};

// The columns of one build, in the order of "run_columns".
struct run_t {
  gprs::state_build_report_t report;
  double release_seconds = 0;  // giving the host arrays back, after the build

  double total_seconds() const
  {
    return report.seconds_upload + report.seconds_device_alloc + report.seconds_device +
           report.seconds_device_free + report.seconds_download + report.seconds_landing;
  }
};

struct variant_t {
  transpose_t transpose;
  gprs::host_arrays_t host_arrays;
  std::vector<run_t> runs;
  int best         = 0;
  int runs_checked = 0;
  int runs_equal   = 0;
  // Of the first run that differs, or of the last run.
  std::vector<array_check_t> checks;
  size_t sampled_bytes   = 0;
  int64_t samples        = 0;
  double untimed_seconds = 0;
};

struct spmv_t {
  bool deterministic;
  spmv_timing_t timing;
  int64_t rows_different = 0;
  double max_difference  = 0;
};

std::string first_line(const char* path)
{
  std::ifstream file(path);
  std::string line;
  std::getline(file, line);
  return line;
}

std::string loadavg() { return first_line("/proc/loadavg"); }

std::vector<std::string> split(const std::string& text)
{
  std::vector<std::string> parts;
  size_t begin = 0;
  while (begin <= text.size()) {
    size_t end = text.find(',', begin);
    if (end == std::string::npos) { end = text.size(); }
    parts.push_back(text.substr(begin, end - begin));
    begin = end + 1;
  }
  return parts;
}

void print_run(FILE* out, const run_t& r)
{
  fprintf(out,
          "[%.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f, %.6f]",
          r.report.seconds_upload,
          r.report.seconds_device_alloc,
          r.report.seconds_device,
          r.report.seconds_device_free,
          r.report.seconds_download,
          r.report.seconds_landing,
          r.total_seconds(),
          r.release_seconds);
}

void print_runs(FILE* out, const std::vector<double>& runs)
{
  fprintf(out, "[");
  for (size_t k = 0; k < runs.size(); ++k) {
    fprintf(out, "%s%.6f", k ? ", " : "", runs[k]);
  }
  fprintf(out, "]");
}

double minimum(const std::vector<double>& runs)
{
  return *std::min_element(runs.begin(), runs.end());
}

// The mean number of busy CPUs, among those this process may run on, since the constructor;
// this process is one of them while it computes. The load average of the node says nothing
// about the CPUs of the container.
struct cpu_busy_t {
  cpu_set_t allowed;
  double ticks_begin;
  std::chrono::steady_clock::time_point begin;

  cpu_busy_t()
  {
    sched_getaffinity(0, sizeof(allowed), &allowed);
    ticks_begin = ticks();
    begin       = std::chrono::steady_clock::now();
  }

  // user + nice + system + irq + softirq + steal of the allowed CPUs.
  double ticks() const
  {
    std::ifstream file("/proc/stat");
    std::string line;
    double sum = 0;
    while (std::getline(file, line)) {
      int cpu;
      // "cpu " is the sum over all CPUs.
      if (line.size() < 4 || line[3] == ' ' || sscanf(line.c_str(), "cpu%d", &cpu) != 1 ||
          !CPU_ISSET(cpu, &allowed)) {
        continue;
      }
      std::istringstream fields(line.substr(line.find(' ')));
      double t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (double& field : t) {
        fields >> field;
      }
      sum += t[0] + t[1] + t[2] + t[5] + t[6] + t[7];
    }
    return sum;
  }

  int allowed_cpus() const { return CPU_COUNT(&allowed); }

  double mean() const
  {
    return (ticks() - ticks_begin) / (seconds_since(begin) * sysconf(_SC_CLK_TCK));
  }
};

#define CUDA_CHECK(call)                                                                       \
  do {                                                                                         \
    cudaError_t cuda_status_ = (call);                                                         \
    if (cuda_status_ != cudaSuccess) {                                                         \
      fprintf(stderr, "state_build_bench: %s: %s\n", #call, cudaGetErrorString(cuda_status_)); \
      abort();                                                                                 \
    }                                                                                          \
  } while (0)

// What a process that has used CUDA before has behind it when it comes to the presolve: device
// memory and a transfer each way. Nothing of the device library is touched.
double prewarm()
{
  auto start = std::chrono::steady_clock::now();
  std::vector<char> host(1 << 20, 1);
  void* device;
  CUDA_CHECK(cudaMalloc(&device, host.size()));
  CUDA_CHECK(cudaMemcpy(device, host.data(), host.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(host.data(), device, host.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(device));
  return seconds_since(start);
}

void print_system(FILE* out, const cpu_busy_t& busy)
{
  const char* tunables = std::getenv("GLIBC_TUNABLES");
  fprintf(out,
          "\"loadavg\": \"%s\", \"cpus_allowed\": %d, \"cpus_busy_mean\": %.2f, "
          "\"glibc_tunables\": \"%s\"",
          loadavg().c_str(),
          busy.allowed_cpus(),
          busy.mean(),
          tunables ? tunables : "");
}

// What is built and how, the same for every variant of a process.
struct setup_t {
  gprs::state_options_t options;
  build_variants_t variants;
  // The reference of a model whose rows are not sorted: the eight arrays of the host loop.
  const state_arrays_t* host_loop = nullptr;
  const gprs::state_t* state      = nullptr;
};

// One build on the resource of the path, with the hint of a presolve call. The arrays are
// compared while they live and are given back inside a timed interval.
bool build_once(context_t& context,
                const gprs::model_t& model,
                const setup_t& setup,
                run_t& run,
                std::vector<array_check_t>& checks)
{
  gprs::tolerances_t tol;
  gprs::memory_resource_t& memory =
    context.memory(setup.options.memory_path).host_arrays(setup.options);
  bool built;
  std::chrono::steady_clock::time_point release_begin;
  {
    memory.reserve(gprs::state_array_bytes(model.nrows, model.ncols, model.nnz()));
    gprs::built_arrays_t out(memory);
    run.report = gprs::state_build_report_t();
    built      = build_state(context, model, tol, setup.options, setup.variants, out, run.report);
    memory.reserve(0);
    if (built) {
      checks = setup.host_loop != nullptr
                 ? check_arrays(reference_of(out), reference_of(*setup.host_loop))
                 : check_built(out, *setup.state, out.groups);
    }
    release_begin = std::chrono::steady_clock::now();
  }
  run.release_seconds = seconds_since(release_begin);
  return built;
}

int run_cold_host(const gprs::model_t& model, const std::string& instance, int host_reps)
{
  cpu_busy_t busy;
  std::vector<double> derived_runs;
  state_arrays_t derived;
  for (int k = 0; k < host_reps; ++k) {
    derived    = state_arrays_t();
    auto start = std::chrono::steady_clock::now();
    host_derived_arrays(model, derived);
    derived_runs.push_back(seconds_since(start));
  }
  gprs::tolerances_t tol;
  auto start = std::chrono::steady_clock::now();
  gprs::state_t st(model, tol);
  double build_seconds = seconds_since(start);
  bool equal           = all_equal(check_arrays(reference_of(derived), reference_of(st)));

  printf(
    "{\"mode\": \"cold_host\", \"instance\": \"%s\", \"rows\": %d, \"cols\": %d, "
    "\"nnz\": %lld, ",
    instance.c_str(),
    model.nrows,
    model.ncols,
    (long long)model.nnz());
  print_system(stdout, busy);
  printf(", \"derived_arrays_first_seconds\": %.6f, \"derived_arrays_runs\": ", derived_runs[0]);
  print_runs(stdout, derived_runs);
  printf(", \"state_build_after_seconds\": %.6f, \"derived_arrays_equal_state\": %s}\n",
         build_seconds,
         equal ? "true" : "false");
  return equal ? 0 : 3;
}

int run_cold_device(const gprs::model_t& model, const std::string& instance, setup_t setup)
{
  cpu_busy_t busy;
  context_t context;
  double prewarm_seconds = prewarm();
  gprs::tolerances_t tol;
  // The reference is built after the two builds, so that nothing of the host precedes them:
  // the arrays of both builds are kept until then.
  gprs::memory_resource_t& memory =
    context.memory(setup.options.memory_path).host_arrays(setup.options);
  std::vector<std::unique_ptr<gprs::built_arrays_t>> out;
  run_t run[2];
  for (int k = 0; k < 2; ++k) {
    out.emplace_back(new gprs::built_arrays_t(memory));
    memory.reserve(gprs::state_array_bytes(model.nrows, model.ncols, model.nnz()));
    bool built =
      build_state(context, model, tol, setup.options, setup.variants, *out[k], run[k].report);
    memory.reserve(0);
    if (!built) {
      fprintf(stderr,
              "state_build_bench: the device build of %s fell back: %s\n",
              instance.c_str(),
              name(run[k].report.fallback));
      return 1;
    }
  }

  gprs::state_t st(model, tol);
  bool equal[2];
  for (int k = 0; k < 2; ++k) {
    equal[k] = all_equal(check_built(*out[k], st, out[k]->groups));
  }
  out.clear();

  const context_info_t& info = context.info();
  printf(
    "{\"mode\": \"cold\", \"instance\": \"%s\", \"rows\": %d, \"cols\": %d, \"nnz\": %lld, "
    "\"transpose\": \"%s\", \"host_arrays\": \"%s\", \"memory_path\": \"%s\", \"groups\": %u, ",
    instance.c_str(),
    model.nrows,
    model.ncols,
    (long long)model.nnz(),
    name(setup.variants.transpose),
    name(setup.options.host_arrays),
    name(run[0].report.memory_path),
    setup.variants.groups);
  print_system(stdout, busy);
  printf(
    ", \"cuda_context_seconds\": %.6f, \"cusparse_create_seconds\": %.6f, "
    "\"prewarm_seconds\": %.6f, \"first\": ",
    info.context_seconds,
    info.cusparse_seconds,
    prewarm_seconds);
  print_run(stdout, run[0]);
  printf(", \"second\": ");
  print_run(stdout, run[1]);
  printf(
    ", \"first_call_seconds\": %.6f, \"second_call_seconds\": %.6f, "
    "\"first_equal\": %s, \"second_equal\": %s}\n",
    run[0].total_seconds() + info.cusparse_seconds,
    run[1].total_seconds(),
    equal[0] ? "true" : "false",
    equal[1] ? "true" : "false");
  return equal[0] && equal[1] ? 0 : 3;
}

const char* fault_name(fault_t fault)
{
  switch (fault) {
    case fault_t::none: return "none";
    case fault_t::reverse_column: return "reverse_column";
    case fault_t::drop_lock: return "drop_lock";
    case fault_t::singleton_plus_one: return "singleton_plus_one";
    case fault_t::fold_merge_order: return "fold_merge_order";
    case fault_t::fill_wrong_constant: return "fill_wrong_constant";
  }
  return "";
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    fprintf(stderr, "usage: state_build_bench <model.csr> <out.json> [options]\n");
    return 2;
  }
  std::string path = argv[1];
  int reps = 0, host_reps = 0;
  bool reverse_rows = false, with_spmv = true;
  bool cold = false, cold_host = false;
  int fault_run = -2;
  fault_t fault = fault_t::none;
  setup_t setup;
  setup.options.memory_path           = gprs::memory_path_t::pinned;
  setup.variants.groups               = gprs::built_group::column_store | gprs::built_group::locks;
  std::vector<transpose_t> transposes = {
    transpose_t::cusparse, transpose_t::radix_sort, transpose_t::scatter_sort};
  std::vector<gprs::host_arrays_t> host_arrays = {gprs::host_arrays_t::zero_filled,
                                                  gprs::host_arrays_t::prefault,
                                                  gprs::host_arrays_t::untouched,
                                                  gprs::host_arrays_t::locked};
  bool host_arrays_given                       = false;
  for (int k = 3; k < argc; ++k) {
    std::string arg = argv[k];
    if (arg == "--reps") {
      reps = std::atoi(argv[++k]);
    } else if (arg == "--host-reps") {
      host_reps = std::atoi(argv[++k]);
    } else if (arg == "--wide") {
      setup.variants.wide_positions = true;
    } else if (arg == "--one-block") {
      setup.variants.device_blocks = device_blocks_t::one_block;
    } else if (arg == "--huge-pages") {
      setup.options.huge_pages = true;
    } else if (arg == "--groups") {
      setup.variants.groups = (uint32_t)std::atoi(argv[++k]);
      // Groups 5 and 6 are the device's only in this position of the host part.
      setup.variants.host_part = host_part_t::device;
    } else if (arg == "--memory-path") {
      std::string value = argv[++k];
      if (value != "pinned" && value != "managed") {
        fprintf(stderr, "state_build_bench: unknown memory path %s\n", value.c_str());
        return 2;
      }
      setup.options.memory_path =
        value == "managed" ? gprs::memory_path_t::managed : gprs::memory_path_t::pinned;
    } else if (arg == "--reverse-rows") {
      reverse_rows = true;
    } else if (arg == "--no-spmv") {
      with_spmv = false;
    } else if (arg == "--cold") {
      cold = true;
    } else if (arg == "--cold-host") {
      cold_host = true;
    } else if (arg == "--fault") {
      std::string kind = argv[++k];
      for (fault_t f : {fault_t::reverse_column,
                        fault_t::drop_lock,
                        fault_t::singleton_plus_one,
                        fault_t::fold_merge_order,
                        fault_t::fill_wrong_constant}) {
        if (kind == fault_name(f)) { fault = f; }
      }
      if (fault == fault_t::none) {
        fprintf(stderr, "state_build_bench: unknown fault %s\n", kind.c_str());
        return 2;
      }
    } else if (arg == "--fault-run") {
      fault_run = std::atoi(argv[++k]);
    } else if (arg == "--transposes") {
      transposes.clear();
      for (const std::string& part : split(argv[++k])) {
        for (transpose_t t :
             {transpose_t::cusparse, transpose_t::radix_sort, transpose_t::scatter_sort}) {
          if (part == name(t)) { transposes.push_back(t); }
        }
      }
    } else if (arg == "--host-arrays") {
      host_arrays.clear();
      host_arrays_given = true;
      for (const std::string& part : split(argv[++k])) {
        for (gprs::host_arrays_t h : {gprs::host_arrays_t::zero_filled,
                                      gprs::host_arrays_t::prefault,
                                      gprs::host_arrays_t::untouched,
                                      gprs::host_arrays_t::locked}) {
          if (part == name(h)) { host_arrays.push_back(h); }
        }
      }
    } else {
      fprintf(stderr, "state_build_bench: unknown option %s\n", arg.c_str());
      return 2;
    }
  }
  // Huge pages have no effect on page-locked arrays, and the option has none on the managed
  // path: no variant is run whose name would say more than it does.
  if (setup.options.huge_pages) {
    host_arrays.erase(
      std::remove(host_arrays.begin(), host_arrays.end(), gprs::host_arrays_t::locked),
      host_arrays.end());
  }
  if (setup.options.memory_path == gprs::memory_path_t::managed && !host_arrays_given) {
    host_arrays = {gprs::host_arrays_t::zero_filled};
  }
  if (transposes.empty() || host_arrays.empty()) {
    fprintf(stderr, "state_build_bench: no variant is left to run\n");
    return 2;
  }

  gprs::model_t model;
  std::string error;
  auto start = std::chrono::steady_clock::now();
  if (!gprs::read_csr_dump(path, model, error)) {
    fprintf(stderr, "state_build_bench: %s\n", error.c_str());
    return 1;
  }
  double read_seconds = seconds_since(start);
  int64_t nnz         = model.nnz();
  if (reps == 0) { reps = nnz < 50000000 ? 5 : 3; }
  if (host_reps == 0) { host_reps = 5; }
  if (reverse_rows) {
    for (int32_t i = 0; i < model.nrows; ++i) {
      std::reverse(model.col_index.begin() + model.row_start[i],
                   model.col_index.begin() + model.row_start[i + 1]);
      std::reverse(model.value.begin() + model.row_start[i],
                   model.value.begin() + model.row_start[i + 1]);
    }
    reps                  = 1;
    host_reps             = 1;
    with_spmv             = false;
    setup.variants.groups = gprs::built_group::column_store | gprs::built_group::locks;
  }
  std::string instance = path.substr(path.find_last_of('/') + 1);
  instance             = instance.substr(0, instance.rfind(".csr"));
  if (cold_host) { return run_cold_host(model, instance, host_reps); }
  if (cold) {
    if (transposes.size() != 1 || host_arrays.size() != 1) {
      fprintf(stderr, "state_build_bench: --cold takes one transpose and one host_arrays\n");
      return 2;
    }
    setup.variants.transpose  = transposes[0];
    setup.options.host_arrays = host_arrays[0];
    return run_cold_device(model, instance, setup);
  }
  std::string load_start = loadavg();
  cpu_busy_t busy;
  fprintf(stderr,
          "%s: %d rows, %d columns, %lld nonzeros, read in %.2f s\n",
          instance.c_str(),
          model.nrows,
          model.ncols,
          (long long)nnz,
          read_seconds);

  // Host: the constructor and the fold as state_build_probe times them, then the derived arrays
  // alone.
  std::unique_ptr<gprs::state_t> st;
  std::vector<double> build_runs, fold_runs, derived_runs;
  double checksum = 0;
  if (!reverse_rows) {
    gprs::tolerances_t tol;
    for (int k = 0; k < host_reps; ++k) {
      st.reset();
      start = std::chrono::steady_clock::now();
      st    = std::make_unique<gprs::state_t>(model, tol);
      build_runs.push_back(seconds_since(start));

      start = std::chrono::steady_clock::now();
      gprs::side_sum_t low, high;
      double sum = 0;
      for (int32_t i = 0; i < st->nrows; ++i) {
        st->fold_row_activity(i, low, high);
        sum += low.sum.hi + high.sum.hi;
      }
      fold_runs.push_back(seconds_since(start));
      checksum = sum;
    }
  }
  state_arrays_t derived;
  for (int k = 0; k < host_reps; ++k) {
    derived = state_arrays_t();
    start   = std::chrono::steady_clock::now();
    host_derived_arrays(model, derived);
    derived_runs.push_back(seconds_since(start));
  }
  bool derived_equals_state = true;
  if (!reverse_rows) {
    derived_equals_state = all_equal(check_arrays(reference_of(derived), reference_of(*st)));
    derived              = state_arrays_t();
    setup.state          = st.get();
  } else {
    setup.host_loop = &derived;
  }
  fprintf(stderr, "host done, load %s\n", loadavg().c_str());

  context_t context;
  gprs::memory_path_t resolved = context.resolve(setup.options.memory_path);

  std::vector<variant_t> variants;
  for (gprs::host_arrays_t host : host_arrays) {
    for (transpose_t transpose : transposes) {
      variant_t v;
      v.transpose               = transpose;
      v.host_arrays             = host;
      setup.variants.transpose  = transpose;
      setup.options.host_arrays = host;
      for (int k = -1; k < reps; ++k) {
        run_t run;
        std::vector<array_check_t> checks;
        setup.variants.fault  = fault_run == -2 || fault_run == k ? fault : fault_t::none;
        setup.variants.poison = k < 0;
        bool built;
        if (k < 0) {
          size_t baseline = context.device_used_bytes();
          memory_sampler_t sampler;
          sampler.start(context);
          start             = std::chrono::steady_clock::now();
          built             = build_once(context, model, setup, run, checks);
          v.untimed_seconds = seconds_since(start);
          sampler.finish();
          v.sampled_bytes = sampler.peak > baseline ? sampler.peak - baseline : 0;
          v.samples       = sampler.samples;
        } else {
          built = build_once(context, model, setup, run, checks);
          v.runs.push_back(run);
          if (run.total_seconds() < v.runs[v.best].total_seconds()) { v.best = k; }
        }
        if (!built) {
          fprintf(stderr,
                  "state_build_bench: the device build fell back: %s\n",
                  name(run.report.fallback));
          return 1;
        }
        bool equal = all_equal(checks);
        if (v.runs_equal == v.runs_checked) { v.checks = checks; }
        ++v.runs_checked;
        v.runs_equal += equal;
      }
      fprintf(stderr,
              "%s %s: total %.4f s, %d of %d runs equal\n",
              name(transpose),
              name(host),
              v.runs[v.best].total_seconds(),
              v.runs_equal,
              v.runs_checked);
      variants.push_back(v);
    }
  }

  std::vector<spmv_t> spmvs;
  std::vector<double> host_product_runs;
  if (with_spmv) {
    std::vector<double> x(model.ncols, 1.), host_product(model.nrows);
    for (int k = 0; k < host_reps; ++k) {
      start = std::chrono::steady_clock::now();
      for (int32_t i = 0; i < model.nrows; ++i) {
        double sum = 0;
        for (int64_t e = model.row_start[i]; e < model.row_start[i + 1]; ++e) {
          sum += model.value[e] * x[model.col_index[e]];
        }
        host_product[i] = sum;
      }
      host_product_runs.push_back(seconds_since(start));
    }
    for (bool deterministic : {false, true}) {
      spmv_t r;
      r.deterministic = deterministic;
      std::vector<double> product;
      spmv_ones(context, model, 10, deterministic, product, r.timing);
      for (int32_t i = 0; i < model.nrows; ++i) {
        if (memcmp(&product[i], &host_product[i], sizeof(double)) != 0) {
          ++r.rows_different;
          r.max_difference = std::max(r.max_difference, std::fabs(product[i] - host_product[i]));
        }
      }
      spmvs.push_back(r);
    }
  }
  std::string load_end       = loadavg();
  double cpus_busy           = busy.mean();
  const char* tunables       = std::getenv("GLIBC_TUNABLES");
  const context_info_t& info = context.info();
  bool every_run_equal       = true;

  FILE* out = fopen(argv[2], "w");
  if (!out) {
    fprintf(stderr, "state_build_bench: cannot write %s\n", argv[2]);
    return 1;
  }
  fprintf(out, "{\n  \"tool\": \"state_build_bench\",\n");
  fprintf(out, "  \"instance\": \"%s\",\n  \"file\": \"%s\",\n", instance.c_str(), path.c_str());
  fprintf(out,
          "  \"rows\": %d,\n  \"cols\": %d,\n  \"nnz\": %lld,\n",
          model.nrows,
          model.ncols,
          (long long)nnz);
  fprintf(out,
          "  \"mode\": \"%s\",\n  \"memory_path\": \"%s\",\n  \"groups\": %u,\n  "
          "\"device_blocks\": \"%s\",\n  \"huge_pages\": %s,\n  \"wide_positions\": %s,\n",
          reverse_rows ? "reverse_rows_check" : "timing",
          name(resolved),
          setup.variants.groups,
          setup.variants.device_blocks == device_blocks_t::one_block ? "one_block" : "per_array",
          setup.options.huge_pages ? "true" : "false",
          setup.variants.wide_positions ? "true" : "false");
  fprintf(out,
          "  \"system\": {\"gpu\": \"%s\", \"gpu_memory_bytes\": %zu, \"cuda_runtime\": %d, "
          "\"cusparse\": %d, \"cub\": %d, \"direct_managed_access\": %s, "
          "\"loadavg_start\": \"%s\", \"loadavg_end\": \"%s\", "
          "\"cpus_allowed\": %d, \"cpus_busy_mean\": %.2f, "
          "\"transparent_hugepage\": \"%s\", \"glibc_tunables\": \"%s\"},\n",
          info.gpu_name.c_str(),
          info.gpu_memory_bytes,
          info.cuda_runtime_version,
          info.cusparse_version,
          info.cub_version,
          info.direct_managed_access ? "true" : "false",
          load_start.c_str(),
          load_end.c_str(),
          busy.allowed_cpus(),
          cpus_busy,
          first_line("/sys/kernel/mm/transparent_hugepage/enabled").c_str(),
          tunables ? tunables : "");
  if (fault != fault_t::none) {
    fprintf(out,
            "  \"fault\": {\"kind\": \"%s\", \"run\": \"%s\"},\n",
            fault_name(fault),
            fault_run == -2 ? "every" : std::to_string(fault_run).c_str());
  }
  fprintf(out,
          "  \"once\": {\"cuda_context_seconds\": %.6f, \"cusparse_create_seconds\": %.6f},\n",
          info.context_seconds,
          info.cusparse_seconds);
  fprintf(out,
          "  \"run_columns\": [\"upload_seconds\", \"device_alloc_seconds\", \"device_seconds\", "
          "\"device_free_seconds\", \"download_seconds\", \"landing_seconds\", "
          "\"total_seconds\", \"release_seconds\"],\n");
  fprintf(out, "  \"host\": {\"repetitions\": %d", host_reps);
  if (!reverse_rows) {
    double build = minimum(build_runs), fold = minimum(fold_runs);
    fprintf(out,
            ", \"state_build_seconds\": %.6f, \"fold_all_rows_seconds\": %.6f, "
            "\"build_without_fold_seconds\": %.6f, \"checksum\": %.17g, "
            "\"derived_arrays_equal_state\": %s, \"state_build_runs\": ",
            build,
            fold,
            build - fold,
            checksum,
            derived_equals_state ? "true" : "false");
    print_runs(out, build_runs);
    fprintf(out, ", \"fold_all_rows_runs\": ");
    print_runs(out, fold_runs);
  }
  fprintf(
    out, ", \"derived_arrays_seconds\": %.6f, \"derived_arrays_runs\": ", minimum(derived_runs));
  print_runs(out, derived_runs);
  fprintf(out, "},\n  \"variants\": [\n");
  for (size_t k = 0; k < variants.size(); ++k) {
    const variant_t& v                      = variants[k];
    const gprs::state_build_report_t& first = v.runs[0].report;
    every_run_equal                         = every_run_equal && v.runs_equal == v.runs_checked;
    fprintf(out,
            "    {\"transpose\": \"%s\", \"host_arrays\": \"%s\", \"repetitions\": %d, \"best\": ",
            name(v.transpose),
            name(v.host_arrays),
            reps);
    print_run(out, v.runs[v.best]);
    fprintf(out, ",\n     \"runs\": [");
    for (size_t r = 0; r < v.runs.size(); ++r) {
      fprintf(out, "%s", r ? ", " : "");
      print_run(out, v.runs[r]);
    }
    fprintf(out,
            "],\n     \"device_bytes_peak\": %lld, \"device_bytes_planned\": %lld, "
            "\"device_bytes_sampled_peak\": %zu, \"memory_samples\": %lld, "
            "\"library_bytes\": %lld, \"host_bytes\": %lld, \"bytes_uploaded\": %lld, "
            "\"bytes_downloaded\": %lld, \"untimed_run_seconds\": %.6f,\n"
            "     \"runs_checked\": %d, \"runs_equal\": %d, \"bit_equal\": %s, "
            "\"arrays_different\": {",
            (long long)first.device_bytes_peak,
            (long long)first.device_bytes_planned,
            v.sampled_bytes,
            (long long)v.samples,
            (long long)first.library_bytes,
            (long long)first.host_bytes,
            (long long)first.bytes_uploaded,
            (long long)first.bytes_downloaded,
            v.untimed_seconds,
            v.runs_checked,
            v.runs_equal,
            v.runs_equal == v.runs_checked ? "true" : "false");
    const char* separator = "";
    for (const array_check_t& check : v.checks) {
      if (check.different == 0 && check.nans == 0) { continue; }
      fprintf(out,
              "%s\"%s\": {\"different\": %lld, \"first\": %lld, \"nan\": %lld}",
              separator,
              check.name,
              (long long)check.different,
              (long long)check.first,
              (long long)check.nans);
      separator = ", ";
    }
    fprintf(out, "}}%s\n", k + 1 < variants.size() ? "," : "");
  }
  fprintf(out, "  ],\n  \"every_run_bit_equal\": %s", every_run_equal ? "true" : "false");
  if (with_spmv) {
    fprintf(out,
            ",\n  \"spmv_ones\": {\"host_loop_seconds\": %.6f, \"host_loop_runs\": ",
            minimum(host_product_runs));
    print_runs(out, host_product_runs);
    fprintf(out, ", \"cusparse\": [");
    for (size_t k = 0; k < spmvs.size(); ++k) {
      const spmv_t& r = spmvs[k];
      fprintf(out,
              "%s\n    {\"algorithm\": \"%s\", \"repetitions\": %d, \"spmv_seconds\": %.6f, "
              "\"first_spmv_seconds\": %.6f, \"upload_seconds\": %.6f, \"setup_seconds\": %.6f, "
              "\"download_seconds\": %.6f, \"buffer_bytes\": %zu, "
              "\"rows_different_from_host_loop\": %lld, \"max_difference\": %.6g}",
              k ? "," : "",
              r.deterministic ? "CUSPARSE_SPMV_CSR_ALG2" : "CUSPARSE_SPMV_ALG_DEFAULT",
              r.timing.repetitions,
              r.timing.min_seconds,
              r.timing.first_seconds,
              r.timing.upload_seconds,
              r.timing.setup_seconds,
              r.timing.download_seconds,
              r.timing.buffer_bytes,
              (long long)r.rows_different,
              r.max_difference);
    }
    fprintf(out, "]}");
  }
  fprintf(out, "\n}\n");
  fclose(out);

  printf("%s: %d rows, %d columns, %lld nonzeros; %s path, groups %u; context %.4f s",
         instance.c_str(),
         model.nrows,
         model.ncols,
         (long long)nnz,
         name(resolved),
         setup.variants.groups,
         info.context_seconds);
  double host_rest = 0;
  if (!reverse_rows) {
    host_rest = minimum(build_runs) - minimum(fold_runs);
    printf(
      "\nhost (min of %d): state_t %.4f s, fold %.4f s, state_t without fold %.4f s, "
      "derived arrays alone %.4f s",
      host_reps,
      minimum(build_runs),
      minimum(fold_runs),
      host_rest,
      minimum(derived_runs));
  }
  printf("\n%-13s %-12s %8s %8s %8s %8s %8s %8s %8s %8s %6s %7s\n",
         "transpose",
         "host_arrays",
         "upload",
         "dev_allo",
         "device",
         "dev_free",
         "download",
         "landing",
         "total",
         "release",
         "equal",
         "dev GB");
  for (const variant_t& v : variants) {
    const run_t& t = v.runs[v.best];
    printf("%-13s %-12s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %3d/%-2d %7.2f\n",
           name(v.transpose),
           name(v.host_arrays),
           t.report.seconds_upload,
           t.report.seconds_device_alloc,
           t.report.seconds_device,
           t.report.seconds_device_free,
           t.report.seconds_download,
           t.report.seconds_landing,
           t.total_seconds(),
           t.release_seconds,
           v.runs_equal,
           v.runs_checked,
           std::max((size_t)v.runs[0].report.device_bytes_peak, v.sampled_bytes) / 1e9);
  }
  for (const spmv_t& r : spmvs) {
    printf("spmv %s: device %.6f s, host loop %.6f s, %lld rows differ, max difference %.3g\n",
           r.deterministic ? "CSR_ALG2" : "default",
           r.timing.min_seconds,
           minimum(host_product_runs),
           (long long)r.rows_different,
           r.max_difference);
  }
  return every_run_equal && derived_equals_state ? 0 : 3;
}
