/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device state build (build_state) on small models made here, against the host bit for bit.
//
// Two parts. The first is the test of the eight arrays that the device has built since M1 (the
// column store and the locks) through every transpose, position width and position of
// host_arrays: against the state_t of the host library when the model is well_formed, against
// the host loop of bench/reference.hpp when it is not (rows that are not sorted, duplicate
// entries). The second is level 1 of section 4 of the M2 spec: every array the device delivers
// against state_t(model, tol), on both memory paths, with both forms of the device memory, with
// each variant at each of its values while the others are at their defaults, with 20 fixed
// random combinations, with three limits of an infinite term, with poisoned device outputs, on
// the host resource of the tests (every block filled with 0xff, a guard word behind it) and
// with a guard behind every device block. Every build is also held against what must hold for
// any build: the figures of its report, nothing left on the device, no guard changed.
//
// usage: state_build_test                    both parts, the planted faults, the failures
//        state_build_test --memory           builds while another allocation holds the device
//                                            memory (needs the device alone)
//        state_build_test --managed-edge [<megabytes>]
//                                            one build on the managed path while the device
//                                            has room for the device blocks of the build and
//                                            <megabytes> more (default 16), not for the
//                                            managed arrays: the build must return false. (A
//                                            kernel that writes managed arrays on a device
//                                            without room for them ends the process: seen with
//                                            16 megabytes before the build asked first.)
//        state_build_test --big [<nonzeros>] [--groups <mask>] [--path pinned|managed]
//                                            one generated model above 2^31 nonzeros through
//                                            the build, groups 1 to 4 (or those of the mask)
//                                            against the host state; without <nonzeros> the
//                                            largest model that the size plan fits into the
//                                            free device memory less 2 GB
//        state_build_test --dumps [--repeat <n>] [--infinite-term <limit>] <dump> ...
//                                            instance dumps (gprs/io.hpp) through the build:
//                                            four builds per instance and repeat, which
//                                            together hold both paths, both forms of the
//                                            device memory, all 45 arrays and both values of
//                                            every kernel variant, each against the host state
//        state_build_test --dump-models <directory>
//                                            every model of the test that is well_formed as a
//                                            dump (gprs/io.hpp), for the gate's hand-made set
// Returns 0 when everything is as expected, 3 otherwise; --big returns 1 when the device has
// not the memory.

#include "../bench/reference.hpp"
#include "kernel_checks.hpp"
#include "test_memory.hpp"

#include <gprs/device/state_build.hpp>
#include <gprs/io.hpp>
#include <gprs/state.hpp>
#include <gprs/state_compare.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace gprs::device;
namespace test = gprs::device::test;

namespace {

#if defined(GPRS_ASSERT) && GPRS_ASSERT
constexpr bool assertion_build = true;
#else
constexpr bool assertion_build = false;
#endif

struct random_t {
  uint64_t state;

  uint32_t next()
  {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return state >> 33;
  }

  uint32_t below(uint32_t n) { return next() % n; }
};

// Both signs, the largest and the smallest magnitudes of a double.
double some_value(random_t& random)
{
  static const double magnitude[] = {1.,
                                     0.5,
                                     3.,
                                     1e-300,
                                     1e300,
                                     std::numeric_limits<double>::denorm_min(),
                                     std::numeric_limits<double>::max(),
                                     0.1};
  double a                        = magnitude[random.below(8)];
  return random.below(2) ? a : -a;
}

void set_columns(gprs::model_t& model, int32_t ncols)
{
  model.ncols = ncols;
  model.col_lower.assign(ncols, 0.);
  model.col_upper.assign(ncols, 1.);
  model.cost.assign(ncols, 0.);
  model.col_type.assign(ncols, 0);
}

// The four kinds of sides in turn: both finite, lower only, upper only, none.
void add_row(gprs::model_t& model, const std::vector<std::pair<int32_t, double>>& entries)
{
  if (model.row_start.empty()) { model.row_start.push_back(0); }
  int kind = model.nrows % 4;
  model.row_lower.push_back(kind == 0 || kind == 1 ? -2. : -gprs::inf);
  model.row_upper.push_back(kind == 0 || kind == 2 ? 3. : gprs::inf);
  for (const std::pair<int32_t, double>& entry : entries) {
    model.col_index.push_back(entry.first);
    model.value.push_back(entry.second);
  }
  model.row_start.push_back(model.col_index.size());
  ++model.nrows;
}

gprs::model_t empty_model(int32_t nrows, int32_t ncols)
{
  gprs::model_t model;
  set_columns(model, ncols);
  model.row_start.push_back(0);
  for (int32_t i = 0; i < nrows; ++i) {
    add_row(model, {});
  }
  return model;
}

// Every entry (i, j) for which keep(i, j) holds, rows sorted.
template <typename F>
gprs::model_t pattern_model(int32_t nrows, int32_t ncols, uint64_t seed, F&& keep)
{
  random_t random{seed};
  gprs::model_t model;
  set_columns(model, ncols);
  model.row_start.push_back(0);
  std::vector<std::pair<int32_t, double>> entries;
  for (int32_t i = 0; i < nrows; ++i) {
    entries.clear();
    for (int32_t j = 0; j < ncols; ++j) {
      if (keep(i, j)) { entries.push_back({j, some_value(random)}); }
    }
    add_row(model, entries);
  }
  return model;
}

gprs::model_t random_model(int32_t nrows, int32_t ncols, uint32_t one_in, uint64_t seed)
{
  random_t pick{seed ^ 0x9e3779b97f4a7c15ull};
  return pattern_model(
    nrows, ncols, seed, [&](int32_t, int32_t) { return pick.below(one_in) == 0; });
}

void shuffle_rows(gprs::model_t& model, uint64_t seed)
{
  random_t random{seed};
  for (int32_t i = 0; i < model.nrows; ++i) {
    for (int64_t e = model.row_start[i + 1] - 1; e > model.row_start[i]; --e) {
      int64_t other = model.row_start[i] + random.below(e - model.row_start[i] + 1);
      std::swap(model.col_index[e], model.col_index[other]);
      std::swap(model.value[e], model.value[other]);
    }
  }
}

void reverse_rows(gprs::model_t& model)
{
  for (int32_t i = 0; i < model.nrows; ++i) {
    std::reverse(model.col_index.begin() + model.row_start[i],
                 model.col_index.begin() + model.row_start[i + 1]);
    std::reverse(model.value.begin() + model.row_start[i],
                 model.value.begin() + model.row_start[i + 1]);
  }
}

// Every third entry gets the column of the entry before it.
void duplicate_entries(gprs::model_t& model)
{
  for (int32_t i = 0; i < model.nrows; ++i) {
    for (int64_t e = model.row_start[i] + 1; e < model.row_start[i + 1]; e += 3) {
      model.col_index[e] = model.col_index[e - 1];
    }
  }
}

// ---- The models of the test ----

// eight: one of the 24 models of the first part; all of them are in the second part too.
struct unit_model_t {
  std::string name;
  bool eight;
  std::function<gprs::model_t()> make;
};

std::vector<unit_model_t> unit_models()
{
  std::vector<unit_model_t> models;
  auto old = [&models](const char* name, std::function<gprs::model_t()> make) {
    models.push_back({name, true, std::move(make)});
  };
  auto more = [&models](const std::string& name, std::function<gprs::model_t()> make) {
    models.push_back({name, false, std::move(make)});
  };
  auto every = [](int32_t, int32_t) { return true; };

  old("no rows, no columns", [] { return empty_model(0, 0); });
  old("rows, no columns", [] { return empty_model(3, 0); });
  old("columns, no rows", [] { return empty_model(0, 3); });
  old("rows and columns, no entry", [] { return empty_model(5, 7); });
  old("one entry", [every] { return pattern_model(1, 1, 1, every); });
  old("one dense row", [every] { return pattern_model(1, 1000, 2, every); });
  old("one dense column", [every] { return pattern_model(1000, 1, 3, every); });
  old("dense 37 x 41", [every] { return pattern_model(37, 41, 4, every); });
  old("diagonal",
      [] { return pattern_model(3000, 3000, 5, [](int32_t i, int32_t j) { return i == j; }); });
  old("first and last row and column empty", [] {
    return pattern_model(6, 6, 6, [](int32_t i, int32_t j) {
      return i > 0 && i < 5 && j > 0 && j < 5 && i != 3 && j != 2;
    });
  });
  // Runs of 96 empty rows and 112 empty columns: longer than a chunk of the walks.
  old("long runs of empty rows and columns", [] {
    return pattern_model(9000, 9000, 7, [](int32_t i, int32_t j) {
      return i % 97 == 0 && j % 113 == 0 && (i / 97 + j / 113) % 3 == 0;
    });
  });
  old("only the last row and the last column", [] {
    return pattern_model(
      5000, 5000, 8, [](int32_t i, int32_t j) { return i == 4999 || j == 4999; });
  });
  old("only the first row and the first column", [] {
    return pattern_model(5000, 5000, 9, [](int32_t i, int32_t j) { return i == 0 || j == 0; });
  });
  // More than the 8192 slots of one block of a walk in one row and in one column.
  old("three dense rows of 20000", [every] { return pattern_model(3, 20000, 10, every); });
  old("three dense columns of 20000", [every] { return pattern_model(20000, 3, 11, every); });
  old("random 300 x 300, one in 20", [] { return random_model(300, 300, 20, 12); });
  old("random 4000 x 4000, one in 1500", [] { return random_model(4000, 4000, 1500, 13); });
  old("random 50 x 20000, one in 20", [] { return random_model(50, 20000, 20, 14); });
  old("random 20000 x 50, one in 20", [] { return random_model(20000, 50, 20, 15); });
  old("random 2000 x 3000, one in 40", [] { return random_model(2000, 3000, 40, 16); });
  old("rows in random order", [] {
    gprs::model_t unsorted = random_model(2000, 3000, 40, 17);
    shuffle_rows(unsorted, 18);
    return unsorted;
  });
  old("rows in decreasing column order", [] {
    gprs::model_t reversed = random_model(2000, 3000, 40, 19);
    reverse_rows(reversed);
    return reversed;
  });
  old("duplicate entries", [] {
    gprs::model_t duplicates = random_model(2000, 3000, 40, 20);
    duplicate_entries(duplicates);
    return duplicates;
  });
  old("duplicate entries, rows in random order", [] {
    gprs::model_t duplicates = random_model(2000, 3000, 40, 20);
    duplicate_entries(duplicates);
    shuffle_rows(duplicates, 21);
    return duplicates;
  });

  // Column counts at the borders of a page for elements of 4 and of 8 bytes: an overrun of
  // the two arrays that are one element longer on the device is silent on a managed block
  // unless the array ends at a page.
  for (int32_t ncols : {511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 262144, 524288}) {
    more("mixed rows, " + std::to_string(ncols) + " columns",
         [ncols] { return test::mixed_model(300, ncols, 100 + ncols); });
  }

  // The models of the kernel tests: MIP column types with the bounds for which the type
  // matters, infinite bounds, row lengths at every border of the lane count and of the kernels.
  more("5,000 empty rows", [] { return test::empty_model(5000, 3); });
  more("typed columns: one entry", [] { return test::dense_model(1, 1, 10); });
  more("typed columns: one dense row of 1,000", [] { return test::dense_model(1, 1000, 11); });
  more("typed columns: one dense column of 1,000", [] { return test::dense_model(1000, 1, 12); });
  more("typed columns: dense 37 x 41", [] { return test::dense_model(37, 41, 13); });
  more("dense 20 x 300, heavy rows only", [] { return test::dense_model(20, 300, 14); });
  more("row lengths at the borders", [] { return test::lengths_model(); });
  more("one row of 3,000,000 entries", [] { return test::long_row_model(); });
  more("infinite terms: 0 to 100,000 per row and side", [] {
    std::vector<int32_t> expected[2];
    return test::infinite_model(expected);
  });
  more("column kinds and bounds at the limits", [] { return test::bounds_model(); });
  more("cancelling sums and extreme magnitudes", [] { return test::cancel_model(); });
  more("singleton columns", [] {
    std::vector<int32_t> expected;
    return test::singleton_model(expected);
  });
  more("400 heavy rows", [] { return test::heavy_model(15, 400, 6000); });
  for (int32_t nrows : {1, 31, 32, 33, 1023, 1024, 1025, 2047, 2049, 33000}) {
    more("mixed rows, " + std::to_string(nrows),
         [nrows] { return test::mixed_model(nrows, 400, 16 + nrows); });
  }
  more("mixed rows, 1,049,601 (more than one group of tiles)",
       [] { return test::mixed_model(1024 * 1024 + 1025, 5000, 17); });
  more("outside the contract: typed columns, rows in decreasing column order", [] {
    gprs::model_t reversed = test::mixed_model(3000, 400, 18);
    test::reverse_rows(reversed);
    return reversed;
  });
  more("outside the contract: typed columns, duplicate entries", [] {
    gprs::model_t duplicates = test::mixed_model(3000, 400, 19);
    test::duplicate_entries(duplicates);
    return duplicates;
  });
  more("outside the contract: explicit zeros", [] {
    gprs::model_t zeros = test::mixed_model(3000, 400, 20);
    test::explicit_zeros(zeros);
    return zeros;
  });
  return models;
}

// ---- One build, and what holds for every build ----

struct run_t {
  std::string name;
  gprs::state_options_t options;
  build_variants_t variants;
  // Whether the resource gets the hint of build_call_state before the build.
  bool hint = true;
  // Level 1: 0 for the four runs of both paths with both forms of the device memory, 1 for a
  // run of one variant on the pinned path, 2 for the same on the managed path, 3 for a random
  // combination.
  int tier = 0;
};

constexpr uint32_t eight_groups = gprs::built_group::column_store | gprs::built_group::locks;

double seconds_since(std::chrono::steady_clock::time_point begin)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

// The bytes of the arrays of a group per row, column and nonzero (section 2.1 of the M2 spec):
// written here by hand, so that the layout table is held against it.
int64_t group_bytes(uint32_t groups, int64_t nrows, int64_t ncols, int64_t nnz)
{
  int64_t bytes = 0;
  if (groups & gprs::built_group::column_store) { bytes += 28 * nnz + 12 * ncols; }
  if (groups & gprs::built_group::locks) { bytes += 8 * ncols; }
  if (groups & gprs::built_group::singletons) { bytes += 4 * nrows; }
  if (groups & gprs::built_group::activities) { bytes += 80 * nrows; }
  if (groups & gprs::built_group::derived) { bytes += 21 * nrows + 41 * ncols; }
  if (groups & gprs::built_group::input_copies) { bytes += 12 * nnz + 24 * nrows + 25 * ncols; }
  return bytes;
}

// The bytes of the inputs that a build of these groups uploads, by hand: the row starts for
// the transpose, the fold and the derived sizes, the columns and the values of the entries,
// the sides for the locks, the bounds for the fold, and cost and type only for the copies.
int64_t input_bytes(uint32_t groups, bool in_fold, int64_t nrows, int64_t ncols, int64_t nnz)
{
  using namespace gprs::built_group;
  bool store = groups & column_store, lock = groups & locks, single = groups & singletons;
  bool acts = groups & activities, sizes = groups & derived, copies = groups & input_copies;
  bool by_fold    = single && acts && in_fold;
  bool transposed = store || lock || (single && !by_fold);
  bool counted    = transposed || sizes || by_fold;
  int64_t bytes   = 0;
  if (transposed || acts || sizes || copies) { bytes += 8 * (nrows + 1); }
  if (counted || acts || copies) { bytes += 4 * nnz; }
  if (transposed || acts || copies) { bytes += 8 * nnz; }
  if (lock || copies) { bytes += 16 * nrows; }
  if (acts || copies) { bytes += 16 * ncols; }
  if (copies) { bytes += 9 * ncols; }
  return bytes;
}

struct tester_t {
  context_t context;
  int failures          = 0;
  int64_t builds        = 0;
  int64_t arrays        = 0;  // arrays compared with the host
  int64_t different     = 0;  // of them not equal
  int64_t report_checks = 0;

  tester_t()
  {
    context.memory(gprs::memory_path_t::pinned).set_guards(true);
    context.memory(gprs::memory_path_t::managed).set_guards(true);
  }

  void expect(bool ok, const std::string& what)
  {
    if (!ok) { printf("FAIL %s\n", what.c_str()); }
    failures += !ok;
  }

  // One build on the test resource of its path. check(built, out, report) sees the arrays
  // while they live; what holds for every build is checked here.
  template <typename F>
  bool build(const gprs::model_t& model,
             const gprs::tolerances_t& tol,
             const run_t& run,
             const std::string& what,
             F&& check)
  {
    gprs::memory_path_t path = context.resolve(run.options.memory_path);
    image_memory_t& mem      = context.memory(path);
    test::test_memory_t memory(mem.host_arrays(run.options));
    image_counters_t before = mem.counters();
    int64_t nrows = model.nrows, ncols = model.ncols, nnz = model.nnz();
    bool built;
    gprs::state_build_report_t report;
    {
      if (run.hint) { memory.reserve(gprs::state_array_bytes(model.nrows, model.ncols, nnz)); }
      gprs::built_arrays_t out(memory);
      auto begin  = std::chrono::steady_clock::now();
      built       = build_state(context, model, tol, run.options, run.variants, out, report);
      double wall = seconds_since(begin);
      if (run.hint) { memory.reserve(0); }
      ++builds;

      image_counters_t after = mem.counters();
      state_build_bytes_t planned =
        state_build_bytes(model.nrows, model.ncols, nnz, path, run.variants);
      uint32_t groups   = delivered_groups(path, run.variants);
      int64_t out_bytes = 0;
      for (const array_view_t& view : views_of(out)) {
        out_bytes += (int64_t)(view.size * view.element);
      }
      bool ok    = true;
      auto holds = [&](bool condition, const char* text) {
        ++report_checks;
        if (!condition) {
          printf("FAIL %s: %s\n", what.c_str(), text);
          ok = false;
        }
      };
      holds(mem.device_bytes_now() == 0, "device bytes are left after the build");
      holds(report.memory_path == path, "the report names another memory path");
      holds((size_t)report.device_bytes_planned == planned.peak,
            "device_bytes_planned is not the peak of state_build_bytes");
      holds(report.device_bytes_peak <= report.device_bytes_planned,
            "the measured device peak is above the size plan");
      holds(after.guard_failures == before.guard_failures, "a guard behind a device block changed");
      if (built) {
        bool in_fold        = run.variants.singletons == singletons_t::in_fold;
        int64_t allocations = after.runtime_allocations - before.runtime_allocations;
        double parts = report.seconds_upload + report.seconds_device_alloc + report.seconds_device +
                       report.seconds_device_free + report.seconds_download +
                       report.seconds_landing;
        holds(report.fallback == gprs::fallback_t::none,
              "a build that returned true has a fallback");
        holds(out.groups == groups, "out.groups is not delivered_groups()");
        holds(out_bytes == group_bytes(groups, nrows, ncols, nnz),
              "the bytes of the delivered arrays are not those of their groups");
        holds(report.host_bytes == out_bytes,
              "host_bytes is not the bytes of the delivered arrays");
        holds((size_t)report.host_bytes == planned.host, "host_bytes is not the plan's");
        holds(report.bytes_uploaded == input_bytes(groups, in_fold, nrows, ncols, nnz),
              "bytes_uploaded is not the bytes of the inputs of the delivered groups");
        holds(report.bytes_downloaded == (path == gprs::memory_path_t::pinned ? out_bytes : 0),
              "bytes_downloaded is not the bytes of the delivered arrays (pinned) or 0 (managed)");
        holds(report.device_bytes_peak >= report.bytes_uploaded,
              "the device peak is below the bytes of the inputs");
        holds((size_t)report.device_bytes_peak >=
                planned.inputs + planned.outputs + planned.device_only,
              "the device peak is below the blocks that live for the whole build");
        holds(report.library_bytes >= 0 && (size_t)report.library_bytes <= planned.library + 64,
              "library_bytes is above the bounds of the size plan");
        holds((report.library_bytes > 0) == (planned.library > 0 || planned.scratch > 0) ||
                (groups &
                 (eight_groups | gprs::built_group::singletons | gprs::built_group::derived)) == 0,
              "library_bytes does not say whether a library call ran");
        holds(report.seconds_upload >= 0 && report.seconds_device_alloc >= 0 &&
                report.seconds_device >= 0 && report.seconds_device_free >= 0 &&
                report.seconds_download >= 0 && report.seconds_landing >= 0,
              "a part of the seconds is negative");
        holds(parts <= wall + 1e-6,
              "the parts of the seconds are more than the seconds of the call");
        holds(report.seconds_failed_attempt == 0 && report.huge_bytes_asked == 0 &&
                report.minor_faults == 0,
              "the build filled a figure of the report that is the caller's");
        // The device blocks of the plan: on the managed path the arrays of the state are
        // counted and are no block.
        size_t planned_blocks =
          planned.peak - (path == gprs::memory_path_t::managed ? planned.outputs : 0);
        if (run.variants.device_blocks == device_blocks_t::one_block) {
          holds(allocations == (planned_blocks > 0 ? 1 : 0),
                "one_block did not make exactly one allocation of the runtime");
        } else {
          holds((allocations > 0) == (planned_blocks > 0),
                "per_array: allocations of the runtime and device blocks do not go together");
        }
        holds((report.seconds_device_alloc > 0) == (allocations > 0),
              "seconds_device_alloc does not go with the allocations of the runtime");
        holds(after.runtime_frees - before.runtime_frees == allocations,
              "not every allocation of the runtime was freed");
      } else {
        holds(report.fallback != gprs::fallback_t::none,
              "a build that returned false has no fallback");
        holds(out.groups == 0 && out_bytes == 0, "a build that returned false left arrays");
        holds(memory.blocks_out() == 0, "a build that returned false left host blocks");
      }
      failures += !ok;
      check(built, out, report);
    }
    expect(memory.blocks_out() == 0 && memory.bytes_now() == 0,
           what + ": host blocks are out after the arrays are gone");
    expect(memory.guard_failures() == 0, what + ": a guard behind a host array changed");
    return built;
  }

  // The arrays of `out` against the host: counts and prints the arrays that differ.
  bool add_checks(const std::string& what, const std::vector<array_check_t>& checks)
  {
    bool equal = true;
    for (const array_check_t& check : checks) {
      ++arrays;
      if (check.different == 0 && check.nans == 0) { continue; }
      ++different;
      equal = false;
      if (check.different < 0) {
        printf("FAIL %s: %s has another length than the host array\n", what.c_str(), check.name);
      } else {
        printf("FAIL %s: %s differs in %lld elements (first %lld), %lld NaN\n",
               what.c_str(),
               check.name,
               (long long)check.different,
               (long long)check.first,
               (long long)check.nans);
      }
    }
    failures += !equal;
    return equal;
  }

  // ---- The first part: the eight arrays ----

  // The eight arrays of the host for this model.
  state_arrays_t host(const gprs::model_t& model, bool& from_state)
  {
    state_arrays_t want;
    host_derived_arrays(model, want);
    from_state = gprs::well_formed(model);
    if (from_state) {
      gprs::tolerances_t tol;
      gprs::state_t st(model, tol);
      if (!all_equal(check_arrays(reference_of(want), reference_of(st)))) {
        printf("FAIL the host loop differs from state_t\n");
        ++failures;
      }
    }
    return want;
  }

  void check_eight(const std::string& name, const gprs::model_t& model)
  {
    bool from_state;
    state_arrays_t want = host(model, from_state);
    int failed          = failures;
    int64_t before      = builds;
    gprs::tolerances_t tol;
    for (transpose_t transpose :
         {transpose_t::cusparse, transpose_t::radix_sort, transpose_t::scatter_sort}) {
      for (bool wide : {false, true}) {
        if (wide && transpose == transpose_t::cusparse) { continue; }
        for (gprs::host_arrays_t host_arrays : {gprs::host_arrays_t::zero_filled,
                                                gprs::host_arrays_t::prefault,
                                                gprs::host_arrays_t::untouched,
                                                gprs::host_arrays_t::locked}) {
          run_t run;
          run.options.memory_path     = gprs::memory_path_t::pinned;
          run.options.host_arrays     = host_arrays;
          run.variants.transpose      = transpose;
          run.variants.wide_positions = wide;
          run.variants.poison         = true;
          run.variants.groups         = eight_groups;
          std::string what            = name + ", eight arrays, " + gprs::device::name(transpose) +
                             (wide ? " 64-bit " : " 32-bit ") + gprs::device::name(host_arrays);
          build(
            model,
            tol,
            run,
            what,
            [&](bool built, const gprs::built_arrays_t& out, const gprs::state_build_report_t&) {
              expect(built, what + ": the build returned false");
              if (built) { add_checks(what, check_arrays(reference_of(out), reference_of(want))); }
            });
        }
      }
    }
    printf(
      "%s %s: %d rows, %d columns, %lld nonzeros, %lld builds of the eight arrays against %s\n",
      failures == failed ? "ok  " : "FAIL",
      name.c_str(),
      model.nrows,
      model.ncols,
      (long long)model.nnz(),
      (long long)(builds - before),
      from_state ? "state_t" : "the host loop (not well_formed)");
  }

  // The comparison must see a fault of the eight arrays, in the arrays the fault touches and
  // in no other.
  void check_old_fault(const gprs::model_t& model, fault_t fault)
  {
    bool from_state;
    state_arrays_t want = host(model, from_state);
    bool as_expected    = true;
    gprs::tolerances_t tol;
    for (transpose_t transpose :
         {transpose_t::cusparse, transpose_t::radix_sort, transpose_t::scatter_sort}) {
      run_t run;
      run.options.memory_path = gprs::memory_path_t::pinned;
      run.variants.transpose  = transpose;
      run.variants.poison     = true;
      run.variants.fault      = fault;
      run.variants.groups     = eight_groups;
      build(
        model,
        tol,
        run,
        std::string("fault of the eight arrays, ") + gprs::device::name(transpose),
        [&](bool built, const gprs::built_arrays_t& out, const gprs::state_build_report_t&) {
          as_expected = as_expected && built;
          if (!built) { return; }
          for (const array_check_t& check : check_arrays(reference_of(out), reference_of(want))) {
            std::string array = check.name;
            int64_t expected  = 0;
            if (fault == fault_t::reverse_column) {
              expected = array == "csc_index" || array == "csc_twin" || array == "csr_twin" ? 2 : 0;
              // The two values that changed places can be equal.
              if (array == "csc_value") { expected = check.different; }
            } else if (array == "up_locks") {
              expected = 1;
            }
            if (check.different != expected) {
              printf("FAIL fault %d, %s: %s differs in %lld elements, expected %lld\n",
                     (int)fault,
                     gprs::device::name(transpose),
                     check.name,
                     (long long)check.different,
                     (long long)expected);
              as_expected = false;
            }
          }
        });
    }
    printf("%s fault %s: the comparison of the eight arrays reports it for every transpose\n",
           as_expected ? "ok  " : "FAIL",
           fault == fault_t::reverse_column ? "reverse_column" : "drop_lock");
    failures += !as_expected;
  }

  // ---- The second part: level 1 ----

  // The runs of level 1: both paths with both forms of the device memory and all 45 arrays;
  // each variant and each option at each of its other values, the others at their defaults, on
  // the pinned path with one allocation per array and on the managed path with one block; 20
  // fixed random combinations.
  static std::vector<run_t> level1_runs()
  {
    std::vector<run_t> runs;
    auto add =
      [&runs](const std::string& name, gprs::memory_path_t path, device_blocks_t blocks) -> run_t& {
      run_t run;
      run.name                   = name;
      run.options.memory_path    = path;
      run.variants.device_blocks = blocks;
      run.variants.poison        = true;
      runs.push_back(run);
      return runs.back();
    };
    for (gprs::memory_path_t path : {gprs::memory_path_t::pinned, gprs::memory_path_t::managed}) {
      for (device_blocks_t blocks : {device_blocks_t::per_array, device_blocks_t::one_block}) {
        std::string where = std::string(gprs::device::name(path)) +
                            (blocks == device_blocks_t::one_block ? " one_block" : " per_array");
        add("all 45 arrays, " + where, path, blocks).variants.host_part = host_part_t::device;
      }
    }
    for (int side = 0; side < 2; ++side) {
      gprs::memory_path_t path =
        side == 0 ? gprs::memory_path_t::pinned : gprs::memory_path_t::managed;
      device_blocks_t blocks = side == 0 ? device_blocks_t::per_array : device_blocks_t::one_block;
      std::string where      = side == 0 ? ", pinned per_array" : ", managed one_block";
      auto one               = [&](const std::string& name) -> run_t& {
        run_t& run = add(name + where, path, blocks);
        run.tier   = 1 + side;
        return run;
      };
      one("defaults");
      one("transpose cusparse").variants.transpose     = transpose_t::cusparse;
      one("transpose scatter_sort").variants.transpose = transpose_t::scatter_sort;
      one("lock_adds when_nonzero").variants.lock_adds = lock_adds_t::when_nonzero;
      one("singletons in_fold").variants.singletons    = singletons_t::in_fold;
      one("light_rows one_thread").variants.light_rows = light_rows_t::one_thread;
      one("fold_counts tree").variants.fold_counts     = fold_counts_t::tree;
      one("device_blocks swapped").variants.device_blocks =
        side == 0 ? device_blocks_t::one_block : device_blocks_t::per_array;
      one("host_part host").variants.host_part          = host_part_t::host;
      one("host_part device").variants.host_part        = host_part_t::device;
      one("managed_prefetch").variants.managed_prefetch = true;
      one("wide_positions").variants.wide_positions     = true;
      one("no hint").hint                               = false;
      one("host_arrays prefault").options.host_arrays   = gprs::host_arrays_t::prefault;
      one("host_arrays untouched").options.host_arrays  = gprs::host_arrays_t::untouched;
      one("host_arrays locked").options.host_arrays     = gprs::host_arrays_t::locked;
      one("huge_pages").options.huge_pages              = true;
      run_t& huge_prefault                              = one("huge_pages prefault");
      huge_prefault.options.huge_pages                  = true;
      huge_prefault.options.host_arrays                 = gprs::host_arrays_t::prefault;
      run_t& huge_untouched                             = one("huge_pages untouched");
      huge_untouched.options.huge_pages                 = true;
      huge_untouched.options.host_arrays                = gprs::host_arrays_t::untouched;
    }
    random_t random{20261129};
    for (int k = 0; k < 20; ++k) {
      run_t run;
      run.name = "random combination " + std::to_string(k + 1);
      run.tier = 3;
      run.options.memory_path =
        random.below(2) ? gprs::memory_path_t::pinned : gprs::memory_path_t::managed;
      run.options.host_arrays = (gprs::host_arrays_t)random.below(4);
      run.options.huge_pages =
        run.options.host_arrays != gprs::host_arrays_t::locked && random.below(2);
      run.hint                      = random.below(4) != 0;
      run.variants.transpose        = (transpose_t)random.below(3);
      run.variants.lock_adds        = (lock_adds_t)random.below(2);
      run.variants.singletons       = (singletons_t)random.below(2);
      run.variants.light_rows       = (light_rows_t)random.below(2);
      run.variants.fold_counts      = (fold_counts_t)random.below(2);
      run.variants.device_blocks    = (device_blocks_t)random.below(2);
      run.variants.host_part        = (host_part_t)random.below(3);
      run.variants.managed_prefetch = random.below(2);
      run.variants.wide_positions   = random.below(2);
      run.variants.poison           = random.below(4) != 0;
      runs.push_back(run);
    }
    return runs;
  }

  // Every run of level 1 with the three limits of an infinite term: every array the device
  // delivers against state_t(model, tol), every other array of the build empty; and the state
  // that takes the arrays against the host state, array by array.
  // A model whose state has more than 128 MB is built in fewer runs, so that the test stays
  // within minutes: the four runs of both paths and both forms of the device memory with every
  // limit, and with the default limit alone the runs of one variant on the pinned path and
  // the first six random combinations.
  void check_level1(const std::string& name, const gprs::model_t& model, bool in_contract)
  {
    int failed              = failures;
    int64_t before          = builds;
    int64_t compared        = arrays;
    auto begin              = std::chrono::steady_clock::now();
    std::vector<run_t> runs = level1_runs();
    bool large =
      gprs::state_array_bytes(model.nrows, model.ncols, model.nnz()) > ((size_t)128 << 20);
    int limits = 0;
    for (double limit : test::test_limits()) {
      gprs::tolerances_t tol = test::tolerances_with(limit);
      gprs::state_t st(model, tol);
      std::vector<array_view_t> want = views_of(st);
      int randoms                    = 0;
      ++limits;
      for (const run_t& run : runs) {
        randoms += run.tier == 3;
        if (large && run.tier != 0 &&
            (limits > 1 || run.tier == 2 || (run.tier == 3 && randoms > 6))) {
          continue;
        }
        char label[64];
        snprintf(label, sizeof(label), ", infinite_term %g, ", limit);
        std::string what = name + label + run.name;
        build(model,
              tol,
              run,
              what,
              [&](bool built, gprs::built_arrays_t& out, const gprs::state_build_report_t&) {
                expect(built, what + ": the build returned false");
                if (!built) { return; }
                gprs::memory_path_t path = context.resolve(run.options.memory_path);
                bool equal =
                  add_checks(what, check_built(out, want, delivered_groups(path, run.variants)));
                // The hand-over: the state that takes the arrays equals the host state in all
                // of its arrays, the lists and the masks included.
                if (equal && in_contract) {
                  gprs::state_t taken(model, tol, out.csr.start.memory(), std::move(out));
                  std::string differences;
                  expect(gprs::compare_states(st, taken, differences),
                         what + ": the state that took the arrays differs:\n" + differences);
                }
              });
      }
    }
    printf(
      "%s %s: %d rows, %d columns, %lld nonzeros, %lld builds%s, %lld arrays compared with "
      "state_t, %.1f s\n",
      failures == failed ? "ok  " : "FAIL",
      name.c_str(),
      model.nrows,
      model.ncols,
      (long long)model.nnz(),
      (long long)(builds - before),
      large ? " (a large model: fewer runs)" : "",
      (long long)(arrays - compared),
      seconds_since(begin));
    fflush(stdout);
  }

  // A planted fault must be reported in the arrays it changes and in no other, on both paths.
  // differs(name) is true for the arrays that must differ.
  void check_fault(const char* fault_name,
                   fault_t fault,
                   const gprs::model_t& model,
                   const std::function<bool(const std::string&)>& differs,
                   const std::function<void(run_t&)>& vary = nullptr)
  {
    gprs::tolerances_t tol;
    gprs::state_t st(model, tol);
    bool as_planted = true;
    for (gprs::memory_path_t path : {gprs::memory_path_t::pinned, gprs::memory_path_t::managed}) {
      for (device_blocks_t blocks : {device_blocks_t::per_array, device_blocks_t::one_block}) {
        run_t run;
        run.options.memory_path    = path;
        run.variants.device_blocks = blocks;
        run.variants.host_part     = host_part_t::device;
        run.variants.poison        = true;
        run.variants.fault         = fault;
        if (vary) { vary(run); }
        std::string what = std::string("fault ") + fault_name + ", " + gprs::device::name(path);
        build(model,
              tol,
              run,
              what,
              [&](bool built, const gprs::built_arrays_t& out, const gprs::state_build_report_t&) {
                as_planted = as_planted && built;
                if (!built) { return; }
                for (const array_check_t& check : check_built(out, st, out.groups)) {
                  bool wanted = differs(check.name);
                  bool seen   = check.different != 0;
                  if (wanted != seen || check.nans != 0 || check.different < 0) {
                    printf("FAIL %s: %s differs in %lld elements, %s\n",
                           what.c_str(),
                           check.name,
                           (long long)check.different,
                           wanted ? "and must differ" : "and must not");
                    as_planted = false;
                  }
                }
              });
      }
    }
    printf("%s fault %s: reported in the arrays it changes and in no other, both paths\n",
           as_planted ? "ok  " : "FAIL",
           fault_name);
    failures += !as_planted;
  }
};

// ---- What a build does when it cannot build ----

// Rows of 5 to 64 entries with full mantissas on columns with finite bounds: the order of the
// merges of the lanes changes bits.
gprs::model_t sums_model(
  uint64_t seed, int32_t ncols, int32_t nrows, int32_t shortest, int32_t span)
{
  test::model_maker_t m(seed);
  for (int32_t j = 0; j < ncols; ++j) {
    m.add_column(-1.5 - j % 7, 0.75 + j % 5, (uint8_t)(j % 3 == 0));
  }
  for (int32_t i = 0; i < nrows; ++i) {
    int32_t n = shortest + m.rng.below(span);
    std::vector<double> values(n);
    for (double& v : values) {
      v = m.plain_value();
    }
    m.add_row(m.random_columns(n), values);
  }
  return m.take();
}

void failure_tests(tester_t& tester)
{
  gprs::model_t model = random_model(2000, 3000, 40, 30);
  gprs::tolerances_t tol;
  gprs::state_t st(model, tol);
  int failed = tester.failures;

  for (gprs::memory_path_t path : {gprs::memory_path_t::pinned, gprs::memory_path_t::managed}) {
    image_memory_t& mem = tester.context.memory(path);
    for (device_blocks_t blocks : {device_blocks_t::per_array, device_blocks_t::one_block}) {
      run_t run;
      run.options.memory_path    = path;
      run.variants.device_blocks = blocks;
      run.variants.host_part     = host_part_t::device;
      std::string where          = std::string(name(path)) +
                          (blocks == device_blocks_t::one_block ? " one_block" : " per_array");
      size_t peak =
        state_build_bytes(model.nrows, model.ncols, model.nnz(), path, run.variants).peak;

      // A byte budget below the plan: false without an allocation. At the plan: a build.
      image_counters_t before = mem.counters();
      run.options.byte_budget = (int64_t)peak - 1;
      tester.build(
        model,
        tol,
        run,
        "byte budget one below the plan, " + where,
        [&](bool built, const gprs::built_arrays_t&, const gprs::state_build_report_t& report) {
          tester.expect(
            !built && report.fallback == gprs::fallback_t::byte_budget,
            where + ": a budget one byte below the plan must end the build with byte_budget");
          tester.expect(mem.counters().runtime_allocations == before.runtime_allocations,
                        where + ": a build that the budget refused touched device memory");
        });
      run.options.byte_budget = 1;
      tester.build(
        model,
        tol,
        run,
        "byte budget 1, " + where,
        [&](bool built, const gprs::built_arrays_t&, const gprs::state_build_report_t& report) {
          tester.expect(!built && report.fallback == gprs::fallback_t::byte_budget,
                        where + ": a budget of one byte must end the build with byte_budget");
        });
      run.options.byte_budget = (int64_t)peak;
      tester.build(
        model,
        tol,
        run,
        "byte budget at the plan, " + where,
        [&](bool built, const gprs::built_arrays_t& out, const gprs::state_build_report_t&) {
          tester.expect(built, where + ": a budget at the plan must build");
          if (built) {
            tester.add_checks("byte budget at the plan", check_built(out, st, out.groups));
          }
        });
      run.options.byte_budget = 0;

      // A library that asks for more than its bound: size_plan in a release build. In a build
      // with assertions it is an assertion, which ends the process, so it is not run there.
      if (!assertion_build) {
        run.variants.small_library_bound = true;
        tester.build(
          model,
          tol,
          run,
          "library bound too small, " + where,
          [&](bool built, const gprs::built_arrays_t&, const gprs::state_build_report_t& report) {
            tester.expect(
              !built && report.fallback == gprs::fallback_t::size_plan,
              where + ": a library bound of one byte must end the build with size_plan");
          });
        run.variants.small_library_bound = false;
      }
    }

    // The host resource refuses the k-th block of the landing, for every k: host_memory, no
    // array half made, nothing on the device.
    run_t run;
    run.options.memory_path = path;
    run.variants.host_part  = host_part_t::device;
    for (int granted = 0; granted < 45; ++granted) {
      test::test_memory_t memory(mem.host_arrays(run.options));
      gprs::state_build_report_t report;
      bool built;
      {
        gprs::built_arrays_t out(memory);
        memory.refuse_from(granted);
        built = build_state(tester.context, model, tol, run.options, run.variants, out, report);
        memory.refuse_from(-1);
        ++tester.builds;
        tester.expect(
          !built && report.fallback == gprs::fallback_t::host_memory,
          std::string(name(path)) + ": a refused host block must end the build with host_memory");
        tester.expect(
          memory.blocks_out() == 0 && out.groups == 0,
          std::string(name(path)) + ": a build that the host resource refused left arrays");
        tester.expect(
          mem.device_bytes_now() == 0,
          std::string(name(path)) + ": a build that the host resource refused left device bytes");
      }
      tester.expect(memory.guard_failures() == 0, "a guard changed in a refused build");
    }
  }
  printf(
    "%s what a build does when it cannot build: the byte budget below, at and far below the "
    "plan; a library bound of one byte%s; every one of the 45 host blocks refused in turn; "
    "both paths, both forms of the device memory\n",
    tester.failures == failed ? "ok  " : "FAIL",
    assertion_build ? " (not run: an assertion in this build)" : "");
}

#define CUDA_CHECK(call)                                                                      \
  do {                                                                                        \
    cudaError_t cuda_status_ = (call);                                                        \
    if (cuda_status_ != cudaSuccess) {                                                        \
      fprintf(stderr, "state_build_test: %s: %s\n", #call, cudaGetErrorString(cuda_status_)); \
      abort();                                                                                \
    }                                                                                         \
  } while (0)

size_t free_device_bytes()
{
  size_t free_bytes, total_bytes;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  return free_bytes;
}

// Device memory that the CUDA runtime may keep for itself after managed memory was freed.
constexpr size_t managed_kept_bytes = (size_t)256 << 20;

// One build on the managed path while another allocation leaves `over` megabytes more than the
// device blocks of the build need, so that the managed arrays of the state do not fit the
// device beside them: the build asks the image memory first and returns false.
int managed_edge(size_t over)
{
  tester_t tester;
  tester.context.memory(gprs::memory_path_t::managed).set_guards(false);
  gprs::model_t model =
    pattern_model(200000, 1000, 7, [](int32_t i, int32_t j) { return (i * 7 + j) % 10 == 0; });
  gprs::tolerances_t tol;
  gprs::state_t st(model, tol);
  run_t run;
  run.options.memory_path  = gprs::memory_path_t::managed;
  size_t megabyte          = 1 << 20;
  state_build_bytes_t plan = state_build_bytes(
    model.nrows, model.ncols, model.nnz(), gprs::memory_path_t::managed, run.variants);
  size_t blocks      = plan.peak - plan.outputs;
  size_t leave       = blocks + over * megabyte;
  size_t free_before = free_device_bytes();
  void* hold         = nullptr;
  if (free_before > leave) { CUDA_CHECK(cudaMalloc(&hold, free_before - leave)); }
  printf(
    "managed edge: plan %zu MB, of them %zu MB managed arrays; %zu MB of the device are "
    "left free\n",
    plan.peak / megabyte,
    plan.outputs / megabyte,
    leave / megabyte);
  fflush(stdout);
  bool equal              = false;
  gprs::fallback_t reason = gprs::fallback_t::none;
  bool built              = tester.build(
    model,
    tol,
    run,
    "managed edge",
    [&](bool ok, const gprs::built_arrays_t& out, const gprs::state_build_report_t& report) {
      reason = report.fallback;
      if (ok) { equal = tester.add_checks("managed edge", check_built(out, st, out.groups)); }
    });
  if (hold) { CUDA_CHECK(cudaFree(hold)); }
  bool room = over * megabyte >= plan.outputs + 64 * megabyte;
  tester.expect(room ? built && equal : !built && reason == gprs::fallback_t::device_memory,
                "managed edge: a device without room for the managed arrays must end the build "
                "with device_memory");
  printf("managed edge: build returned %s%s, fallback %s, %d failures\n",
         built ? "true" : "false",
         built ? (equal ? ", bits equal" : ", bits differ") : "",
         name(reason),
         tester.failures);
  return tester.failures ? 3 : 0;
}

// Builds while another allocation holds the device memory: the build returns false exactly
// when the device has not the memory, with the reason device_memory, and nothing stays
// allocated.
int memory_test()
{
  tester_t tester;
  tester.context.memory(gprs::memory_path_t::pinned).set_guards(false);
  tester.context.memory(gprs::memory_path_t::managed).set_guards(false);
  gprs::model_t model =
    pattern_model(200000, 1000, 7, [](int32_t i, int32_t j) { return (i * 7 + j) % 10 == 0; });
  gprs::tolerances_t tol;
  gprs::state_t st(model, tol);
  size_t megabyte   = 1 << 20;
  size_t free_start = free_device_bytes();
  for (gprs::memory_path_t path : {gprs::memory_path_t::pinned, gprs::memory_path_t::managed}) {
    for (transpose_t transpose :
         {transpose_t::cusparse, transpose_t::radix_sort, transpose_t::scatter_sort}) {
      for (device_blocks_t blocks : {device_blocks_t::per_array, device_blocks_t::one_block}) {
        run_t run;
        run.options.memory_path    = path;
        run.variants.transpose     = transpose;
        run.variants.device_blocks = blocks;
        run.variants.poison        = true;
        std::string where          = std::string(name(path)) + " " + name(transpose) +
                            (blocks == device_blocks_t::one_block ? " one_block" : " per_array");
        size_t peak = 0;
        state_build_bytes_t plan_bytes =
          state_build_bytes(model.nrows, model.ncols, model.nnz(), path, run.variants);
        size_t plan = plan_bytes.peak;
        bool built  = tester.build(
          model,
          tol,
          run,
          where + " on the free device",
          [&](bool ok, const gprs::built_arrays_t& out, const gprs::state_build_report_t& report) {
            peak = report.device_bytes_peak;
            if (ok) { tester.add_checks(where, check_built(out, st, out.groups)); }
          });
        printf("%s %s on the free device: build returned %s, measured peak %zu MB, plan %zu MB\n",
               built ? "ok  " : "FAIL",
               where.c_str(),
               built ? "true" : "false",
               peak / megabyte,
               plan / megabyte);
        tester.failures += !built;
        // The device blocks of the build: all of it on the pinned path; on the managed path
        // the arrays of the state are no allocation of the device, but they need its memory
        // while kernels write them, so the build asks the image memory whether they fit
        // before it launches. What is held leaves less than the blocks, between the blocks and
        // the whole build (managed path: the blocks fit and the arrays do not), and more than
        // the whole build.
        size_t arrays       = path == gprs::memory_path_t::managed ? plan_bytes.outputs : 0;
        size_t blocks_bytes = peak - std::min(peak, arrays);
        for (size_t leave : {8 * megabyte,
                             blocks_bytes / 4,
                             blocks_bytes / 2,
                             blocks_bytes / 4 * 3,
                             blocks_bytes + arrays / 16,
                             blocks_bytes + arrays / 2,
                             peak + 1024 * megabyte}) {
          // On the pinned path the two levels between are the whole build itself.
          if (leave == peak) { continue; }
          size_t free_before = free_device_bytes();
          void* hold         = nullptr;
          if (free_before > leave) { CUDA_CHECK(cudaMalloc(&hold, free_before - leave)); }
          bool expected           = leave > peak;
          bool equal              = false;
          gprs::fallback_t reason = gprs::fallback_t::none;
          built                   = tester.build(
            model,
            tol,
            run,
            where + " with the device held",
            [&](
              bool ok, const gprs::built_arrays_t& out, const gprs::state_build_report_t& report) {
              reason = report.fallback;
              if (ok) { equal = tester.add_checks(where, check_built(out, st, out.groups)); }
            });
          if (hold) { CUDA_CHECK(cudaFree(hold)); }
          size_t free_after = free_device_bytes();
          size_t missing    = free_before > free_after ? free_before - free_after : 0;
          // What the build held is counted by the image memory and by the host resource, and
          // both are held against zero in every build. The free memory of the device is a
          // second look from outside: it must be back but for what the runtime keeps for
          // itself. On an H200 that is nothing on the pinned path; on the managed path 108 MB
          // stay with the runtime after a build with one allocation per array on a device
          // that is nearly full, and they do not add up over the builds (the end of the test).
          size_t kept   = path == gprs::memory_path_t::managed ? managed_kept_bytes : 2 * megabyte;
          bool restored = missing <= kept;
          bool ok       = built == expected &&
                    (built ? equal : reason == gprs::fallback_t::device_memory) && restored;
          printf(
            "%s %s with %zu MB of the device free: build returned %s%s, fallback %s, free "
            "device memory %.1f MB before and %.1f MB less after\n",
            ok ? "ok  " : "FAIL",
            where.c_str(),
            leave / megabyte,
            built ? "true" : "false",
            built ? (equal ? ", bits equal" : ", bits differ") : "",
            name(reason),
            (double)free_before / megabyte,
            (double)missing / megabyte);
          tester.failures += !ok;
        }
      }
    }
  }
  // What the runtime keeps does not grow with the builds.
  size_t free_end = free_device_bytes();
  bool no_growth  = free_end + managed_kept_bytes >= free_start;
  printf("%s free device memory: %.1f MB before the first build, %.1f MB after the last\n",
         no_growth ? "ok  " : "FAIL",
         (double)free_start / megabyte,
         (double)free_end / megabyte);
  tester.failures += !no_growth;
  printf("memory test: %lld builds, %d failures\n", (long long)tester.builds, tester.failures);
  return tester.failures ? 3 : 0;
}

// ---- The test above 2^31 nonzeros ----

// A 64-bit value per piece of 2^20 elements of an array.
std::vector<uint64_t> piece_hashes(const void* data, size_t size, size_t element)
{
  const size_t piece = (size_t)1 << 20;
  std::vector<uint64_t> hashes;
  const unsigned char* bytes = (const unsigned char*)data;
  for (size_t first = 0; first < size; first += piece) {
    size_t n               = std::min(piece, size - first) * element;
    const unsigned char* p = bytes + first * element;
    uint64_t h             = 0x9e3779b97f4a7c15ull ^ n;
    size_t k               = 0;
    for (; k + 8 <= n; k += 8) {
      uint64_t word;
      memcpy(&word, p + k, 8);
      h = (h ^ word) * 0x100000001b3ull;
      h = (h << 23) | (h >> 41);
    }
    for (; k < n; ++k) {
      h = (h ^ p[k]) * 0x100000001b3ull;
    }
    hashes.push_back(h);
  }
  return hashes;
}

// Rows of 33 entries, the largest light class, and one row in 4,096 with 300; columns of the
// sixteen kinds of the kernel tests, so that rows have none, one, two and many infinite terms
// on each side.
gprs::model_t big_model(int64_t nnz, int32_t ncols)
{
  const int32_t light = 33, heavy = 300, period = 4096;
  gprs::model_t model;
  model.ncols = ncols;
  model.col_lower.resize(ncols);
  model.col_upper.resize(ncols);
  model.cost.assign(ncols, 0.);
  model.col_type.resize(ncols);
  for (int32_t j = 0; j < ncols; ++j) {
    test::bounds_t bounds = test::column_kind(j);
    model.col_lower[j]    = bounds.lower;
    model.col_upper[j]    = bounds.upper;
    model.col_type[j]     = bounds.type;
  }
  int64_t per_period = (int64_t)(period - 1) * light + heavy;
  int64_t nrows      = nnz / per_period * period + (nnz % per_period + light - 1) / light;
  model.row_start.reserve(nrows + 1);
  model.row_lower.reserve(nrows);
  model.row_upper.reserve(nrows);
  model.col_index.resize(nnz);
  model.value.resize(nnz);
  int64_t e = 0;
  model.row_start.push_back(0);
  for (int64_t i = 0; e < nnz; ++i) {
    int32_t n      = (int32_t)std::min<int64_t>(i % period == 7 ? heavy : light, nnz - e);
    int32_t stride = ncols / n;
    int32_t first  = (uint32_t)(i * 2654435761u) % stride;
    for (int32_t k = 0; k < n; ++k, ++e) {
      model.col_index[e] = first + k * stride;
      model.value[e]     = (e % 3 == 0 ? -1. : 1.) * (1 + e % 5);
    }
    model.row_lower.push_back(i % 4 < 2 ? -2. : -gprs::inf);
    model.row_upper.push_back(i % 2 == 0 ? 3. : gprs::inf);
    model.row_start.push_back(e);
  }
  model.nrows = (int32_t)(model.row_start.size() - 1);
  return model;
}

int big_test(int64_t nnz, uint32_t groups, gprs::memory_path_t path)
{
  const int32_t ncols = 1 << 20;
  context_t context;
  build_variants_t variants;
  variants.groups = groups;
  variants.poison = true;
  if (nnz == 0) {
    // The largest model that the size plan fits into the free device memory less 2 GB.
    size_t room = free_device_bytes() - ((size_t)2 << 30);
    int64_t low = 0, high = (int64_t)1 << 36;
    while (high - low > (1 << 20)) {
      int64_t mid = low + (high - low) / 2;
      size_t peak = state_build_bytes((int32_t)(mid / 33) + 1, ncols, mid, path, variants).peak;
      (peak <= room ? low : high) = mid;
    }
    nnz = low;
  }
  int64_t least = ((int64_t)1 << 31) + ((int64_t)1 << 20);
  printf("big test: %lld nonzeros (%s 2^31 + 2^20), groups %u, %s path\n",
         (long long)nnz,
         nnz >= least ? "at least" : "BELOW",
         groups,
         name(path));
  fflush(stdout);
  auto start          = std::chrono::steady_clock::now();
  gprs::model_t model = big_model(nnz, ncols);
  printf("generated: %d rows, %d columns, %lld nonzeros, %.1f s\n",
         model.nrows,
         model.ncols,
         (long long)model.nnz(),
         seconds_since(start));
  fflush(stdout);

  // The host state, kept as one hash per piece of 2^20 elements of every array of the groups.
  gprs::tolerances_t tol;
  std::vector<std::vector<uint64_t>> want(image_state_arrays);
  int64_t infinite = 0, wide = 0;
  {
    start = std::chrono::steady_clock::now();
    gprs::state_t st(model, tol);
    double host_seconds = seconds_since(start);
    for (int32_t i = 0; i < model.nrows; ++i) {
      infinite += st.min_act.inf_count[i] > 0 || st.max_act.inf_count[i] > 0;
      wide += st.min_act.inf_slot[i] > UINT32_MAX || st.max_act.inf_slot[i] > UINT32_MAX;
    }
    start                           = std::chrono::steady_clock::now();
    std::vector<array_view_t> views = views_of(st);
    for (int k = 0; k < image_state_arrays; ++k) {
      if (groups & image_layout[first_state_array + k].group) {
        want[k] = piece_hashes(views[k].data, views[k].size, views[k].element);
      }
    }
    printf(
      "host state: %.1f s, hashes of its pieces %.1f s; %lld rows with infinite terms, %lld "
      "of them with a slot sum above 2^32\n",
      host_seconds,
      seconds_since(start),
      (long long)infinite,
      (long long)wide);
    fflush(stdout);
  }

  gprs::state_options_t options;
  options.memory_path = path;
  gprs::state_build_report_t report;
  gprs::memory_resource_t& memory = context.memory(path).host_arrays(options);
  bool equal                      = true;
  int compared                    = 0;
  {
    memory.reserve(gprs::state_array_bytes(model.nrows, model.ncols, model.nnz()));
    gprs::built_arrays_t out(memory);
    start          = std::chrono::steady_clock::now();
    bool built     = build_state(context, model, tol, options, variants, out, report);
    double seconds = seconds_since(start);
    memory.reserve(0);
    if (!built) {
      printf("FAIL the build returned false: %s (size plan %.2f GB)\n",
             name(report.fallback),
             report.device_bytes_planned / 1e9);
      return 1;
    }
    std::vector<array_view_t> views = views_of(out);
    for (int k = 0; k < image_state_arrays; ++k) {
      const array_layout_t& layout = image_layout[first_state_array + k];
      if (!(out.groups & layout.group)) { continue; }
      ++compared;
      std::vector<uint64_t> got = piece_hashes(views[k].data, views[k].size, views[k].element);
      size_t pieces             = 0;
      for (size_t piece = 0; piece < got.size() && piece < want[k].size(); ++piece) {
        pieces += got[piece] != want[k][piece];
      }
      if (got.size() != want[k].size() || pieces != 0 || views[k].nans != 0) {
        printf("FAIL %s: %zu of %zu pieces differ, %lld NaN\n",
               layout.name,
               got.size() != want[k].size() ? got.size() : pieces,
               got.size(),
               (long long)views[k].nans);
        equal = false;
      }
    }
    printf(
      "%s big test, groups %u delivered %u: %d arrays compared by pieces of 2^20 elements; "
      "build %.1f s (upload %.2f, device alloc %.2f, device %.3f, download %.2f, landing "
      "%.2f, device free %.2f); device peak %.2f GB (plan %.2f GB, %.1f bytes per nonzero), "
      "host arrays %.2f GB, uploaded %.2f GB\n",
      equal ? "ok  " : "FAIL",
      groups,
      out.groups,
      compared,
      seconds,
      report.seconds_upload,
      report.seconds_device_alloc,
      report.seconds_device,
      report.seconds_download,
      report.seconds_landing,
      report.seconds_device_free,
      report.device_bytes_peak / 1e9,
      report.device_bytes_planned / 1e9,
      (double)report.device_bytes_peak / nnz,
      report.host_bytes / 1e9,
      report.bytes_uploaded / 1e9);
  }
  return equal && compared > 0 ? 0 : 3;
}

// The four builds of an instance dump.
std::vector<run_t> dump_runs()
{
  std::vector<run_t> runs(4);
  runs[0].name                      = "pinned per_array, all 45 arrays";
  runs[0].options.memory_path       = gprs::memory_path_t::pinned;
  runs[0].variants.host_part        = host_part_t::device;
  runs[0].variants.poison           = true;
  runs[1].name                      = "managed one_block, all 45 arrays";
  runs[1].options.memory_path       = gprs::memory_path_t::managed;
  runs[1].variants.device_blocks    = device_blocks_t::one_block;
  runs[1].variants.host_part        = host_part_t::device;
  runs[1].variants.poison           = true;
  runs[2].name                      = "pinned one_block, the other kernels";
  runs[2].options.memory_path       = gprs::memory_path_t::pinned;
  runs[2].options.host_arrays       = gprs::host_arrays_t::prefault;
  runs[2].variants.device_blocks    = device_blocks_t::one_block;
  runs[2].variants.lock_adds        = lock_adds_t::when_nonzero;
  runs[2].variants.singletons       = singletons_t::in_fold;
  runs[2].variants.light_rows       = light_rows_t::one_thread;
  runs[2].variants.fold_counts      = fold_counts_t::tree;
  runs[3].name                      = "managed per_array, the other kernels, no hint";
  runs[3].options.memory_path       = gprs::memory_path_t::managed;
  runs[3].variants.lock_adds        = lock_adds_t::when_nonzero;
  runs[3].variants.singletons       = singletons_t::in_fold;
  runs[3].variants.light_rows       = light_rows_t::one_thread;
  runs[3].variants.fold_counts      = fold_counts_t::tree;
  runs[3].variants.managed_prefetch = true;
  runs[3].hint                      = false;
  return runs;
}

int dumps_test(int argc, char** argv)
{
  int repeats = 1;
  gprs::tolerances_t tol;
  tester_t tester;
  std::vector<run_t> runs = dump_runs();
  int64_t instances = 0, rows = 0, columns = 0, nonzeros = 0;
  for (int k = 2; k < argc; ++k) {
    std::string argument = argv[k];
    if (argument == "--repeat" && k + 1 < argc) {
      repeats = std::atoi(argv[++k]);
      continue;
    }
    if (argument == "--infinite-term" && k + 1 < argc) {
      tol.infinite_term = std::atof(argv[++k]);
      continue;
    }
    gprs::model_t model;
    std::string error;
    auto start = std::chrono::steady_clock::now();
    if (!gprs::read_csr_dump(argument, model, error)) {
      printf("FAIL %s: %s\n", argument.c_str(), error.c_str());
      ++tester.failures;
      continue;
    }
    double read_seconds = seconds_since(start);
    start               = std::chrono::steady_clock::now();
    gprs::state_t st(model, tol);
    double host_seconds = seconds_since(start);
    std::string name    = argument.substr(argument.find_last_of('/') + 1);
    size_t dot          = name.rfind(".csr");
    if (dot != std::string::npos) { name.resize(dot); }

    int failed        = tester.failures;
    int64_t builds    = tester.builds;
    int64_t arrays    = tester.arrays;
    int64_t different = tester.different;
    double peak       = 0;
    start             = std::chrono::steady_clock::now();
    for (int repeat = 0; repeat < repeats; ++repeat) {
      for (const run_t& run : runs) {
        std::string what = name + ", run " + std::to_string(repeat + 1) + ", " + run.name;
        tester.build(
          model,
          tol,
          run,
          what,
          [&](
            bool built, const gprs::built_arrays_t& out, const gprs::state_build_report_t& report) {
            tester.expect(
              built, what + ": the build returned false, " + gprs::device::name(report.fallback));
            if (!built) { return; }
            peak                     = std::max(peak, (double)report.device_bytes_peak);
            gprs::memory_path_t path = tester.context.resolve(run.options.memory_path);
            tester.add_checks(what, check_built(out, st, delivered_groups(path, run.variants)));
          });
      }
    }
    printf(
      "%s %s: %d rows, %d columns, %lld nonzeros; %lld builds, %lld arrays compared, %lld "
      "differ; read %.2f s, host state %.3f s, builds and comparisons %.2f s, device peak "
      "%.3f GB\n",
      tester.failures == failed ? "ok  " : "FAIL",
      name.c_str(),
      model.nrows,
      model.ncols,
      (long long)model.nnz(),
      (long long)(tester.builds - builds),
      (long long)(tester.arrays - arrays),
      (long long)(tester.different - different),
      read_seconds,
      host_seconds,
      seconds_since(start),
      peak / 1e9);
    fflush(stdout);
    ++instances;
    rows += model.nrows;
    columns += model.ncols;
    nonzeros += model.nnz();
  }
  printf(
    "dumps: %lld instances, %lld rows, %lld columns, %lld nonzeros, infinite_term %g, %d "
    "runs of 4 builds each; %lld builds, %lld arrays compared, %lld differ, %lld checks of "
    "a report, %d failures\n",
    (long long)instances,
    (long long)rows,
    (long long)columns,
    (long long)nonzeros,
    tol.infinite_term,
    repeats,
    (long long)tester.builds,
    (long long)tester.arrays,
    (long long)tester.different,
    (long long)tester.report_checks,
    tester.failures);
  return tester.failures != 0 || instances == 0 ? 3 : 0;
}

int dump_models(const std::string& directory)
{
  int written = 0, left_out = 0;
  for (const unit_model_t& unit : unit_models()) {
    gprs::model_t model = unit.make();
    if (!gprs::well_formed(model)) {
      printf("left out, not well_formed: %s\n", unit.name.c_str());
      ++left_out;
      continue;
    }
    std::string file;
    for (char c : unit.name) {
      bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
      if (plain) {
        file += c;
      } else if (!file.empty() && file.back() != '_') {
        file += '_';
      }
    }
    while (!file.empty() && file.back() == '_') {
      file.pop_back();
    }
    std::string error;
    std::string path = directory + "/" + file + ".csr";
    if (!gprs::write_csr_dump(path, model, error)) {
      fprintf(stderr, "state_build_test: %s\n", error.c_str());
      return 1;
    }
    printf("wrote %s: %s, %d rows, %d columns, %lld nonzeros\n",
           path.c_str(),
           unit.name.c_str(),
           model.nrows,
           model.ncols,
           (long long)model.nnz());
    ++written;
  }
  printf("%d dumps written, %d models left out\n", written, left_out);
  return written > 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv)
{
  std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "--memory") { return memory_test(); }
  if (mode == "--managed-edge") { return managed_edge(argc > 2 ? std::atoll(argv[2]) : 16); }
  if (mode == "--dumps") { return dumps_test(argc, argv); }
  if (mode == "--dump-models") {
    if (argc < 3) {
      fprintf(stderr, "usage: state_build_test --dump-models <directory>\n");
      return 2;
    }
    return dump_models(argv[2]);
  }
  if (mode == "--big") {
    int64_t nnz              = 0;
    uint32_t groups          = 15;
    gprs::memory_path_t path = gprs::memory_path_t::pinned;
    for (int k = 2; k < argc; ++k) {
      std::string argument = argv[k];
      if (argument == "--groups" && k + 1 < argc) {
        groups = (uint32_t)std::atoi(argv[++k]);
      } else if (argument == "--path" && k + 1 < argc) {
        path = std::string(argv[++k]) == "managed" ? gprs::memory_path_t::managed
                                                   : gprs::memory_path_t::pinned;
      } else {
        nnz = std::atoll(argv[k]);
      }
    }
    return big_test(nnz, groups, path);
  }
  if (!mode.empty()) {
    fprintf(stderr, "state_build_test: unknown mode %s\n", mode.c_str());
    return 2;
  }

  tester_t tester;
  std::vector<unit_model_t> models = unit_models();

  // The first part: the eight arrays of the 24 models, and their two faults.
  for (const unit_model_t& unit : models) {
    if (unit.eight) { tester.check_eight(unit.name, unit.make()); }
  }
  gprs::model_t faulty = random_model(300, 300, 20, 22);
  tester.check_old_fault(faulty, fault_t::reverse_column);
  tester.check_old_fault(faulty, fault_t::drop_lock);
  printf("the eight arrays: %lld builds, %d failures\n", (long long)tester.builds, tester.failures);
  int64_t eight_builds = tester.builds;

  // The second part: level 1 on every model. A model that is not well_formed is compared with
  // state_t in a release build only: its constructor asserts well_formed.
  int outside = 0;
  for (const unit_model_t& unit : models) {
    gprs::model_t model = unit.make();
    bool in_contract    = gprs::well_formed(model);
    if (!in_contract && assertion_build) {
      printf(
        "     %s: not well_formed, so no array is compared with state_t in a build with "
        "assertions%s\n",
        unit.name.c_str(),
        unit.eight ? "; its eight arrays were compared with the host loop" : "");
      ++outside;
      continue;
    }
    tester.check_level1(unit.name, model, in_contract);
  }

  // The planted faults of the new groups, through the build.
  std::vector<int32_t> expected;
  tester.check_fault("singleton_plus_one",
                     fault_t::singleton_plus_one,
                     test::singleton_model(expected),
                     [](const std::string& array) { return array == "row_singletons"; });
  tester.check_fault(
    "singleton_plus_one with singletons in_fold",
    fault_t::singleton_plus_one,
    test::singleton_model(expected),
    [](const std::string& array) { return array == "row_singletons"; },
    [](run_t& run) { run.variants.singletons = singletons_t::in_fold; });
  auto sums = [](const std::string& array) {
    return array == "min_act.hi" || array == "min_act.lo" || array == "max_act.hi" ||
           array == "max_act.lo";
  };
  tester.check_fault("fold_merge_order on rows of 5 to 64 entries",
                     fault_t::fold_merge_order,
                     sums_model(8, 500, 4000, 5, 60),
                     sums);
  tester.check_fault("fold_merge_order on rows of 65 to 2,000 entries",
                     fault_t::fold_merge_order,
                     sums_model(9, 2000, 300, 65, 1936),
                     sums);
  tester.check_fault(
    "fill_wrong_constant", fault_t::fill_wrong_constant, faulty, [](const std::string& array) {
      return array == "implied_lower";
    });
  tester.check_fault(
    "reverse_column", fault_t::reverse_column, faulty, [](const std::string& array) {
      return array == "csc.index" || array == "csc.twin" || array == "csr.twin" ||
             array == "csc.value";
    });
  tester.check_fault("drop_lock", fault_t::drop_lock, faulty, [](const std::string& array) {
    return array == "up_locks";
  });

  // A race in the block kernel gives a wrong count now and then: 100 builds per form of the
  // counts on a model of heavy rows with infinite terms.
  {
    gprs::model_t heavy = test::heavy_model(21, 400, 6000);
    gprs::tolerances_t tol;
    gprs::state_t st(heavy, tol);
    int failed = tester.failures;
    for (fold_counts_t counts : {fold_counts_t::atomic_when_nonzero, fold_counts_t::tree}) {
      for (int repeat = 0; repeat < 100; ++repeat) {
        run_t run;
        run.options.memory_path =
          repeat % 2 ? gprs::memory_path_t::managed : gprs::memory_path_t::pinned;
        run.variants.fold_counts = counts;
        std::string what         = "400 heavy rows, build " + std::to_string(repeat + 1);
        tester.build(
          heavy,
          tol,
          run,
          what,
          [&](bool built, const gprs::built_arrays_t& out, const gprs::state_build_report_t&) {
            tester.expect(built, what + ": the build returned false");
            if (built) { tester.add_checks(what, check_built(out, st, out.groups)); }
          });
      }
    }
    printf(
      "%s 400 heavy rows with infinite terms: 100 builds with each form of the counts, both "
      "paths in turn\n",
      tester.failures == failed ? "ok  " : "FAIL");
  }

  failure_tests(tester);

  printf(
    "state_build_test: %lld builds (%lld of the eight arrays, %lld of level 1 and after), "
    "%lld arrays compared, %lld differ, %lld checks of a report, %d models outside the "
    "contract not compared with state_t, %d failures\n",
    (long long)tester.builds,
    (long long)eight_builds,
    (long long)(tester.builds - eight_builds),
    (long long)tester.arrays,
    (long long)tester.different,
    (long long)tester.report_checks,
    outside,
    tester.failures);
  return tester.failures ? 3 : 0;
}
