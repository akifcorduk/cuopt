/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The hook of the state build, without a device: a source of the test builds the arrays on the
// host (it constructs a second state and moves arrays out of it).

#include "../tools/state_flags.hpp"
#include "harness.hpp"
#include "oracle.hpp"
#include "test_state_support.hpp"

#include <gprs/presolve.hpp>
#include <gprs/state_compare.hpp>
#include <gprs/state_source.hpp>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace gprs;

namespace {

// The arrays of the groups, moved out of a state that the host built.
void take_groups(state_t& st, uint32_t groups, built_arrays_t& out)
{
  if (groups & built_group::column_store) {
    out.csc.start = std::move(st.csc.start);
    out.csc.size  = std::move(st.csc.size);
    out.csc.index = std::move(st.csc.index);
    out.csc.value = std::move(st.csc.value);
    out.csc.twin  = std::move(st.csc.twin);
    out.csr.twin  = std::move(st.csr.twin);
  }
  if (groups & built_group::locks) {
    out.down_locks = std::move(st.down_locks);
    out.up_locks   = std::move(st.up_locks);
  }
  if (groups & built_group::singletons) { out.row_singletons = std::move(st.row_singletons); }
  if (groups & built_group::activities) {
    out.min_act = std::move(st.min_act);
    out.max_act = std::move(st.max_act);
  }
  if (groups & built_group::derived) {
    out.csr.used              = std::move(st.csr.used);
    out.csr.capacity          = std::move(st.csr.capacity);
    out.csr.size              = std::move(st.csr.size);
    out.csc.used              = std::move(st.csc.used);
    out.csc.capacity          = std::move(st.csc.capacity);
    out.row_alive             = std::move(st.row_alive);
    out.row_free_size         = std::move(st.row_free_size);
    out.row_version           = std::move(st.row_version);
    out.col_status            = std::move(st.col_status);
    out.implied_lower         = std::move(st.implied_lower);
    out.implied_upper         = std::move(st.implied_upper);
    out.implied_lower_row     = std::move(st.implied_lower_row);
    out.implied_upper_row     = std::move(st.implied_upper_row);
    out.implied_lower_version = std::move(st.implied_lower_version);
    out.implied_upper_version = std::move(st.implied_upper_version);
  }
  if (groups & built_group::input_copies) {
    out.csr.start = std::move(st.csr.start);
    out.csr.index = std::move(st.csr.index);
    out.csr.value = std::move(st.csr.value);
    out.row_lower = std::move(st.row_lower);
    out.row_upper = std::move(st.row_upper);
    out.col_lower = std::move(st.col_lower);
    out.col_upper = std::move(st.col_upper);
    out.cost      = std::move(st.cost);
    out.col_type  = std::move(st.col_type);
  }
  out.groups = groups;
}

double seconds_from(std::chrono::steady_clock::time_point begin)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

// Plain memory that keeps the hints it was given and counts what is out.
class noting_memory_t final : public memory_resource_t {
 public:
  void* allocate(size_t bytes) override
  {
    ++out;
    return plain_host_memory().allocate(bytes);
  }
  void deallocate(void* block, size_t bytes) noexcept override
  {
    --out;
    plain_host_memory().deallocate(block, bytes);
  }
  bool reserve(size_t bytes) override
  {
    hints.push_back(bytes);
    return bytes == 0 || !refuse_hint;
  }
  memory_counters_t counters() const override { return memory_counters_t(); }
  const char* name() const override { return "noting"; }

  std::vector<size_t> hints;
  int64_t out      = 0;
  bool refuse_hint = false;
};

// A state source without a device.
class host_source_t final : public state_source_t {
 public:
  memory_resource_t& host_arrays(const state_options_t&) override
  {
    ++asked;
    return *memory;
  }

  bool build(const model_t& model,
             const options_t& options,
             built_arrays_t& out,
             state_build_report_t& report) override
  {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    ++calls;
    report.memory_path      = memory_path_t::pinned;
    report.bytes_uploaded   = 11;
    report.bytes_downloaded = 22;
    report.host_bytes       = 33;
    if (fail != fallback_t::none) {
      // An attempt takes time before it fails.
      while (seconds_from(begin) < 0.002) {}
      report.seconds_upload = report.seconds_device = report.seconds_download = 0.001;
      report.fallback                                                         = fail;
      return false;
    }
    state_t st(model, options.tol, *memory);
    take_groups(st, groups, out);
    report.seconds_device = seconds_from(begin);
    return true;
  }

  memory_resource_t* memory = &plain_host_memory();
  uint32_t groups           = built_group::all;
  fallback_t fail           = fallback_t::none;
  int32_t asked             = 0;
  int32_t calls             = 0;
};

// Rows, integer and continuous columns, entries.
model_t mixed_model(uint64_t seed, int32_t nrows = 17, int32_t ncols = 23)
{
  state_test::rng_t rng(seed);
  state_test::model_options_t o;
  o.nrows       = nrows;
  o.ncols       = ncols;
  o.density     = 0.3;
  o.long_rows   = nrows > 0 ? 1 : 0;
  model_t model = state_test::random_model(rng, o);
  if (ncols > 1) {
    model.col_type[0] = 1;
    model.col_type[1] = 0;
  }
  return model;
}

std::vector<model_t> models_with_empty_ones()
{
  std::vector<model_t> models;
  for (uint64_t seed = 1; seed <= 4; ++seed) {
    models.push_back(mixed_model(seed, 6 + 5 * (int32_t)seed, 30 - 4 * (int32_t)seed));
  }
  models.push_back(mixed_model(5, 0, 7));  // no rows
  models.push_back(mixed_model(6, 7, 0));  // no columns
  models.push_back(mixed_model(7, 0, 0));
  model_t no_entry = mixed_model(8, 5, 6);  // rows and columns, no entry
  no_entry.col_index.clear();
  no_entry.value.clear();
  no_entry.row_start.assign(6, 0);
  models.push_back(no_entry);
  // One long row above the light rows, so that a fold needs the lanes of the state.
  models.push_back(mixed_model(9, 3, 300));
  return models;
}

bool equal_states(const state_t& a, const state_t& b)
{
  std::string report;
  bool equal = compare_states(a, b, report);
  if (!equal) { GPRS_CHECK(report.empty()); }
  return equal;
}

bool same_seconds_parts(const state_build_report_t& r, double value)
{
  return r.seconds_upload == value && r.seconds_device_alloc == value &&
         r.seconds_device == value && r.seconds_device_free == value &&
         r.seconds_download == value && r.seconds_landing == value;
}

// What a presolve returns but its seconds and how its state was built.
bool same_result(const result_t& a, const result_t& b)
{
  return a.status == b.status && a.hash == b.hash && a.phase_hash == b.phase_hash &&
         a.build_hash == b.build_hash && a.rounds == b.rounds && a.rebuilds == b.rebuilds &&
         a.fixed_point == b.fixed_point && a.dual_findings == b.dual_findings &&
         a.objective_offset_low == b.objective_offset_low &&
         model_hash(a.reduced) == model_hash(b.reduced) &&
         postsolve_hash(a.postsolve) == postsolve_hash(b.postsolve) &&
         a.start.findings == b.start.findings;
}

std::vector<oracle::case_t> generated_cases()
{
  std::vector<oracle::case_t> cases;
  oracle::generator_options_t mixed;
  oracle::generator_options_t integer;
  integer.max_line_cols = 0;
  integer.max_enum_cols = 6;
  integer.max_rows      = 6;
  oracle::generator_options_t continuous;
  continuous.max_line_cols = 6;
  continuous.max_enum_cols = 1;
  continuous.p_continuous  = 1.;
  for (uint64_t seed = 1; seed <= 60; ++seed) {
    cases.push_back(oracle::generate(seed, mixed));
    cases.push_back(oracle::generate(1000 + seed, integer));
    cases.push_back(oracle::generate(2000 + seed, continuous));
  }
  return cases;
}

int flag(std::vector<const char*> words, options_t& o, int* index = nullptr)
{
  std::vector<char*> argv;
  for (const char* word : words) {
    argv.push_back((char*)word);
  }
  int i     = 0;
  int taken = gprs_tools::take_state_flag((int)argv.size(), argv.data(), i, o);
  if (index != nullptr) { *index = i; }
  return taken;
}

}  // namespace

GPRS_TEST(state_source_options_defaults)
{
  options_t options;
  const state_options_t& s = options.state;
  GPRS_CHECK(s.state_build == state_build_t::automatic);
  GPRS_CHECK_EQ(s.state_build_min_nnz, 1300000);
  GPRS_CHECK(s.memory_path == memory_path_t::automatic);
  GPRS_CHECK(s.host_arrays == host_arrays_t::zero_filled);
  GPRS_CHECK(!s.huge_pages);
  GPRS_CHECK(s.on_device_failure == device_failure_t::host);
  GPRS_CHECK_EQ(s.byte_budget, 0);
  GPRS_CHECK(state_options_in_range(s));
  state_options_t wrong = s;
  wrong.state_build     = (state_build_t)3;
  GPRS_CHECK(!state_options_in_range(wrong));
  wrong             = s;
  wrong.byte_budget = -1;
  GPRS_CHECK(!state_options_in_range(wrong));
  state_build_report_t report;
  GPRS_CHECK(report.built_by == built_by_t::host && report.fallback == fallback_t::none);
  GPRS_CHECK(same_seconds_parts(report, 0.) && report.seconds_failed_attempt == 0.);
  GPRS_CHECK_EQ(state_host_seconds(1.5, report), 1.5);
  report.seconds_upload = report.seconds_device = report.seconds_landing = 0.25;
  report.seconds_failed_attempt                                          = 0.125;
  GPRS_CHECK_EQ(state_host_seconds(1.5, report), 0.625);
}

GPRS_TEST(state_source_all_groups_equal_the_host_state)
{
  tolerances_t tol;
  for (const model_t& model : models_with_empty_ones()) {
    GPRS_REQUIRE(well_formed(model));
    state_t host(model, tol);
    state_t source_state(model, tol);
    built_arrays_t built(plain_host_memory());
    take_groups(source_state, built_group::all, built);
    const void* index = built.csc.index.data();
    const void* hi    = built.min_act.hi.data();
    const void* cost  = built.cost.data();
    state_t st(model, tol, plain_host_memory(), std::move(built));
    GPRS_CHECK(equal_states(host, st));
    GPRS_CHECK_EQ(state_hash(host), state_hash(st));
    GPRS_CHECK(st.consistency_error().empty());
    // A move of blocks: the state holds the arrays that were built.
    GPRS_CHECK(st.csc.index.data() == index && st.min_act.hi.data() == hi);
    GPRS_CHECK(st.cost.data() == cost);
    GPRS_CHECK(built.csc.index.empty() && built.min_act.hi.empty() && built.cost.empty());
  }
}

GPRS_TEST(state_source_every_subset_of_the_groups)
{
  tolerances_t tol;
  tol.infinite_term = 50.;
  for (const model_t& model : models_with_empty_ones()) {
    state_t host(model, tol);
    uint64_t host_hash = state_hash(host);
    for (uint32_t groups = 0; groups <= built_group::all; ++groups) {
      noting_memory_t memory;
      {
        state_t source_state(model, tol, memory);
        built_arrays_t built(memory);
        take_groups(source_state, groups, built);
        state_t st(model, tol, memory, std::move(built));
        std::string report;
        bool equal = compare_states(host, st, report);
        if (!equal) {
          GPRS_CHECK_EQ(groups, 99u);
          GPRS_CHECK(report.empty());
          return;
        }
        GPRS_CHECK_EQ(state_hash(st), host_hash);
        GPRS_CHECK(st.memory == &memory);
        // The lanes are there also when the activities came built: a fold of a long row works.
        GPRS_CHECK_EQ(st.lane_scratch.size(), (size_t)(2 * max_activity_lanes));
        if (!st.consistency_error().empty()) {
          GPRS_CHECK_EQ(groups, 99u);
          return;
        }
      }
      GPRS_CHECK_EQ(memory.out, 0);
    }
  }
}

GPRS_TEST(state_source_positions_of_the_switch)
{
  model_t model = mixed_model(21, 40, 50);
  int64_t nnz   = model.nnz();
  GPRS_REQUIRE(nnz > 10);
  options_t options;
  state_t host(model, options.tol);
  struct position_t {
    state_build_t state_build;
    int64_t min_nnz;
    bool with_source;
    bool by_source;
  };
  position_t positions[] = {
    {state_build_t::automatic, 1300000, true, false},  // the default: a small model
    {state_build_t::automatic, nnz + 1, true, false},  // one below the threshold
    {state_build_t::automatic, nnz, true, true},       // at the threshold
    {state_build_t::automatic, 0, true, true},
    {state_build_t::automatic, nnz, false, false},  // no source to ask
    {state_build_t::host, 0, true, false},
    {state_build_t::host, nnz, false, false},
    {state_build_t::device, 1300000, true, true},  // forced, whatever the size
    {state_build_t::device, 0, false, false},      // the library has nobody else
  };
  for (const position_t& p : positions) {
    noting_memory_t memory;
    host_source_t source;
    source.memory                     = &memory;
    options.state.state_build         = p.state_build;
    options.state.state_build_min_nnz = p.min_nnz;
    {
      std::optional<state_t> state;
      state_build_report_t report;
      report.fallback = fallback_t::size_plan;  // the report is set from scratch
      GPRS_CHECK(
        build_call_state(model, options, p.with_source ? &source : nullptr, state, report));
      GPRS_REQUIRE(state.has_value());
      GPRS_CHECK(equal_states(host, *state));
      GPRS_CHECK(report.fallback == fallback_t::none);
      GPRS_CHECK_EQ(report.seconds_failed_attempt, 0.);
      GPRS_CHECK(report.minor_faults >= 0);
      GPRS_CHECK_EQ(report.huge_bytes_asked, 0);
      if (p.by_source) {
        GPRS_CHECK(report.built_by == built_by_t::device);
        GPRS_CHECK(source.calls == 1 && source.asked == 1);
        GPRS_CHECK(state->memory == &memory);
        GPRS_CHECK(report.seconds_device > 0. && report.memory_path == memory_path_t::pinned);
        GPRS_CHECK(report.bytes_uploaded == 11 && report.host_bytes == 33);
        // The hint for the arrays of the state, and its end.
        GPRS_REQUIRE(memory.hints.size() == 2);
        GPRS_CHECK_EQ(memory.hints[0], state_array_bytes(model.nrows, model.ncols, nnz));
        GPRS_CHECK_EQ(memory.hints[1], (size_t)0);
      } else {
        // Zeros for a build by the host.
        GPRS_CHECK(report.built_by == built_by_t::host);
        GPRS_CHECK(source.calls == 0 && source.asked == 0 && memory.hints.empty());
        GPRS_CHECK(state->memory == &plain_host_memory());
        GPRS_CHECK(same_seconds_parts(report, 0.));
        GPRS_CHECK(report.memory_path == memory_path_t::automatic);
        GPRS_CHECK(report.bytes_uploaded == 0 && report.host_bytes == 0);
      }
    }
    GPRS_CHECK_EQ(memory.out, 0);
  }
}

GPRS_TEST(state_source_huge_pages_on_the_host)
{
  model_t model = mixed_model(22, 40, 50);
  options_t options;
  state_t host(model, options.tol);
  options.state.huge_pages = true;
  memory_counters_t before = huge_page_host_memory().counters();
  {
    std::optional<state_t> state;
    state_build_report_t report;
    GPRS_CHECK(build_call_state(model, options, nullptr, state, report));
    GPRS_REQUIRE(state.has_value());
    GPRS_CHECK(state->memory == &huge_page_host_memory());
    GPRS_CHECK(equal_states(host, *state));
    GPRS_CHECK(report.built_by == built_by_t::host);
    memory_counters_t held = huge_page_host_memory().counters();
    // One block for the 45 arrays.
    GPRS_CHECK_EQ(held.allocations, before.allocations + 1);
    GPRS_CHECK_EQ(held.bytes_now,
                  before.bytes_now + (size_t)129 * 40 + (size_t)86 * 50 + (size_t)40 * model.nnz());
#if defined(__linux__)
    GPRS_CHECK_EQ(report.huge_bytes_asked, (int64_t)huge_page_bytes);
#else
    GPRS_CHECK_EQ(report.huge_bytes_asked, 0);
#endif
  }
  GPRS_CHECK_EQ(huge_page_host_memory().counters().bytes_now, before.bytes_now);
  // The whole presolve on that memory gives the result of the plain one.
  options_t plain;
  plain.phase_hashes   = true;
  options.phase_hashes = true;
  for (const oracle::case_t& c : generated_cases()) {
    result_t a = presolve(c.model, plain);
    result_t b = presolve(c.model, options);
    if (!same_result(a, b)) {
      GPRS_CHECK(same_result(a, b));
      return;
    }
  }
  GPRS_CHECK_EQ(huge_page_host_memory().counters().bytes_now, before.bytes_now);
}

GPRS_TEST(state_source_presolve_gives_the_host_result)
{
  std::vector<oracle::case_t> cases = generated_cases();
  options_t host_options;
  host_options.phase_hashes = true;
  options_t options         = host_options;
  options.state.state_build = state_build_t::device;
  int32_t reduced = 0, integer_columns = 0, continuous_columns = 0, started = 0;
  for (size_t k = 0; k < cases.size(); ++k) {
    const model_t& model = cases[k].model;
    result_t host        = presolve(model, host_options);
    host_source_t source;
    // Every group in turn, and all of them.
    source.groups   = k % 3 == 0 ? built_group::all : (uint32_t)(1 + k % 63);
    result_t result = presolve(model, options, &source);
    if (!same_result(host, result)) {
      GPRS_CHECK(same_result(host, result));
      GPRS_CHECK_EQ(k, (size_t)999999);
      return;
    }
    GPRS_CHECK(source.calls == 1);
    GPRS_CHECK(result.state_build.built_by == built_by_t::device);
    GPRS_CHECK(host.state_build.built_by == built_by_t::host);
    // The hash of the state as built, before the start step; no element of the phase hashes.
    GPRS_CHECK_EQ(result.build_hash, state_hash(state_t(model, options.tol)));
    GPRS_CHECK(result.build_hash != 0);
    GPRS_CHECK(result.phase_hash.empty() || result.phase_hash[0] != result.build_hash);
    // The seconds of the report: a host build has none, and the release is timed on both.
    GPRS_CHECK(same_seconds_parts(host.state_build, 0.));
    GPRS_CHECK_EQ(state_host_seconds(host.seconds_state, host.state_build), host.seconds_state);
    GPRS_CHECK(result.state_build.seconds_device > 0.);
    GPRS_CHECK(result.state_build.seconds_device <= result.seconds_state);
    GPRS_CHECK(state_host_seconds(result.seconds_state, result.state_build) >= 0.);
    GPRS_CHECK(host.seconds_release > 0. && result.seconds_release > 0.);
    GPRS_CHECK(host.seconds_state <= host.seconds && result.seconds_state <= result.seconds);
    reduced += host.status == status_t::reduced || host.status == status_t::reduced_to_empty;
    started += !host.phase_hash.empty();
    for (uint8_t type : model.col_type) {
      integer_columns += type == 1;
      continuous_columns += type == 0;
    }
    // presolve(model, options) is the call without a source.
    if (k < 10) {
      result_t none = presolve(model, host_options, nullptr);
      GPRS_CHECK(same_result(host, none));
    }
  }
  // The cases are no empty test.
  std::printf(
    "    %zu cases: %d reduced, %d past the start step, %d integer and %d continuous "
    "columns\n",
    cases.size(),
    reduced,
    started,
    integer_columns,
    continuous_columns);
  GPRS_CHECK(reduced >= 50 && started >= 150);
  GPRS_CHECK(integer_columns >= 300 && continuous_columns >= 150);

  // Without phase hashes there is no build hash.
  options_t quiet;
  quiet.state.state_build = state_build_t::device;
  host_source_t source;
  result_t result = presolve(cases[0].model, quiet, &source);
  GPRS_CHECK(result.build_hash == 0 && result.phase_hash.empty());
  GPRS_CHECK_EQ(result.hash, presolve(cases[0].model, options_t()).hash);
}

GPRS_TEST(state_source_failed_build_falls_back_to_the_host)
{
  std::vector<oracle::case_t> cases = generated_cases();
  options_t host_options;
  host_options.phase_hashes = true;
  options_t options         = host_options;
  options.state.state_build = state_build_t::device;
  fallback_t reasons[]      = {fallback_t::byte_budget,
                               fallback_t::device_memory,
                               fallback_t::host_memory,
                               fallback_t::size_plan};
  for (size_t k = 0; k < 12; ++k) {
    const model_t& model = cases[k].model;
    result_t host        = presolve(model, host_options);
    noting_memory_t memory;
    host_source_t source;
    source.memory   = &memory;
    source.fail     = reasons[k % 4];
    result_t result = presolve(model, options, &source);
    GPRS_CHECK(same_result(host, result));
    const state_build_report_t& r = result.state_build;
    GPRS_CHECK(r.built_by == built_by_t::host_after_device);
    GPRS_CHECK(r.fallback == reasons[k % 4]);
    GPRS_CHECK_EQ(source.calls, 1);
    // The seconds of the attempt are one figure, inside the state seconds and no host seconds.
    GPRS_CHECK(r.seconds_failed_attempt >= 0.002);
    GPRS_CHECK(r.seconds_failed_attempt <= result.seconds_state);
    GPRS_CHECK(same_seconds_parts(r, 0.));
    double host_part = state_host_seconds(result.seconds_state, r);
    GPRS_CHECK(host_part >= 0. && host_part < result.seconds_state - 0.0019);
    GPRS_CHECK(result.seconds_release > 0.);
    // The hint was given and has ended, and nothing of the attempt is left.
    GPRS_CHECK(memory.hints.size() == 2 && memory.hints[1] == 0 && memory.out == 0);

    // The switch makes it an error: nothing runs.
    options_t strict               = options;
    strict.state.on_device_failure = device_failure_t::error;
    host_source_t failing          = source;
    failing.calls                  = 0;
    result_t failed                = presolve(model, strict, &failing);
    const state_build_report_t& f  = failed.state_build;
    GPRS_CHECK(failed.status == status_t::failed);
    GPRS_CHECK(std::strcmp(status_name(failed.status), "failed") == 0);
    GPRS_CHECK(f.fallback == reasons[k % 4] && failing.calls == 1);
    GPRS_CHECK(f.seconds_failed_attempt >= 0.002 && same_seconds_parts(f, 0.));
    GPRS_CHECK(failed.reduced.nrows == 0 && failed.reduced.ncols == 0);
    GPRS_CHECK(failed.phase_hash.empty() && failed.build_hash == 0 && failed.rounds == 0);
    GPRS_CHECK_EQ(failed.seconds_release, 0.);
    GPRS_CHECK(failed.seconds >= failed.seconds_state && failed.seconds_state >= 0.002);
    GPRS_CHECK_EQ(failed.hash, model_hash(model_t()));
    std::optional<state_t> state;
    state_build_report_t report;
    GPRS_CHECK(!build_call_state(model, strict, &failing, state, report));
    GPRS_CHECK(!state.has_value() && report.fallback == reasons[k % 4]);
    GPRS_CHECK(memory.out == 0);
  }

  // The resource of the source refuses the block of the hint: no build is tried.
  const model_t& model = cases[0].model;
  noting_memory_t memory;
  memory.refuse_hint = true;
  host_source_t source;
  source.memory = &memory;
  std::optional<state_t> state;
  state_build_report_t report;
  GPRS_CHECK(build_call_state(model, options, &source, state, report));
  GPRS_REQUIRE(state.has_value());
  GPRS_CHECK(report.built_by == built_by_t::host_after_device);
  GPRS_CHECK(report.fallback == fallback_t::host_memory);
  GPRS_CHECK(source.calls == 0 && state->memory == &plain_host_memory());
  GPRS_CHECK(equal_states(state_t(model, options.tol), *state));
  options.state.on_device_failure = device_failure_t::error;
  GPRS_CHECK(!build_call_state(model, options, &source, state, report));
  GPRS_CHECK(!state.has_value() && report.fallback == fallback_t::host_memory);
}

GPRS_TEST(state_source_tool_flags)
{
  options_t o;
  int index = -1;
  GPRS_CHECK_EQ(flag({"--state-build", "device"}, o, &index), 1);
  GPRS_CHECK(o.state.state_build == state_build_t::device && index == 1);
  GPRS_CHECK_EQ(flag({"--state-build", "host"}, o), 1);
  GPRS_CHECK(o.state.state_build == state_build_t::host);
  GPRS_CHECK_EQ(flag({"--state-build", "auto"}, o), 1);
  GPRS_CHECK(o.state.state_build == state_build_t::automatic);
  GPRS_CHECK_EQ(flag({"--state-build", "gpu"}, o), -1);
  GPRS_CHECK_EQ(flag({"--state-build"}, o), -1);
  GPRS_CHECK_EQ(flag({"--state-build-min-nnz", "0"}, o), 1);
  GPRS_CHECK_EQ(o.state.state_build_min_nnz, 0);
  GPRS_CHECK_EQ(flag({"--state-build-min-nnz", "9223372036854775807"}, o), 1);
  GPRS_CHECK_EQ(o.state.state_build_min_nnz, INT64_MAX);
  GPRS_CHECK_EQ(flag({"--state-build-min-nnz", "-1"}, o), -1);
  GPRS_CHECK_EQ(flag({"--state-build-min-nnz", "1e6"}, o), -1);
  GPRS_CHECK_EQ(flag({"--state-build-min-nnz", ""}, o), -1);
  GPRS_CHECK_EQ(o.state.state_build_min_nnz, INT64_MAX);
  GPRS_CHECK_EQ(flag({"--memory-path", "managed"}, o), 1);
  GPRS_CHECK(o.state.memory_path == memory_path_t::managed);
  GPRS_CHECK_EQ(flag({"--memory-path", "pinned"}, o), 1);
  GPRS_CHECK(o.state.memory_path == memory_path_t::pinned);
  GPRS_CHECK_EQ(flag({"--memory-path", "automatic"}, o), -1);
  const char* kinds[] = {"zero_filled", "prefault", "untouched", "locked"};
  for (int k = 0; k < 4; ++k) {
    GPRS_CHECK_EQ(flag({"--host-arrays", kinds[k]}, o), 1);
    GPRS_CHECK_EQ((int)o.state.host_arrays, k);
  }
  GPRS_CHECK_EQ(flag({"--host-arrays", "pinned"}, o), -1);
  GPRS_CHECK_EQ(flag({"--on-device-failure", "error"}, o), 1);
  GPRS_CHECK(o.state.on_device_failure == device_failure_t::error);
  GPRS_CHECK_EQ(flag({"--on-device-failure", "host"}, o), 1);
  GPRS_CHECK(o.state.on_device_failure == device_failure_t::host);
  GPRS_CHECK_EQ(flag({"--byte-budget", "123456789012"}, o), 1);
  GPRS_CHECK_EQ(o.state.byte_budget, 123456789012);
  GPRS_CHECK_EQ(flag({"--byte-budget"}, o), -1);
  GPRS_CHECK(!o.state.huge_pages && !o.phase_hashes);
  GPRS_CHECK_EQ(flag({"--huge-pages", "x"}, o, &index), 1);
  GPRS_CHECK(o.state.huge_pages && index == 0);
  GPRS_CHECK_EQ(flag({"--phase-hashes"}, o), 1);
  GPRS_CHECK(o.phase_hashes);
  GPRS_CHECK_EQ(flag({"--primal-only"}, o, &index), 0);
  GPRS_CHECK_EQ(index, 0);
  GPRS_CHECK(state_options_in_range(o.state));

  // What a tool refuses.
  options_t asked;
  GPRS_CHECK(gprs_tools::state_flags_error(asked, false) == nullptr);
  asked.state.state_build = state_build_t::device;
  GPRS_CHECK(gprs_tools::state_flags_error(asked, false) != nullptr);
  GPRS_CHECK(gprs_tools::state_flags_error(asked, true) == nullptr);
  asked.state.huge_pages = true;
  GPRS_CHECK(gprs_tools::state_flags_error(asked, true) == nullptr);
  asked.state.host_arrays = host_arrays_t::locked;
  GPRS_CHECK(gprs_tools::state_flags_error(asked, true) != nullptr);
  asked.state.huge_pages = false;
  GPRS_CHECK(gprs_tools::state_flags_error(asked, true) == nullptr);
  // A name for every value.
  GPRS_CHECK(std::strcmp(gprs_tools::built_by_names[(int)built_by_t::host_after_device],
                         "host_after_device") == 0);
  GPRS_CHECK(std::strcmp(gprs_tools::fallback_names[(int)fallback_t::size_plan], "size_plan") == 0);
  GPRS_CHECK(std::strcmp(gprs_tools::memory_path_names[(int)memory_path_t::managed], "managed") ==
             0);
}
