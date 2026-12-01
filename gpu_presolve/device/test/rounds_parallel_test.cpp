/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The parallel-rows sub-step of the device phase (device/src/rounds.cu) against the same
// sub-step as host loops (tests/test_parallel_bulk_support.hpp of the host project, which
// calls the functions that the kernels call): on generated models with buckets of
// proportional rows, short and long, the phase with that sub-step alone must write the
// records of the host loops, round by round and in their order, and leave the engine the model
// that they leave. With the sub-step switched off the engine makes the same merges; staged and
// locked transfers and a second run give the same result.
// Returns 0 when everything is as expected, 3 otherwise.

#include "../../tests/test_parallel_bulk_support.hpp"

#include <gprs/device/context.hpp>
#include <gprs/device/rounds.hpp>
#include <gprs/device/state_build.hpp>
#include <gprs/presolve.hpp>

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace gprs;

namespace {

int failures = 0;
int checks   = 0;

void expect(bool ok, const std::string& what)
{
  ++checks;
  if (ok) { return; }
  ++failures;
  fprintf(stderr, "rounds_parallel_test: FAILED: %s\n", what.c_str());
}

// `groups` cores of up to max_length entries over ncols columns, each with one to six rows
// that are the core times a power of two (so that every image of a side is exact) with sides
// around one value, in a shuffled order.
model_t generate(uint64_t seed, int groups, int ncols, int max_length)
{
  std::mt19937_64 rng(seed);
  auto pick = [&](int n) { return (int)(rng() % (uint64_t)n); };
  struct row_t {
    std::map<int, double> entries;
    double lower, upper;
  };
  std::vector<row_t> rows;
  const double scales[] = {1., 1., -1., 2., -2., 0.5, 4.};
  for (int g = 0; g < groups; ++g) {
    std::map<int, double> core;
    int length = 2 + pick(g % 16 == 0 ? max_length : 6);
    while ((int)core.size() < length) {
      core[pick(ncols)] = (double)(1 + pick(5)) * (pick(2) ? 1. : -1.);
    }
    int members   = 1 + pick(6);
    double centre = (double)(pick(9) - 2);
    for (int k = 0; k < members; ++k) {
      double scale = scales[pick(7)];
      row_t row;
      for (const auto& entry : core) {
        row.entries[entry.first] = entry.second * scale;
      }
      double lower = centre - (double)pick(4), upper = centre + (double)pick(4);
      int kind = pick(5);
      if (kind == 0) { lower = -inf; }
      if (kind == 1) { upper = inf; }
      if (kind == 2) { lower = upper = centre; }
      if (scale < 0) {
        double swap = lower;
        lower       = -upper;
        upper       = -swap;
      }
      row.lower = lower * std::fabs(scale);
      row.upper = upper * std::fabs(scale);
      rows.push_back(row);
    }
  }
  // A shuffle that every standard library makes alike.
  for (size_t k = rows.size(); k > 1; --k) {
    std::swap(rows[k - 1], rows[(size_t)(rng() % (uint64_t)k)]);
  }
  model_t m;
  m.nrows = (int32_t)rows.size();
  m.ncols = ncols;
  m.row_start.push_back(0);
  for (const row_t& row : rows) {
    for (const auto& entry : row.entries) {
      m.col_index.push_back(entry.first);
      m.value.push_back(entry.second);
    }
    m.row_start.push_back((int64_t)m.value.size());
    m.row_lower.push_back(row.lower);
    m.row_upper.push_back(row.upper);
  }
  m.col_lower.assign(ncols, -10.);
  m.col_upper.assign(ncols, 10.);
  m.cost.assign(ncols, 0.);
  m.col_type.assign(ncols, 0);
  return m;
}

struct expected_t {
  std::vector<parallel_row_record_t> records;
  model_t reduced;
  int32_t rounds = 0;
};

// The rounds of the phase with the sub-step alone, as host loops: the sub-step on the model
// of the moment until it merges nothing, the records in the indices of the input.
expected_t host_rounds(const model_t& model, const options_t& options)
{
  expected_t expected;
  model_t cur = model;
  std::vector<int32_t> origin(model.nrows);
  for (int32_t i = 0; i < model.nrows; ++i) {
    origin[i] = i;
  }
  while (true) {
    model_t reduced;
    pre_reduction_t pre;
    bulk_parallel::counts_t counts = bulk_parallel::run(cur, options, reduced, pre);
    expect(!counts.infeasible && counts.merged >= 0, "host loops: a feasible model");
    if (counts.infeasible || counts.merged <= 0) { break; }
    ++expected.rounds;
    for (size_t k = 0; k < pre.parallel_removed.size(); ++k) {
      expected.records.push_back(parallel_row_record_t{
        origin[pre.parallel_removed[k]], origin[pre.parallel_kept[k]], pre.parallel_ratio[k]});
    }
    std::vector<int32_t> next(pre.row_origin.size());
    for (size_t i = 0; i < next.size(); ++i) {
      next[i] = origin[pre.row_origin[i]];
    }
    origin = next;
    cur    = reduced;
  }
  expected.reduced = cur;
  return expected;
}

bool same_model(const model_t& a, const model_t& b)
{
  return a.nrows == b.nrows && a.ncols == b.ncols && a.row_start == b.row_start &&
         a.col_index == b.col_index && a.value == b.value && a.row_lower == b.row_lower &&
         a.row_upper == b.row_upper && a.col_lower == b.col_lower && a.col_upper == b.col_upper;
}

void check_model(device::context_t& context,
                 device::state_source_t& source,
                 const std::string& name,
                 const model_t& model)
{
  expect(well_formed(model), name + ": well_formed");
  options_t options;
  for (int32_t r = 0; r < rule::count; ++r) {
    options.enabled[r] = r == rule::parallel_rows;
  }
  options.start_filters      = true;
  options.state.state_build  = state_build_t::device;
  options.device_rounds      = true;
  options.device_round_share = 0.;
  options.device_keep_share  = 0.;
  expected_t expected        = host_rounds(model, options);
  result_t after             = presolve(expected.reduced, options);
  const model_t& final_model =
    after.status == status_t::unchanged ? expected.reduced : after.reduced;

  result_t on                     = device::presolve_rounds(context, source, model, options);
  const device_rounds_report_t& d = on.device_rounds;
  size_t n                        = expected.records.size();
  expect(n > 0, name + ": the model has merges");
  expect(d.ran && d.dropped == rounds_dropped_t::none, name + ": the phase is kept");
  expect(d.parallel_rows == (int64_t)n,
         name + ": rows merged by the phase " + std::to_string(d.parallel_rows) + ", host loops " +
           std::to_string(n));
  expect(d.rounds == expected.rounds + 1,
         name + ": rounds " + std::to_string(d.rounds) + ", host loops " +
           std::to_string(expected.rounds) + " and one that finds nothing");
  expect(d.rows == expected.reduced.nrows && d.nnz == expected.reduced.nnz(),
         name + ": the model that the engine got");
  const std::vector<parallel_row_record_t>& records = on.postsolve.parallel_rows;
  bool equal                                        = records.size() >= n;
  for (size_t k = 0; equal && k < n; ++k) {
    equal = records[k].removed_row == expected.records[k].removed_row &&
            records[k].kept_row == expected.records[k].kept_row &&
            records[k].ratio == expected.records[k].ratio &&
            on.postsolve.order[k] == record_kind_t::parallel_row;
  }
  expect(equal, name + ": the records of the phase are those of the host loops, in order");
  expect(on.status == status_t::reduced, name + ": status reduced");
  expect(same_model(on.reduced, final_model), name + ": the reduced model");

  // The same call again, with staged transfers and with one helper thread.
  result_t again = device::presolve_rounds(context, source, model, options);
  expect(again.hash == on.hash && again.hash != 0, name + ": a second run has the same hash");
  options_t staged      = options;
  staged.state.transfer = transfer_mode_t::staged;
  expect(device::presolve_rounds(context, source, model, staged).hash == on.hash,
         name + ": staged transfers");
  options_t one_thread              = options;
  one_thread.state.transfer_threads = 1;
  expect(device::presolve_rounds(context, source, model, one_thread).hash == on.hash,
         name + ": one helper thread");

  // Without the sub-step the phase finds nothing and is dropped, and the engine makes the
  // merges on the input (in its own order: where a pair is left, a row more or less can stay).
  options_t off            = options;
  off.device_parallel_rows = false;
  result_t without         = device::presolve_rounds(context, source, model, off);
  expect(without.device_rounds.parallel_rows == 0 &&
           without.device_rounds.step_findings[rounds_step::parallel_rows] == 0 &&
           without.device_rounds.dropped == rounds_dropped_t::below_share,
         name + ": no merge of the phase without the sub-step");
  expect(without.status == status_t::reduced, name + ": the engine merges without the sub-step");
  printf(
    "rounds_parallel_test: %s: rows %d, nonzeros %lld, merged %zu in %d rounds, reduced "
    "rows %d (the engine alone %d)\n",
    name.c_str(),
    model.nrows,
    (long long)model.nnz(),
    n,
    expected.rounds,
    on.reduced.nrows,
    without.reduced.nrows);
}

}  // namespace

int main()
{
  device::context_t context;
  device::state_source_t source(context);
  check_model(context, source, "small", generate(11, 40, 30, 12));
  check_model(context, source, "long rows", generate(12, 600, 3000, 700));
  check_model(context, source, "many", generate(13, 30000, 5000, 200));
  printf("rounds_parallel_test: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 3;
}
