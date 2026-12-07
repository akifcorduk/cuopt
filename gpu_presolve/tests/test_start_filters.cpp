/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The start filters (gprs/filters.hpp, options_t::start_filters): what each filter lists of a
// small model, that a row which a filter leaves out comes on its list with the event of a
// change, and that the engine reduces a model to the same model with and without them.

#include "harness.hpp"
#include "test_engine_support.hpp"

#include <gprs/filters.hpp>
#include <gprs/presolve.hpp>
#include <gprs/state_source.hpp>

#include <utility>
#include <vector>

using namespace gprs;
using namespace gprs::engine_test;

namespace {

bool listed(const std::vector<list_mask_t>& masks, int32_t index, int32_t list)
{
  return (masks[index] & list_bit(list)) != 0;
}

// Columns x0..x5; x0, x1 binary, x2..x5 continuous in [0, 10].
//   r0:  x0 + x1                 = 1     a doubleton equation
//   r1:  x2 + x3 + x4           <= 100   redundant: its maximum activity is 30
//   r2:  x2 + 2 x3 + x4         <= 25    nothing to find
//   r3:  2 x2 + 4 x3 + 2 x4     <= 60    parallel to r2
//   r4:  x2 - x3                >= -20   redundant
//   r5:  3 x0 + 3 x1 + x5       <= 4.5   x5 a singleton column; nothing else
// Cost: x4 has cost 1 and only up locks... r1, r2, r3 lock it up, nothing locks it down.
model_t small_model()
{
  return make_model({{1., 1., 0., 0., 0., 0.},
                     {0., 0., 1., 1., 1., 0.},
                     {0., 0., 1., 2., 1., 0.},
                     {0., 0., 2., 4., 2., 0.},
                     {0., 0., 1., -1., 0., 0.},
                     {3., 3., 0., 0., 0., 1.}},
                    {1., -inf, -inf, -inf, -20., -inf},
                    {1., 100., 25., 60., inf, 4.5},
                    {0., 0., 0., 0., 0., 0.},
                    {1., 1., 10., 10., 10., 10.},
                    {0., 0., -1., -1., 1., -1.},
                    {1, 1, 0, 0, 0, 0});
}

}  // namespace

GPRS_TEST(start_filters_are_off_by_default)
{
  options_t options;
  GPRS_CHECK(!options.start_filters);
  result_t result = presolve(small_model(), options);
  GPRS_CHECK_EQ(result.seconds_filter, 0.);
  GPRS_CHECK_EQ(result.seconds_filter_apply, 0.);
  for (int32_t r = 0; r < rule::count; ++r) {
    GPRS_CHECK(!result.filtered[r]);
    GPRS_CHECK_EQ(result.filter_listed[r], (int64_t)0);
  }
}

GPRS_TEST(start_filters_list_what_each_family_can_find)
{
  model_t model = small_model();
  options_t options;
  state_t st(model, options.tol);
  start_filters_t f                    = start_filters(st, options);
  const std::vector<list_mask_t>& rows = f.row_lists;
  const std::vector<list_mask_t>& cols = f.col_lists;

  // Row rules: the two redundant rows.
  for (int32_t row = 0; row < 6; ++row) {
    GPRS_CHECK_EQ(listed(rows, row, row_list::row_rules), row == 1 || row == 4);
  }
  GPRS_CHECK_EQ(f.listed[rule::row_rules], (int64_t)2);
  // Doubleton equations: r0.
  for (int32_t row = 0; row < 6; ++row) {
    GPRS_CHECK_EQ(listed(rows, row, row_list::doubleton), row == 0);
  }
  // Parallel rows: r2 and r3 share a bucket, and so do r0 and r5, which has the core of r0
  // next to its singleton column x5. r1 and r4 have a key and no partner.
  for (int32_t row = 0; row < 6; ++row) {
    GPRS_CHECK_EQ(listed(rows, row, row_list::parallel_rows), row != 1 && row != 4);
  }
  GPRS_CHECK_EQ(f.listed[rule::parallel_rows], (int64_t)4);
  GPRS_CHECK(f.keys);
  GPRS_CHECK_EQ(f.key_length[0], 2);
  GPRS_CHECK_EQ(f.key_length[2], 3);
  GPRS_CHECK_EQ(f.key_length[5], 2);
  GPRS_CHECK_EQ(f.key_hash[2], f.key_hash[3]);
  GPRS_CHECK_EQ(f.key_hash[0], f.key_hash[5]);
  GPRS_CHECK(f.key_hash[1] != f.key_hash[2]);
  GPRS_CHECK_EQ(f.sorted_keys.size(), (size_t)6);
  for (size_t i = 1; i < f.sorted_keys.size(); ++i) {
    GPRS_CHECK(f.sorted_keys[i - 1] < f.sorted_keys[i]);
  }
  // Bound propagation: r2 gives x3 <= 12.5 and x2, x4 <= 25, r3 gives x3 <= 15: no bound
  // below 10. r5 gives x5 <= 4.5.
  for (int32_t row = 0; row < 6; ++row) {
    GPRS_CHECK_EQ(listed(rows, row, row_list::propagation), row == 5);
  }
  // Row tightening: only r0 has integer columns alone, and it is integral as it is. r5 has
  // one finite side and its maximum activity 16 lies 11.5 above it: no coefficient above
  // that.
  for (int32_t row = 0; row < 6; ++row) {
    GPRS_CHECK(!listed(rows, row, row_list::tightening));
  }
  // Simple probing: no equation with three entries.
  for (int32_t row = 0; row < 6; ++row) {
    GPRS_CHECK(!listed(rows, row, row_list::simple_probing));
  }
  // Dual fixing: x4 costs 1 and has no down lock.
  for (int32_t col = 0; col < 6; ++col) {
    GPRS_CHECK_EQ(listed(cols, col, col_list::dual_fixing), col == 4);
  }
  // Singleton columns: x5.
  for (int32_t col = 0; col < 6; ++col) {
    GPRS_CHECK_EQ(listed(cols, col, col_list::singleton_cols), col == 5);
  }
  // The lists without a filter hold what the build puts on them.
  for (int32_t col = 0; col < 6; ++col) {
    GPRS_CHECK(listed(cols, col, col_list::dual_cols));
    GPRS_CHECK(listed(cols, col, col_list::parallel_cols));
  }
}

GPRS_TEST(start_filters_tightening_lists_rows_it_would_edit)
{
  // Binaries x0, x1, x2.
  //   r0:  2 x0 + 2 x1 + 2 x2 <= 3     a common divisor and a side to round
  //   r1:  x0 + x1 + x2       <= 1.5   a side to round
  //   r2:  x0 + x1 + x2       <= 2     as the family leaves it
  //   r3:  5 x0 + x1 + x2     <= 6     maximum activity 7: the coefficient 5 is above 1
  model_t model = make_model({{2., 2., 2.}, {1., 1., 1.}, {1., 1., 1.}, {5., 1., 1.}},
                             {-inf, -inf, -inf, -inf},
                             {3., 1.5, 2., 6.},
                             {0., 0., 0.},
                             {1., 1., 1.},
                             {-1., -1., -1.},
                             {1, 1, 1});
  options_t options;
  state_t st(model, options.tol);
  start_filters_t f = start_filters(st, options);
  for (int32_t row = 0; row < 4; ++row) {
    GPRS_CHECK_EQ(listed(f.row_lists, row, row_list::tightening), row != 2);
  }
}

GPRS_TEST(start_filters_a_family_that_is_off_keeps_its_list)
{
  model_t model = small_model();
  options_t options;
  options.enabled[rule::propagation] = false;
  options.primal_only                = true;
  state_t st(model, options.tol);
  start_filters_t f = start_filters(st, options);
  GPRS_CHECK(!f.filtered[rule::propagation] && !f.filtered[rule::dual_fixing]);
  GPRS_CHECK(f.filtered[rule::row_rules]);
  for (int32_t row = 0; row < 6; ++row) {
    GPRS_CHECK(listed(f.row_lists, row, row_list::propagation));
  }
  for (int32_t col = 0; col < 6; ++col) {
    GPRS_CHECK(listed(f.col_lists, col, col_list::dual_fixing));
  }
}

GPRS_TEST(start_filters_a_row_left_out_is_listed_by_its_events)
{
  model_t model = small_model();
  options_t options;
  state_t st(model, options.tol);
  start_filters_t f = start_filters(st, options);
  apply_start_filters(st, f);
  GPRS_CHECK(st.consistency_error().empty());
  const std::vector<list_mask_t>& pending = st.row_frontier.pending;
  auto on = [&pending](int32_t row, int32_t list) { return (pending[row] & list_bit(list)) != 0; };
  GPRS_CHECK_EQ(st.row_frontier.list[row_list::row_rules].size(), (size_t)2);
  GPRS_CHECK_EQ(st.row_frontier.list[row_list::doubleton].size(), (size_t)1);

  // A bound of a column: r2 reads x3 through its minimum activity and its upper side.
  GPRS_CHECK(!on(2, row_list::propagation) && !on(2, row_list::row_rules));
  st.set_col_lower(3, 1.);
  GPRS_CHECK(on(2, row_list::propagation) && on(2, row_list::row_rules));
  GPRS_CHECK(on(2, row_list::tightening) && on(3, row_list::propagation));
  // r4 holds x3 with a negative coefficient: the bound enters its maximum activity, which
  // bound propagation reads with the lower side of the row.
  GPRS_CHECK(on(4, row_list::row_rules) && on(4, row_list::propagation));
  // r0 and r5 do not hold x3.
  GPRS_CHECK(!on(0, row_list::propagation) && !on(5, row_list::row_rules));

  // A side.
  GPRS_CHECK(!on(5, row_list::doubleton) && !on(5, row_list::row_rules));
  GPRS_CHECK(!on(4, row_list::parallel_rows));
  st.set_row_upper(5, 4.);
  st.set_row_lower(4, -19.);
  GPRS_CHECK(on(5, row_list::doubleton) && on(5, row_list::row_rules));
  GPRS_CHECK(on(5, row_list::tightening) && on(4, row_list::parallel_rows));

  // An entry.
  GPRS_CHECK(!on(0, row_list::row_rules) && !on(0, row_list::propagation));
  GPRS_CHECK(!on(0, row_list::tightening));
  st.set_coefficient(st.find_entry(0, 1), 2.);
  GPRS_CHECK(on(0, row_list::row_rules) && on(0, row_list::propagation));
  GPRS_CHECK(on(0, row_list::tightening) && on(0, row_list::parallel_rows));
  // The column of the entry.
  GPRS_CHECK((st.col_frontier.pending[1] & list_bit(col_list::dual_fixing)) != 0);
  GPRS_CHECK((st.col_frontier.pending[1] & list_bit(col_list::singleton_cols)) != 0);
  GPRS_CHECK(st.consistency_error().empty());
}

GPRS_TEST(start_filters_parallel_rows_find_a_partner_that_was_not_listed)
{
  // r0: x0 + x1 + x2 <= 8 and r1: x0 + x1 + x2 + x3 <= 9 with x3 fixed at 1 by its bounds;
  // r2: x3 + x4 + x5 <= 20 gives x3 a second entry, so that it is a core column of r1. The
  // build gives r0 and r1 different keys, so neither is listed. The start step fixes x3,
  // which lists r1 alone; r0 is found through its key.
  model_t model =
    make_model({{1., 1., 1., 0., 0., 0.}, {1., 1., 1., 1., 0., 0.}, {0., 0., 0., 1., 1., 1.}},
               {-inf, -inf, -inf},
               {8., 9., 20.},
               {0., 0., 0., 1., 0., 0.},
               {5., 5., 5., 1., 5., 5.},
               {-1., -1., -1., 0., -1., -1.},
               {0, 0, 0, 0, 0, 0});
  options_t options;
  {
    state_t st(model, options.tol);
    start_filters_t f = start_filters(st, options);
    GPRS_CHECK(!listed(f.row_lists, 0, row_list::parallel_rows));
    GPRS_CHECK(!listed(f.row_lists, 1, row_list::parallel_rows));
    GPRS_CHECK_EQ(f.listed[rule::parallel_rows], (int64_t)0);
  }
  result_t off          = presolve(model, options);
  options.start_filters = true;
  result_t on           = presolve(model, options);
  GPRS_CHECK_EQ(off.stats[rule::parallel_rows].findings, (int64_t)1);
  GPRS_CHECK_EQ(on.stats[rule::parallel_rows].findings, (int64_t)1);
  GPRS_CHECK_EQ(on.reduced.nrows, off.reduced.nrows);
  GPRS_CHECK_EQ(on.hash, off.hash);
  GPRS_CHECK(on.filtered[rule::parallel_rows]);
}

GPRS_TEST(start_filters_same_reduced_model_on_small_models)
{
  model_t model = small_model();
  options_t options;
  result_t off          = presolve(model, options);
  options.start_filters = true;
  result_t on           = presolve(model, options);
  GPRS_CHECK(on.status == off.status);
  GPRS_CHECK_EQ(on.hash, off.hash);
  GPRS_CHECK_EQ(on.fixed_point, off.fixed_point);

  // Random integer models, with the cases of the start step.
  random_options_t shape;
  shape.max_rows         = 6;
  shape.max_cols         = 6;
  shape.start_step_cases = true;
  int32_t different      = 0;
  for (uint64_t seed = 1; seed <= 3000; ++seed) {
    model_t m = random_model(seed, shape);
    options_t o;
    result_t a      = presolve(m, o);
    o.start_filters = true;
    result_t b      = presolve(m, o);
    if (a.status != b.status || a.hash != b.hash) {
      if (different < 5) { std::printf("  seed %llu differs\n", (unsigned long long)seed); }
      ++different;
    }
  }
  GPRS_CHECK_EQ(different, 0);
}

namespace {

// A state source without a device that gives start filters: it builds no array (the host
// derives every group) and hands over the filters of the host, changed by `spoil`.
class giving_source_t final : public state_source_t {
 public:
  memory_resource_t& host_arrays(const state_options_t&) override { return plain_host_memory(); }

  bool build(const model_t& model,
             const options_t& options,
             built_arrays_t& out,
             state_build_report_t&) override
  {
    out.groups = 0;
    has        = options.start_filters && options.filter_source == filter_source_t::device;
    if (has) {
      state_t st(model, options.tol);
      filters                  = start_filters(st, options);
      filters.from_device      = true;
      filters.seconds_device   = 0.25;
      filters.seconds_download = 0.125;
      filters.listed.fill(0);
      if (spoil && !filters.row_lists.empty()) {
        filters.row_lists[0] ^= list_bit(row_list::propagation);
      }
    }
    return true;
  }

  bool take_start_filters(start_filters_t& out) override
  {
    if (!has) { return false; }
    out = std::move(filters);
    has = false;
    return true;
  }

  start_filters_t filters;
  bool has   = false;
  bool spoil = false;
};

}  // namespace

GPRS_TEST(start_filters_of_the_state_source_are_used_and_checked)
{
  model_t model = small_model();
  options_t options;
  options.start_filters     = true;
  options.state.state_build = state_build_t::device;
  result_t by_host          = presolve(model, options);
  GPRS_CHECK(!by_host.filters_from_device);

  giving_source_t source;
  options.check_filters = true;
  result_t by_source    = presolve(model, options, &source);
  GPRS_CHECK(by_source.filters_from_device);
  GPRS_CHECK(by_source.filters_checked);
  GPRS_CHECK_EQ(by_source.seconds_filter, 0.375);
  GPRS_CHECK_EQ(by_source.hash, by_host.hash);
  GPRS_CHECK_EQ(by_source.filter_differences_other + by_source.filter_differences_keys +
                  by_source.filter_differences_sorted,
                (int64_t)0);
  for (int32_t r = 0; r < rule::count; ++r) {
    GPRS_CHECK_EQ(by_source.filter_differences[r], (int64_t)0);
    GPRS_CHECK_EQ(by_source.filtered[r], by_host.filtered[r]);
    GPRS_CHECK_EQ(by_source.filter_listed[r], by_host.filter_listed[r]);
  }

  // A wrong bit is counted for its family.
  source.spoil    = true;
  result_t spoilt = presolve(model, options, &source);
  GPRS_CHECK_EQ(spoilt.filter_differences[rule::propagation], (int64_t)1);
  GPRS_CHECK_EQ(spoilt.filter_differences[rule::row_rules], (int64_t)0);

  // filter_source host: the source is not asked.
  source.spoil          = false;
  options.filter_source = filter_source_t::host;
  result_t asked_host   = presolve(model, options, &source);
  GPRS_CHECK(!asked_host.filters_from_device);
  GPRS_CHECK_EQ(asked_host.hash, by_host.hash);
}

// A row with two finite sides one of which the bounds imply is listed for the row rules, which
// drop that side (options_t::implied_sides): -10 <= x - y <= 5 over x, y in [0, 10].
GPRS_TEST(start_filters_list_a_row_with_an_implied_side)
{
  model_t model = make_model({{1., -1.}}, {-10.}, {5.}, {0., 0.}, {10., 10.}, {0., 0.}, {0, 0});
  for (bool on : {true, false}) {
    options_t options;
    options.implied_sides = on;
    state_t st(model, options.tol);
    start_filters_t f = start_filters(st, options);
    GPRS_CHECK_EQ(listed(f.row_lists, 0, row_list::row_rules), on);
    GPRS_CHECK_EQ(f.listed[rule::row_rules], (int64_t)on);
  }
}

GPRS_TEST(result_hash_can_be_switched_off)
{
  model_t model = small_model();
  options_t options;
  result_t with       = presolve(model, options);
  options.result_hash = false;
  result_t without    = presolve(model, options);
  GPRS_CHECK(with.hash != 0);
  GPRS_CHECK_EQ(without.hash, (uint64_t)0);
  GPRS_CHECK_EQ(without.seconds_hash, 0.);
  GPRS_CHECK_EQ(model_hash(without.reduced), with.hash);
}
