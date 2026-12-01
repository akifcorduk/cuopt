/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The host side of the device phase: the composition of a result with the step that ran before
// the engine (gprs/device_rounds.hpp), and the decisions that the host rules share with the
// device (src/bulk_tests.hpp, src/parallel_tests.hpp).

#include "../check/structure_check.hpp"
#include "../src/bulk_tests.hpp"
#include "../src/parallel_tests.hpp"
#include "harness.hpp"
#include "test_parallel_bulk_support.hpp"
#include "test_rows_support.hpp"

#include <gprs/device_rounds.hpp>
#include <gprs/presolve.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace gprs;
using rule_test::col_t;
using rule_test::make_model;
using rule_test::row_t;

namespace {

// Five columns; x0 is fixed at 2 and row 3 deleted by the step before the engine.
//   r0: x0 + x1 + x2 <= 10      r1: x1 - x3 = 0      r2: x2 + x4 >= 1      r3: x0 <= 5
model_t composed_original()
{
  model_t m = make_model(
    {{0., 4., false}, {0., 10., false}, {0., 10., true}, {0., 10., false}, {0., 10., true}},
    {{{{0, 1.}, {1, 1.}, {2, 1.}}, -inf, 10.},
     {{{1, 1.}, {3, -1.}}, 0., 0.},
     {{{2, 1.}, {4, 1.}}, 1., inf},
     {{{0, 1.}}, -inf, 5.}});
  m.cost             = {-3., 1., 2., 1., 5.};
  m.objective_offset = 0.5;
  return m;
}

// What the step leaves: x0 = 2 moved into the side of r0, r3 gone.
model_t composed_reduced()
{
  model_t m = make_model(
    {{0., 10., false}, {0., 10., true}, {0., 10., false}, {0., 10., true}},
    {{{{0, 1.}, {1, 1.}}, -inf, 8.}, {{{0, 1.}, {2, -1.}}, 0., 0.}, {{{1, 1.}, {3, 1.}}, 1., inf}});
  m.cost = {1., 2., 1., 5.};
  return m;
}

pre_reduction_t composed_step()
{
  pre_reduction_t pre;
  pre.row_origin  = {0, 1, 2};
  pre.col_origin  = {1, 2, 3, 4};
  pre.fixed_col   = {0};
  pre.fixed_value = {2.};
  return pre;
}

}  // namespace

// The records of the engine come after those of the step and name rows and columns of the
// model before the step; a point of the reduced model goes back to a feasible point of that
// model, and a feasible point of it crushes to a feasible point of the reduced model.
GPRS_TEST(device_rounds_compose)
{
  model_t original = composed_original();
  model_t reduced  = composed_reduced();
  GPRS_REQUIRE(well_formed(original) && well_formed(reduced));
  pre_reduction_t pre      = composed_step();
  reduced.objective_offset = fixed_offset(original, pre);
  GPRS_CHECK_EQ(reduced.objective_offset, 0.5 - 6.);
  GPRS_CHECK_EQ(pre.offset_low, 0.);

  options_t options;
  result_t result       = presolve(reduced, options);
  size_t engine_records = result.postsolve.order.size();
  GPRS_REQUIRE(result.status == status_t::reduced || result.status == status_t::reduced_to_empty);
  GPRS_REQUIRE(engine_records > 0);
  model_t engine_model = result.reduced;
  compose_result(original, pre, result);

  const postsolve_t& ps = result.postsolve;
  GPRS_CHECK_EQ(ps.nrows, 4);
  GPRS_CHECK_EQ(ps.ncols, 5);
  GPRS_CHECK_EQ(ps.nnz, original.nnz());
  GPRS_CHECK(ps.col_type == original.col_type);
  GPRS_REQUIRE(ps.order.size() == engine_records + 1);
  GPRS_CHECK(ps.order[0] == record_kind_t::fixed_col);
  GPRS_CHECK_EQ(ps.fixed_cols[0].col, 0);
  GPRS_CHECK_EQ(ps.fixed_cols[0].value, 2.);
  GPRS_CHECK_EQ((int32_t)ps.col_origin.size(), result.reduced.ncols);
  GPRS_CHECK_EQ((int32_t)ps.row_origin.size(), result.reduced.nrows);
  // Every column is in the reduced model or removed by a record, never both.
  std::vector<int32_t> seen(5, 0);
  for (int32_t col : ps.col_origin) {
    GPRS_REQUIRE(col >= 1 && col < 5);
    ++seen[col];
  }
  for (int32_t j = 0; j < 5; ++j) {
    GPRS_CHECK_EQ(seen[j] + ps.col_removed[j], 1);
  }
  for (const alias_record_t& r : ps.aliases) {
    GPRS_CHECK(r.col >= 1 && r.rep >= 1 && r.row < 3);
  }
  GPRS_CHECK(result.reduced.col_index == engine_model.col_index);

  // Every point of the reduced model inside its bounds that meets its rows goes back to a
  // feasible point of the original model.
  std::vector<double> z(result.reduced.ncols);
  for (int32_t j = 0; j < result.reduced.ncols; ++j) {
    z[j] = result.reduced.col_lower[j];
  }
  if (point_feasible(check_point(result.reduced, z), options.tol)) {
    std::vector<double> x;
    ps.postsolve(z, x);
    GPRS_REQUIRE(x.size() == 5);
    GPRS_CHECK_EQ(x[0], 2.);
    point_check_t back = check_point(original, x);
    GPRS_CHECK(point_feasible(back, options.tol));
    double low = result.objective_offset_low;
    GPRS_CHECK(std::fabs(back.objective - (check_point(result.reduced, z).objective + low)) <=
               1e-9);
  }
  // A feasible point of the original model with x0 at its fixed value.
  std::vector<double> point = {2., 1., 1., 1., 0.};
  GPRS_REQUIRE(point_feasible(check_point(original, point), options.tol));
  std::vector<double> crushed;
  ps.crush(point, crushed);
  GPRS_REQUIRE((int32_t)crushed.size() == result.reduced.ncols);
  GPRS_CHECK(point_feasible(check_point(result.reduced, crushed), options.tol));
  std::vector<double> restored;
  ps.postsolve(crushed, restored);
  GPRS_CHECK(point_feasible(check_point(original, restored), options.tol));
}

// A step that leaves nothing for the engine: unchanged on the empty model is reduced_to_empty
// for the model before the step, and the low part of the offset is the step's.
GPRS_TEST(device_rounds_compose_empty)
{
  model_t original =
    make_model({{1., 1., true}, {0., 3., false}}, {{{{0, 1.}, {1, 1.}}, -inf, 9.}});
  original.cost             = {0.1, 1.};
  original.objective_offset = 1e17;
  pre_reduction_t pre;
  pre.fixed_col     = {0, 1};
  pre.fixed_value   = {1., 0.};
  pre.dual_findings = 1;
  model_t reduced;
  reduced.row_start.push_back(0);
  reduced.objective_offset = fixed_offset(original, pre);
  GPRS_CHECK_EQ(reduced.objective_offset, 1e17);
  GPRS_CHECK_EQ(pre.offset_low, 0.1);
  result_t result = presolve(reduced, options_t());
  GPRS_REQUIRE(result.status == status_t::unchanged);
  compose_result(original, pre, result);
  GPRS_CHECK(result.status == status_t::reduced_to_empty);
  GPRS_CHECK_EQ(result.dual_findings, 1);
  GPRS_CHECK_EQ(result.objective_offset_low, 0.1);
  GPRS_CHECK_EQ(result.postsolve.fixed_cols.size(), (size_t)2);
  std::vector<double> x;
  result.postsolve.postsolve({}, x);
  GPRS_REQUIRE(x.size() == 2);
  GPRS_CHECK_EQ(x[0], 1.);
  GPRS_CHECK_EQ(x[1], 0.);
}

// A status without a reduced model keeps its status; the stack has the sizes of the model
// before the step.
GPRS_TEST(device_rounds_compose_infeasible)
{
  model_t original     = composed_original();
  model_t reduced      = composed_reduced();
  reduced.row_lower[0] = 30.;
  reduced.row_upper[0] = inf;
  pre_reduction_t pre  = composed_step();
  result_t result      = presolve(reduced, options_t());
  GPRS_REQUIRE(result.status == status_t::infeasible);
  compose_result(original, pre, result);
  GPRS_CHECK(result.status == status_t::infeasible);
  GPRS_CHECK_EQ(result.postsolve.ncols, 5);
  GPRS_CHECK_EQ(result.postsolve.nrows, 4);
}

// bulk_bounds is tighten_lower followed by tighten_upper with the same candidates.
GPRS_TEST(device_rounds_bulk_bounds)
{
  struct case_t {
    double lower, upper, cand_lower, cand_upper;
    bool integer;
  };
  const case_t cases[] = {{0., 10., -inf, inf, false},       {0., 10., 2.5, inf, false},
                          {0., 10., -inf, 7.25, false},      {0., 10., 2.5, 7.25, false},
                          {0., 10., 2.5, 7.25, true},        {0., 10., 10., inf, false},
                          {0., 10., 10.0000005, inf, false}, {0., 10., 11., inf, false},
                          {0., 10., -inf, 0., true},         {0., 10., -inf, -0.0000005, false},
                          {0., 10., -inf, -1., true},        {0., 10., 4., 4., false},
                          {0., 10., 4.0000004, 4., false},   {0., 10., 5., 4., false},
                          {0., 10., 3.2, 3.9, true},         {0., 10., 3.2, 4.1, true},
                          {0., 10., 12., 4., false},         {-inf, inf, -3., inf, true},
                          {-inf, inf, -inf, 2.5, true},      {-inf, 5., 5., 5., true},
                          {0., 10., 9.9999999, 3., true},    {0., 1., 1., 0., true},
                          {0., 1., 0.9999996, inf, true}};
  tolerances_t tol;
  for (const case_t& c : cases) {
    rule_test::fixture_t f({{c.lower, c.upper, c.integer}}, {{{{0, 1.}}, -inf, inf}});
    bulk::bulk_bounds_t b =
      bulk::bulk_bounds(c.lower, c.upper, c.cand_lower, c.cand_upper, c.integer, tol);
    bound_change_t low = tighten_lower(f.st, f.ps, 0, c.cand_lower);
    bool infeasible    = low.outcome != rule_outcome_t::ok;
    bool changed_upper = false;
    if (!infeasible && f.st.is_live(0)) {
      bound_change_t up = tighten_upper(f.st, f.ps, 0, c.cand_upper);
      infeasible        = up.outcome != rule_outcome_t::ok;
      changed_upper     = up.changed;
    } else if (!infeasible) {
      // The lower bound fixed the column, and tighten_upper is not called for a fixed column:
      // the two candidates of a sub-step both hold, so an upper one below the value by more
      // than the tolerance leaves the column without a value.
      double upper = c.integer ? round_upper_integer(c.cand_upper, tol) : c.cand_upper;
      infeasible   = f.st.col_lower[0] - upper > tol.feasibility;
    }
    GPRS_CHECK_EQ(b.infeasible, infeasible);
    if (infeasible || b.infeasible) { continue; }
    GPRS_CHECK_EQ(b.fixed, !f.st.is_live(0));
    GPRS_CHECK_EQ(b.lower, f.st.col_lower[0]);
    GPRS_CHECK_EQ(b.upper, f.st.col_upper[0]);
    GPRS_CHECK_EQ(b.changed_lower, low.changed);
    // A column that the lower bound fixed has no call for the upper one.
    if (f.st.is_live(0) || !low.changed) { GPRS_CHECK_EQ(b.changed_upper, changed_upper); }
    if (b.fixed) { GPRS_CHECK_EQ(b.value, f.st.col_lower[0]); }
  }
}

GPRS_TEST(device_rounds_shared_decisions)
{
  tolerances_t tol;
  // The start step: integer bounds rounded, a crossing within the tolerance closed.
  bulk::start_bounds_t s = bulk::start_bounds(1.2, 1.9999999, true, tol);
  GPRS_CHECK(!s.infeasible);
  GPRS_CHECK_EQ(s.lower, 2.);
  GPRS_CHECK_EQ(s.upper, 2.);
  GPRS_CHECK(bulk::start_bounds(1.2, 1.8, true, tol).infeasible);
  s = bulk::start_bounds(1.0000005, 1., false, tol);
  GPRS_CHECK(!s.infeasible);
  GPRS_CHECK_EQ(s.lower, 1.);
  GPRS_CHECK(bulk::start_bounds(1.1, 1., false, tol).infeasible);

  // Dual fixing.
  double value = -1.;
  GPRS_CHECK(bulk::dual_fix(1., 0, 3, 2., 9., value) == bulk::dual_fix_t::fix);
  GPRS_CHECK_EQ(value, 2.);
  GPRS_CHECK(bulk::dual_fix(-1., 3, 0, 2., 9., value) == bulk::dual_fix_t::fix);
  GPRS_CHECK_EQ(value, 9.);
  GPRS_CHECK(bulk::dual_fix(0., 0, 0, -inf, 9., value) == bulk::dual_fix_t::fix);
  GPRS_CHECK_EQ(value, 9.);
  GPRS_CHECK(bulk::dual_fix(0., 0, 0, -inf, inf, value) == bulk::dual_fix_t::fix);
  GPRS_CHECK_EQ(value, 0.);
  GPRS_CHECK(bulk::dual_fix(1., 0, 1, -inf, 9., value) == bulk::dual_fix_t::unbounded);
  GPRS_CHECK(bulk::dual_fix(0., 0, 1, -inf, 9., value) == bulk::dual_fix_t::none);
  GPRS_CHECK(bulk::dual_fix(1., 1, 0, 2., 9., value) == bulk::dual_fix_t::none);
  GPRS_CHECK(bulk::dual_fix(1., 2, 2, 2., 9., value) == bulk::dual_fix_t::none);

  // A singleton row 2 <= -4 x + (fixed terms 1) <= 9: x in [-2, -0.25].
  bulk::singleton_bounds_t b =
    bulk::singleton_bounds(2., 9., dd_t{1., 0.}, -4., false, -10., 10., tol);
  GPRS_CHECK(!b.infeasible);
  GPRS_CHECK_EQ(b.lower, -2.);
  GPRS_CHECK_EQ(b.upper, -0.25);
  // An integer column between 0.3 and 0.6 has no value.
  GPRS_CHECK(bulk::singleton_bounds(0.3, 0.6, dd_t(), 1., true, 0., 1., tol).infeasible);

  // The gaps and the strengthening on a state: 3 x + 2 y <= 4 with binaries.
  rule_test::fixture_t f({{0., 1., true}, {0., 1., true}}, {{{{0, 3.}, {1, 2.}}, -inf, 4.}});
  bulk::row_gaps_t gaps = bulk::row_gaps(f.st, tol, 0);
  GPRS_CHECK(!gaps.infeasible && !gaps.redundant);
  GPRS_CHECK_EQ(gaps.upper_gap, 4.);
  GPRS_CHECK_EQ(gaps.lower_gap, -inf);
  bulk::strengthening_t st = bulk::strengthening(f.st, tol, 0);
  GPRS_REQUIRE(st.possible && st.upper_side);
  GPRS_CHECK_EQ(st.magnitude, 1.);
  GPRS_CHECK(bulk::strengthens_entry(f.st, f.st.csr.begin(0), st.threshold));
  double side = 0.;
  GPRS_REQUIRE(bulk::strengthened_side(f.st, tol, 0, st, side));
  // Both coefficients become 1 and the side 4 - (3 - 1) - (2 - 1) = 1.
  GPRS_CHECK_EQ(side, 1.);
}

// A step with an alias between two fixed columns: the records keep their order, the offset
// takes the cost of the aliased column times its offset and the cost that the fixed column
// had when it was fixed, and a point of the model that the step left goes back to a feasible
// point with the aliased column on its equation.
//   r0: x0 <= 5 (x0 fixed at 2, r0 deleted)     r1: x1 - 2 x2 = 1 (x1 = 2 x2 + 1 leaves)
//   r2: x1 + x2 + x3 <= 20 becomes 3 x2 + x3 <= 19, then x3 is fixed at 4: 3 x2 <= 15
GPRS_TEST(device_rounds_compose_alias)
{
  model_t original =
    make_model({{0., 4., false}, {1., 11., false}, {0., 5., false}, {0., 9., false}},
               {{{{0, 1.}}, -inf, 5.},
                {{{1, 1.}, {2, -2.}}, 1., 1.},
                {{{1, 1.}, {2, 1.}, {3, 1.}}, -inf, 20.}});
  original.cost             = {-3., 2., 1., -1.};
  original.objective_offset = 0.25;
  model_t reduced           = make_model({{0., 5., false}}, {{{{0, 3.}}, -inf, 15.}});
  reduced.cost              = {5.};
  GPRS_REQUIRE(well_formed(original) && well_formed(reduced));

  pre_reduction_t pre;
  pre.row_origin = {2};
  pre.col_origin = {2};
  pre.batches    = {
    {record_kind_t::fixed_col, 1}, {record_kind_t::alias, 1}, {record_kind_t::fixed_col, 1}};
  pre.fixed_col            = {0, 3};
  pre.fixed_value          = {2., 4.};
  pre.fixed_cost           = {-3., -1.};
  pre.alias_col            = {1};
  pre.alias_rep            = {2};
  pre.alias_row            = {1};
  pre.alias_scale          = {2.};
  pre.alias_offset         = {1.};
  pre.alias_cost           = {2.};
  reduced.objective_offset = fixed_offset(original, pre);
  // 0.25 - 3 * 2 + 2 * 1 - 1 * 4.
  GPRS_CHECK_EQ(reduced.objective_offset, -7.75);

  options_t options;
  for (int32_t rule = 0; rule < rule::count; ++rule) {
    options.enabled[rule] = false;
  }
  result_t result = presolve(reduced, options);
  GPRS_REQUIRE(result.status == status_t::unchanged);
  compose_result(original, pre, result);
  GPRS_CHECK(result.status == status_t::reduced);
  const postsolve_t& ps = result.postsolve;
  GPRS_REQUIRE(ps.order.size() == 3 && ps.fixed_cols.size() == 2 && ps.aliases.size() == 1);
  GPRS_CHECK(ps.order[0] == record_kind_t::fixed_col && ps.order[1] == record_kind_t::alias &&
             ps.order[2] == record_kind_t::fixed_col);
  GPRS_CHECK_EQ(ps.aliases[0].col, 1);
  GPRS_CHECK_EQ(ps.aliases[0].rep, 2);
  GPRS_CHECK_EQ(ps.aliases[0].row, 1);
  GPRS_CHECK(ps.aliases[0].origin == alias_origin_t::doubleton);
  GPRS_CHECK(ps.col_removed == std::vector<uint8_t>({1, 1, 0, 1}));
  std::vector<double> z = {3.}, x;
  ps.postsolve(z, x);
  GPRS_REQUIRE(x.size() == 4);
  GPRS_CHECK(x == std::vector<double>({2., 7., 3., 4.}));
  point_check_t back = check_point(original, x);
  GPRS_CHECK(point_feasible(back, options.tol));
  GPRS_CHECK_EQ(back.objective, check_point(result.reduced, z).objective);
}

// The decisions of the doubleton equations that the alias forest and the device share.
GPRS_TEST(device_rounds_doubleton_decisions)
{
  tolerances_t tol;
  // 2 y - 4 x = 6 with y as the child: y = 2 x + 3; integers on both sides are admissible.
  bulk::edge_map_t map = bulk::edge_map(tol, true, true, 2., -4., 6., 0., 10.);
  GPRS_CHECK(map.admissible);
  GPRS_CHECK_EQ(map.scale, 2.);
  GPRS_CHECK_EQ(map.offset, 3.);
  // The other direction, x = y / 2 - 1.5, is no integer map; an integer child of a
  // continuous parent is none either, a continuous child always is one.
  GPRS_CHECK(!bulk::edge_map(tol, true, true, -4., 2., 6., 0., 10.).admissible);
  GPRS_CHECK(!bulk::edge_map(tol, true, false, 2., -4., 6., 0., 10.).admissible);
  map = bulk::edge_map(tol, false, true, -4., 2., 6., 0., 10.);
  GPRS_CHECK(map.admissible);
  GPRS_CHECK_EQ(map.scale, 0.5);
  GPRS_CHECK_EQ(map.offset, -1.5);
  // The root: integer above continuous, then the score, the entries, the smaller index.
  GPRS_CHECK(bulk::better_root(true, 0, 1, 9, false, 1, 5, 2));
  GPRS_CHECK(bulk::better_root(false, 1, 1, 9, false, 0, 5, 2));
  GPRS_CHECK(bulk::better_root(false, 1, 5, 9, false, 1, 4, 2));
  GPRS_CHECK(bulk::better_root(false, 1, 5, 2, false, 1, 5, 9));
  GPRS_CHECK(!bulk::better_root(false, 1, 5, 9, false, 1, 5, 2));
  // The bounds [1, 11] of y = 2 x + 1 as bounds of x; with a negative scale they swap, and
  // those of an integer root are rounded inward.
  bulk::transferred_bounds_t b = bulk::transferred_bounds(1., 11., 2., 1., false, tol);
  GPRS_CHECK_EQ(b.lower, 0.);
  GPRS_CHECK_EQ(b.upper, 5.);
  b = bulk::transferred_bounds(1., 11., -2., 1., false, tol);
  GPRS_CHECK_EQ(b.lower, -5.);
  GPRS_CHECK_EQ(b.upper, 0.);
  b = bulk::transferred_bounds(0., 10., 4., 1., true, tol);
  GPRS_CHECK_EQ(b.lower, 0.);
  GPRS_CHECK_EQ(b.upper, 2.);
  b = bulk::transferred_bounds(-inf, 10., 4., 1., true, tol);
  GPRS_CHECK_EQ(b.lower, -inf);
  // Two entries that cancel, and two that do not.
  double sum = 0.;
  GPRS_CHECK(!bulk::merged_entry(tol, 1., -1., sum));
  GPRS_CHECK(bulk::merged_entry(tol, 1., 2., sum));
  GPRS_CHECK_EQ(sum, 3.);
}

// A step with a col_from_rows record: x0, a free singleton column of the equation r0, left
// with it; its cost 3 moved onto x1 and x2 and 3 * 4 into the offset. The records of the
// engine with saved rows follow those of the step, with their ranges behind its parts.
//   r0: x0 + x1 + x2 = 4      r1: x1 + x2 + x3 = 3      r2: x1 - x2 <= 1
GPRS_TEST(device_rounds_compose_saved_rows)
{
  model_t original =
    make_model({{-inf, inf, false}, {0., 5., false}, {0., 5., false}, {-inf, inf, false}},
               {{{{0, 1.}, {1, 1.}, {2, 1.}}, 4., 4.},
                {{{1, 1.}, {2, 1.}, {3, 1.}}, 3., 3.},
                {{{1, 1.}, {2, -1.}}, -inf, 1.}});
  original.cost = {3., 5., 1., 0.};
  model_t reduced =
    make_model({{0., 5., false}, {0., 5., false}, {-inf, inf, false}},
               {{{{0, 1.}, {1, 1.}, {2, 1.}}, 3., 3.}, {{{0, 1.}, {1, -1.}}, -inf, 1.}});
  reduced.cost = {2., -2., 0.};
  GPRS_REQUIRE(well_formed(original) && well_formed(reduced));

  pre_reduction_t pre;
  pre.row_origin = {1, 2};
  pre.col_origin = {1, 2, 3};
  pre.batches    = {{record_kind_t::col_from_rows, 1}};
  pre.from_rows.push_back(
    col_from_rows_record_t{col_from_rows_kind_t::defined, false, 0, 1, 0, 1, 0});
  pre.record_cols.push_back(record_col_t{0, -inf, inf, 0.});
  pre.saved_rows.push_back(saved_row_t{0, 4., 4., 0, 2});
  pre.record_coefficients  = {1.};
  pre.saved_entries.col    = {1, 2};
  pre.saved_entries.value  = {1., 1.};
  pre.from_rows_factor     = {3.};
  pre.from_rows_side       = {4.};
  reduced.objective_offset = fixed_offset(original, pre);
  GPRS_CHECK_EQ(reduced.objective_offset, 12.);

  options_t options;
  result_t result = presolve(reduced, options);
  GPRS_REQUIRE(result.status == status_t::reduced || result.status == status_t::reduced_to_empty ||
               result.status == status_t::unchanged);
  size_t engine_from_rows = result.postsolve.col_from_rows.size();
  size_t engine_records   = result.postsolve.order.size();
  compose_result(original, pre, result);
  const postsolve_t& ps = result.postsolve;
  GPRS_REQUIRE(ps.order.size() == engine_records + 1);
  GPRS_CHECK(ps.order[0] == record_kind_t::col_from_rows);
  GPRS_REQUIRE(ps.col_from_rows.size() == engine_from_rows + 1);
  GPRS_CHECK_EQ(ps.record_cols[ps.col_from_rows[0].cols_begin].col, 0);
  GPRS_CHECK_EQ(ps.saved_rows[ps.col_from_rows[0].rows_begin].row, 0);
  for (size_t k = 1; k < ps.col_from_rows.size(); ++k) {
    const col_from_rows_record_t& r = ps.col_from_rows[k];
    GPRS_CHECK(r.cols_begin >= 1 && r.rows_begin >= 1 && r.coefficients >= 1);
    GPRS_CHECK(ps.saved_rows[r.rows_begin].begin >= 2);
    GPRS_CHECK(ps.record_cols[r.cols_begin].col >= 1);
    GPRS_CHECK(ps.saved_rows[r.rows_begin].row >= 1);
  }
  GPRS_CHECK(ps.col_removed[0] == 1);
  // A point of the reduced model inside its bounds that meets its rows goes back to a
  // feasible point of the original model with the same objective value.
  std::vector<double> z(result.reduced.ncols);
  for (int32_t j = 0; j < result.reduced.ncols; ++j) {
    double low = result.reduced.col_lower[j], up = result.reduced.col_upper[j];
    z[j] = low > -inf ? low : up < inf ? up : 0.;
  }
  GPRS_REQUIRE(point_feasible(check_point(result.reduced, z), options.tol));
  std::vector<double> x;
  ps.postsolve(z, x);
  GPRS_REQUIRE(x.size() == 4);
  point_check_t back = check_point(original, x);
  GPRS_CHECK(point_feasible(back, options.tol));
  GPRS_CHECK(std::fabs(back.objective - (check_point(result.reduced, z).objective +
                                         result.objective_offset_low)) <= 1e-9);
  GPRS_CHECK(std::fabs(x[0] + x[1] + x[2] - 4.) <= 1e-9);
}

// The decisions of the singleton columns that the host rule and the device share.
GPRS_TEST(device_rounds_singleton_decisions)
{
  tolerances_t tol;
  double q = 0.;
  GPRS_CHECK(bulk::pivot_cost(6., -2., 5., q));
  GPRS_CHECK_EQ(q, -3.);
  GPRS_CHECK(bulk::pivot_cost(0., -2., 5., q));
  GPRS_CHECK(!bulk::pivot_cost(1e-320, 1e10, 5., q));
  GPRS_CHECK(!bulk::pivot_cost(1., 2., inf, q));
  // The growth tests: a bounded column next to a coefficient 2000 times its own is refused
  // by its row; a free column passes and hands nothing on; a factor of 600 from earlier
  // substitutions refuses a ratio of 2.
  double growth = -1.;
  GPRS_CHECK_EQ(bulk::pivot_growth(2000., 1., true, 0., 1000., growth), 1);
  GPRS_CHECK_EQ(bulk::pivot_growth(2000., 1., false, 0., 1000., growth), 0);
  GPRS_CHECK_EQ(growth, 0.);
  GPRS_CHECK_EQ(bulk::pivot_growth(4., -2., true, 600., 1000., growth), 2);
  GPRS_CHECK_EQ(bulk::pivot_growth(4., -2., true, 0., 1000., growth), 0);
  GPRS_CHECK_EQ(growth, 1.);
  GPRS_CHECK(bulk::free_side_readable(tol, 1e3));
  GPRS_CHECK(!bulk::free_side_readable(tol, 1e30));
  GPRS_CHECK(bulk::interval_term_readable(tol, 2., -inf, 10.));
  GPRS_CHECK(!bulk::interval_term_readable(tol, 2., 0., 1e30));
  GPRS_CHECK_EQ(bulk::preferred_value(-inf, 7.), 7.);
  GPRS_CHECK_EQ(bulk::preferred_value(2., 7.), 2.);
  GPRS_CHECK_EQ(bulk::preferred_value(-inf, inf), 0.);
}

// ---- Parallel rows: the decisions that the host rule and the device share ----

namespace {

parallel::pair_row_t side_row(int32_t row, double first, double lower, double upper)
{
  parallel::pair_row_t r;
  r.row   = row;
  r.first = first;
  r.lower = lower;
  r.upper = upper;
  return r;
}

bool took_nothing(const parallel::merged_t& m)
{
  return m.after.owed == 0. && m.after.side_off == 0.;
}

// Ten rows over five columns in [0, 10]. Rows 0, 2, 3 and 4 say 2 <= 2 x0 + 4 x1 + 2 x2 <= 16
// in four ways (half the size, the row itself, its negative, a weaker multiple), rows 5 and 6
// are one equation, rows 7 and 8 differ in their side only; rows 1 and 9 have no partner.
model_t parallel_groups()
{
  std::vector<col_t> cols(5, col_t{0., 10., false});
  return make_model(cols,
                    {{{{0, 1.}, {1, 2.}, {2, 1.}}, -inf, 8.},
                     {{{1, 1.}, {3, 1.}}, 1., inf},
                     {{{0, 2.}, {1, 4.}, {2, 2.}}, -inf, 16.},
                     {{{0, -2.}, {1, -4.}, {2, -2.}}, -inf, -2.},
                     {{{0, 1.}, {1, 2.}, {2, 1.}}, 0.5, inf},
                     {{{2, 1.}, {4, 1.}}, 3., 3.},
                     {{{2, 1.}, {4, 1.}}, 3., 3.},
                     {{{3, 3.}, {4, 1.}}, -inf, 9.},
                     {{{3, 3.}, {4, 1.}}, -inf, 7.},
                     {{{3, 0.5}, {4, 1.}}, -inf, 6.}});
}

options_t only_parallel_rows()
{
  options_t options;
  for (int32_t r = 0; r < rule::count; ++r) {
    options.enabled[r] = r == rule::parallel_rows;
  }
  return options;
}

using record_t = std::array<double, 3>;

std::vector<record_t> sorted_records(const std::vector<int32_t>& removed,
                                     const std::vector<int32_t>& kept,
                                     const std::vector<double>& ratio)
{
  std::vector<record_t> records;
  for (size_t k = 0; k < removed.size(); ++k) {
    records.push_back(record_t{(double)removed[k], (double)kept[k], ratio[k]});
  }
  std::sort(records.begin(), records.end());
  return records;
}

std::vector<record_t> sorted_records(const postsolve_t& ps)
{
  std::vector<int32_t> removed, kept;
  std::vector<double> ratio;
  for (const parallel_row_record_t& r : ps.parallel_rows) {
    removed.push_back(r.removed_row);
    kept.push_back(r.kept_row);
    ratio.push_back(r.ratio);
  }
  return sorted_records(removed, kept, ratio);
}

}  // namespace

// merge_pair on two rows with identical or exactly proportional cores: which row stays, the
// sides it has afterwards, and what the merge takes from the tolerance.
GPRS_TEST(device_rounds_parallel_pair)
{
  options_t options;
  const tolerances_t& tol        = options.tol;
  parallel::pair_limits_t limits = bulk_parallel::limits_of(options);
  parallel::exact_cores_t exact;
  using parallel::merge_t;
  // Equal rows: the one with the smaller index stays, with both sides.
  {
    parallel::pair_step_t s = parallel::merge_pair(
      tol, limits, side_row(0, 1., -inf, 10.), side_row(3, 1., 2., inf), true, exact);
    GPRS_REQUIRE(s.step == merge_t::made);
    GPRS_CHECK(s.first_kept);
    GPRS_CHECK_EQ(s.merged.ratio, 1.);
    GPRS_CHECK_EQ(s.merged.lower, 2.);
    GPRS_CHECK_EQ(s.merged.upper, 10.);
    GPRS_CHECK(took_nothing(s.merged));
  }
  // A row and its negative: the sides of the removed row change places.
  {
    parallel::pair_step_t s = parallel::merge_pair(
      tol, limits, side_row(0, 1., -inf, 10.), side_row(1, -1., -inf, -3.), true, exact);
    GPRS_REQUIRE(s.step == merge_t::made);
    GPRS_CHECK(s.first_kept);
    GPRS_CHECK_EQ(s.merged.ratio, -1.);
    GPRS_CHECK_EQ(s.merged.lower, 3.);
    GPRS_CHECK_EQ(s.merged.upper, 10.);
    GPRS_CHECK(took_nothing(s.merged));
  }
  // The row with the larger coefficients stays whatever its index; a removed row that says
  // the same leaves it as it is.
  {
    parallel::pair_step_t s = parallel::merge_pair(
      tol, limits, side_row(0, 1., -inf, 5.), side_row(1, 2., -inf, 10.), false, exact);
    GPRS_REQUIRE(s.step == merge_t::made);
    GPRS_CHECK(!s.first_kept);
    GPRS_CHECK_EQ(s.merged.ratio, 0.5);
    GPRS_CHECK_EQ(s.merged.lower, -inf);
    GPRS_CHECK_EQ(s.merged.upper, 10.);
    GPRS_CHECK(took_nothing(s.merged));
    // With keep_larger off the smaller index stays, and takes the side as its own.
    parallel::pair_limits_t smaller = limits;
    smaller.keep_larger             = false;
    s                               = parallel::merge_pair(
      tol, smaller, side_row(0, 1., -inf, 5.), side_row(1, 2., -inf, 10.), false, exact);
    GPRS_REQUIRE(s.step == merge_t::made);
    GPRS_CHECK(s.first_kept);
    GPRS_CHECK_EQ(s.merged.ratio, 2.);
    GPRS_CHECK_EQ(s.merged.upper, 5.);
  }
  // Rows of unequal size are merged only where the kept row stays as it is.
  {
    parallel::pair_row_t a = side_row(0, 1., -inf, 4.), b = side_row(1, 2., -inf, 10.);
    GPRS_CHECK(parallel::merge_pair(tol, limits, a, b, false, exact).step == merge_t::left);
    parallel::pair_limits_t unequal = limits;
    unequal.unequal_sides           = true;
    parallel::pair_step_t s         = parallel::merge_pair(tol, unequal, a, b, false, exact);
    GPRS_REQUIRE(s.step == merge_t::made);
    GPRS_CHECK(!s.first_kept);
    GPRS_CHECK_EQ(s.merged.upper, 8.);
  }
  // Sides that cross beyond the tolerance.
  GPRS_CHECK(parallel::merge_pair(
               tol, limits, side_row(0, 1., 5., inf), side_row(1, 1., -inf, 4.), true, exact)
               .step == merge_t::infeasible);
  // A crossing within the tolerance is closed, and what it takes is on the account of the
  // kept row.
  {
    parallel::pair_step_t s = parallel::merge_pair(
      tol, limits, side_row(0, 1., -inf, 4.), side_row(1, 1., 4. + 5e-7, inf), true, exact);
    GPRS_REQUIRE(s.step == merge_t::made);
    GPRS_CHECK_EQ(s.merged.lower, 4.);
    GPRS_CHECK_EQ(s.merged.upper, 4.);
    GPRS_CHECK(s.merged.after.owed > 4.9e-7 && s.merged.after.owed <= tol.feasibility);
  }
  // A side whose image is rounded (3 / 0.3 is no double): the merge is made and takes the
  // rounding from the tolerance.
  {
    parallel::pair_step_t s = parallel::merge_pair(
      tol, limits, side_row(0, 1., -inf, 10.), side_row(1, 0.3, -inf, 3.), false, exact);
    GPRS_REQUIRE(s.step == merge_t::made);
    GPRS_CHECK(s.first_kept);
    GPRS_CHECK_EQ(s.merged.upper, 10.);
    GPRS_CHECK(s.merged.after.owed > 0. && s.merged.after.owed < 1e-12);
  }
  // The -0 of a side that no merge changes stays a -0.
  {
    parallel::pair_step_t s = parallel::merge_pair(
      tol, limits, side_row(0, 1., -0., -0.), side_row(1, 1., 0., 0.), true, exact);
    GPRS_REQUIRE(s.step == merge_t::made);
    GPRS_CHECK(std::signbit(s.merged.lower) && std::signbit(s.merged.upper));
  }
  // exact_multiple: 0.6 is 2 * 0.3 as stored, 0.9 is not 3 * 0.3.
  double size = -1.;
  GPRS_CHECK(parallel::exact_multiple(parallel::parts_of(0.3),
                                      parallel::parts_of(0.6),
                                      parallel::parts_of(1.),
                                      parallel::parts_of(2.),
                                      size));
  GPRS_CHECK_EQ(size, 0.);
  GPRS_CHECK(!parallel::exact_multiple(parallel::parts_of(0.3),
                                       parallel::parts_of(0.9),
                                       parallel::parts_of(1.),
                                       parallel::parts_of(3.),
                                       size));
  GPRS_CHECK(size != 0. && std::fabs(size) < 1e-15);
}

// The merges of the sub-step on a model whose parallel rows are multiples of each other as
// stored are those of the engine's rule: the same rows stay, with the same sides, and the
// same records.
GPRS_TEST(device_rounds_parallel_bulk_as_engine)
{
  model_t m = parallel_groups();
  GPRS_REQUIRE(well_formed(m));
  options_t options = only_parallel_rows();
  result_t engine   = presolve(m, options);
  GPRS_REQUIRE(engine.status == status_t::reduced);
  GPRS_CHECK_EQ(engine.reduced.nrows, 5);

  model_t reduced;
  pre_reduction_t pre;
  bulk_parallel::counts_t counts = bulk_parallel::run(m, options, reduced, pre);
  GPRS_CHECK(!counts.infeasible);
  GPRS_CHECK_EQ(counts.candidates, 5);
  GPRS_CHECK_EQ(counts.unlike, 0);
  GPRS_CHECK_EQ(counts.merged, 5);
  GPRS_REQUIRE(well_formed(reduced));
  GPRS_CHECK(pre.row_origin == std::vector<int32_t>({1, 2, 5, 7, 9}));
  GPRS_CHECK(pre.row_origin == engine.postsolve.row_origin);
  GPRS_CHECK(reduced.row_start == engine.reduced.row_start);
  GPRS_CHECK(reduced.col_index == engine.reduced.col_index);
  GPRS_CHECK(reduced.value == engine.reduced.value);
  GPRS_CHECK(reduced.row_lower == engine.reduced.row_lower);
  GPRS_CHECK(reduced.row_upper == engine.reduced.row_upper);
  // Row 2 took the lower side of its negative; the weaker multiples changed nothing.
  GPRS_CHECK_EQ(reduced.row_lower[1], 2.);
  GPRS_CHECK_EQ(reduced.row_upper[1], 16.);
  GPRS_CHECK_EQ(reduced.row_upper[3], 7.);
  GPRS_CHECK(sorted_records(pre.parallel_removed, pre.parallel_kept, pre.parallel_ratio) ==
             sorted_records(engine.postsolve));
  // The chain of the first bucket is in the order of its merges: row 0 into row 2, then the
  // rows after it.
  std::vector<int32_t> into_two;
  for (size_t k = 0; k < pre.parallel_removed.size(); ++k) {
    if (pre.parallel_kept[k] == 2) { into_two.push_back(pre.parallel_removed[k]); }
  }
  GPRS_CHECK(into_two == std::vector<int32_t>({0, 3, 4}));

  // The engine finds nothing more on what the sub-step left.
  result_t again = presolve(reduced, options);
  GPRS_CHECK(again.status == status_t::unchanged);
}

// What the sub-step leaves to the engine: a pair whose merge takes from the tolerance, a pair
// that is parallel within the tolerance and not as stored, and a row with a singleton column.
GPRS_TEST(device_rounds_parallel_bulk_leaves)
{
  std::vector<col_t> cols(3, col_t{0., 10., false});
  options_t options = only_parallel_rows();
  // 3 / 0.3 is rounded: the engine merges, the sub-step does not.
  {
    model_t m =
      make_model(cols, {{{{0, 1.}, {1, 1.}}, -inf, 10.}, {{{0, 0.3}, {1, 0.3}}, -inf, 3.}});
    model_t reduced;
    pre_reduction_t pre;
    bulk_parallel::counts_t counts = bulk_parallel::run(m, options, reduced, pre);
    GPRS_CHECK_EQ(counts.candidates, 1);
    GPRS_CHECK_EQ(counts.unlike, 0);
    GPRS_CHECK_EQ(counts.merged, 0);
    GPRS_CHECK_EQ(reduced.nrows, 2);
    GPRS_CHECK(pre.batches.empty());
    GPRS_CHECK_EQ(presolve(m, options).reduced.nrows, 1);
  }
  // 0.9 is not 3 * 0.3 as stored.
  {
    model_t m =
      make_model(cols, {{{{0, 0.3}, {1, 0.1}}, -inf, 1.}, {{{0, 0.9}, {1, 0.3}}, -inf, 3.}});
    model_t reduced;
    pre_reduction_t pre;
    bulk_parallel::counts_t counts = bulk_parallel::run(m, options, reduced, pre);
    GPRS_CHECK_EQ(counts.candidates + counts.merged, counts.unlike);
    GPRS_CHECK_EQ(counts.merged, 0);
    GPRS_CHECK_EQ(reduced.nrows, 2);
  }
  // Two rows that are equal up to a singleton column of one of them have no common key.
  {
    model_t m =
      make_model(cols, {{{{0, 1.}, {1, 1.}}, -inf, 4.}, {{{0, 1.}, {1, 1.}, {2, 1.}}, 4., 4.}});
    model_t reduced;
    pre_reduction_t pre;
    bulk_parallel::counts_t counts = bulk_parallel::run(m, options, reduced, pre);
    GPRS_CHECK_EQ(counts.candidates, 0);
    GPRS_CHECK_EQ(reduced.nrows, 2);
  }
  // Sides that cross beyond the tolerance.
  {
    model_t m = make_model(cols, {{{{0, 1.}, {1, 1.}}, 5., inf}, {{{0, 1.}, {1, 1.}}, -inf, 4.}});
    model_t reduced;
    pre_reduction_t pre;
    GPRS_CHECK(bulk_parallel::run(m, options, reduced, pre).infeasible);
    GPRS_CHECK(presolve(m, options).status == status_t::infeasible);
  }
}

// The records of the sub-step in front of those of the engine: the stack keeps its contract,
// the structure check passes, and points go both ways.
GPRS_TEST(device_rounds_compose_parallel)
{
  model_t m = parallel_groups();
  m.cost    = {1., -1., 2., 0.5, -3.};
  options_t options;
  model_t reduced;
  pre_reduction_t pre;
  bulk_parallel::counts_t counts = bulk_parallel::run(m, options, reduced, pre);
  GPRS_REQUIRE(counts.merged == 5 && well_formed(reduced));
  GPRS_CHECK_EQ(reduced.objective_offset, 0.);
  result_t result = presolve(reduced, options);
  GPRS_REQUIRE(result.status == status_t::reduced || result.status == status_t::unchanged ||
               result.status == status_t::reduced_to_empty);
  size_t engine_records  = result.postsolve.order.size();
  size_t engine_parallel = result.postsolve.parallel_rows.size();
  compose_result(m, pre, result);
  const postsolve_t& ps = result.postsolve;
  GPRS_REQUIRE(ps.order.size() == engine_records + 5);
  GPRS_REQUIRE(ps.parallel_rows.size() == engine_parallel + 5);
  for (size_t k = 0; k < 5; ++k) {
    GPRS_CHECK(ps.order[k] == record_kind_t::parallel_row);
    GPRS_CHECK_EQ(ps.parallel_rows[k].removed_row, pre.parallel_removed[k]);
    GPRS_CHECK_EQ(ps.parallel_rows[k].kept_row, pre.parallel_kept[k]);
    GPRS_CHECK_EQ(ps.parallel_rows[k].ratio, pre.parallel_ratio[k]);
  }
  gprs_check::structure_report_t report = gprs_check::structure_check(m, result, options);
  GPRS_CHECK(report.composed && report.stack_error.empty());
  GPRS_CHECK_EQ(report.lost_integers, 0);
  GPRS_CHECK_EQ(report.bound_failures, 0);
  GPRS_CHECK_EQ(report.row_failures, 0);
  GPRS_CHECK_EQ(report.kept_failures, 0);
  GPRS_CHECK_EQ(report.added_failures, 0);
  // A feasible point of the model: x = (1, 1, 1, 1, 2).
  std::vector<double> point = {1., 1., 1., 1., 2.};
  GPRS_REQUIRE(point_feasible(check_point(m, point), options.tol));
  std::vector<double> crushed, back;
  ps.crush(point, crushed);
  GPRS_REQUIRE((int32_t)crushed.size() == result.reduced.ncols);
  GPRS_CHECK(point_feasible(check_point(result.reduced, crushed), options.tol));
  ps.postsolve(crushed, back);
  GPRS_CHECK(point_feasible(check_point(m, back), options.tol));
}
