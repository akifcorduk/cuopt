/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The objective offset of a result as a pair (result_t::objective_offset_low,
// options_t::offset_low): class C2 of the numerical defects. The state holds the offset as a
// compensated pair; the reduced model holds its nearest double and the result the rest.
//
// Each model has the offset 2^70, whose unit in the last place is 2^18: a term of the size
// of a small integer that a reduction adds to the offset changes no bit of the high part, so
// that it is in the low part or nowhere. One model per writer of the offset
// (state_t::add_objective_offset): a fixed column (state_t::fix_column), the substitution of
// an alias (src/alias_apply.hpp, here through a doubleton equation) and a free singleton
// column (src/rules_singleton_cols.cpp). The expected values are sums of small integers,
// computed by hand next to each model.

#include "harness.hpp"
#include "oracle.hpp"
#include "test_engine_support.hpp"

#include <gprs/presolve.hpp>

#include <vector>

using namespace gprs;
using engine_test::make_model;

namespace {

constexpr double huge = 0x1p70;

options_t only(int32_t family)
{
  options_t options;
  options.enabled.fill(false);
  options.enabled[family] = true;
  return options;
}

options_t dropped(options_t options)
{
  options.offset_low = offset_low_t::dropped;
  return options;
}

// The objective of the model at x without the offset 2^70, and that of the reduced model at
// the crushed point without the high part of its offset, which must be 2^70: both are sums of
// small terms then, and exact.
bool same_objective(const model_t& model, const result_t& result, const std::vector<double>& x)
{
  if (result.reduced.objective_offset != huge) { return false; }
  model_t m          = model;
  model_t q          = result.reduced;
  m.objective_offset = 0.;
  q.objective_offset = 0.;
  std::vector<double> z;
  result.postsolve.crush(x, z);
  return oracle::exact_objective(m, x) ==
         oracle::exact_objective(q, z, result.objective_offset_low);
}

// With offset_low dropped the result is that of the engine before the option: the same
// reduced model, hash and record stack, and no low part.
void check_dropped(const model_t& model, const options_t& options, const result_t& result)
{
  result_t before = presolve(model, dropped(options));
  GPRS_CHECK(before.status == result.status);
  GPRS_CHECK_EQ(before.objective_offset_low, 0.);
  GPRS_CHECK_EQ(before.reduced.objective_offset, result.reduced.objective_offset);
  GPRS_CHECK_EQ(before.hash, result.hash);
  GPRS_CHECK_EQ(postsolve_hash(before.postsolve), postsolve_hash(result.postsolve));
}

// x0 = 5 with the cost 3 (fixed by the start step), x1 in [0, 4] with the cost 1 and no row.
model_t fixed_column_model()
{
  model_t m          = make_model({}, {}, {}, {5., 0.}, {5., 4.}, {3., 1.}, {1, 1});
  m.objective_offset = huge;
  return m;
}

// x0 + x1 = 5 with the costs 3 and 1, x0 in [0, 5], x1 in [0, 4], both continuous.
model_t alias_model()
{
  model_t m          = make_model({{1., 1.}}, {5.}, {5.}, {0., 0.}, {5., 4.}, {3., 1.}, {0, 0});
  m.objective_offset = huge;
  return m;
}

// x0 + x1 + x2 = 7 with x0 free and continuous with the cost 2, and x1 - x2 <= 3 so that x1
// and x2 are no singleton columns; x1, x2 in [0, 4] with the costs 1 and 5.
model_t free_singleton_model()
{
  model_t m          = make_model({{1., 1., 1.}, {0., 1., -1.}},
                                  {7., -inf},
                                  {7., 3.},
                                  {-inf, 0., 0.},
                                  {inf, 4., 4.},
                                  {2., 1., 5.},
                                  {0, 0, 0});
  m.objective_offset = huge;
  return m;
}

}  // namespace

// The pair of dd_value and dd_low is the value of the compensated sum: the nearest double and
// what it leaves, exactly.
GPRS_TEST(numeric_offset_dd_low)
{
  GPRS_CHECK_EQ(dd_low(dd_t{huge, 15.}), 15.);
  GPRS_CHECK_EQ(dd_value(dd_t{huge, 15.}), huge);
  GPRS_CHECK_EQ(dd_low(dd_t{-9e19, -10.}), -10.);
  // 2^70 + 2^17 lies halfway between two doubles and goes to the even one, 2^70.
  GPRS_CHECK_EQ(dd_value(dd_t{huge, 0x1p17}), huge);
  GPRS_CHECK_EQ(dd_low(dd_t{huge, 0x1p17}), 0x1p17);
  // Beyond half a unit the high part moves and the low part is what is left: 2^18 - 2^17 - 1.
  GPRS_CHECK_EQ(dd_value(dd_t{huge, 0x1p17 + 1.}), huge + 0x1p18);
  GPRS_CHECK_EQ(dd_low(dd_t{huge, 0x1p17 + 1.}), 1. - 0x1p17);
  // One double holds the sum: no low part.
  GPRS_CHECK_EQ(dd_low(dd_t{12., 0.5}), 0.);
  GPRS_CHECK_EQ(dd_low(dd_t{huge, 0x1p18}), 0.);
}

// The start step fixes x0 = 5: the offset is 2^70 + 3 * 5. Only the start step runs.
GPRS_TEST(numeric_offset_low_of_a_fixed_column)
{
  model_t m = fixed_column_model();
  options_t options;
  options.enabled.fill(false);
  result_t result = presolve(m, options);
  GPRS_REQUIRE(result.status == status_t::reduced);
  GPRS_CHECK_EQ(result.reduced.ncols, 1);
  GPRS_CHECK_EQ(result.reduced.objective_offset, huge);
  GPRS_CHECK_EQ(result.objective_offset_low, 15.);
  GPRS_CHECK(same_objective(m, result, {5., 2.}));
  check_dropped(m, options, result);
  // With every rule, dual fixing takes x1 to 0: nothing is added to 15.
  result = presolve(m, options_t());
  GPRS_REQUIRE(result.status == status_t::reduced_to_empty);
  GPRS_CHECK_EQ(result.reduced.objective_offset, huge);
  GPRS_CHECK_EQ(result.objective_offset_low, 15.);
}

// The doubleton equation alone: the alias x1 = 5 - x0 or x0 = 5 - x1 moves a cost times 5
// into the offset, 5 or 15, and the reduced objective at a point is that of the model.
GPRS_TEST(numeric_offset_low_of_an_alias)
{
  model_t m         = alias_model();
  options_t options = only(rule::doubleton);
  result_t result   = presolve(m, options);
  GPRS_REQUIRE(result.status == status_t::reduced);
  GPRS_REQUIRE(result.reduced.ncols == 1);
  GPRS_CHECK_EQ(result.postsolve.aliases.size(), size_t(1));
  GPRS_CHECK_EQ(result.reduced.objective_offset, huge);
  bool x0_stays = result.postsolve.col_origin[0] == 0;
  GPRS_CHECK_EQ(result.objective_offset_low, x0_stays ? 5. : 15.);
  GPRS_CHECK_EQ(result.reduced.cost[0], x0_stays ? 2. : -2.);
  GPRS_CHECK(same_objective(m, result, {1., 4.}));
  GPRS_CHECK(same_objective(m, result, {3.5, 1.5}));
  check_dropped(m, options, result);
}

// The singleton columns alone: x0 = 7 - x1 - x2 leaves the model with its cost 2 times the
// side 7 in the offset, and the costs of x1 and x2 are 1 - 2 and 5 - 2.
GPRS_TEST(numeric_offset_low_of_a_free_singleton_column)
{
  model_t m         = free_singleton_model();
  options_t options = only(rule::singleton_cols);
  result_t result   = presolve(m, options);
  GPRS_REQUIRE(result.status == status_t::reduced);
  GPRS_CHECK_EQ(result.sub_findings[sub_rule::free_singleton], 1);
  GPRS_REQUIRE(result.reduced.ncols == 2);
  GPRS_CHECK_EQ(result.reduced.objective_offset, huge);
  GPRS_CHECK_EQ(result.objective_offset_low, 14.);
  GPRS_CHECK_EQ(result.reduced.cost[0], -1.);
  GPRS_CHECK_EQ(result.reduced.cost[1], 3.);
  GPRS_CHECK(same_objective(m, result, {2., 4., 1.}));
  check_dropped(m, options, result);
}

// The three writers one after the other on one model: x0 = 5 fixed (15), then the alias of
// x1 + x2 = 5 with the costs 3 and 1, then dual fixing of what is left. The low part is the
// whole small sum, and the reduced objective of the empty model is the optimum 2^70 + 15 + 9:
// the model has the costs 3, 3, 1 on x0 = 5, x1 + x2 = 5, x1 in [0, 5], x2 in [0, 4], so the
// optimum takes x2 = 4, x1 = 1 and costs 15 + 3 + 4 = 22 beyond the offset.
GPRS_TEST(numeric_offset_low_of_several_writers)
{
  model_t m =
    make_model({{0., 1., 1.}}, {5.}, {5.}, {5., 0., 0.}, {5., 5., 4.}, {3., 3., 1.}, {1, 0, 0});
  m.objective_offset = huge;
  result_t result    = presolve(m, options_t());
  GPRS_REQUIRE(result.status == status_t::reduced_to_empty);
  GPRS_CHECK_EQ(result.reduced.objective_offset, huge);
  GPRS_CHECK_EQ(result.objective_offset_low, 22.);
  std::vector<double> x;
  result.postsolve.postsolve({}, x);
  GPRS_CHECK(x == std::vector<double>({5., 1., 4.}));
  check_dropped(m, options_t(), result);
}

// The low part is what the high part of the result leaves, not the low part of the state:
// two columns fixed at 131071 = 2^17 - 1 with the cost 1 each stay below half a unit in the
// last place of 2^70 and collect 262142 in the low part of the state. The nearest double of
// 2^70 + 262142 is 2^70 + 2^18, and the rest is 262142 - 262144 = -2.
GPRS_TEST(numeric_offset_low_is_what_the_high_part_leaves)
{
  model_t m =
    make_model({}, {}, {}, {131071., 131071., 0.}, {131071., 131071., 4.}, {1., 1., 1.}, {1, 1, 1});
  m.objective_offset = huge;
  options_t options;
  options.enabled.fill(false);
  result_t result = presolve(m, options);
  GPRS_REQUIRE(result.status == status_t::reduced);
  GPRS_CHECK_EQ(result.reduced.objective_offset, huge + 0x1p18);
  GPRS_CHECK_EQ(result.objective_offset_low, -2.);
  check_dropped(m, options, result);
}

// One double holds the offset of a model of small integers: no low part, with either value
// of the option, and none where the status carries no reduced model.
GPRS_TEST(numeric_offset_low_is_zero_where_one_double_holds_the_offset)
{
  model_t m          = fixed_column_model();
  m.objective_offset = -3.;
  for (offset_low_t value : {offset_low_t::returned, offset_low_t::dropped}) {
    options_t options;
    options.offset_low = value;
    result_t result    = presolve(m, options);
    GPRS_REQUIRE(result.status == status_t::reduced_to_empty);
    GPRS_CHECK_EQ(result.reduced.objective_offset, 12.);
    GPRS_CHECK_EQ(result.objective_offset_low, 0.);
  }
  // Infeasible in the start step: x0 in [5, 4].
  m              = fixed_column_model();
  m.col_upper[0] = 4.;
  result_t none  = presolve(m, options_t());
  GPRS_REQUIRE(none.status == status_t::infeasible);
  GPRS_CHECK_EQ(none.objective_offset_low, 0.);
  // A model that the presolve leaves as it is has its own offset and no low part.
  model_t same = make_model({{1., 1.}}, {-inf}, {5.}, {0., 0.}, {5., 4.}, {-1., -1.}, {1, 1});
  same.objective_offset = huge;
  result_t unchanged    = presolve(same, only(rule::doubleton));
  GPRS_REQUIRE(unchanged.status == status_t::unchanged);
  GPRS_CHECK_EQ(unchanged.objective_offset_low, 0.);
}
