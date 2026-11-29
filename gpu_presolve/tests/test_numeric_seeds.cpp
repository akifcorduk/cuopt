/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The 17 campaign seeds of class C2 of the numerical defects under the oracle of the campaign
// (tests/oracle.hpp), which allows nothing for the rounding of an objective offset.
//
// Written by tools/numeric/unit_tests.py: each case and the options of its seed are those of
// tools/gprs_fuzz.cpp for the seed, written out (gprs_numeric code), so that a change of the
// generator or of the options that a seed draws does not change the test.
// In every one a column with a cost is fixed at a bound of 1e19 to 1e22: the offset of the
// state is that term and a few units, and one double holds the term alone. With the low part
// of the offset in the result (options_t::offset_low returned, the default) the oracle passes;
// without it (dropped, the engine before milestone S0 of the repair) a crushed point costs 1
// to 12 more than its point of the model and the oracle fails with the message of the
// campaign. One seed (2000441508493) lost nothing: the failure of its campaign was the
// oracle's own sum, which the oracle has summed exactly since.

#include "harness.hpp"
#include "oracle.hpp"

#include <string>

using namespace gprs;
using oracle::verdict_t;

namespace {

// The oracle on the result with the low part of the offset, and on the one without.
void check_pair(const oracle::case_t& c, const options_t& options, bool loses)
{
  result_t result   = presolve(c.model, options);
  verdict_t verdict = oracle::check_result(c, options, result);
  if (!verdict.ok) { test::fail(__FILE__, __LINE__, verdict.message); }
  GPRS_CHECK(verdict.crushed_points > 0);
  options_t before  = options;
  before.offset_low = offset_low_t::dropped;
  result_t dropped  = presolve(c.model, before);
  GPRS_CHECK_EQ(dropped.hash, result.hash);
  GPRS_CHECK_EQ(dropped.objective_offset_low, 0.);
  GPRS_CHECK_EQ(result.objective_offset_low != 0., loses);
  verdict = oracle::check_result(c, before, dropped);
  if (loses) {
    GPRS_CHECK(!verdict.ok && verdict.message.rfind("feasible point", 0) == 0 &&
               verdict.message.find("its crushed point") != std::string::npos);
  } else {
    GPRS_CHECK(verdict.ok);
  }
}

}  // namespace

GPRS_TEST(numeric_C2_oracle_open_ends_403349198)
{
  // profile open_ends seed 403349198: variant 8
  model_t base;
  base.nrows            = 1;
  base.ncols            = 7;
  base.row_start        = {0, 5};
  base.col_index        = {0, 1, 3, 5, 6};
  base.value            = {-2., 2., -2., -2., 1.};
  base.row_lower        = {-inf};
  base.row_upper        = {-4.};
  base.col_lower        = {0., 0., -3e+19, 3., -3e+19, -inf, 0.};
  base.col_upper        = {3., 1., inf, 6., inf, inf, 2.};
  base.cost             = {1., 2., 3., 3., -3., 0., 0.};
  base.col_type         = {1, 1, 1, 1, 1, 0, 1};
  base.objective_offset = -10.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_parallel_1000074524938)
{
  // profile huge_parallel seed 1000074524938: variant 8
  model_t base;
  base.nrows            = 1;
  base.ncols            = 6;
  base.row_start        = {0, 4};
  base.col_index        = {0, 2, 3, 5};
  base.value            = {3., 1., 2., 2.};
  base.row_lower        = {-3.};
  base.row_upper        = {inf};
  base.col_lower        = {0., -10000000., -inf, -10., -inf, -0.5};
  base.col_upper        = {1., 1e+21, 2e+20, -7., 1e+21, 2.};
  base.cost             = {3., -3., 0., 3., 3., 0.};
  base.col_type         = {1, 0, 1, 1, 0, 1};
  base.objective_offset = -9.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit = 100000000.;
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_equations_1000149468558_singletons)
{
  // profile huge_equations seed 1000149468558 --singletons: variant 8
  model_t base;
  base.nrows            = 2;
  base.ncols            = 6;
  base.row_start        = {0, 0, 3};
  base.col_index        = {0, 3, 5};
  base.value            = {-2., 2., 3.};
  base.row_lower        = {-inf, 3.};
  base.row_upper        = {0., 3.};
  base.col_lower        = {-inf, 0., -10000000., 0., -inf, -1.};
  base.col_upper        = {1000000000000000., 1., 4e+19, 2., 4e+19, 0.};
  base.cost             = {0., 0., -2., 0., 2., 2.};
  base.col_type         = {1, 1, 1, 1, 0, 1};
  base.objective_offset = -6.;
  oracle::case_t c      = oracle::make_case(base, {1., 1.}, {1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_open_ends_1000110929538_singletons)
{
  // profile open_ends seed 1000110929538 --singletons: variant 8
  model_t base;
  base.nrows            = 2;
  base.ncols            = 5;
  base.row_start        = {0, 2, 5};
  base.col_index        = {1, 2, 1, 2, 4};
  base.value            = {3., 2., 2., -1., 3.};
  base.row_lower        = {-12., -12.};
  base.row_upper        = {-12., inf};
  base.col_lower        = {-1e+20, -8., 0., -inf, 0.};
  base.col_upper        = {12., inf, 3., 1e+20, 1.};
  base.cost             = {1., 1., 0., 1., 3.};
  base.col_type         = {1, 1, 1, 0, 1};
  base.objective_offset = -12.;
  oracle::case_t c      = oracle::make_case(base, {1., 1.}, {1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_equations_1000118664898_singletons)
{
  // profile equations seed 1000118664898 --singletons: variant 8
  model_t base;
  base.nrows            = 1;
  base.ncols            = 8;
  base.row_start        = {0, 3};
  base.col_index        = {3, 4, 7};
  base.value            = {-3., -3., -1.};
  base.row_lower        = {-12.};
  base.row_upper        = {-12.};
  base.col_lower        = {0., 11., 0., -2., 0., -inf, 0., 0.};
  base.col_upper        = {3., 4e+19, 1., 1., 3., 4e+19, 1., 4.};
  base.cost             = {2., -2., -3., 3., 3., 2., 0., -2.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 1, 0};
  base.objective_offset = -1.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_parallel_1000209869848_columns)
{
  // profile huge_parallel seed 1000209869848 --columns: variant 8
  model_t base;
  base.nrows            = 2;
  base.ncols            = 8;
  base.row_start        = {0, 2, 8};
  base.col_index        = {0, 4, 0, 2, 3, 4, 5, 7};
  base.value            = {-1., -2., -2., -2., -2., -2., -2., -3.};
  base.row_lower        = {3., -1.};
  base.row_upper        = {3., -1.};
  base.col_lower        = {-inf, -2e+20, 0., 0., 0., 0., -1e+20, 1.};
  base.col_upper        = {1e+20, 2e+20, 1., 2., 2., 3., inf, 2.};
  base.cost             = {0., 1., 0., 3., 3., 2., -2., 0.};
  base.col_type         = {1, 0, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -5.;
  oracle::case_t c      = oracle::make_case(base, {1., 1.}, {1., 1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0., 0., 20});
  options.alias_scale_limit = 2.;
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_parallel_1000242124018_columns)
{
  // profile huge_parallel seed 1000242124018 --columns: variant 8
  model_t base;
  base.nrows            = 1;
  base.ncols            = 7;
  base.row_start        = {0, 5};
  base.col_index        = {0, 1, 2, 4, 5};
  base.value            = {-3., -2., -2., 2., -3.};
  base.row_lower        = {-inf};
  base.row_upper        = {-1.};
  base.col_lower        = {0., 0., 2., -1e+21, 0., -10000000., -inf};
  base.col_upper        = {2., 2., 4., 2e+20, 3., 4e+19, 2e+20};
  base.cost             = {0., 0., -1., -1., -2., 1., 1.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = 0.;
  oracle::case_t c      = oracle::make_case(base, {128.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit = 2.;
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_parallel_1000342975398)
{
  // profile huge_parallel seed 1000342975398: variant 8
  model_t base;
  base.nrows            = 3;
  base.ncols            = 7;
  base.row_start        = {0, 1, 1, 5};
  base.col_index        = {1, 0, 2, 3, 5};
  base.value            = {3., 3., 2., -3., 3.};
  base.row_lower        = {-inf, 0., -4.};
  base.row_upper        = {-3., inf, 2.};
  base.col_lower        = {5., -1e+22, -inf, -3., -inf, 0., 0.};
  base.col_upper        = {6., 1e+21, 3e+19, 0., 1e+22, 3., 1.};
  base.cost             = {3., 1., -1., 0., 1., 3., -3.};
  base.col_type         = {1, 0, 1, 1, 1, 1, 1};
  base.objective_offset = -10.;
  oracle::case_t c      = oracle::make_case(base, {1., 1., 1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_equations_1000409012258_singletons)
{
  // profile huge_equations seed 1000409012258 --singletons: variant 8
  model_t base;
  base.nrows            = 1;
  base.ncols            = 7;
  base.row_start        = {0, 5};
  base.col_index        = {0, 2, 3, 4, 6};
  base.value            = {-3., 1., 2., 2., -3.};
  base.row_lower        = {-3.};
  base.row_upper        = {-3.};
  base.col_lower        = {-10000000000., -2e+20, -2., -3., 0., -inf, 1.};
  base.col_upper        = {1e+20, 10000000000., 1., -0.5, 1., 2e+20, 3.};
  base.cost             = {0., 1., 0., 2., 0., 1., 0.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -10.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_parallel_1000409012258_singletons)
{
  // profile huge_parallel seed 1000409012258 --singletons: variant 8
  model_t base;
  base.nrows            = 1;
  base.ncols            = 7;
  base.row_start        = {0, 5};
  base.col_index        = {0, 2, 3, 4, 6};
  base.value            = {-3., 1., 2., 2., -3.};
  base.row_lower        = {-3.};
  base.row_upper        = {-3.};
  base.col_lower        = {-10000000000., -2e+20, -2., -3., 0., -inf, 1.};
  base.col_upper        = {1e+20, 10000000000., 1., -0.5, 1., 2e+20, 3.};
  base.cost             = {0., 1., 0., 2., 0., 1., 0.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -10.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_open_ends_1000407955258_singletons)
{
  // profile open_ends seed 1000407955258 --singletons: variant 8
  model_t base;
  base.nrows            = 1;
  base.ncols            = 9;
  base.row_start        = {0, 7};
  base.col_index        = {0, 1, 2, 4, 5, 7, 8};
  base.value            = {-3., 1., -1., -2., -2., 3., 2.};
  base.row_lower        = {-12.};
  base.row_upper        = {inf};
  base.col_lower        = {-1., -2., 11., -3e+19, 0., 0., -inf, -2., 1.};
  base.col_upper        = {2., 1., 11., inf, 2., 3., 3e+19, -1., 2.};
  base.cost             = {0., 0., 0., 1., -3., -3., 1., -2., 0.};
  base.col_type         = {1, 1, 1, 0, 1, 1, 1, 1, 1};
  base.objective_offset = -11.;
  oracle::case_t c =
    oracle::make_case(base, {0.001953125}, {1., 1., 1., 1024., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit = 2.;
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_equations_2000441508493_singletons_switches)
{
  // profile huge_equations seed 2000441508493 --singletons --switches: variant 3, drawn
  // interval_order_descending
  model_t base;
  base.nrows            = 1;
  base.ncols            = 7;
  base.row_start        = {0, 2};
  base.col_index        = {2, 6};
  base.value            = {-2., -3.};
  base.row_lower        = {0.};
  base.row_upper        = {0.};
  base.col_lower        = {-1e+22, -3., 0., 0., -3., -1e+22, -inf};
  base.col_upper        = {inf, -1., 1., 3., -1., inf, inf};
  base.cost             = {-3., 2., 0., 0., 0., 3., -1.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 0};
  base.objective_offset = 1.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.primal_only    = true;
  options.interval_order = (interval_order_t)1;
  check_pair(c, options, false);
}

GPRS_TEST(numeric_C2_oracle_huge_equations_2000221017098_columns_switches)
{
  // profile huge_equations seed 2000221017098 --columns --switches: variant 8
  model_t base;
  base.nrows            = 2;
  base.ncols            = 9;
  base.row_start        = {0, 3, 8};
  base.col_index        = {0, 2, 6, 0, 3, 4, 7, 8};
  base.value            = {-2., 2., -2., -3., 2., -1., -3., -1.};
  base.row_lower        = {-3., 0.};
  base.row_upper        = {inf, 2.};
  base.col_lower        = {-2e+20, -1e+20, 0., -6., 0., -inf, -2., 0., 0.};
  base.col_upper        = {1e+22, 2e+20, 2., -3., 2., 2e+20, -1., 1., 1.};
  base.cost             = {0., -3., -2., 0., 2., 3., 0., 0., -2.};
  base.col_type         = {1, 0, 1, 1, 1, 0, 1, 1, 1};
  base.objective_offset = -1.;
  oracle::case_t c      = oracle::make_case(base, {1., 1.}, {1., 1., 1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_equations_2000282741238_columns_switches)
{
  // profile huge_equations seed 2000282741238 --columns --switches: variant 8, drawn
  // order_zero_cost_first
  model_t base;
  base.nrows            = 1;
  base.ncols            = 7;
  base.row_start        = {0, 3};
  base.col_index        = {2, 4, 6};
  base.value            = {-3., -1., -3.};
  base.row_lower        = {3.};
  base.row_upper        = {3.};
  base.col_lower        = {2., -10000000., -1e+21, -inf, 0., -2., 0.};
  base.col_upper        = {5., 2e+20, inf, 2e+20, 1., -1., 1.};
  base.cost             = {-2., -2., 1., 2., 0., -3., 0.};
  base.col_type         = {1, 0, 1, 0, 1, 1, 1};
  base.objective_offset = 0.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.singleton_order = (singleton_order_t)2;
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_equations_2000054779158_switches)
{
  // profile huge_equations seed 2000054779158 --switches: variant 8, drawn primal_projections
  model_t base;
  base.nrows            = 1;
  base.ncols            = 7;
  base.row_start        = {0, 5};
  base.col_index        = {1, 2, 3, 4, 5};
  base.value            = {2., 3., -3., 1., 1.};
  base.row_lower        = {1.};
  base.row_upper        = {inf};
  base.col_lower        = {-3e+19, 0., -3., -2e+20, 7., -0.5, -4e+19};
  base.col_upper        = {4e+19, 3., -1., 10000000., 10., 2., inf};
  base.cost             = {-1., 0., 1., 0., 0., -1., -1.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 0};
  base.objective_offset = -1.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.primal_projections = true;
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_parallel_2000054779158_switches)
{
  // profile huge_parallel seed 2000054779158 --switches: variant 8, drawn primal_projections
  model_t base;
  base.nrows            = 1;
  base.ncols            = 7;
  base.row_start        = {0, 5};
  base.col_index        = {1, 2, 3, 4, 5};
  base.value            = {2., 3., -3., 1., 1.};
  base.row_lower        = {1.};
  base.row_upper        = {inf};
  base.col_lower        = {-3e+19, 0., -3., -2e+20, 7., -0.5, -4e+19};
  base.col_upper        = {4e+19, 3., -1., 10000000., 10., 2., inf};
  base.cost             = {-1., 0., 1., 0., 0., -1., -1.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 0};
  base.objective_offset = -1.;
  oracle::case_t c      = oracle::make_case(base, {1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.primal_projections = true;
  check_pair(c, options, true);
}

GPRS_TEST(numeric_C2_oracle_huge_parallel_2000078578158_switches)
{
  // profile huge_parallel seed 2000078578158 --switches: variant 8, drawn no_dual_integer_pivots
  // growth_ratio_continuous interval_order_descending forcing_rounding_units_0 side_guard_scale_8
  model_t base;
  base.nrows            = 2;
  base.ncols            = 7;
  base.row_start        = {0, 5, 10};
  base.col_index        = {1, 2, 3, 4, 5, 1, 2, 3, 4, 5};
  base.value            = {3., -2., -3., -1., -2., 3., -2., -3., -1., -2.};
  base.row_lower        = {-2., 2.};
  base.row_upper        = {inf, 3.};
  base.col_lower        = {-1000000000000000., 0., -1e+22, 3., 0., 0., -inf};
  base.col_upper        = {1e+21, 1., 10000000000., 4., 3., 1., 1e+21};
  base.cost             = {-2., 0., -1., 0., 2., 0., 2.};
  base.col_type         = {0, 1, 1, 1, 1, 1, 0};
  base.objective_offset = -5.;
  oracle::case_t c      = oracle::make_case(base, {1., 1.}, {1., 1., 1., 1., 1., 1., 1.});
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit      = 2.;
  options.dual_integer_pivots    = false;
  options.growth_ratio           = (growth_ratio_t)1;
  options.interval_order         = (interval_order_t)1;
  options.forcing_rounding_units = 0.;
  options.side_guard_scale       = 8.;
  check_pair(c, options, true);
}
