/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// How the oracle compares objective values on models with a huge finite bound, where not every
// sum is exact: the campaign seeds that it failed with a right engine, and the errors of the
// same size and larger that it still sees.

#include "harness.hpp"
#include "oracle.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace gprs;
using oracle::case_t;
using oracle::verdict_t;

namespace {

bool starts_with(const std::string& text, const char* start) { return text.rfind(start, 0) == 0; }

// The options of gprs_fuzz for a seed that ends in 8 with an odd digit before it.
options_t small_budgets()
{
  options_t options;
  for (budget_t& b : options.budget) {
    b = budget_t{0.25, 0.125, 0};
  }
  return options;
}

// Profile huge_parallel, seed 1000052005627 (and huge_equations with the same seed): row 1 is
// 3 x0 + 2 x1 <= 1 times 2^-10 with x0 = 8 times the column of the model, which is continuous
// in [-8e22, 8e15] with the cost -3 / 8. Its term in the minimum activity of row 1 is
// -2.93e19, finite for the engine. The row gives x0 <= 8 / 3, moved outward by the error bound
// of that activity over the coefficient, 3 * 2^-106 * 2.93e19 / 3.66e-4 = 2.96e-9; the row is
// then redundant within the tolerance and dual fixing takes x0 to the bound: the optimal value
// is -1 - 1.109e-9.
case_t outward_bound_case()
{
  model_t base;
  base.nrows            = 2;
  base.ncols            = 3;
  base.row_start        = {0, 2, 4};
  base.col_index        = {0, 1, 0, 1};
  base.value            = {-1., 3., 3., 2.};
  base.row_lower        = {-2., -inf};
  base.row_upper        = {inf, 1.};
  base.col_lower        = {-1e+22, 0., -inf};
  base.col_upper        = {1000000000000000., 2., 1000000000000000.};
  base.cost             = {-3., 0., 0.};
  base.col_type         = {0, 1, 1};
  base.objective_offset = 0.;
  return oracle::make_case(base, {64., 0.0009765625}, {0.125, 1., 1.});
}

// Profile open_ends, seed 403349198: x2 and x4 are integer in [-3e19, inf) without a row, with
// the costs 3 and -3, and the offset is -10. The model is unbounded along x4. With small
// budgets dual fixing fixes x2 at -3e19 and stops: the offset of the state is -9e19 - 10, that
// of the reduced model, one double, -9e19, and the low part of the result -10. At the point of
// the oracle with x2 = x4 = -3e19 the two terms cancel and the objective is -1; the reduced
// model without the low part gives 9.
case_t huge_offset_case()
{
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
  return oracle::make_case(base, {}, {});
}

// Profile huge_parallel with --singletons, seed 1000130321033, in primal-only mode: x2 and x6
// have the upper bound 1e20 and the costs 3 and -3, and the model is unbounded along x2. The
// far point of the oracle has both at 1e20 - 1024e20: two terms of 3.07e23 that cancel, next
// to an objective of 1 / 3.
case_t far_point_case()
{
  model_t base;
  base.nrows            = 3;
  base.ncols            = 10;
  base.row_start        = {0, 3, 6, 9};
  base.col_index        = {1, 5, 7, 1, 4, 8, 0, 4, 9};
  base.value            = {-1., 2., -3., 3., 2., -2., -2., -3., -1.};
  base.row_lower        = {-5., 4., -inf};
  base.row_upper        = {-5., 4., inf};
  base.col_lower        = {-2., 0., -inf, 0., -1e+21, -3., -inf, -3., -1., 0.};
  base.col_upper        = {0.5, 1., 1e+20, 1., 1000000000000000., -2., 1e+20, 2., 1., 2.};
  base.cost             = {0., -3., 3., 0., 0., 0., -3., -1., 0., 1.};
  base.col_type         = {1, 1, 0, 1, 0, 1, 1, 0, 1, 1};
  base.objective_offset = 0.;
  return oracle::make_case(base, {}, {});
}

}  // namespace

// The sum of the products without error: two terms of 3.07e23 that cancel leave the rest as
// it is, in any order of the columns: -5 / 3 and 2 as doubles, the product of the latter 2^-53
// below 2. The compensated sum of check_point keeps the rounding errors of the products, 3e7
// each, in one double with the offset and the small terms: 6e-10 and 1.2e-9 off here.
GPRS_TEST(oracle_exact_objective)
{
  model_t m;
  m.ncols            = 4;
  m.row_start        = {0};
  m.col_lower        = {-inf, -inf, -inf, -inf};
  m.col_upper        = {inf, inf, inf, inf};
  m.col_type         = {0, 0, 0, 0};
  m.objective_offset = -1.6666666666666665;
  for (bool huge_first : {true, false}) {
    m.cost                = huge_first ? std::vector<double>{3., -3., -0.66666666666666663, 1.}
                                       : std::vector<double>{-0.66666666666666663, 3., 1., -3.};
    std::vector<double> x = huge_first ? std::vector<double>{-1.023e23, -1.023e23, -3., 0.}
                                       : std::vector<double>{-3., -1.023e23, 0., -1.023e23};
    GPRS_CHECK(well_formed(m));
    double exact = oracle::exact_objective(m, x);
    GPRS_CHECK_EQ(exact, 0.33333333333333337);
    GPRS_CHECK(std::fabs(check_point(m, x).objective - exact) > 5e-10);
  }
  // Small integers, and one term that the offset cannot be added to in a double.
  m.cost             = {1., 2., 3., 4.};
  m.objective_offset = 5.;
  GPRS_CHECK_EQ(oracle::exact_objective(m, {1., -1., 2., 0.5}), 12.);
  m.objective_offset = -9e19;
  GPRS_CHECK_EQ(oracle::exact_objective(m, {9e19, 0., 3., 0.25}), 10.);
  // The low part of the offset of a reduced model is one more term of the sum.
  GPRS_CHECK_EQ(oracle::exact_objective(m, {9e19, 0., 3., 0.25}, -10.), 0.);
  GPRS_CHECK_EQ(oracle::exact_objective(m, {9e19, 0., 3., 0.25}, 0.), 10.);
}

// Nothing on a model of small integers, the outward move of the bound times the cost on the
// model above, and never more than the guard of a candidate lets through.
GPRS_TEST(oracle_slack_in_objective)
{
  tolerances_t tol;
  case_t small            = outward_bound_case();
  small.base.col_lower[0] = -100.;
  small.base.col_upper[0] = 100.;
  GPRS_CHECK(oracle::slack_in_objective(small.base, tol) < 1e-26);
  case_t c     = outward_bound_case();
  double slack = oracle::slack_in_objective(c.model, tol);
  // Four updates per term where the engine had one: 12 * 2^-106 * 2.93e19 / 3.66e-4 * 0.375.
  GPRS_CHECK(slack > 4.43e-9 && slack < 4.44e-9);
  // A term just below the limit of an infinite one next to a coefficient of 2^-30.
  model_t m;
  m.nrows     = 1;
  m.ncols     = 2;
  m.row_start = {0, 2};
  m.col_index = {0, 1};
  m.value     = {0x1p-30, 1.};
  m.row_lower = {-inf};
  m.row_upper = {1.};
  m.col_lower = {0., -9e19};
  m.col_upper = {1., 0.};
  m.cost      = {2., 1.};
  m.col_type  = {0, 1};
  GPRS_CHECK(well_formed(m));
  GPRS_CHECK_EQ(oracle::slack_in_objective(m, tol),
                2. * tol.activity_error_share * tol.feasibility);
  // An integer column has no bound that is moved outward.
  m.col_type = {1, 1};
  GPRS_CHECK_EQ(oracle::slack_in_objective(m, tol), 0.);
}

// A bound of a continuous column that bound propagation moved outward, and dual fixing at it:
// the optimal value lies 1.109e-9 below the optimum, inside what the rule allows. An optimal
// value below that, or above the optimum by twice the tolerance of the comparison, fails.
GPRS_TEST(oracle_optimum_below_by_the_outward_move_of_a_bound)
{
  case_t c = outward_bound_case();
  options_t options;
  options.rebuild_dead_fraction  = 2.;
  options.rebuild_fixed_fraction = 2.;
  // The outward move is that of the engine before the numerical repair.
  options.rest_error = rest_error_t::with_own_term;
  result_t result    = presolve(c.model, options);
  GPRS_REQUIRE(result.status == status_t::reduced_to_empty);
  GPRS_CHECK_EQ(result.reduced.objective_offset, -1.0000000011093362);
  GPRS_CHECK(oracle::check_result(c, options, result).ok);
  GPRS_CHECK(oracle::check_presolve(c, options_t()).ok);

  result_t lower = result;
  lower.reduced.objective_offset -= 1e-8;
  verdict_t verdict = oracle::check_result(c, options, lower);
  GPRS_CHECK(!verdict.ok && starts_with(verdict.message, "the reduced optimum is"));
  result_t higher                 = result;
  higher.reduced.objective_offset = -1. + 2e-9;
  verdict                         = oracle::check_result(c, options, higher);
  GPRS_CHECK(!verdict.ok && starts_with(verdict.message, "the reduced optimum is"));
  // A value that is the optimum within the tolerance passes as before.
  result_t exact                 = result;
  exact.reduced.objective_offset = -1.;
  GPRS_CHECK(oracle::check_result(c, options, exact).ok);
}

// The offset of the result is a pair: -9e19 in the reduced model and -10 beside it, for
// -9e19 - 10. The oracle sums the pair and allows nothing for the rounding of an offset: the
// result without the low part fails with the message of the campaign (class C2 of the
// numerical defects), and so does a low part that is off by one or has the other sign, and
// an offset that is one double further.
GPRS_TEST(oracle_offset_of_the_reduced_model_is_a_pair)
{
  case_t c          = huge_offset_case();
  options_t options = small_budgets();
  result_t result   = presolve(c.model, options);
  GPRS_REQUIRE(result.status == status_t::reduced);
  GPRS_CHECK_EQ(result.dual_findings, 2);
  GPRS_CHECK_EQ(result.reduced.objective_offset, -9e19);
  GPRS_CHECK_EQ(result.objective_offset_low, -10.);
  GPRS_CHECK_EQ(result.reduced.ncols, 5);
  verdict_t verdict = oracle::check_result(c, options, result);
  GPRS_CHECK(verdict.ok);
  GPRS_CHECK(verdict.crushed_points > 0);

  // The engine before the option: one double, and the crushed point costs 10 more.
  options_t before_options  = options;
  before_options.offset_low = offset_low_t::dropped;
  result_t before           = presolve(c.model, before_options);
  GPRS_REQUIRE(before.status == status_t::reduced);
  GPRS_CHECK_EQ(before.reduced.objective_offset, -9e19);
  GPRS_CHECK_EQ(before.objective_offset_low, 0.);
  GPRS_CHECK_EQ(before.hash, result.hash);
  verdict = oracle::check_result(c, before_options, before);
  GPRS_CHECK(!verdict.ok && starts_with(verdict.message, "feasible point") &&
             verdict.message.find("its crushed point the higher") != std::string::npos);

  for (double low : {-9., 10.}) {
    result_t off             = result;
    off.objective_offset_low = low;
    verdict                  = oracle::check_result(c, options, off);
    GPRS_CHECK(!verdict.ok && starts_with(verdict.message, "feasible point"));
  }
  // A low part that is one too low makes the crushed point cheaper, which a result with a dual
  // finding may be: this model does not see it (numeric_offset_low_of_a_fixed_column does).
  result_t off             = result;
  off.objective_offset_low = -11.;
  GPRS_CHECK(oracle::check_result(c, options, off).ok);
  off                          = result;
  off.reduced.objective_offset = std::nextafter(-9e19, 0.);
  verdict                      = oracle::check_result(c, options, off);
  GPRS_CHECK(!verdict.ok && starts_with(verdict.message, "feasible point"));
  // With every budget the engine reaches x4 and reports the model unbounded.
  GPRS_CHECK(presolve(c.model, options_t()).status == status_t::unbounded_or_infeasible);
}

// A far point with two entries of -1.023e23 whose terms cancel: its objective and that of its
// crushed point are equal, and the oracle no longer reads its own rounding of 2.5e-9 as a
// difference. A reduced model that is off by that much fails.
GPRS_TEST(oracle_objective_of_a_far_point)
{
  case_t c = far_point_case();
  options_t options;
  options.primal_only = true;
  result_t result     = presolve(c.model, options);
  GPRS_REQUIRE(result.status == status_t::reduced);
  GPRS_CHECK_EQ(result.dual_findings, 0);
  GPRS_CHECK_EQ(result.sub_findings[sub_rule::free_singleton], 2);
  verdict_t verdict = oracle::check_result(c, options, result);
  GPRS_CHECK(verdict.ok);
  GPRS_CHECK(verdict.crushed_points > 0);

  result_t off = result;
  off.reduced.objective_offset += 2.5e-9;
  verdict = oracle::check_result(c, options, off);
  GPRS_CHECK(!verdict.ok && starts_with(verdict.message, "feasible point"));
}
