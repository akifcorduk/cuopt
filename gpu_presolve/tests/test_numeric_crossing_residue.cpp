/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// From the check of the default hold of implied_band (results/numeric/m1m3_hold_review): lost
// optima at the default options, on models for which the engine before the repair reports
// "infeasible", which is wrong as well and which every solver sees.
// A doubleton equation and a row that is its multiple up to a skew of 2^-36 in one coefficient
// leave, after the substitution, a residue row whose coefficient of the integer column x0 is
// the skew (2.9e-11 and 4.4e-11 in the two models) and whose side is the rounding of the
// substitution, 1.1e-16, where the exact side is 0. Bound propagation reads that row as exact:
// the candidate of x0 is 3.8e-6 or 2.5e-6, its lower bound is rounded up to 1 in the units of
// the column (propagation_rounding is column), and the upper bound from the same equation is
// 0. In the engine before the repair the two bounds cross in the units of the column and the
// status is infeasible. With column_crossing = row_judges the crossing is no verdict, since
// the row misses its side by 4.4e-11 at most with x0 at 1: the column goes to the bound that
// was written first, 1 (crossings_propagation counts it), and the value 0, at which the row
// is off by its rounding alone and which every point of the model has, is cut off. The
// reduced model then has an optimum above that of the model. It is the residue of class A5
// with the crossing rule of milestone M1 on it, as numeric_A5_skew_huge_parallel_9200500011310
// has it with the band of rounding; here the band is the tolerance share, the default, and
// either position of the band gives the same result. With the doubleton equations off the
// engine is exact on both models. The side shift of milestone M2 leaves no residue.
// tools/numeric/judge.py calls these results "tol" (its reading within the tolerance keeps the
// point of the engine); the oracle of gprs_fuzz and the exact judge of the campaign call them
// lost. The seeds are of gprs_fuzz with first seed 5500000000000 + k * 1e8 for flag set k.

#include "harness.hpp"
#include "test_numeric_support.hpp"

using namespace gprs;

namespace {

// The model that the presolve gets for seed 5500800142434 of gprs_fuzz --skew --columns, profile
// dense: -2 x0 + 3 x1 - 2 x2 + 3 x3 = 2 next to -2 (1 + 2^-36) x0 + 3 x1 = 2 with x0 in
// {0, 1, 2}, binaries x2, x3 and x1 free. The difference of the rows is 2^-35 x0 - 2 x2 + 3 x3
// = 0, so x0 = x2 = x3 = 0, x1 = 2/3 and the optimum is 4/3.
model_t skew_dense_5500800142434()
{
  return numeric::make_model(
    {{0., 2., 1, -1.}, {-inf, inf, 0, 2.}, {0., 1., 1, 0.}, {0., 1., 1, 1.}},
    {{2., 2., {{0, -2.}, {1, 3.}, {2, -2.}, {3, 3.}}},
     {2., 2., {{0, -0x1.000000001p+1}, {1, 3.}}}});
}

// The model that the presolve gets for seed 5500500189686 of gprs_fuzz --skew-singletons,
// profiles huge_equations and huge_parallel (offset 12): -3 x0 + 3 x1 = -2 next to
// 3 (1 + 2^-36) x0 - 3 x1 + 2^-10 x3 = 2 with x0 in {0, ..., 3} and x3 in {-1, 0}. The sum of
// the rows is 3 * 2^-36 x0 + 2^-10 x3 = 0, so x0 = x3 = 0, x1 = -2/3 and the optimum is 10.
model_t skew_huge_equations_5500500189686()
{
  return numeric::make_model(
    {{0., 3., 1, 1.},
     {-0x1.b1ae4d6e2ef5p+69, 0x1.2a05f2p+33, 0, 3.},
     {-0x1.5af1d78b58c4p+66, 0x1.a055690d9db8p+64, 0, 0.},
     {-1., 0., 1, -2.}},
    {{-2., -2., {{0, -3.}, {1, 3.}}}, {2., 2., {{0, 0x1.8000000018p+1}, {1, -3.}, {3, 0x1p-10}}}},
    12.);
}

options_t with_column_tolerance()
{
  options_t options;
  options.column_crossing = column_crossing_t::column_tolerance;
  return options;
}

}  // namespace

// At the default options the reduced model is empty and its optimum is 5/3 for 4/3: x0 is 1.
GPRS_PENDING_TEST(numeric_A5_skew_dense_5500800142434, "M2", "A5 (new: lost at the defaults)")
{
  numeric::judged_t j = numeric::judge(skew_dense_5500800142434(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// The same with column_crossing in the position of the engine before the repair: the status is
// infeasible for a model with a point, the result of that engine.
GPRS_PENDING_TEST(numeric_A5_skew_dense_5500800142434_column_tolerance,
                  "M2",
                  "A5 (new: lost at the defaults)")
{
  numeric::judged_t j = numeric::judge(skew_dense_5500800142434(), with_column_tolerance());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// At the default options the reduced model is empty and its optimum is 14 for 10: x0 is 1.
GPRS_PENDING_TEST(numeric_A5_skew_huge_equations_5500500189686,
                  "M2",
                  "A5 (new: lost at the defaults)")
{
  numeric::judged_t j = numeric::judge(skew_huge_equations_5500500189686(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "10", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// With column_crossing in the position of the engine before the repair: infeasible.
GPRS_PENDING_TEST(numeric_A5_skew_huge_equations_5500500189686_column_tolerance,
                  "M2",
                  "A5 (new: lost at the defaults)")
{
  numeric::judged_t j =
    numeric::judge(skew_huge_equations_5500500189686(), with_column_tolerance());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "10", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}
