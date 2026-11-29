/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Milestone M3 of the numerical repair: the band of the implied-bound test
// (options_t::implied_band). The five models of the milestone are tests of
// test_numeric_catalogue.cpp and test_numeric_critics.cpp at the default options, where no
// postsolved point is off. Here: the same models with the switch in its other position, the
// tolerance share, which is the engine before the option and gives the points that the
// catalogue names; the counter of the guard on each of them; and the bound of a column that a
// chain of free singleton columns restores.

#include "harness.hpp"
#include "test_numeric_support.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace gprs;

namespace {

// B4 band_chain: x + 1000 y + w = 500 and y + 0.5 z + 0.5 v = 1 with y in [1.5e-7, 1] and
// x in [-501, 499.99985]. `inside` is what the lower bound of y lies inside the bound that its
// row implies (0), and the upper bound of x that much times 1000 inside its own (500).
model_t band_chain(double inside)
{
  return numeric::make_model(
    {{-501., 500. - 1000. * inside, 0, 0.},
     {inside, 1., 0, 0.},
     {0., 1., 0, 1.},
     {0., 1., 1, -1.},
     {0., 1., 1, -1.}},
    {{500., 500., {{0, 1.}, {1, 1000.}, {2, 1.}}}, {1., 1., {{1, 1.}, {3, 0.5}, {4, 0.5}}}});
}

// UB1: 1000 p + 1e-4 c = 6e-7 (c = 6e-3 - 1e7 p), c in [-1, 0]; p + w + v = 1e-7 with w, v in
// [0, 5e-8].
model_t band_times_alias_scale()
{
  return numeric::make_model(
    {{0., 1000., 0, 0.}, {-1., 0., 0, 0.}, {0., 5e-08, 0, -1.}, {0., 5e-08, 0, -1.}},
    {{6e-07, 6e-07, {{0, 1000.}, {1, 0.0001}}}, {1e-07, 1e-07, {{0, 1.}, {2, 1.}, {3, 1.}}}});
}

// BCH6: x_k + x_{k+1} + v_k = 10 for k = 1..6; each bound of x_k is 1.9e-7 inside the implied
// one.
model_t band_chain_of_six()
{
  return numeric::make_model({{-inf, 3.99999886, 0, 0.},
                              {6.00000095, inf, 0, 0.},
                              {-inf, 2.99999924, 0, 0.},
                              {7.00000057, inf, 0, 0.},
                              {-inf, 1.99999962, 0, 0.},
                              {8.00000019, inf, 0, 0.},
                              {0., 1., 0, -1.},
                              {0., 1., 0, 1.},
                              {0., 1., 0, -1.},
                              {0., 1., 0, 1.},
                              {0., 1., 0, -1.},
                              {0., 1., 0, 1.},
                              {0., 1., 0, -1.}},
                             {{10., 10., {{0, 1.}, {1, 1.}, {7, 1.}}},
                              {10., 10., {{1, 1.}, {2, 1.}, {8, 1.}}},
                              {10., 10., {{2, 1.}, {3, 1.}, {9, 1.}}},
                              {10., 10., {{3, 1.}, {4, 1.}, {10, 1.}}},
                              {10., 10., {{4, 1.}, {5, 1.}, {11, 1.}}},
                              {10., 10., {{5, 1.}, {6, 1.}, {12, 1.}}}});
}

// XL1: 1e4 x <= 9999.9985 gives x its bound 0.99999985; x + 0.5 y + 0.5 z = 1 implies 1.
model_t band_after_singleton()
{
  return numeric::make_model(
    {{0., 0.99999985, 0, -1.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{-inf, 9999.9985, {{0, 10000.}}}, {1., 1., {{0, 1.}, {1, 0.5}, {2, 0.5}}}});
}

// band_bound: 1e4 x >= 20000 next to x - y - z = 0 with y >= 1 and z >= 0.99999985.
model_t band_bound()
{
  return numeric::make_model(
    {{0., 10., 0, 1.}, {1., 3., 0, 0.}, {0.99999985, 3., 0, 0.}},
    {{20000., inf, {{0, 10000.}}}, {0., 0., {{0, 1.}, {1, -1.}, {2, -1.}}}});
}

struct band_model_t {
  const char* name;
  model_t model;
  // What the worst postsolved test point is off by with the tolerance share: in a row, in a
  // bound (the values of the catalogue and of the critics' table).
  double row;
  double bound;
};

std::vector<band_model_t> band_models()
{
  return {{"B4 band_chain", band_chain(1.5e-7), 0., 1.5e-4},
          {"UB1", band_times_alias_scale(), 0., 6e-3},
          {"BCH6", band_chain_of_six(), 0., 1.14e-6},
          {"XL1", band_after_singleton(), 1.5e-3, 1.5e-7},
          {"band_bound", band_bound(), 1.5e-3, 0.}};
}

bool near(double value, double expected)
{
  return std::fabs(value - expected) <= 1e-3 * expected + 1e-20;
}

}  // namespace

// The other position of the switch is the engine before it: with the band of the tolerance
// share each of the five models postsolves a point of its reduced model beyond a bound or a
// row by what the catalogue names. No refusal is counted there: the counter is of the band of
// rounding.
GPRS_TEST(numeric_band_models_with_the_tolerance_share)
{
  for (const band_model_t& b : band_models()) {
    options_t options;
    options.implied_band = implied_band_t::tolerance_share;
    numeric::judged_t j  = numeric::judge(b.model, options);
    GPRS_REQUIRE(j.carries);
    GPRS_CHECK(j.points > 0);
    double row = j.worst.row.value(), bound = j.worst.bound.value();
    if (!near(row, b.row) || !near(bound, b.bound) || !(std::fmax(row, bound) > 1e-6)) {
      test::fail(__FILE__,
                 __LINE__,
                 std::string(b.name) + ": the worst postsolved point is off by " +
                   std::to_string(row) + " in a row and " + std::to_string(bound) + " in a bound");
    }
    GPRS_CHECK_EQ(j.result.columns.counts[column_count::band_refused], 0);
    GPRS_CHECK(j.result.sub_findings[sub_rule::free_singleton] +
                 j.result.sub_findings[sub_rule::free_singleton_dual] >=
               1);
  }
}

// With the band of rounding the guard fires on each of them: a free singleton column is left
// that the tolerance share takes, and no postsolved point is off.
GPRS_TEST(numeric_band_models_fire_the_guard)
{
  for (const band_model_t& b : band_models()) {
    options_t options;
    GPRS_REQUIRE(options.implied_band == implied_band_t::rounding);
    numeric::judged_t j = numeric::judge(b.model, options);
    GPRS_REQUIRE(j.carries);
    if (j.result.columns.counts[column_count::band_refused] < 1) {
      test::fail(__FILE__, __LINE__, std::string(b.name) + ": band_refused is 0");
    }
    numeric::expect_points(j, GPRS_NUMERIC_AT);
    numeric::expect_structure(j, GPRS_NUMERIC_AT);
  }
}

// What the band lets a column pass its bound by is multiplied by the growth of the column
// that is restored after it (options_t::pivot_growth_limit, 1000 here). With the band of
// rounding no bound of y that lies inside what its row implies lets y leave, from two units
// in the last place of the tolerance share down to 1e-12: the chain keeps x within its bound.
// With the tolerance share y leaves for every one of them below 2e-7, and x passes its bound
// by 1000 times that.
GPRS_TEST(numeric_band_times_the_growth_of_a_chain)
{
  for (double inside : {1.9e-7, 1.5e-7, 1e-8, 1e-10, 1e-12}) {
    model_t m = band_chain(inside);
    options_t options;
    numeric::judged_t j = numeric::judge(m, options);
    GPRS_REQUIRE(j.carries);
    numeric::expect_points(j, GPRS_NUMERIC_AT);
    GPRS_CHECK(j.worst.bound.value() <= 1e-9);
    GPRS_CHECK(j.result.columns.counts[column_count::band_refused] >= 1);

    options.implied_band = implied_band_t::tolerance_share;
    j                    = numeric::judge(m, options);
    GPRS_REQUIRE(j.carries);
    GPRS_CHECK(near(j.worst.bound.value(), 1000. * inside));
  }
}
