/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Milestone M3 of the numerical repair: the band of the implied-bound test
// (options_t::implied_band). The five models of the milestone are tests of
// test_numeric_catalogue.cpp and test_numeric_critics.cpp with the band at rounding, where no
// postsolved point is off. Here: the same models with the switch in its other position, the
// tolerance share, which is the engine before the option and gives the points that the
// catalogue names; the counter of the guard on each of them; and the bound of a column that a
// chain of free singleton columns restores.
// The default of the switch is held at the tolerance share until milestone M2 is merged
// (presolve.hpp, options_t::implied_band). Every test here sets the position that it is about,
// so that it says the same when the default moves.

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

// From the review of the milestone. B4 with y near `big`, a power of two, and a pivot of 2^-9
// in the row of x: 2^-9 x + y + w = big + 1/2 and y + 0.5 z + 0.5 v = big + 1. The lower bound
// of y is `units` units in the last place of big inside what its row gives (big); the upper
// bound of x is what its row gives with that bound of y. Every number is a double as written:
// both bounds of both columns follow from their rows to the last bit or within those units.
model_t band_chain_at(double big, double units)
{
  double inside = units * big * 0x1p-52;
  return numeric::make_model({{-768., 256. - 512. * inside, 0, 0.},
                              {big + inside, big + 1., 0, 0.},
                              {0., 1., 0, 1.},
                              {0., 1., 1, -1.},
                              {0., 1., 1, -1.}},
                             {{big + 0.5, big + 0.5, {{0, 0x1p-9}, {1, 1.}, {2, 1.}}},
                              {big + 1., big + 1., {{1, 1.}, {3, 0.5}, {4, 0.5}}}});
}

// The same chain with bounds of size 1 and an alias behind it: 2^10 p + 2^-13 c = 0, which is
// c = -2^23 p, with c in [-2^20, 0] (p in [0, 1/8]); 2^-9 p + y + w = 1 + 2^-12 + e;
// y + 2^-14 z + 2^-14 v = 1 + 2^-13 with y >= 1 + e, where its row gives 1; e is `units` units
// in the last place of 1.
model_t band_chain_behind_an_alias(double units)
{
  double e = units * 0x1p-52;
  return numeric::make_model({{-0x1p20, 0., 0, 0.},
                              {-1., 1., 0, 0.},
                              {1. + e, 1. + 0x1p-13, 0, 0.},
                              {0., 0x1p-13 + e, 0, 1.},
                              {0., 1., 1, -1.},
                              {0., 1., 1, -1.}},
                             {{0., 0., {{0, 0x1p-13}, {1, 0x1p10}}},
                              {1. + 0x1p-12 + e, 1. + 0x1p-12 + e, {{1, 0x1p-9}, {2, 1.}, {3, 1.}}},
                              {1. + 0x1p-13, 1. + 0x1p-13, {{2, 1.}, {4, 0x1p-14}, {5, 0x1p-14}}}});
}

// From the review of the milestone: the model that the presolve gets for seed 7701400149608
// of gprs_fuzz --skew --columns, profile parallel_equations (offset -6). 2 x0 - 3 x2 + 3 x3 +
// x4 = -1 next to 2 (1 + 2^-36) x0 - 3 x2 = -1 with binaries x0, x3, x4 and x2 <= 1: x0 = 1
// would need x2 = 1 + 2^-35 / 3, so x0 = x3 = x4 = 0, x2 = 1/3 and the optimum is -16/3.
model_t skew_columns_7701400149608()
{
  return numeric::make_model(
    {{0., 1., 1, 0.}, {0., 1., 1, 1.}, {-3e19, 1., 0, 2.}, {0., 1., 1, -1.}, {0., 1., 1, 0.}},
    {{-1., -1., {{0, 2.}, {2, -3.}, {3, 3.}, {4, 1.}}},
     {-1., -1., {{0, 0x1.000000001p+1}, {2, -3.}}}},
    -6.);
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

// The default options with the band at rounding, the position of the repair.
options_t with_rounding()
{
  options_t options;
  options.implied_band = implied_band_t::rounding;
  return options;
}

}  // namespace

// The tolerance share is the engine before the switch, and the default while it is held: with
// that band each of the five models postsolves a point of its reduced model beyond a bound or a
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
    numeric::judged_t j = numeric::judge(b.model, with_rounding());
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
    model_t m           = band_chain(inside);
    options_t options   = with_rounding();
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

// From the review of the milestone: where the band of rounding ends. The band is eight
// rounding units of the bound, which are four units in the last place of a power of two (up
// to eight elsewhere), and a bound that lies so far inside what its row gives still counts as
// implied. The column then passes
// its bound by that, and the column that is restored after it by that times their ratio (512
// here; options_t::pivot_growth_limit allows 1000). With bounds up to 2^20 this stays within
// the tolerance: y leaves, and x passes its bound by 512 times the units, 4.8e-7 at 2^20.
GPRS_TEST(numeric_band_of_rounding_times_the_growth_within_the_tolerance)
{
  for (double big : {1., 0x1p10, 0x1p20}) {
    for (double units : {3., 4.}) {
      numeric::judged_t j = numeric::judge(band_chain_at(big, units), with_rounding());
      GPRS_REQUIRE(j.carries);
      numeric::expect_points(j, GPRS_NUMERIC_AT);
      GPRS_CHECK(near(j.worst.bound.value(), 512. * units * big * 0x1p-52));
      GPRS_CHECK_EQ(j.result.columns.counts[column_count::band_refused], 0);
    }
    // Five units are beyond the band: y stays, and no bound is passed.
    numeric::judged_t j = numeric::judge(band_chain_at(big, 5.), with_rounding());
    GPRS_REQUIRE(j.carries);
    numeric::expect_points(j, GPRS_NUMERIC_AT);
    GPRS_CHECK_EQ(j.worst.bound.value(), 0.);
    GPRS_CHECK(j.result.columns.counts[column_count::band_refused] >= 1);
  }
}

// From the review of the milestone: class B4 is not closed for large bounds. The same chain
// with y near 2^26 (sides up to 1e8 are read): the lower bound of y is four units in its last
// place (6e-8) inside what its row gives, y leaves, and x is restored at 256, which is 3.05e-5
// above its bound. Exact optimum -1 (y >= 2^26 + 2^-24 forbids z = v = 1); the engine gives -2
// with that point, in both positions of options_t::implied_band and in the engine before the
// option. The band of rounding is rounding of the bound of y; in the units of x, whose row
// subtracts terms of 2^26 from each other, it is not rounding. No milestone of the repair
// design owns this (its section 2.1 holds that a bound is never passed beyond its own
// rounding); "M4" is the reviewer's proposal, the next milestone that changes the
// singleton-column rules. Model file: tools/numeric/models/tests/B4_band_chain_2p26.txt.
GPRS_PENDING_TEST(numeric_band_of_rounding_times_the_growth_at_2p26,
                  "M4",
                  "B4 (new: a bound of 2^26)")
{
  numeric::judged_t j = numeric::judge(band_chain_at(0x1p26, 4.), with_rounding());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// From the review of the milestone: the band of rounding times the growth of a chain times the
// scale of an alias, with bounds of size 1 (classes B4 and UB1 together). c = -2^23 p with c in
// [-2^20, 0]; p is restored from 2^-9 p + y + w = 1 + 2^-12 + 2^-50 after y, whose lower bound
// 1 + 2^-50 is four units in its last place inside what y + 2^-14 z + 2^-14 v = 1 + 2^-13
// gives. y leaves and is restored at 1; p passes its bound 1/8 by 512 * 2^-50, and c its bound
// -2^20 by 2^23 times that, 3.8e-6. Exact optimum -1; the engine gives -2 with that point, in
// both positions of options_t::implied_band and in the engine before the option. With
// pivot_growth_limit 1000 and a scale of 1e7 one unit in the last place of 1 is enough (2e-6),
// so no band above zero closes it: what is missing is a limit on the product of the factors
// behind a column that may pass its bound. "M4" is the reviewer's proposal, as above. Model
// file: tools/numeric/models/tests/UB1_band_chain_behind_an_alias.txt.
GPRS_PENDING_TEST(numeric_band_of_rounding_times_the_growth_and_an_alias_scale,
                  "M4",
                  "UB1 (new: growth times scale)")
{
  numeric::judged_t j = numeric::judge(band_chain_behind_an_alias(4.), with_rounding());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// From the review of the milestone, gprs_fuzz --skew --columns: of the eight wrong results
// that the band of rounding adds in 3,000,000 models of that flag set, the one that is left
// when milestone M1 is merged in (class A4 of the catalogue). The alias x2 = fl(2 (1 + 2^-36)
// / 3) x0 + fl(1/3) leaves -2^-35 x0 + 3 x3 + x4 = -2^-54 where the exact row has the side 0.
// With the tolerance share a free singleton column leaves with that row (once x3 is 0 the row
// gives x4 its bound 0 within 6e-17). With the band of rounding it stays, the residue is read
// as exact, x0 >= 2^-19 becomes x0 >= 1, and the result is -4 with x2 1e-11 above its bound:
// the optimum -16/3 is lost (the oracle of the campaign and its exact judge say so; judge.py
// calls the point within the tolerance). The mechanism is read from the row and from the
// results with a family off, not traced step by step: with the singleton columns off the
// engine before the option gives -4 as well, and with bound propagation off both hand on an
// infeasible reduced model. The side shift in double-double of M2 would leave the side 0.
// This lost optimum is one of the results for which the default of the band is held at the
// tolerance share until M2 is merged: the test sets the band of rounding and stays pending
// for M2, which has to close it before the default can move.
// Model file: tools/numeric/models/tests/A4_skew_columns_7701400149608.txt.
GPRS_PENDING_TEST(numeric_A4_skew_columns_7701400149608, "M2", "A4 (new: a skewed row)")
{
  numeric::judged_t j = numeric::judge(skew_columns_7701400149608(), with_rounding());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-16/3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-16/3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// The same with the band of the tolerance share, the engine before the option and the default
// while it is held: -16/3.
GPRS_TEST(numeric_A4_skew_columns_7701400149608_tolerance_share)
{
  options_t options;
  options.implied_band = implied_band_t::tolerance_share;
  numeric::judged_t j  = numeric::judge(skew_columns_7701400149608(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-16/3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-16/3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// The chain behind an alias with the bound of y one unit in the last place inside: y leaves as
// well, and c passes its bound by 9.5e-7, within the tolerance.
GPRS_TEST(numeric_band_of_rounding_times_the_growth_and_an_alias_scale_one_unit)
{
  numeric::judged_t j = numeric::judge(band_chain_behind_an_alias(1.), with_rounding());
  GPRS_REQUIRE(j.carries);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  GPRS_CHECK(near(j.worst.bound.value(), 0x1p-20));
}
