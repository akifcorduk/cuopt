/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// state_t::shift_row_sides(row, dd_t): the sides of a row less a pair of doubles, with one
// rounding (step M1c of the numerical repair; the pair is the exact shift of a subtraction of
// the parallel rows, src/rules_parallel_rows.cpp). Held against rationals.
// And three models of the sibling sites of that step, where another rounded quotient goes into
// a side or into the objective; each is wrong at the default options, also in the engine
// before the step, and pending with the milestone of the repair design that has it:
// the rounded value of a fixed continuous column, read by row tightening in the scaled row
// (found by the generator flag of the step, gprs_fuzz --free-singletons); the rounded offset
// of a doubleton alias, read the same way; the rounded quotient of a free singleton column's
// cost in the objective offset. A fourth model has the term of a fixed column rounded into a
// large side before a subtraction cancels that side: the exact shift keeps the rounding, and
// the rounded factor happens to offset it there.

#include "harness.hpp"
#include "test_numeric_support.hpp"

#include <gprs/state.hpp>

#include <cmath>
#include <string>
#include <vector>

using namespace gprs;
using numeric::rational_t;

namespace {

struct rng_t {
  uint64_t state;
  uint64_t next()
  {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  int32_t uniform(int32_t lo, int32_t hi)
  {
    return lo + (int32_t)(next() % (uint64_t)(hi - lo + 1));
  }
  // A double with `bits` significant bits and an exponent in [low, high], of either sign.
  double value(int32_t low, int32_t high, int32_t bits = 53)
  {
    uint64_t mantissa = (next() >> (64 - bits)) | (1ull << (bits - 1));
    double x          = std::ldexp((double)mantissa, uniform(low, high) - bits);
    return next() % 2 ? -x : x;
  }
};

// One row x in [lower, upper] over a column of its own.
state_t one_row(double lower, double upper)
{
  return state_t(numeric::make_model({{0., 1., 0, 0.}}, {{lower, upper, {{0, 1.}}}}),
                 tolerances_t());
}

double step_of(double x) { return std::nextafter(std::fabs(x), inf) - std::fabs(x); }

}  // namespace

// The new side is the nearest double of side - hi - lo, whatever the sizes of the three are:
// sides that cancel the high part to its last bits, low parts of exactly half a step of the
// difference (a tie, to even), low parts far below and far above the high part, parts of few
// bits. 12,000 triples against rationals.
GPRS_TEST(numeric_shift_of_a_pair_is_rounded_once)
{
  rng_t rng{7100182910335};
  int32_t ties = 0;
  for (int32_t k = 0; k < 12000; ++k) {
    double side = rng.value(-40, 40), hi = 0., lo = 0.;
    switch (k % 6) {
      case 0:
        hi = rng.value(-40, 40);
        lo = rng.value(-40, 40);
        break;
      case 1:
        // The side is the high part to a few steps; the low part far below.
        hi = side * (1. + rng.uniform(-3, 3) * 0x1p-52);
        lo = rng.value(-120, -40);
        break;
      case 2:
        // A power of two and half a step of the side, or one and a half, or a quarter.
        hi = std::ldexp(1., rng.uniform(-60, 60)) * (rng.uniform(0, 1) ? 1. : -1.);
        lo = step_of(side) / 2. * (rng.uniform(0, 1) ? 1. : -1.) * (1. + 0.5 * rng.uniform(-1, 1));
        break;
      case 3:
        hi = rng.value(-40, 40, rng.uniform(1, 53));
        lo = rng.value(-150, 40, rng.uniform(1, 53));
        break;
      case 4: {
        // The low part is half a step of the exact difference of the other two.
        double sum = side + rng.value(-40, 40);
        hi         = side - sum;
        lo         = step_of(side - hi) / 2. * (rng.uniform(0, 1) ? 1. : -1.);
        break;
      }
      default:
        hi = side;
        lo = rng.value(-300, 300);
        break;
    }
    state_t st = one_row(side, side);
    st.shift_row_sides(0, dd_t{hi, lo});
    rational_t exact = rational_t::of(side) - rational_t::of(hi) - rational_t::of(lo);
    double want      = exact.value();
    if (st.row_lower[0] != want || st.row_upper[0] != want) {
      test::fail(__FILE__,
                 __LINE__,
                 "side " + std::to_string(side) + " less " + std::to_string(hi) + " and " +
                   std::to_string(lo) + ": " + std::to_string(st.row_lower[0]) + " for " +
                   std::to_string(want));
    }
    // A tie: the exact difference lies in the middle of two doubles.
    ties += !(exact == rational_t::of(want)) &&
            (exact - rational_t::of(want)).abs() == rational_t::of(step_of(want)) / rational_t(2);
  }
  GPRS_CHECK(ties > 100);
}

// The counters, the version and the event are those of the form with a product; an infinite
// side stays; a pair that is one product gives the sides of that form; two sides keep their
// order, and equal sides stay equal (two sides that differ by less than the rounding of the
// result become equal, as in any shift).
GPRS_TEST(numeric_shift_of_a_pair_is_the_shift_of_a_product_elsewhere)
{
  state_t a = one_row(0.3, 2.), b = one_row(0.3, 2.);
  a.shift_row_sides(0, 0.5, 3.);
  b.shift_row_sides(0, dd_t{1.5, 0.});
  GPRS_CHECK_EQ(a.row_lower[0], b.row_lower[0]);
  GPRS_CHECK_EQ(a.row_upper[0], b.row_upper[0]);
  GPRS_CHECK_EQ(a.row_version[0], b.row_version[0]);
  GPRS_CHECK_EQ(a.side_changes, b.side_changes);
  GPRS_CHECK_EQ(b.side_changes, 2);
  GPRS_CHECK(a.row_frontier.pending[0] == b.row_frontier.pending[0]);

  state_t c = one_row(-inf, 7.);
  c.shift_row_sides(0, dd_t{2., 0x1p-60});
  GPRS_CHECK_EQ(c.row_lower[0], -inf);
  GPRS_CHECK_EQ(c.row_upper[0], 5.);
  GPRS_CHECK_EQ(c.side_changes, 1);

  // The pair that is the side: +0.
  state_t d = one_row(1. + 0x1p-52, inf);
  d.shift_row_sides(0, dd_t{1., 0x1p-52});
  GPRS_CHECK_EQ(d.row_lower[0], 0.);
  GPRS_CHECK(!std::signbit(d.row_lower[0]));

  rng_t rng{11};
  for (int32_t k = 0; k < 2000; ++k) {
    double lower = rng.value(-30, 30), width = std::fabs(rng.value(-80, 30));
    double upper = k % 3 == 0 ? lower : lower + width;
    state_t st   = one_row(lower, upper);
    st.shift_row_sides(0, dd_t{rng.value(-30, 30), rng.value(-90, -20)});
    GPRS_CHECK(st.row_lower[0] <= st.row_upper[0]);
    GPRS_CHECK(lower != upper || st.row_lower[0] == st.row_upper[0]);
  }
}

// Found with the generator flag of step M1c (gprs_fuzz --free-singletons, profile default,
// seed 5100000000128 of its first form, here reduced by hand), at the default options and in
// the engine before the step as well: -35 x0 = 62999986 and
// -30 x0 + 0.999 x1 + 0.999 x2 = 53999988 with x0 free and integers x1, x2 in [-1, 1].
// x0 = -1799999.6 and x1 = x2 = 0 meets both rows, and the optimum is 0. The row rules fix x0
// at the double next to -1799999.6; its term leaves the second row with the side -3.3e-9 for
// 0; row tightening scales that row by 1000 and rounds the side with 1e-6 in the scaled row:
// "infeasible". No parallel rows and no alias take part: the source is the rounding of the
// value of a fixed continuous column times its coefficient in another row, which nothing
// books, and the reader is the one of class B13. The design has the reader in milestone M4
// (F11: row tightening reads what the row has left in its own units).
// Model file: tools/numeric/models/tests/N1_fixed_value_then_tightening.txt.
GPRS_PENDING_TEST(numeric_fixed_value_then_row_tightening, "M4", "new: the value of a fixed column")
{
  model_t m = numeric::make_model({{-inf, inf, 0, 0.}, {-1., 1., 1, 0.}, {-1., 1., 1, 0.}},
                                  {{62999986., 62999986., {{0, -35.}}},
                                   {53999988., 53999988., {{0, -30.}, {1, 0.999}, {2, 0.999}}}});
  numeric::judged_t j = numeric::judge(m, options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// The doubleton alias at the default options, also in the engine before the step:
// 7 x0 + 3 x1 = 70000001 and 14 x0 + 6 x1 + 0.999 x2 + 0.999 x3 = 140000002, with x0 free,
// x1 integer in [0, 1] and x2, x3 integer in [-1, 1] with the cost -1. The second row is twice
// the first one and x2 + x3 = 0: the optimum is 0. The parallel rows leave the pair (the
// factor is 2, above 1); the doubleton equations write x0 = -(3 / 7) x1 + 70000001 / 7, whose
// scale and offset are no doubles, and the substitution leaves the rounding of the offset
// times 14 as the side of the second row; row tightening scales that row by 1000 and rounds
// the side with 1e-6: "infeasible". Class B10 of the numerical defects with the reader of
// class B13: the answer to the question that the catalogue leaves to milestone M2 (does row
// tightening amplify an alias residue in the same way: yes). The models of class B13 are such
// models when the parallel rows are off (B13 default lost_optimum: -7 for -8).
// Model file: tools/numeric/models/tests/B10_default_alias_then_tightening.txt.
GPRS_PENDING_TEST(numeric_B10_alias_side_then_row_tightening, "M2", "B10")
{
  model_t m =
    numeric::make_model({{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., 1., 1, -1.}, {-1., 1., 1, -1.}},
                        {{70000001., 70000001., {{0, 7.}, {1, 3.}}},
                         {140000002., 140000002., {{0, 14.}, {1, 6.}, {2, 0.999}, {3, 0.999}}}});
  numeric::judged_t j = numeric::judge(m, options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// The objective offset of a free singleton column at the default options, also in the engine
// before the step: 3 x + 6 y + 6 w = 99999999 with x free and the cost 1, binaries y and w
// with the cost 2, and a column fixed at 1 with the cost -33333333. The objective is
// x + 2 y + 2 w - 33333333 = 99999999 / 3 - 33333333 = 0 at every point. The singleton columns
// take x with its row and move its cost into the offset as fl(1 / 3) * 99999999, the quotient
// of the cost by the coefficient as one rounded double (src/rules_singleton_cols.cpp,
// substitute): the reduced optimum is -1.8503716892048772e-09. The rounding of the factor
// times a side again, here in the objective; the costs that the same quotient writes cancel
// by tol.cancellation, the offset by nothing. The repair design names no milestone for it:
// its rule for costs (F8) is in M2, which this test names.
// Model file: tools/numeric/models/tests/N2_pivot_offset.txt.
GPRS_PENDING_TEST(numeric_offset_of_a_free_singleton_column_is_the_exact_one,
                  "M2",
                  "new: the offset of a pivot")
{
  model_t m = numeric::make_model(
    {{-inf, inf, 0, 1.}, {0., 1., 1, 2.}, {0., 1., 1, 2.}, {1., 1., 1, -33333333.}},
    {{99999999., 99999999., {{0, 3.}, {1, 6.}, {2, 6.}}}});
  numeric::judged_t j = numeric::judge(m, options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  GPRS_REQUIRE(j.carries && j.reduced.outcome == numeric::outcome_t::optimal);
  GPRS_CHECK(j.reduced.value.is_zero());
}

// The term of a fixed column in a large side, then a subtraction (found on the campaign with
// gprs_fuzz --free-singletons: profile binary, seed 6200800024385, and 96 more seeds of
// 3,000,015 that fail with the exact shift and not with the rounded factor).
// T: 2 x0 + 2 x1 + 1.251 x2 + 1.251 x3 - 1.251 x4 <= 20000000 and E: 3 x0 + 3 x1 = 30000000,
// with x0 free, x1 binary, x2 fixed at -1 and integers x3, x4 in [-1, 1] with the costs -1 and
// 1. The exact row is 1.251 (x3 - x4) <= 1.251, so x3 - x4 <= 1 and the optimum is -1.
// With a rebuild after every phase (rebuild_dead_fraction and rebuild_fixed_fraction 0, the
// option variant 6 of the campaign) the term -1.251 of x2 leaves T for its side before the
// parallel rows run: 20000001.251 is no double, and the side is stored 1.7e-9 below it. The
// subtraction of E then takes 20000000 away, exactly, and what is left is 1.251 less that
// rounding: 1.251 (x3 - x4) <= 1.2509999983012676 cuts x3 - x4 = 1, and the optimum 0 comes
// back for -1. The shift is exact here and the side that it reads is not: the rounding of a
// fixed term at the size of the side that takes it, which nothing books (milestone M4 of the
// repair design: every rounded write of a side goes into the account of its row).
// Model file: tools/numeric/models/tests/N3_fixed_term_then_subtraction.txt.
model_t fixed_term_then_subtraction()
{
  return numeric::make_model(
    {{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., -1., 1, 0.}, {-1., 1., 1, -1.}, {-1., 1., 1, 1.}},
    {{-inf, 20000000., {{0, 2.}, {1, 2.}, {2, 1.251}, {3, 1.251}, {4, -1.251}}},
     {30000000., 30000000., {{0, 3.}, {1, 3.}}}});
}

options_t rebuild_after_every_phase()
{
  options_t options;
  options.rebuild_dead_fraction  = 0.;
  options.rebuild_fixed_fraction = 0.;
  return options;
}

GPRS_PENDING_TEST(numeric_fixed_term_in_a_side_then_subtraction,
                  "M4",
                  "new: a fixed term in a large side")
{
  numeric::judged_t j = numeric::judge(fixed_term_then_subtraction(), rebuild_after_every_phase());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
}

// The same model with the rounded factor, the engine before step M1c: right, by the sign of
// its own residue. fl(2 / 3) * 30000000 is 1.1e-9 below 20000000, so the side that it leaves
// is 1.1e-9 above the stored one, 0.6e-9 below 1.251, which row tightening rounds away in the
// row scaled by 1000. With the terms in the other order of sizes it is the rounded factor that
// loses the optimum (the tests of class B13). At the default options, where the term of x2 is
// still an entry of T when the parallel rows run, both positions are right.
GPRS_TEST(numeric_fixed_term_in_a_side_is_offset_by_the_rounded_factor)
{
  options_t options         = rebuild_after_every_phase();
  options.subtraction_shift = subtraction_shift_t::factor;
  numeric::judged_t j       = numeric::judge(fixed_term_then_subtraction(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  for (subtraction_shift_t shift : {subtraction_shift_t::exact, subtraction_shift_t::factor}) {
    options                   = options_t();
    options.subtraction_shift = shift;
    j                         = numeric::judge(fixed_term_then_subtraction(), options);
    numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  }
}
