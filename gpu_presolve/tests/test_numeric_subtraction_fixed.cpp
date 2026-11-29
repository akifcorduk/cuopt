/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Class B13 with a fixed column in the equation (the review of step M1c of the numerical
// repair). The subtraction of the parallel rows takes from the sides of its target the
// right-hand side of the equation less its fixed terms, times the ratio of the two rows. That
// right-hand side was read as one double, dd_residual(side, fixed terms): with a column fixed at
// 0.1 in an equation with the side 6e7 the difference is no double, the one double is 3.0e-9
// off it, and the target kept 2 / 3 of that as its side where it has 0. Row tightening reads it in
// the row scaled by 1000: "infeasible" at the default options for a model with a point, with
// options_t::subtraction_shift exact as commit 43a45e3db built it, and on the first model below
// not with factor, whose two roundings offset each other there. The exact position now reads
// the right-hand side as a pair (src/rules_parallel_rows.cpp, free_side_pair) where the
// equation is a row as the model gave it; factor is the engine before, pinned here once.
// What stays, and is pending for milestone M4 of the repair design: the fixed terms of the
// target are entries of its row until a rebuild, so the side that the subtraction writes holds
// them, rounded at their size; where they are large and no double (28 * 1000000.1) the row is
// left with that rounding.
// And a second thing that no shift can close, also pending for M4: a target whose side is the
// nearest double of a multiple that is no double. The exact shift leaves the rounding of that
// side, which is what the row has; row tightening reads it in the scaled row and the presolve
// reports "infeasible" for a model that holds within 1.3e-9.
// Models: tools/numeric/models/tests/B13_fixed_column_*.txt, N4_*.txt and N5_*.txt.

#include "harness.hpp"
#include "test_numeric_support.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace gprs;
using numeric::rational_t;

namespace {

struct kept_t {
  bool present = false;
  double lower = 0., upper = 0.;
  int32_t entries = 0;
};

kept_t kept_row(const result_t& r, int32_t origin)
{
  kept_t kept;
  for (int32_t i = 0; i < r.reduced.nrows; ++i) {
    if (r.postsolve.row_origin[i] != origin) { continue; }
    kept.present = true;
    kept.lower   = r.reduced.row_lower[i];
    kept.upper   = r.reduced.row_upper[i];
    kept.entries = r.reduced.row_start[i + 1] - r.reduced.row_start[i];
  }
  return kept;
}

options_t only_parallel_rows()
{
  options_t options;
  options.enabled.fill(false);
  options.enabled[rule::parallel_rows] = true;
  return options;
}

options_t with_the_factor(options_t options)
{
  options.subtraction_shift = subtraction_shift_t::factor;
  return options;
}

// T: t (x0 + x1 + x4) + c (x2 + x3) = t * b and E: e (x0 + x1 + x4) = e * b, with x0 free, x1
// integer in [0, 1], x2 and x3 integer in [-1, 1] with the cost -1 and x4 fixed at `fixed`.
// T is t / e of E plus its singleton columns: the rows hold for x2 + x3 = 0 and the optimum
// is 0, whatever the fixed value is.
model_t fixed_column_model(double t, double e, double c, double fixed, double b)
{
  return numeric::make_model({{-inf, inf, 0, 0.},
                              {0., 1., 1, 0.},
                              {-1., 1., 1, -1.},
                              {-1., 1., 1, -1.},
                              {fixed, fixed, 0, 0.}},
                             {{t * b, t * b, {{0, t}, {1, t}, {2, c}, {3, c}, {4, t}}},
                              {e * b, e * b, {{0, e}, {1, e}, {4, e}}}});
}

// The exact side of the kept row of fixed_column_model, in rationals: the side of T less the
// right-hand side of E without its fixed term, times t / e, less the fixed term of T.
rational_t exact_kept_side(double t, double e, double fixed, double b)
{
  rational_t rhs = rational_t::of(e * b) - rational_t::of(e) * rational_t::of(fixed);
  return rational_t::of(t * b) - rhs * rational_t::of(t) / rational_t::of(e) -
         rational_t::of(t) * rational_t::of(fixed);
}

// What one double for a side can hold of it while the fixed term of T is an entry of the row:
// the side after the exact shift, rounded once, and then less the fixed term, rounded once.
double two_step_side(double t, double e, double fixed, double b)
{
  rational_t rhs    = rational_t::of(e * b) - rational_t::of(e) * rational_t::of(fixed);
  double after_step = (rational_t::of(t * b) - rhs * rational_t::of(t) / rational_t::of(e)).value();
  return (rational_t::of(after_step) - rational_t::of(t) * rational_t::of(fixed)).value();
}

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
  int64_t uniform(int64_t lo, int64_t hi)
  {
    return lo + (int64_t)(next() % (uint64_t)(hi - lo + 1));
  }
};

void report(const std::string& what) { test::fail(__FILE__, __LINE__, what); }

}  // namespace

// The default options: 2 x0 + 2 x1 + 0.999 x2 + 0.999 x3 + 2 x4 = 4e7 next to
// 3 x0 + 3 x1 + 3 x4 = 6e7 with x4 fixed at 0.1 (and four neighbours: other sides, the ratio
// 14 : 41, the coefficients 1023 / 512). x0 = b - 0.1 with the others at 0 meets both rows.
GPRS_TEST(numeric_B13_fixed_column_default_decimal)
{
  struct form_t {
    double t, e, c, fixed, b;
  };
  const form_t forms[] = {{2., 3., 0.999, 0.1, 20000000.},
                          {2., 3., 0.999, 0.1, 30000000.},
                          {2., 3., 1023. / 512, 0.3, 25000000.},
                          {14., 41., 0.999, 0.3, 2000000.},
                          {3., 7., 0.999, 0.7, 10000000.}};
  for (const form_t& f : forms) {
    GPRS_REQUIRE(exact_kept_side(f.t, f.e, f.fixed, f.b).is_zero());
    numeric::judged_t j =
      numeric::judge(fixed_column_model(f.t, f.e, f.c, f.fixed, f.b), options_t());
    numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
    numeric::expect_feasible(j, GPRS_NUMERIC_AT);
    numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
    numeric::expect_points(j, GPRS_NUMERIC_AT);
  }
}

// The side of the kept row, to the last bit, under the parallel rows alone: 0 where the fixed
// term of the target is a double (2 * 0.1), and the rounding of that term alone where it is
// none (14 * 0.3: what the row holds while the term is one of its entries). One double for
// the right-hand side left -1.9868215128671096e-09 on the first.
GPRS_TEST(numeric_B13_fixed_column_kept_side)
{
  result_t r  = presolve(fixed_column_model(2., 3., 0.999, 0.1, 20000000.), only_parallel_rows());
  kept_t kept = kept_row(r, 0);
  GPRS_REQUIRE(kept.present && r.postsolve.row_additions.size() == 1);
  GPRS_CHECK_EQ(kept.entries, 2);
  GPRS_CHECK_EQ(kept.lower, 0.);
  GPRS_CHECK_EQ(kept.upper, 0.);
  GPRS_CHECK_EQ(two_step_side(2., 3., 0.1, 20000000.), 0.);

  struct form_t {
    double t, e, fixed, b;
  };
  const form_t forms[] = {{14., 41., 0.3, 2000000.},
                          {3., 7., 0.7, 10000000.},
                          {2., 3., 0.1, 32512616.},
                          {5., 11., 1. / 3, 7088892.},
                          {28., 82., 2.5, 1000001.}};
  for (const form_t& f : forms) {
    r    = presolve(fixed_column_model(f.t, f.e, 0.999, f.fixed, f.b), only_parallel_rows());
    kept = kept_row(r, 0);
    GPRS_REQUIRE(kept.present && r.postsolve.row_additions.size() == 1);
    double want = two_step_side(f.t, f.e, f.fixed, f.b);
    GPRS_CHECK_EQ(kept.lower, want);
    GPRS_CHECK_EQ(kept.upper, want);
    // Below the rounding of the fixed term of the target, 2^-53 of t * fixed.
    GPRS_CHECK(std::fabs(kept.lower) <= 0x1p-53 * f.t * f.fixed);
  }
}

// Today's position on the same models: the rounded factor times the right-hand side as one
// double. "infeasible" at the default options on the second form, and right on the first one,
// where its rounding and that of the right-hand side offset each other in the scaled row.
GPRS_TEST(numeric_B13_fixed_column_with_the_rounded_factor)
{
  result_t r =
    presolve(fixed_column_model(2., 3., 0.999, 0.1, 30000000.), with_the_factor(options_t()));
  GPRS_CHECK(r.status == status_t::infeasible);
  r = presolve(fixed_column_model(2., 3., 0.999, 0.1, 20000000.), with_the_factor(options_t()));
  GPRS_CHECK(r.status == status_t::reduced_to_empty);
  // The side that it leaves under the parallel rows alone.
  for (double b : {20000000., 30000000.}) {
    r = presolve(fixed_column_model(2., 3., 0.999, 0.1, b), with_the_factor(only_parallel_rows()));
    kept_t kept = kept_row(r, 0);
    GPRS_REQUIRE(kept.present);
    GPRS_CHECK(kept.lower == kept.upper && kept.lower != 0. && std::fabs(kept.lower) < 1e-8);
  }
}

// Random pairs against rationals: an equation e (x0 + x1) + a x4 = side with x4 fixed at a
// value that is no integer, and a target t (x0 + x1) + x2 with the sides of the multiple plus
// an offset; the target holds no fixed column, so its kept side is one number, the side less
// (side of E - a * fixed) * t / e. The engine's side is within half a step of its own last
// place and 2^-103 of the shift of it.
GPRS_TEST(numeric_B13_fixed_column_random_pairs_against_rationals)
{
  rng_t rng{20261129};
  const double fixed_values[] = {0.1, 0.3, 0.7, 2.5, 1. / 3, 0.001, 123.456, 100000.1};
  const double offsets[]      = {0., 0., 1., -1., 0.5, 7.};
  int32_t made = 0, nearest = 0, one_double = 0;
  for (int32_t k = 0; k < 3000; ++k) {
    double e = (double)rng.uniform(2, 5000000), t = (double)rng.uniform(1, (int64_t)e);
    double b      = (double)rng.uniform(1, (int64_t)(99000000. / e));
    double fixed  = fixed_values[rng.uniform(0, 7)];
    double a      = (double)rng.uniform(1, 7);
    double offset = offsets[rng.uniform(0, 5)];
    double side   = t * b + offset;
    model_t m     = numeric::make_model(
      {{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., 1., 1, 0.}, {fixed, fixed, 0, 0.}},
      {{side, side, {{0, t}, {1, t}, {2, 1.}}}, {e * b, e * b, {{0, e}, {1, e}, {3, a}}}});
    result_t r = presolve(m, only_parallel_rows());
    if (r.postsolve.row_additions.size() != 1 || !kept_row(r, 0).present) { continue; }
    ++made;
    double kept      = kept_row(r, 0).lower;
    rational_t rhs   = rational_t::of(e * b) - rational_t::of(a) * rational_t::of(fixed);
    rational_t shift = rhs * rational_t::of(t) / rational_t::of(e);
    rational_t want  = rational_t::of(side) - shift;
    nearest += kept == want.value();
    rational_t off = (rational_t::of(kept) - want).abs();
    double step    = std::nextafter(std::fabs(kept), inf) - std::fabs(kept);
    rational_t bound =
      rational_t::of(step) / rational_t(2) + shift.abs() * rational_t::of(0x1p-103);
    if (!(off <= bound)) {
      report("the kept side " + std::to_string(kept) + " is off the exact one by " + off.text());
    }
    // The side with the right-hand side as one double, the exact shift of it rounded once.
    double rounded = (rational_t::of(e * b) - rational_t::of(a) * rational_t::of(fixed)).value();
    one_double +=
      (rational_t::of(side) - rational_t::of(rounded) * rational_t::of(t) / rational_t::of(e))
        .value() == want.value();
  }
  GPRS_CHECK(made > 2500);
  // Measured: all 3,000 kept sides of this stream are the nearest double of the exact one;
  // one double for the right-hand side gives it on 586.
  GPRS_CHECK(1000 * nearest >= 995 * made);
  GPRS_CHECK(3 * one_double < made);
}

// An equation that a merge has written, with a fixed term in it (campaign of the review,
// gprs_fuzz --free-singletons, profile parallel_equations, seed 8101200036792, at the default
// options; here without its empty row and its offset).
// R1: 15 x0 + 9 x1 - 2.999 x4 - 2.999 x5 >= -75497472, R2: -15 x0 - 9 x1 = 75497472 and
// R3: -10 x0 - 6 x1 - 1.999 x2 + 1.999 x3 = 50331648, with x0 free, integers x1 in [0, 2],
// x2 in [-1, 2], x3 in [-2, 2], x4 in [-1, 1] and x5 in [-2, 0] with the cost 1.
// Dual fixing fixes x4 and x5 at -1 and -2; R1 then holds the term 8.997 and is merged with
// R2 into the equation 15 x0 + 9 x1 + 8.997 = -75497463.003, a side that no double holds: it
// is stored 6.1e-9 off. The subtraction of that equation from R3 reads the right-hand side
// less the fixed term as one double, which is -75497472 again, and R3 is left with
// -1.999 x2 + 1.999 x3 = 0. As a pair that right-hand side keeps the 6.1e-9 of the write, R3
// keeps 2 / 3 of it, and row tightening reads that in the row scaled by 1000: "infeasible".
// So the pair is read only for an equation as the model gave it (row_version 0).
model_t merged_equation_with_a_fixed_term()
{
  return numeric::make_model(
    {{-inf, inf, 0, 0.},
     {0., 2., 1, 0.},
     {-1., 2., 1, 0.},
     {-2., 2., 1, 0.},
     {-1., 1., 1, 0.},
     {-2., 0., 1, 1.}},
    {{-75497472., inf, {{0, 15.}, {1, 9.}, {4, -2.999}, {5, -2.999}}},
     {75497472., 75497472., {{0, -15.}, {1, -9.}}},
     {50331648., 50331648., {{0, -10.}, {1, -6.}, {2, -1.999}, {3, 1.999}}}});
}

GPRS_TEST(numeric_B13_merged_equation_with_a_fixed_term)
{
  numeric::judged_t j = numeric::judge(merged_equation_with_a_fixed_term(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  // The subtraction is made, with the merged row as the equation.
  GPRS_REQUIRE(j.result.postsolve.row_additions.size() == 1);
  GPRS_CHECK_EQ(j.result.postsolve.row_additions[0].equation_row, 0);
  // Today's position on the model: "infeasible".
  result_t r = presolve(merged_equation_with_a_fixed_term(), with_the_factor(options_t()));
  GPRS_CHECK(r.status == status_t::infeasible);
}

// What stays: the fixed term of the target at its own size. T: 28 x0 + 28 x1 + 1.251 x2 +
// 1.251 x3 + 28 x4 = 4501700 and E: 82 x0 + 82 x1 + 82 x4 = 13183550 with x4 fixed at
// 1000000.1. The exact shift leaves T with the side 28 * 1000000.1 next to its entry 28 x4;
// that product is no double, the side is stored 1.4e-9 off it, and when the term leaves the row
// the side is that rounding where the row has 0. Row tightening scales the row by 1000:
// "infeasible" at the default options, in both positions and in the engine before the step.
// No shift of a subtraction can close it: the side has one double while the term is an entry.
// The repair design has it in milestone M4 (every rounded write of a side is booked for its
// row; class N3 of the step, here without a rebuild).
// Model file: tools/numeric/models/tests/N4_fixed_term_of_the_target.txt.
GPRS_PENDING_TEST(numeric_fixed_term_of_the_target_at_a_subtraction,
                  "M4",
                  "new: the fixed term of a target")
{
  model_t m = fixed_column_model(28., 82., 1.251, 1000000.1, 160775.);
  GPRS_REQUIRE(exact_kept_side(28., 82., 1000000.1, 160775.).is_zero());
  // The cause is the term of the target: the parallel rows alone leave its rounding.
  result_t alone = presolve(m, only_parallel_rows());
  kept_t kept    = kept_row(alone, 0);
  GPRS_REQUIRE(kept.present && alone.postsolve.row_additions.size() == 1);
  GPRS_REQUIRE(kept.lower == two_step_side(28., 82., 1000000.1, 160775.) && kept.lower != 0.);
  numeric::judged_t j = numeric::judge(m, options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A target side that is the rounded multiple. E: 3 x0 + 3 x1 = 30000002 and
// T: 2 x0 + 2 x1 + 0.999 x2 + 0.999 x3 = 20000001.333333332, the nearest double of 2 / 3 of
// 30000002 (what a modeller gets who scales a row in doubles), with x0 free, x1 binary and x2,
// x3 integer in [-1, 1]. In rationals the model has no point: T asks 0.999 (x2 + x3) =
// -1.24e-9. Within the tolerance it has one (x2 = x3 = 0, T off by 1.24e-9).
model_t rounded_target_side(double side_of_e)
{
  double side = (rational_t::of(side_of_e) * rational_t(2) / rational_t(3)).value();
  return numeric::make_model(
    {{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., 1., 1, -1.}, {-1., 1., 1, -1.}},
    {{side, side, {{0, 2.}, {1, 2.}, {2, 0.999}, {3, 0.999}}},
     {side_of_e, side_of_e, {{0, 3.}, {1, 3.}}}});
}

// The exact position keeps what the row has, to the last bit: the side of T less 2 / 3 of the
// side of E, which is the rounding of the side of T (-1.2417634328206379e-09 and
// +1.2417634328206379e-09), where the rounded factor adds its own (it leaves -1.3e-10 on the
// first model, by the sign of the two, and 2.35e-9 on the second).
GPRS_TEST(numeric_B13_rounded_target_side_keeps_its_own_rounding)
{
  for (double side_of_e : {30000002., 30000001.}) {
    model_t m   = rounded_target_side(side_of_e);
    double side = m.row_lower[0];
    result_t r  = presolve(m, only_parallel_rows());
    kept_t kept = kept_row(r, 0);
    rational_t off =
      rational_t::of(side) - rational_t::of(side_of_e) * rational_t(2) / rational_t(3);
    GPRS_REQUIRE(kept.present && r.postsolve.row_additions.size() == 1);
    GPRS_CHECK_EQ(kept.lower, off.value());
    GPRS_CHECK_EQ(kept.upper, off.value());
    GPRS_CHECK_EQ(std::fabs(kept.lower), 1.2417634328206379e-09);
    r    = presolve(m, with_the_factor(only_parallel_rows()));
    kept = kept_row(r, 0);
    GPRS_REQUIRE(kept.present);
    GPRS_CHECK_EQ(kept.lower, side_of_e == 30000002. ? -0x1.2142ap-33 : 0x1.43412bp-29);
  }
}

// At the default options the presolve reports "infeasible" for both models: row tightening
// scales the kept row by 1000 and rounds its side, 1.24e-6 in the scaled row, with 1e-6. The
// model holds within 1.24e-9, and "infeasible" means beyond the tolerance (rules.hpp (a)).
// With the rounded factor the first model passes (its two roundings offset) and the second
// does not: of 6,000 such models with sides of 3e6 to 1e8 the exact shift reports 2,180
// infeasible and the rounded factor 2,526 (results/numeric/m1c/review). The reader is the one
// of class B13, which the design has in milestone M4 (F11: row tightening reads what the row
// has left in its own units).
// Model file: tools/numeric/models/tests/N5_rounded_target_side.txt.
GPRS_PENDING_TEST(numeric_rounded_target_side_then_row_tightening,
                  "M4",
                  "new: a target side that is the rounded multiple")
{
  for (double side_of_e : {30000002., 30000001.}) {
    numeric::judged_t j = numeric::judge(rounded_target_side(side_of_e), options_t());
    numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
    GPRS_REQUIRE(j.relaxed.outcome == numeric::outcome_t::optimal);
    numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
    numeric::expect_points(j, GPRS_NUMERIC_AT);
  }
}

// Today's position on the two: right on the first, "infeasible" on the second.
GPRS_TEST(numeric_rounded_target_side_with_the_rounded_factor)
{
  result_t r = presolve(rounded_target_side(30000002.), with_the_factor(options_t()));
  GPRS_CHECK(r.status == status_t::reduced_to_empty);
  r = presolve(rounded_target_side(30000001.), with_the_factor(options_t()));
  GPRS_CHECK(r.status == status_t::infeasible);
}

// Class N3 of the step (a fixed term rounded into a large side, then a subtraction) at the
// default options: campaign of the review, gprs_fuzz --free-singletons, profile binary, seed
// 8101200088282 (variant 2). T: 1242300 x4 - 248460 x5 + 0.501 (x6 + x7 + x8) >= 17640660 is
// -24846 / 92353 of E: -4617650 x4 + 923530 x5 = -65570630 plus its singleton columns; the
// exact row is 0.501 (x6 + x7 + x8) >= 0. Dual fixing fixes x6 at 1 and a rebuild moves its
// term into the side of T while that side is 17640660: 17640659.499 is stored 5.4e-9 off. The
// exact shift then leaves 0.501 (x7 + x8) >= -0.5009999946 for -0.501, row tightening reads
// 501 (x7 + x8) >= -500.9999946 and rounds the side up to -500: x7 + x8 = -1 is cut, and the
// optimum 0 comes back for -3. The rounded factor adds its own rounding, which here has the
// other sign, and returns the optimum. One of 111 seeds of 3,000,000 that fail with the exact
// shift and not with the rounded factor (32 of them at the default options; the exact judge
// calls all 111 within the tolerance: the lost point lies on a side). Milestone M4.
// Model file: tools/numeric/models/tests/N3_default_seed_8101200088282.txt.
model_t fixed_term_then_subtraction_at_the_defaults()
{
  return numeric::make_model(
    {{0., 1., 1, 0.},
     {0., 1., 1, -3.},
     {-inf, 2., 0, 0.},
     {-1., 0., 1, 4.},
     {-inf, inf, 0, 0.},
     {-3., -1., 1, -3.},
     {0., 1., 1, 0.},
     {-2., 0., 1, 1.},
     {-1., 1., 1, 3.}},
    {{1., 1., {{0, 1.}, {3, 3.}}},
     {3., 6., {{0, -1.}, {1, 1.}, {2, 2.}, {3, -1.}}},
     {17640660., inf, {{4, 1242300.}, {5, -248460.}, {6, 0.501}, {7, 0.501}, {8, 0.501}}},
     {-65570630., -65570630., {{4, -4617650.}, {5, 923530.}}}});
}

GPRS_PENDING_TEST(numeric_fixed_term_in_a_side_then_subtraction_at_the_defaults,
                  "M4",
                  "new: a fixed term in a large side")
{
  numeric::judged_t j = numeric::judge(fixed_term_then_subtraction_at_the_defaults(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
}

// Today's position on the same model: the optimum, within the 1e-9 of the judge.
GPRS_TEST(numeric_fixed_term_at_the_defaults_is_offset_by_the_rounded_factor)
{
  numeric::judged_t j =
    numeric::judge(fixed_term_then_subtraction_at_the_defaults(), with_the_factor(options_t()));
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// Coefficients of 2^998 and of 2^-1010: the exact shift reads its three numbers as mantissas
// and exponents, so that the product of the right-hand side and the coefficient of the target
// neither overflows (9.9e7 * 2^998 is above the largest double) nor loses its error to a
// subnormal (a right-hand side of 2^-40 times a coefficient of 2^-1010). T: n (x0 + x1) + x2 =
// side and E: d (x0 + x1) = rhs under the parallel rows alone: the kept side is the exact one
// rounded once, 0 on the first pair. No other test of the step has such coefficients: an
// engine that multiplies the numbers as they are (wrong engine ss_no_split) passed them all.
GPRS_TEST(numeric_B13_edge_huge_and_tiny_coefficients)
{
  struct pair_t {
    double numerator, denominator, rhs, side;
  };
  const pair_t pairs[] = {{0x1p+998, 0x1.8p+998, 99000000., 66000000.},
                          {0x1.0000000cp-1010, 0x1.8p-1010, 0x1.8000003p-40, 0x1.0000002p-40}};
  for (const pair_t& p : pairs) {
    model_t m =
      numeric::make_model({{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., 1., 1, 0.}},
                          {{p.side, p.side, {{0, p.numerator}, {1, p.numerator}, {2, 1.}}},
                           {p.rhs, p.rhs, {{0, p.denominator}, {1, p.denominator}}}});
    result_t r  = presolve(m, only_parallel_rows());
    kept_t kept = kept_row(r, 0);
    GPRS_REQUIRE(kept.present && r.postsolve.row_additions.size() == 1);
    rational_t exact = rational_t::of(p.side) - rational_t::of(p.rhs) *
                                                  rational_t::of(p.numerator) /
                                                  rational_t::of(p.denominator);
    GPRS_CHECK_EQ(kept.lower, exact.value());
    GPRS_CHECK_EQ(kept.upper, exact.value());
  }
  rational_t first =
    rational_t::of(66000000.) - rational_t::of(99000000.) * rational_t(2) / rational_t(3);
  GPRS_CHECK(first.is_zero());
}
