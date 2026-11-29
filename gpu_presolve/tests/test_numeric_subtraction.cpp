/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Class B13 of the numerical defects, step M1c of the repair: the subtraction of an equation
// from a row whose core is a multiple of it (rules.hpp (e)) moved the sides of that row by the
// rounded factor times the right-hand side of the equation, and left the rounding of the
// factor times that side where the row has 0. options_t::subtraction_shift exact, the default,
// moves them by the right-hand side times the two coefficients, product first; factor is the
// engine before, which every group of tests here pins once, with the value that it gives.
// The models are those of tools/numeric/models/tests/B13_*.txt, which the catalogue run of the
// judge covers (tools/numeric/catalogue.py); the expected values are those of the triage of
// campaign seed 7100182910335 and of its independent check (numeric_defects/models/m2c2),
// computed again here in rationals.
// What a test asks is the side of the kept row, to the last bit, and not the verdict of the
// oracle: with the row factors 3 and 7 the engine before left -4.0e-15, which the oracle
// passes.

#include "harness.hpp"
#include "oracle.hpp"
#include "test_numeric_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace gprs;
using numeric::rational_t;

namespace {

// The row of the reduced model that comes from row `origin` of the model.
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

// side - rhs * numerator / denominator as the nearest double, in rationals: the exact side of
// a target, rounded once.
rational_t exact_side(double side, double rhs, double numerator, double denominator)
{
  return rational_t::of(side) -
         rational_t::of(rhs) * rational_t::of(numerator) / rational_t::of(denominator);
}

// The side that the engine before the option leaves: side - fl(numerator / denominator) * rhs,
// the product with its error and the difference rounded (state_t::shift_row_sides(row, a, b)).
double factor_side(double side, double rhs, double numerator, double denominator)
{
  dd_t product;
  product.hi = two_prod(numerator / denominator, rhs, product.lo);
  return dd_residual(side, product);
}

// min_3col: r0 = s0 * (-3 x0 + 2 x1 - 3 x2 = -24), with `offset` added to its sides, and
// r1 = s1 * (3 x0 - 2 x1 = 24); x0 free, x1 integer in [0, 2], x2 integer in [-1, 0]. The only
// points have x2 = 0, and the optimum is 0. place[k] is the column of x_k and `swap` puts r1
// first: 12 orders.
model_t min_3col(double s0,
                 double s1,
                 std::array<int32_t, 3> place = {0, 1, 2},
                 bool swap                    = false,
                 double offset                = 0.)
{
  std::vector<numeric::col_text_t> cols(3);
  cols[place[0]] = {-inf, inf, 0, 0.};
  cols[place[1]] = {0., 2., 1, 0.};
  cols[place[2]] = {-1., 0., 1, 0.};
  auto row       = [&](double lower, double upper, std::vector<numeric::entry_text_t> entries) {
    for (numeric::entry_text_t& entry : entries) {
      entry.col = place[entry.col];
    }
    std::sort(
      entries.begin(),
      entries.end(),
      [](const numeric::entry_text_t& a, const numeric::entry_text_t& b) { return a.col < b.col; });
    return numeric::row_text_t{lower, upper, entries};
  };
  numeric::row_text_t r0 =
    row(-24. * s0 + offset, -24. * s0 + offset, {{0, -3. * s0}, {1, 2. * s0}, {2, -3. * s0}});
  numeric::row_text_t r1 = row(24. * s1, 24. * s1, {{0, 3. * s1}, {1, -2. * s1}});
  return swap ? numeric::make_model(cols, {r1, r0}) : numeric::make_model(cols, {r0, r1});
}

const std::array<int32_t, 3> orders[] = {
  {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

// What the rounded factor leaves of the side of r0 with the row factors 524288 and 999999:
// -(fl(f) - f) * 23999976 with f = -524288 / 999999, which is -681819 / 2^49 (the triage,
// exact_trace.py), and with 3 and 7: -9 / 2^51.
constexpr double residue_of_the_seed = -0x1.4ceb6p-30;  // -1.2111538438830394e-09
constexpr double residue_of_3_and_7  = -0x1.2p-48;      // -3.9968028886505635e-15

// The settings in which nothing rounds the row that the subtraction leaves, so that it is
// returned as it is: the options of the campaign seed (variant 5 with the drawn value
// growth_ratio_continuous; gprs_numeric code parallel_scale 7100182910335 --singletons
// --switches --table 23), the row rules and row tightening off, the parallel rows alone, one
// round, and work budgets of 0 for the row rules, row tightening and bound propagation with
// every family on.
struct setting_t {
  const char* name;
  options_t options;
};

std::vector<setting_t> returning_settings()
{
  std::vector<setting_t> settings;
  options_t options;
  options.enabled[rule::row_rules]                   = false;
  options.enabled[rule::propagation]                 = false;
  options.enabled[rule::tightening]                  = false;
  options.enabled[rule::doubleton]                   = false;
  options.sub_enabled[sub_rule::zero_cost_singleton] = false;
  options.growth_ratio                               = growth_ratio_t::continuous_columns;
  settings.push_back({"the options of the seed", options});
  options                           = options_t();
  options.enabled[rule::row_rules]  = false;
  options.enabled[rule::tightening] = false;
  settings.push_back({"row rules and row tightening off", options});
  settings.push_back({"the parallel rows alone", only_parallel_rows()});
  options            = options_t();
  options.max_rounds = 1;
  settings.push_back({"one round", options});
  options = options_t();
  for (int32_t family : {rule::row_rules, rule::tightening, rule::propagation}) {
    options.budget[family] = budget_t{0., 0., 0};
  }
  settings.push_back({"budgets of 0", options});
  return settings;
}

void report(const std::string& what) { test::fail(__FILE__, __LINE__, what); }

// The default-option models of the independent check (v_default_*) and the two continuous
// ones of the triage (d_cont_*), as tools/numeric/models/tests/B13_*.txt holds them.
model_t default_min_decimal()
{
  return numeric::make_model(
    {{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., 1., 1, -1.}, {-1., 1., 1, -1.}},
    {{20000000., 20000000., {{0, 2.}, {1, 2.}, {2, 0.999}, {3, 0.999}}},
     {30000000., 30000000., {{0, 3.}, {1, 3.}}}});
}

model_t default_min_dyadic()
{
  return numeric::make_model(
    {{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., 1., 1, 0.}, {-1., 1., 1, 0.}},
    {{40000004., 40000004., {{0, 2.}, {1, 2.}, {2, 1023. / 512}, {3, 1023. / 512}}},
     {60000006., 60000006., {{0, 3.}, {1, 3.}}}});
}

model_t default_min_lost()
{
  return numeric::make_model(
    {{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., 1., 1, -1.}, {-1., 1., 1, -1.}},
    {{-inf, 28000000. + 1023. / 512, {{0, 14.}, {1, 14.}, {2, 1023. / 512}, {3, 1023. / 512}}},
     {82000000., 82000000., {{0, 41.}, {1, 41.}}}});
}

model_t default_obj_A2_13885()
{
  return numeric::make_model(
    {{-inf, -1219493., 0, 0.}, {3., 5., 1, 1.}, {-2., -1., 1, 2.}, {-2., 1., 1, 3.}},
    {{99999000., 99999000., {{0, -82.}, {1, 82.}}},
     {34145994., inf, {{0, -28.}, {1, 28.}, {2, 3.}, {3, 3.}}}});
}

model_t default_lost_optimum()
{
  return numeric::make_model(
    {{-inf, inf, 0, 0.},
     {1., 2., 1, -3.},
     {0., 2., 1, -1.},
     {0., 3., 1, -1.},
     {-1., 2., 1, 1.},
     {0., 2., 1, 1.}},
    {{-99999102., -99999102., {{0, 245.}, {1, 49.}}},
     {61223940., 61223940., {{0, -150.}, {1, -30.}, {4, -16.875}, {5, -13.125}}},
     {-inf, -0x1.200bbc36c0000p+26, {{0, 185.}, {1, 37.}, {2, 0x1.2928p+4}, {3, 0x1.2ae4p+5}}}});
}

model_t default_infeasible()
{
  return numeric::make_model(
    {{-inf, -6666667., 0, 0.},
     {-1., 0., 1, -2.},
     {0., 1., 1, -1.},
     {-1., 2., 1, 0.},
     {-3., 0., 1, -1.}},
    {{40000004., 40000004., {{0, -6.}, {1, 10.}, {2, 10.}, {3, 1023. / 512}, {4, 1023. / 512}}},
     {60000006., 60000006., {{0, -9.}, {1, 15.}, {2, 15.}}}});
}

model_t default_single_singleton()
{
  return numeric::make_model({{-inf, inf, 0, 0.}, {3., 5., 1, 0.}, {-5., 5., 1, 2.}},
                             {{99999000., 99999000., {{0, -82.}, {1, 82.}}},
                              {34145994., inf, {{0, -28.}, {1, 28.}, {2, 3.}}}});
}

// r0 = 100347 * (3 x0 - 2 x1) + x2 = 10034700, r1 = 200684 * (3 x0 - 2 x1 = 100), x0 free,
// x1 integer in [1, 4], x2 continuous with the given bounds and cost.
model_t continuous_singleton(double lower, double upper, double cost)
{
  return numeric::make_model({{-inf, inf, 0, 0.}, {1., 4., 1, 0.}, {lower, upper, 0, cost}},
                             {{10034700., 10034700., {{0, 301041.}, {1, -200694.}, {2, 1.}}},
                              {20068400., 20068400., {{0, 602052.}, {1, -401368.}}}});
}

// T: numerator * (x0 + x1) + x2 in [lower, upper] and E: denominator * (x0 + x1) = rhs, with
// x0 free, x1 integer in [0, 1] and x2 integer in [-1, 1]: the parallel rows alone subtract E
// and leave x2 in [lower, upper] - rhs * numerator / denominator.
model_t pair_model(double numerator, double denominator, double rhs, double lower, double upper)
{
  return numeric::make_model({{-inf, inf, 0, 0.}, {0., 1., 1, 0.}, {-1., 1., 1, 0.}},
                             {{lower, upper, {{0, numerator}, {1, numerator}, {2, 1.}}},
                              {rhs, rhs, {{0, denominator}, {1, denominator}}}});
}

// The pair under the parallel rows alone, in the position `shift`; false when the
// subtraction was not made.
bool subtract_pair(const model_t& m, subtraction_shift_t shift, result_t& result)
{
  options_t options         = only_parallel_rows();
  options.subtraction_shift = shift;
  result                    = presolve(m, options);
  return result.postsolve.row_additions.size() == 1 && kept_row(result, 0).present;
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
  // Uniform in [lo, hi].
  int64_t uniform(int64_t lo, int64_t hi)
  {
    return lo + (int64_t)(next() % (uint64_t)(hi - lo + 1));
  }
};

}  // namespace

// The side of the kept row, to the last bit: the parallel rows alone on min_3col return the row
// -3 s0 x2 = side, whose exact side is 0. With the row factors 524288 and 999999 the engine
// before left -1.21e-9, beyond the 1e-9 of the campaign's oracle; with 3 and 7 it left
// -4.0e-15, which the oracle passes and which is as wrong. The counters name the subtraction.
GPRS_TEST(numeric_B13_min_3col_kept_side_is_zero)
{
  for (bool small : {false, true}) {
    double s0 = small ? 3. : 524288., s1 = small ? 7. : 999999.;
    result_t r  = presolve(min_3col(s0, s1), only_parallel_rows());
    kept_t kept = kept_row(r, 0);
    GPRS_REQUIRE(kept.present && r.postsolve.row_additions.size() == 1);
    GPRS_CHECK_EQ(kept.entries, 1);
    GPRS_CHECK_EQ(kept.lower, 0.);
    GPRS_CHECK_EQ(kept.upper, 0.);
    GPRS_CHECK(!std::signbit(kept.lower) && !std::signbit(kept.upper));
    GPRS_CHECK_EQ(r.subtractions.shifted, 1);
    GPRS_CHECK_EQ(r.subtractions.differ, 1);
    GPRS_CHECK_EQ(r.subtractions.differ_at_zero, 1);
    GPRS_CHECK_EQ(r.subtractions.max_difference,
                  small ? -residue_of_3_and_7 : -residue_of_the_seed);
    // The exact side in rationals: the side of r0 less the right-hand side of r1 times the
    // ratio of the two coefficients of x0.
    GPRS_CHECK(exact_side(-24. * s0, 24. * s1, -3. * s0, 3. * s1).is_zero());
  }
}

// Today's position: the same two models keep the rounding of the factor times the right-hand
// side as their side, to the last bit of the triage's value.
GPRS_TEST(numeric_B13_min_3col_keeps_the_residue_with_the_rounded_factor)
{
  for (bool small : {false, true}) {
    double s0 = small ? 3. : 524288., s1 = small ? 7. : 999999.;
    result_t r  = presolve(min_3col(s0, s1), with_the_factor(only_parallel_rows()));
    kept_t kept = kept_row(r, 0);
    GPRS_REQUIRE(kept.present && r.postsolve.row_additions.size() == 1);
    double residue = small ? residue_of_3_and_7 : residue_of_the_seed;
    GPRS_CHECK_EQ(kept.lower, residue);
    GPRS_CHECK_EQ(kept.upper, residue);
    GPRS_CHECK_EQ(kept.lower, factor_side(-24. * s0, 24. * s1, -3. * s0, 3. * s1));
    GPRS_CHECK_EQ(r.subtractions.shifted, 1);
    GPRS_CHECK_EQ(r.subtractions.differ, 0);
    GPRS_CHECK_EQ(r.subtractions.max_difference, 0.);
  }
  GPRS_CHECK_EQ(residue_of_the_seed, -1.2111538438830394e-09);
  GPRS_CHECK_EQ(residue_of_3_and_7, -3.9968028886505635e-15);
}

// min_3col in the five settings that return the row, in all 12 row and column orders: the row
// that is kept of r0 has the side 0, the reduced model has the optimum 0 and no point is off.
// With the row factors 3 and 7 as well.
GPRS_TEST(numeric_B13_min_3col_in_the_settings_that_return_the_row)
{
  for (bool small : {false, true}) {
    double s0 = small ? 3. : 524288., s1 = small ? 7. : 999999.;
    for (const setting_t& setting : returning_settings()) {
      for (const std::array<int32_t, 3>& order : orders) {
        for (bool swap : {false, true}) {
          model_t m           = min_3col(s0, s1, order, swap);
          numeric::judged_t j = numeric::judge(m, setting.options);
          numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
          numeric::expect_feasible(j, GPRS_NUMERIC_AT);
          numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
          numeric::expect_points(j, GPRS_NUMERIC_AT);
          kept_t kept = kept_row(j.result, swap ? 1 : 0);
          if (j.result.postsolve.row_additions.size() != 1 ||
              (kept.present && (kept.lower != 0. || kept.upper != 0.))) {
            report(std::string(setting.name) + ": the row that is kept of r0 has the sides " +
                   std::to_string(kept.lower) + ", " + std::to_string(kept.upper));
          }
        }
      }
    }
  }
}

// Today's position in the same settings and orders: the row is returned with the residue, and
// with the row factors 524288 and 999999 the reduced model is infeasible in exact terms.
GPRS_TEST(numeric_B13_min_3col_is_infeasible_with_the_rounded_factor)
{
  int32_t rows = 0;
  for (const setting_t& setting : returning_settings()) {
    for (const std::array<int32_t, 3>& order : orders) {
      for (bool swap : {false, true}) {
        model_t m           = min_3col(524288., 999999., order, swap);
        numeric::judged_t j = numeric::judge(m, with_the_factor(setting.options));
        numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
        GPRS_CHECK(j.carries && j.reduced.outcome == numeric::outcome_t::infeasible);
        kept_t kept = kept_row(j.result, swap ? 1 : 0);
        GPRS_CHECK(kept.present && kept.lower == residue_of_the_seed &&
                   kept.upper == residue_of_the_seed);
        rows += kept.present;
      }
    }
  }
  GPRS_CHECK_EQ(rows, 60);
}

// At the default options min_3col is right in both positions: row tightening scales the row
// by 1 / 1572864 and rounds the side to 0. It is the reason why no campaign saw the residue
// at the defaults before the models below.
GPRS_TEST(numeric_B13_min_3col_at_the_defaults_in_both_positions)
{
  for (subtraction_shift_t shift : {subtraction_shift_t::exact, subtraction_shift_t::factor}) {
    options_t options;
    options.subtraction_shift = shift;
    numeric::judged_t j       = numeric::judge(min_3col(524288., 999999.), options);
    numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
    numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
    numeric::expect_points(j, GPRS_NUMERIC_AT);
    GPRS_CHECK(j.result.status == status_t::reduced_to_empty);
  }
}

// The campaign seed: profile parallel_scale, seed 7100182910335, --singletons --switches
// (variant 5: the row rules, bound propagation, row tightening and the doubleton equations
// off; drawn: growth_ratio_continuous), as gprs_numeric code writes it. The parallel rows
// subtract row 6 (factor 999999) from row 0 (factor 524288) and from row 1: the two kept rows
// have the side 0, and the oracle of the campaign passes.
oracle::case_t seed_7100182910335()
{
  model_t base;
  base.nrows            = 7;
  base.ncols            = 9;
  base.row_start        = {0, 4, 8, 12, 15, 18, 21, 24};
  base.col_index        = {0, 2, 4, 6, 0, 2, 4, 7, 0, 2, 4, 8, 0, 2, 4, 1, 3, 5, 0, 2, 4, 0, 2, 4};
  base.value            = {-3., 3.,  2.,  -3., 3.,  -3., -2., 1.,  -3., 3., 2.,  1.,
                           3.,  -3., -2., 2.,  -3., 1.,  3.,  -3., -2., 3., -3., -2.};
  base.row_lower        = {12., -12., 12., -12., -12., -12., -12.};
  base.row_upper        = {12., -12., 12., -12., inf, inf, -12.};
  base.col_lower        = {-1., 0., 12., -1e+22, -0.5, 0., -1., -2., 0.};
  base.col_upper        = {inf, 2., 12., 5., 2., 1., 0., 0., 2.};
  base.cost             = {0., -3., 2., 1., 3., 1., 0., 0., 3.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  base.col_type[0]      = 0;
  base.objective_offset = 0.;
  return oracle::make_case(
    base, {524288., 1., 1., 1000., 1., 1., 999999.}, {1., 1., 1., 1., 1., 1., 1., 1., 1.});
}

options_t options_of_the_seed() { return returning_settings()[0].options; }

GPRS_TEST(numeric_B13_seed_7100182910335_seed)
{
  oracle::case_t c          = seed_7100182910335();
  options_t options         = options_of_the_seed();
  result_t result           = presolve(c.model, options);
  oracle::verdict_t verdict = oracle::check_result(c, options, result);
  if (!verdict.ok) { report(verdict.message); }
  for (int32_t row : {0, 1}) {
    kept_t kept = kept_row(result, row);
    GPRS_REQUIRE(kept.present);
    GPRS_CHECK_EQ(kept.lower, 0.);
    GPRS_CHECK_EQ(kept.upper, 0.);
  }
  GPRS_CHECK_EQ(result.postsolve.row_additions.size(), 3u);
  GPRS_CHECK_EQ(result.subtractions.differ, 2);
  GPRS_CHECK_EQ(result.subtractions.differ_at_zero, 2);
  GPRS_CHECK_EQ(result.subtractions.max_difference, -residue_of_the_seed);
}

// Today's position on the seed: the sides -1.2111538438830394e-09 and 2.3100926282559192e-15
// of the triage, and the failure of the campaign.
GPRS_TEST(numeric_B13_seed_7100182910335_fails_with_the_rounded_factor)
{
  oracle::case_t c          = seed_7100182910335();
  options_t options         = with_the_factor(options_of_the_seed());
  result_t result           = presolve(c.model, options);
  oracle::verdict_t verdict = oracle::check_result(c, options, result);
  GPRS_CHECK(!verdict.ok &&
             verdict.message == "the reduced model is infeasible, the base model is optimal");
  kept_t r0 = kept_row(result, 0), r1 = kept_row(result, 1);
  GPRS_REQUIRE(r0.present && r1.present);
  GPRS_CHECK_EQ(r0.lower, residue_of_the_seed);
  GPRS_CHECK_EQ(r0.upper, residue_of_the_seed);
  GPRS_CHECK_EQ(r1.lower, 0x1.4ceb6p-49);
  GPRS_CHECK_EQ(r1.upper, 0x1.4ceb6p-49);
  GPRS_CHECK_EQ(0x1.4ceb6p-49, 2.3100926282559192e-15);
  GPRS_CHECK_EQ(result.subtractions.differ, 0);
}

// A target whose side is one off the consistent value: the kept side is the exact difference,
// 1, and not 0 (a repair that set a small side to 0 would pass the tests above and hide a
// side that the model has), and not 1 less the residue. As an equation, and as the
// inequality of tools/numeric/models/tests/B13_min_3col_side_one_off.txt, one below.
GPRS_TEST(numeric_B13_side_one_off_is_the_exact_difference)
{
  result_t r  = presolve(min_3col(524288., 999999., {0, 1, 2}, false, 1.), only_parallel_rows());
  kept_t kept = kept_row(r, 0);
  GPRS_REQUIRE(kept.present && r.postsolve.row_additions.size() == 1);
  GPRS_CHECK_EQ(kept.lower, 1.);
  GPRS_CHECK_EQ(kept.upper, 1.);
  GPRS_CHECK_EQ(r.subtractions.differ, 1);
  GPRS_CHECK_EQ(r.subtractions.differ_at_zero, 0);

  model_t below      = min_3col(524288., 999999.);
  below.row_lower[0] = -12582913.;
  below.row_upper[0] = inf;
  for (const options_t& options : {only_parallel_rows(), options_t()}) {
    numeric::judged_t j = numeric::judge(below, options);
    numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
    numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
    numeric::expect_points(j, GPRS_NUMERIC_AT);
    kept = kept_row(j.result, 0);
    if (!options.enabled[rule::row_rules]) {
      GPRS_REQUIRE(kept.present);
      GPRS_CHECK_EQ(kept.lower, -1.);
      GPRS_CHECK_EQ(kept.upper, inf);
    }
  }
}

// Today's position on the same target: 1 plus the residue of the seed, rounded, which is
// 0.99999999878884616.
GPRS_TEST(numeric_B13_side_one_off_with_the_rounded_factor)
{
  result_t r  = presolve(min_3col(524288., 999999., {0, 1, 2}, false, 1.),
                        with_the_factor(only_parallel_rows()));
  kept_t kept = kept_row(r, 0);
  GPRS_REQUIRE(kept.present);
  GPRS_CHECK_EQ(kept.lower, 1. + residue_of_the_seed);
  GPRS_CHECK_EQ(kept.upper, 1. + residue_of_the_seed);
  GPRS_CHECK_EQ(kept.lower, 0.99999999878884616);
  GPRS_CHECK_EQ(kept.lower,
                factor_side(-24. * 524288. + 1., 24. * 999999., -3. * 524288., 3. * 999999.));
}

// The default options. T: 2 x0 + 2 x1 + 0.999 x2 + 0.999 x3 = 2e7 and E: 3 x0 + 3 x1 = 3e7
// (and the same with 1023 / 512 and the sides 40000004, 60000006; and the attack model with
// five columns): x0 = 1e7 with the others at 0 meets both rows, and the optimum is 0.
GPRS_TEST(numeric_B13_default_min_decimal)
{
  numeric::judged_t j = numeric::judge(default_min_decimal(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

GPRS_TEST(numeric_B13_default_min_dyadic)
{
  numeric::judged_t j = numeric::judge(default_min_dyadic(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

GPRS_TEST(numeric_B13_default_infeasible)
{
  numeric::judged_t j = numeric::judge(default_infeasible(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// Today's position: the three models are reported infeasible at the default options. The
// subtraction leaves 2.2e-9 and 1.1e-9 for 0; row tightening scales the kept row by 512 and
// by 1000 and rounds its side with 1e-6 in the scaled row, up for the lower side and down for
// the upper one.
GPRS_TEST(numeric_B13_default_decimal_is_infeasible_with_the_rounded_factor)
{
  for (const model_t& m : {default_min_decimal(), default_min_dyadic(), default_infeasible()}) {
    result_t r = presolve(m, with_the_factor(options_t()));
    GPRS_CHECK(r.status == status_t::infeasible);
    // The cause is the side: the parallel rows alone leave the residue, and no side of the
    // model is beyond the tolerance.
    result_t alone = presolve(m, with_the_factor(only_parallel_rows()));
    kept_t kept    = kept_row(alone, 0);
    GPRS_REQUIRE(kept.present);
    GPRS_CHECK(kept.lower == kept.upper && kept.lower != 0. && std::fabs(kept.lower) < 1e-8);
    GPRS_CHECK_EQ(kept_row(presolve(m, only_parallel_rows()), 0).lower, 0.);
  }
}

// A lost optimum at the default options. T: 14 x0 + 14 x1 + (1023 / 512) (x2 + x3) <=
// 28000000 + 1023 / 512 and E: 41 x0 + 41 x1 = 82000000 with the cost -1 on x2 and x3: the
// exact row is x2 + x3 <= 1 and the optimum -1. And the attack model with three rows: -8.
GPRS_TEST(numeric_B13_default_min_lost)
{
  numeric::judged_t j = numeric::judge(default_min_lost(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

GPRS_TEST(numeric_B13_default_lost_optimum)
{
  numeric::judged_t j = numeric::judge(default_lost_optimum(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-8", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-8", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// Today's position: 0 for -1 and -7 for -8. The kept side is a rounding step below the side
// of the row, and row tightening rounds the scaled side down by a whole unit.
GPRS_TEST(numeric_B13_default_optimum_is_lost_with_the_rounded_factor)
{
  numeric::judged_t j = numeric::judge(default_min_lost(), with_the_factor(options_t()));
  GPRS_REQUIRE(j.carries && j.reduced.outcome == numeric::outcome_t::optimal);
  GPRS_CHECK(j.reduced.value == rational_t(0));
  j = numeric::judge(default_lost_optimum(), with_the_factor(options_t()));
  GPRS_REQUIRE(j.carries && j.reduced.outcome == numeric::outcome_t::optimal);
  GPRS_CHECK(j.reduced.value == rational_t(-7));
}

// All data integers, at the default options: E: -82 x0 + 82 x1 = 99999000 and
// T: -28 x0 + 28 x1 + 3 x2 + 3 x3 >= 34145994. The exact kept row is 3 x2 + 3 x3 >= -6 and the
// optimum -2, exactly: the singleton columns take the kept row as a pivot row in the round of
// the subtraction, before the row rules see it.
GPRS_TEST(numeric_B13_default_obj_A2_13885)
{
  numeric::judged_t j = numeric::judge(default_obj_A2_13885(), options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  GPRS_REQUIRE(j.carries && j.reduced.outcome == numeric::outcome_t::optimal);
  GPRS_CHECK(j.reduced.value == rational_t(-2));
  result_t alone = presolve(default_obj_A2_13885(), only_parallel_rows());
  GPRS_CHECK_EQ(kept_row(alone, 1).lower, -6.);
}

// Today's position: the optimum -2.0000000025724418, which the oracle of the campaign fails.
GPRS_TEST(numeric_B13_default_obj_A2_13885_with_the_rounded_factor)
{
  numeric::judged_t j = numeric::judge(default_obj_A2_13885(), with_the_factor(options_t()));
  GPRS_REQUIRE(j.carries && j.reduced.outcome == numeric::outcome_t::optimal);
  GPRS_CHECK_EQ(j.reduced.value.value(), -2.0000000025724418);
  result_t alone = presolve(default_obj_A2_13885(), with_the_factor(only_parallel_rows()));
  GPRS_CHECK_EQ(kept_row(alone, 1).lower, -6.0000000025724418);
}

// The neighbour with one integer singleton column is right in both positions: the row rules
// take the kept row as a singleton row and round its bound. Optimum -4.
GPRS_TEST(numeric_B13_default_single_singleton_passes_in_both_positions)
{
  for (subtraction_shift_t shift : {subtraction_shift_t::exact, subtraction_shift_t::factor}) {
    options_t options;
    options.subtraction_shift = shift;
    numeric::judged_t j       = numeric::judge(default_single_singleton(), options);
    numeric::expect_exact(j, numeric::outcome_t::optimal, "-4", GPRS_NUMERIC_AT);
    numeric::expect_reduced_optimum(j, "-4", GPRS_NUMERIC_AT);
    numeric::expect_points(j, GPRS_NUMERIC_AT);
  }
}

// A continuous singleton column with a cost, at the default options (outside the class of
// the campaign's oracle): x2 free with the cost 3, and x2 in [-5, 0] with the cost -3. The
// kept row is x2 = 0 and the optimum 0, exactly.
GPRS_TEST(numeric_B13_continuous_singleton_column)
{
  for (bool boxed : {false, true}) {
    model_t m = boxed ? continuous_singleton(-5., 0., -3.) : continuous_singleton(-inf, inf, 3.);
    numeric::judged_t j = numeric::judge(m, options_t());
    numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
    numeric::expect_points(j, GPRS_NUMERIC_AT);
    GPRS_REQUIRE(j.carries && j.reduced.outcome == numeric::outcome_t::optimal);
    GPRS_CHECK(j.reduced.value.is_zero());
    GPRS_CHECK(j.has_optimal_point && j.optimal_objective.is_zero());
  }
}

// Today's position: -3.3414604416748261e-09 and +3.3414604416748261e-09, three times the
// residue of the row.
GPRS_TEST(numeric_B13_continuous_singleton_column_with_the_rounded_factor)
{
  for (bool boxed : {false, true}) {
    model_t m = boxed ? continuous_singleton(-5., 0., -3.) : continuous_singleton(-inf, inf, 3.);
    numeric::judged_t j = numeric::judge(m, with_the_factor(options_t()));
    GPRS_REQUIRE(j.carries && j.reduced.outcome == numeric::outcome_t::optimal);
    GPRS_CHECK_EQ(j.reduced.value.value(),
                  boxed ? 3.3414604416748261e-09 : -3.3414604416748261e-09);
  }
}

// The edges of the arithmetic, on the pair T: n (x0 + x1) + x2 in [lower, upper],
// E: d (x0 + x1) = rhs under the parallel rows alone: the kept sides are those of T less
// rhs * n / d.

// A quotient that is no double: 2 / 3 of 30000001. The kept side is the nearest double of
// the exact one, 1 / 3 and 5 + 1 / 3, where the engine before is a few steps off.
GPRS_TEST(numeric_B13_edge_a_quotient_that_is_no_double)
{
  result_t r;
  GPRS_REQUIRE(subtract_pair(
    pair_model(2., 3., 30000001., 20000001., 20000006.), subtraction_shift_t::exact, r));
  kept_t kept = kept_row(r, 0);
  GPRS_CHECK_EQ(kept.lower, exact_side(20000001., 30000001., 2., 3.).value());
  GPRS_CHECK_EQ(kept.upper, exact_side(20000006., 30000001., 2., 3.).value());
  GPRS_CHECK_EQ(kept.lower, 1. / 3);
  GPRS_CHECK_EQ(kept.upper, 5. + 1. / 3);
  GPRS_REQUIRE(subtract_pair(
    pair_model(2., 3., 30000001., 20000001., 20000006.), subtraction_shift_t::factor, r));
  GPRS_CHECK(kept_row(r, 0).lower != 1. / 3);
}

// Sides of opposite sign, a shift of the other sign, one infinite side, and a target that is
// an equation: each finite side loses the same amount, an infinite one stays, the order of
// two sides stays and an equation stays one.
GPRS_TEST(numeric_B13_edge_signs_and_infinite_sides)
{
  struct pair_t {
    double numerator, denominator, rhs, lower, upper;
  };
  const pair_t pairs[] = {{2., 3., 30000001., -5., 7.},
                          {2., 3., -30000001., -5., 7.},
                          {-2., 3., 30000001., -20000006., -20000001.},
                          {2., -3., 30000001., -inf, 7.},
                          {2., 3., 30000001., -5., inf},
                          {14., 41., 82000001., 28000000., 28000000.},
                          {524288., 999999., 23999977., 12582912., 12582912.}};
  for (const pair_t& p : pairs) {
    result_t r;
    GPRS_REQUIRE(subtract_pair(pair_model(p.numerator, p.denominator, p.rhs, p.lower, p.upper),
                               subtraction_shift_t::exact,
                               r));
    kept_t kept = kept_row(r, 0);
    if (p.lower == -inf) {
      GPRS_CHECK_EQ(kept.lower, -inf);
    } else {
      GPRS_CHECK_EQ(kept.lower, exact_side(p.lower, p.rhs, p.numerator, p.denominator).value());
    }
    if (p.upper == inf) {
      GPRS_CHECK_EQ(kept.upper, inf);
    } else {
      GPRS_CHECK_EQ(kept.upper, exact_side(p.upper, p.rhs, p.numerator, p.denominator).value());
    }
    GPRS_CHECK(kept.lower <= kept.upper);
    GPRS_CHECK_EQ(kept.lower == kept.upper, p.lower == p.upper);
    GPRS_CHECK_EQ(r.subtractions.shifted, 1);
  }
}

// An equation whose side is 0: the subtraction is made and no side moves, in both positions.
GPRS_TEST(numeric_B13_edge_an_equation_with_the_side_zero)
{
  for (subtraction_shift_t shift : {subtraction_shift_t::exact, subtraction_shift_t::factor}) {
    result_t r;
    GPRS_REQUIRE(subtract_pair(pair_model(2., 3., 0., -1., 0.5), shift, r));
    kept_t kept = kept_row(r, 0);
    GPRS_CHECK_EQ(kept.lower, -1.);
    GPRS_CHECK_EQ(kept.upper, 0.5);
    GPRS_CHECK_EQ(r.subtractions.shifted, 0);
    GPRS_CHECK_EQ(r.subtractions.differ, 0);
  }
}

// A factor that is a power of two (1 / 2, 1 / 4, 1, -1 / 8): the two positions give the same
// reduced model, bit for bit, whatever the sides and the right-hand side are, and nothing is
// counted as different. So they do with the factor 3 / 4 on these right-hand sides; with a
// factor that is a double and no power of two it holds where the product is a double.
GPRS_TEST(numeric_B13_edge_a_factor_that_is_a_double)
{
  const double factors[][2] = {{1., 2.}, {3., 6.}, {5., 20.}, {3., 4.}, {7., 7.}, {-1., 8.}};
  const double sides[]      = {0., 1., -3., 0.1, 12345.678, 1e7 + 0.3, -99999999.5};
  const double rights[]     = {24., 0.1, 30000001., -7654321.123, 99999999.};
  for (const double* f : factors) {
    for (double side : sides) {
      for (double rhs : rights) {
        result_t exact, factor;
        model_t m = pair_model(f[0], f[1], rhs, side, side + 2.);
        GPRS_REQUIRE(subtract_pair(m, subtraction_shift_t::exact, exact));
        GPRS_REQUIRE(subtract_pair(m, subtraction_shift_t::factor, factor));
        GPRS_CHECK_EQ(exact.hash, factor.hash);
        GPRS_CHECK_EQ(kept_row(exact, 0).lower, kept_row(factor, 0).lower);
        GPRS_CHECK_EQ(kept_row(exact, 0).upper, kept_row(factor, 0).upper);
        GPRS_CHECK_EQ(exact.subtractions.differ, 0);
        GPRS_CHECK_EQ(kept_row(exact, 0).lower, exact_side(side, rhs, f[0], f[1]).value());
      }
    }
  }
}

// Sides and products that are subnormal. A quotient that is a double, here 2 * 2^-1070 from
// 2 / 3 of 3 * 2^-1070, is taken out exactly: the kept side is 0 where the side is that
// quotient. A quotient that is no double (2 / 3 of 2^-1040) leaves the side within half a step
// of its own last place and one step of the smallest double, 2^-1074, of the exact one. A
// product that the rounded factor reads as zero (1 / 3 of the smallest double) moves no
// side, in either position.
GPRS_TEST(numeric_B13_edge_subnormal_sides)
{
  const double tiny = 0x1p-1070;
  result_t r;
  GPRS_REQUIRE(subtract_pair(
    pair_model(2., 3., 3. * tiny, 2. * tiny, 2. * tiny), subtraction_shift_t::exact, r));
  GPRS_CHECK_EQ(kept_row(r, 0).lower, 0.);
  GPRS_CHECK_EQ(kept_row(r, 0).upper, 0.);
  GPRS_CHECK_EQ(r.subtractions.shifted, 1);

  const double small = 0x1p-1040;
  for (double side : {0., small, 1., -3. * small}) {
    GPRS_REQUIRE(
      subtract_pair(pair_model(2., 3., small, side, side), subtraction_shift_t::exact, r));
    double kept    = kept_row(r, 0).lower;
    rational_t off = rational_t::of(kept) - exact_side(side, small, 2., 3.);
    double step    = std::nextafter(std::fabs(kept), inf) - std::fabs(kept);
    GPRS_CHECK(off.abs() <= rational_t::of(step) / rational_t(2) + rational_t::of(0x1p-1074));
    GPRS_CHECK_EQ(kept, kept_row(r, 0).upper);
  }

  for (subtraction_shift_t shift : {subtraction_shift_t::exact, subtraction_shift_t::factor}) {
    GPRS_REQUIRE(subtract_pair(pair_model(1., 3., 0x1p-1074, 0.25, 0.25), shift, r));
    GPRS_CHECK_EQ(kept_row(r, 0).lower, 0.25);
    GPRS_CHECK_EQ(r.subtractions.shifted, 0);
  }
}

// A product beyond the size that a double holds the tolerance at is no step: the pair is left
// in both positions (the size test of the subtraction), so no quotient overflows.
GPRS_TEST(numeric_B13_edge_a_product_that_is_too_large)
{
  for (subtraction_shift_t shift : {subtraction_shift_t::exact, subtraction_shift_t::factor}) {
    for (double rhs : {1.5e8, 1e300, 0x1.fffffffffffffp+1023}) {
      result_t r;
      GPRS_CHECK(!subtract_pair(pair_model(2., 3., rhs, 1., 1.), shift, r));
      GPRS_CHECK_EQ(r.postsolve.row_additions.size(), 0u);
      GPRS_CHECK_EQ(r.subtractions.shifted, 0);
    }
  }
}

// Random pairs in rationals. Row factors up to 5e6 and sides up to 1e8, as the campaign draws
// them: where the row is the multiple of the equation, or that and a small offset, the
// quotient is an integer and the kept side is the offset, exactly. Where the right-hand side
// is one more, the quotient is no double: the kept side is then within half a step of its own
// last place and 2^-104 (1 + 2^-50) of the quotient of the exact side (the bound of
// exact_shift).
GPRS_TEST(numeric_B13_random_pairs_against_rationals)
{
  rng_t rng{20261129};
  const double offsets[] = {0., 0., 0., 1., -1., 7., 0.5, -0.125};
  int32_t made = 0, exact = 0, nearest = 0, today = 0;
  for (int32_t k = 0; k < 3000; ++k) {
    double e = (double)rng.uniform(1, 5000000), t = (double)rng.uniform(1, (int64_t)e);
    double a = (double)rng.uniform(1, 5) * (rng.uniform(0, 1) ? 1. : -1.);
    double b = (double)rng.uniform(1, (int64_t)(99999000. / (e * std::fabs(a)))) *
               (rng.uniform(0, 1) ? 1. : -1.);
    double offset = offsets[rng.uniform(0, 7)];
    bool multiple = rng.uniform(0, 2) != 0;
    double rhs    = e * a * b + (multiple ? 0. : 1.);
    double side   = t * a * b + offset;
    result_t r;
    if (!subtract_pair(pair_model(t * a, e * a, rhs, side, side), subtraction_shift_t::exact, r)) {
      continue;
    }
    ++made;
    double kept      = kept_row(r, 0).lower;
    rational_t want  = exact_side(side, rhs, t * a, e * a);
    rational_t shift = rational_t::of(rhs) * rational_t::of(t * a) / rational_t::of(e * a);
    if (multiple) {
      ++exact;
      if (kept != offset || !(want == rational_t::of(offset))) {
        report("a multiple: the kept side is " + std::to_string(kept) + " for " +
               std::to_string(offset));
      }
    } else {
      nearest += kept == want.value();
      rational_t off   = (rational_t::of(kept) - want).abs();
      double step      = std::nextafter(std::fabs(kept), inf) - std::fabs(kept);
      rational_t bound = rational_t::of(step) / rational_t(2) +
                         shift.abs() * rational_t::of(0x1p-104 * (1. + 0x1p-50));
      if (!(off <= bound)) {
        report("the kept side " + std::to_string(kept) + " is off the exact one by " + off.text());
      }
    }
    today += factor_side(side, rhs, t * a, e * a) == want.value();
  }
  GPRS_CHECK(made > 2500 && exact > 1500);
  // Measured: every kept side of this stream is the nearest double of the exact one; the
  // engine before has it on less than half of them.
  GPRS_CHECK_EQ(nearest, made - exact);
  GPRS_CHECK(2 * today < made);
}
