/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Tests of the numerical repair that are not one model in one option set: the two generated
// models of class C2 that the attack on the structure-check triage judged in rationals
// (numeric_defects/models/huge_knob), the undo of an integer forcing column at a residue side
// (D2), and the scan of offsets of the model S4 of the validity critique.
// The other models are in test_numeric_catalogue.cpp, test_numeric_critics.cpp and
// test_numeric_seeds.cpp, which tools/numeric/unit_tests.py writes.

#include "harness.hpp"
#include "oracle.hpp"
#include "test_numeric_support.hpp"

#include <string>
#include <vector>

using namespace gprs;
using oracle::case_t;
using oracle::verdict_t;

namespace {

// The options of gprs_fuzz for the two seeds (variant 8 with an odd digit before it).
options_t small_budgets()
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  return options;
}

// Seed 5300006477578 of the attack's run (profiles default and integer give this model;
// forcing columns forced on). x2, x3 and x4 are fixed at 2, -12 and 2e20 with the costs 1, 1
// and -2: the offset is -3 + 2 - 12 - 4e20 = -4e20 - 13.
case_t knob_model_1()
{
  model_t base;
  base.nrows            = 4;
  base.ncols            = 8;
  base.row_start        = {0, 3, 6, 9, 11};
  base.col_index        = {2, 3, 4, 0, 5, 7, 1, 2, 7, 2, 6};
  base.value            = {-1., 2., 3., -1., 1., -2., -3., -2., -2., -1., 3.};
  base.row_lower        = {-inf, -1., -4., -inf};
  base.row_upper        = {inf, inf, inf, inf};
  base.col_lower        = {0., 0., 2., -12., -inf, 0., -inf, -inf};
  base.col_upper        = {2., 1., 4., -11., 2e+20, 1., 2e+20, inf};
  base.cost             = {-1., -2., 1., 1., -2., 2., 2., 0.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -3.;
  return oracle::make_case(base, {1., 1., 1., 1.}, {1., 1., 1., 1., 1., 1., 1., 1.});
}

// Seed 5300002070458, profile huge_equations. x0 and x1 are fixed at 1 and -1e20 with the
// costs 0 and 2: the offset is -12 - 2e20.
case_t knob_model_2()
{
  model_t base;
  base.nrows            = 1;
  base.ncols            = 8;
  base.row_start        = {0, 6};
  base.col_index        = {0, 2, 3, 5, 6, 7};
  base.value            = {1., -1., -1., 3., -2., 2.};
  base.row_lower        = {2.};
  base.row_upper        = {2.};
  base.col_lower        = {1., -1e+20, 1., 9., -inf, -1e+20, 0., -3.};
  base.col_upper        = {1.5, 4e+19, 3., 12., 1e+20, 10000000000., 1., -2.};
  base.cost             = {0., 2., 0., 1., 2., -2., -2., -2.};
  base.col_type         = {1, 1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -12.;
  return oracle::make_case(base, {0.0625}, {1., 1., 1., 1., 1., 1., 1., 1.});
}

// The oracle passes the result with the pair and fails the one without the low part, with the
// message of the campaign.
void check_knob(const case_t& c, const options_t& options, double high, double low)
{
  result_t result = presolve(c.model, options);
  GPRS_REQUIRE(result.status == status_t::reduced);
  GPRS_CHECK_EQ(result.reduced.objective_offset, high);
  GPRS_CHECK_EQ(result.objective_offset_low, low);
  verdict_t verdict = oracle::check_result(c, options, result);
  if (!verdict.ok) { test::fail(__FILE__, __LINE__, verdict.message); }
  GPRS_CHECK(verdict.crushed_points > 0);
  options_t before  = options;
  before.offset_low = offset_low_t::dropped;
  result_t dropped  = presolve(c.model, before);
  GPRS_CHECK_EQ(dropped.hash, result.hash);
  GPRS_CHECK_EQ(dropped.objective_offset_low, 0.);
  verdict = oracle::check_result(c, before, dropped);
  GPRS_CHECK(!verdict.ok && verdict.message.rfind("feasible point", 0) == 0 &&
             verdict.message.find("its crushed point the higher") != std::string::npos);
}

// The model of campaign seed 2000296343710, shrunk (tests/test_e2e_check_forcing.cpp):
// 3 k - 3 a - z - 2 w <= -1 with binaries z and w, a + c in [0, 1], a + 3 b = -3; k is a free
// integer column without a cost, a forcing column. with_t adds a binary t that makes the
// equation two rows until t is fixed, so that the same happens at the default options.
model_t forcing_model(bool with_t)
{
  const double low = -inf, high = inf;
  std::vector<numeric::col_text_t> cols = {{low, high, 1, 0.},
                                           {0., 3., 1, 0.},
                                           {low, high, 1, 0.},
                                           {0., 1., 1, 0.},
                                           {0., 1., 1, 0.},
                                           {low, high, 1, 0.}};
  if (!with_t) {
    return numeric::make_model(cols,
                               {{0., 1., {{1, 1.}, {2, 1.}}},
                                {low, -1., {{0, 3.}, {1, -3.}, {3, -1.}, {4, -2.}}},
                                {-3., -3., {{1, 1.}, {5, 3.}}}});
  }
  cols.push_back({0., 1., 1, 1.});
  return numeric::make_model(cols,
                             {{0., 1., {{1, 1.}, {2, 1.}}},
                              {low, -1., {{0, 3.}, {1, -3.}, {3, -1.}, {4, -2.}, {6, -3.}}},
                              {-3., high, {{1, 1.}, {5, 3.}, {6, -1.}}},
                              {low, -3., {{1, 1.}, {5, 3.}}}});
}

// The point of the model that the stack gives for c = 1 and b = -1, the other columns of the
// reduced model at 0.
std::vector<double> forcing_point(const result_t& r)
{
  std::vector<double> reduced(r.reduced.ncols, 0.), x;
  for (int32_t k = 0; k < r.reduced.ncols; ++k) {
    if (r.postsolve.col_origin[k] == 2) { reduced[k] = 1.; }
    if (r.postsolve.col_origin[k] == 5) { reduced[k] = -1.; }
  }
  r.postsolve.postsolve(reduced, x);
  return x;
}

}  // namespace

// C2, the first generated model of numeric_defects/models/huge_knob: the offset -4e20 - 13 is
// the pair -4e20, -13 (by hand, above). Without the low part the point {0, 0, 2, -12, 2e20,
// 0, 2e20, 0} of the model has the objective -13 and its crushed point 0.
GPRS_TEST(numeric_C2_huge_knob_model_1)
{
  check_knob(knob_model_1(), small_budgets(), -4e20, -13.);
}

// C2, the second generated model: the offset -2e20 - 12 is the pair -2e20, -12. Without the
// low part the point {1, -1e20, 1, 9, 1e20, 5, 0, -2} has the objective -9 and its crushed
// point 3.
GPRS_TEST(numeric_C2_huge_knob_model_2)
{
  options_t options       = small_budgets();
  options.probing_balance = 2.;
  check_knob(knob_model_2(), options, -2e20, -12.);
}

// D2: at a residue side the undo of an integer forcing column stops one unit before the
// largest value that its row allows. The row is 3 k - 3 a - z - 2 w <= -1 with z = w = 1, that
// is k <= a + 2/3, and the largest integer k at a = 0 is 0 (by hand). Row tightening has
// divided the row by 3 next to the fixed terms and left the side -2^-54 where the row has 0:
// the undo reads the saved row as stored and gives -1. Feasible, with the same objective.
// With the singleton columns as the first phase (campaign seed 2000296343710) and at the
// default options. The repair that the design names (M6, the owner's decision): the saved
// row stores what its side is off by and the band of the undo includes it.
GPRS_PENDING_TEST(numeric_D2_forcing_undo_at_a_residue_side, "M6", "D2")
{
  for (bool with_t : {false, true}) {
    model_t m = forcing_model(with_t);
    options_t options;
    options.singleton_cols_early = !with_t;
    result_t r                   = presolve(m, options);
    GPRS_REQUIRE(r.status == status_t::reduced);
    std::vector<double> x = forcing_point(r);
    GPRS_REQUIRE(point_feasible(check_point(m, x), options.tol));
    // a = 0 and z = w = 1: the row leaves k every integer up to 0. The point is what the test
    // presupposes; the value of k is what it tests.
    GPRS_REQUIRE(x[1] == 0.);
    GPRS_REQUIRE(x[3] + x[4] == 2.);
    GPRS_CHECK_EQ(x[0], 0.);
  }
}

// Found by the attack on S0, a sibling of B2 (the integer bound of a singleton row): x0 = -3e19
// with the cost 3, x1 integer >= -3e19 with the cost -3, y binary, x3 = 2 with the cost -5, and
// the row x1 + 3e19 y <= -3e19. y = 1 asks for x1 <= -6e19, below its bound, so y = 0 and
// x1 = -3e19: the two huge terms cancel and the optimum is -10 (by hand; the reviewer's exact
// solver and exact.py agree). Dual fixing takes y to 0, the row is a singleton row, and its
// integer bound is moved outward by 4 rounding units of its own size (src/rules_rows.cpp), which
// at 3e19 are three doubles, 12288: the floor that follows cuts nothing where every double is
// an integer. The row is deleted, dual fixing takes x1 to -3e19 + 12288, and the result is the
// empty model with the offset -36874 and a point 12288 beyond the row. The oracle of the
// campaign fails it too ("the reduced optimum is -36874, the base optimum -10"); 5.4 billion
// campaign models did not draw it. That is the engine before milestone M1 of the repair
// (options_t::singleton_rounding at column). The rule of M1 (F3 of the design, the default)
// lets the row leave only when four rounding units of its term are at most a tenth of the
// tolerance: the row stays here, x1 keeps its up lock, and the reduced model, one row and one
// column, has the optimum -10 (catalogue B12).
// Model file: tools/numeric/models/tests/B2_singleton_row_bound_3e19.txt.
GPRS_TEST(numeric_B2_singleton_row_integer_bound_of_3e19)
{
  model_t m = numeric::make_model(
    {{-3e19, -3e19, 1, 3.}, {-3e19, inf, 1, -3.}, {0., 1., 1, 0.}, {2., 2., 1, -5.}},
    {{-inf, -3e19, {{1, 1.}, {2, 3e19}}}});
  numeric::judged_t j = numeric::judge(m, options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  result_t result = presolve(m, options_t());
  GPRS_CHECK(result.status == status_t::reduced);
  GPRS_CHECK_EQ(result.reduced.nrows, 1);
  GPRS_CHECK_EQ(result.reduced.ncols, 1);
  // The engine before the switch: the empty model, the offset -36874 and a point 12288
  // beyond the row.
  options_t before;
  before.singleton_rounding = singleton_rounding_t::column;
  result                    = presolve(m, before);
  GPRS_CHECK(result.status == status_t::reduced_to_empty);
  GPRS_CHECK_EQ(result.reduced.objective_offset + result.objective_offset_low, -36874.);
}

// The mirror of that model, from the review of milestone M1: the huge bound is a lower one.
// x0 = 3e19 with the cost -3, x1 integer <= 3e19 with the cost 3, y binary, x3 = 2 with the
// cost -5, and the row x1 - 3e19 y >= 3e19. y = 1 asks for x1 >= 6e19, above its bound, so
// y = 0 and x1 = 3e19: the optimum is -10 again (in rationals: -9e19 + 9e19 - 10). The rule of
// M1 keeps the row for a lower bound as for an upper one; a wrong engine that kept it for
// upper bounds only passed every test before this one. With singleton_rounding at column the
// row is deleted, x1 goes to 3e19 - 12288, and the result is the empty model with the
// offset -36874.
// Model file: tools/numeric/models/tests/B2_singleton_row_lower_bound_3e19.txt.
GPRS_TEST(numeric_B2_singleton_row_integer_lower_bound_of_3e19)
{
  model_t m = numeric::make_model(
    {{3e19, 3e19, 1, -3.}, {-inf, 3e19, 1, 3.}, {0., 1., 1, 0.}, {2., 2., 1, -5.}},
    {{3e19, inf, {{1, 1.}, {2, -3e19}}}});
  numeric::judged_t j = numeric::judge(m, options_t());
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  result_t result = presolve(m, options_t());
  GPRS_CHECK(result.status == status_t::reduced);
  GPRS_CHECK_EQ(result.reduced.nrows, 1);
  GPRS_CHECK_EQ(result.reduced.ncols, 1);
  GPRS_CHECK(result.numeric.rows_kept > 0);
  options_t before;
  before.singleton_rounding = singleton_rounding_t::column;
  result                    = presolve(m, before);
  GPRS_CHECK(result.status == status_t::reduced_to_empty);
  GPRS_CHECK_EQ(result.reduced.objective_offset + result.objective_offset_low, -36874.);
}

// S4 of the validity critique at 200 offsets: 1e6 c >= 2000000.4 and c - p = o, minimise p,
// for o = 33300000 (k + 1) / 200, k = 0 to 199; the last one is the model of the critique.
// The optimum is p = 2.0000004 - o, and no postsolved point may be off by more than 1e-6
// (exact.py: every row and bound holds exactly at the exact optimum). The bound of c is moved
// to p with the offset beside it and rounded there by a rounding unit of the offset, which the
// row of c multiplies by 1e6: today 125 of the 200 offsets leave the row off by more than
// 1e-6, the last one by 1.39e-3.
GPRS_PENDING_TEST(numeric_S4_transfer_rounding_scan, "M2", "S4")
{
  int32_t off  = 0;
  double worst = 0.;
  for (int32_t k = 0; k < 200; ++k) {
    double o            = 33300000. * (k + 1) / 200;
    model_t m           = numeric::make_model({{-1e9, 1e9, 0, 1.}, {0., 10., 0, 0.}},
                                              {{2000000.4, inf, {{1, 1e6}}}, {o, o, {{0, -1.}, {1, 1.}}}});
    numeric::judged_t j = numeric::judge(m, options_t());
    GPRS_REQUIRE(j.exact.outcome == numeric::outcome_t::optimal);
    GPRS_REQUIRE(j.exact.value ==
                 numeric::rational_t::of(2000000.4) / numeric::rational_t(1000000) -
                   numeric::rational_t::of(o));
    if (j.worst.row > numeric::rational_t(1) / numeric::rational_t(1000000)) { ++off; }
    if (j.worst.row.value() > worst) { worst = j.worst.row.value(); }
  }
  if (off > 0) {
    test::fail(__FILE__,
               __LINE__,
               std::to_string(off) +
                 " of 200 offsets leave a row off by more than 1e-6, the "
                 "largest by " +
                 std::to_string(worst));
  }
}
