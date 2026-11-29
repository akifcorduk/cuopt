/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The exact arithmetic that the tests of the numerical repair judge with
// (tests/test_numeric_support.hpp): rational numbers, the exact simplex method and the branch
// and bound, on numbers and models whose answers are known by hand.

#include "harness.hpp"
#include "test_numeric_support.hpp"

#include <cmath>
#include <string>
#include <vector>

using namespace gprs;
using numeric::exact_model_t;
using numeric::exact_solution_t;
using numeric::outcome_t;
using numeric::rational_t;

namespace {

rational_t q(const char* text) { return rational_t::parse(text); }

}  // namespace

GPRS_TEST(numeric_exact_rational_arithmetic)
{
  GPRS_CHECK(q("1/3") + q("1/6") == q("1/2"));
  GPRS_CHECK(q("1/3") - q("1/2") == q("-1/6"));
  GPRS_CHECK(q("-4/6") == q("-2/3"));
  GPRS_CHECK(q("2/3") * q("-9/4") == q("-3/2"));
  GPRS_CHECK(q("2/3") / q("-4/9") == q("-3/2"));
  GPRS_CHECK(q("7/2").floor() == q("3") && q("7/2").ceil() == q("4"));
  GPRS_CHECK(q("-7/2").floor() == q("-4") && q("-7/2").ceil() == q("-3"));
  GPRS_CHECK(q("-8").floor() == q("-8") && q("-8").ceil() == q("-8"));
  GPRS_CHECK(q("-1/3") < q("-1/4") && q("1/4") < q("1/3") && q("0") > q("-1/1000000"));
  GPRS_CHECK(q("3").is_integer() && !q("3/2").is_integer() && q("0").is_zero());
  GPRS_CHECK_EQ(q("-5/7").sign(), -1);
  // Numbers beyond 64 bits: (10^30 + 1)^2 - 10^60 = 2 * 10^30 + 1, and its division back.
  rational_t big = q("1000000000000000000000000000001");
  GPRS_CHECK(big * big -
               q("1000000000000000000000000000000") * q("1000000000000000000000000000000") ==
             q("2000000000000000000000000000001"));
  GPRS_CHECK((big * big) / big == big);
  GPRS_CHECK(q("1000000000000000000000000000001/1000000000000000000000000000001") == q("1"));
  GPRS_CHECK(q("123456789012345678901234567890/987654321098765432109876543210") ==
             q("13717421/109739369"));
}

// A double is taken exactly and given back as the same double; the nearest double of a
// rational is rounded to even.
GPRS_TEST(numeric_exact_doubles)
{
  for (double v : {0.,
                   1.,
                   -1.,
                   0.1,
                   1e-300,
                   1e300,
                   0x1p-1074,
                   -0x1.fffffffffffffp+1023,
                   1e22,
                   20000.004,
                   0x1p-53,
                   -1.0000076293945312,
                   1.0 / 3.0}) {
    GPRS_CHECK_EQ(rational_t::of(v).value(), v);
  }
  GPRS_CHECK(rational_t::of(0.5) == q("1/2"));
  GPRS_CHECK(rational_t::of(-0.75) == q("-3/4"));
  GPRS_CHECK(rational_t::of(0.1) != q("1/10"));
  GPRS_CHECK(rational_t::of(0.1) == q("3602879701896397/36028797018963968"));
  // A decimal literal is read as its double, a fraction of integers exactly.
  GPRS_CHECK(q("0.1") == rational_t::of(0.1));
  GPRS_CHECK(q("-1e22") == rational_t::of(-1e22));
  GPRS_CHECK_EQ(q("1/3").value(), 1.0 / 3.0);
  GPRS_CHECK_EQ(q("-2/3").value(), -2.0 / 3.0);
  GPRS_CHECK_EQ(q("1/10").value(), 0.1);
  // 2^53 + 1 lies halfway between two doubles: to the even one; 2^53 + 3 as well, upward.
  GPRS_CHECK_EQ(q("9007199254740993").value(), 9007199254740992.);
  GPRS_CHECK_EQ(q("9007199254740995").value(), 9007199254740996.);
  // A rest beyond the half decides: 2^53 + 1 + 1/2^40 goes up.
  GPRS_CHECK_EQ((q("9007199254740993") + rational_t::of(0x1p-40)).value(), 9007199254740994.);
  GPRS_CHECK_EQ(q("-400000000000000000013").value(), -4e20);
  GPRS_CHECK(rational_t::of(-4e20) + rational_t(-13) == q("-400000000000000000013"));
}

namespace {

// min -x - y over x + 2 y <= 4, 3 x + y <= 6, x, y >= 0: the vertex (8/5, 6/5), value -14/5.
model_t two_rows(bool integer)
{
  return numeric::make_model({{0., inf, integer, -1.}, {0., inf, integer, -1.}},
                             {{-inf, 4., {{0, 1.}, {1, 2.}}}, {-inf, 6., {{0, 3.}, {1, 1.}}}});
}

}  // namespace

GPRS_TEST(numeric_exact_simplex)
{
  exact_solution_t s = numeric::exact_solve(numeric::exact_model(two_rows(false)));
  GPRS_REQUIRE(s.outcome == outcome_t::optimal);
  GPRS_CHECK(s.value == q("-14/5"));
  GPRS_CHECK(s.x[0] == q("8/5") && s.x[1] == q("6/5"));
  // The offset is a part of the value, and so is the low part of a reduced model's offset.
  model_t m          = two_rows(false);
  m.objective_offset = -4e20;
  s                  = numeric::exact_solve(numeric::exact_model(m, -13.));
  GPRS_CHECK(s.value == q("-400000000000000000013") + q("-14/5"));
  // An equation, a free column, a ranged row and a column with an upper bound alone:
  // min x0 + x1 with x0 - x1 = 1, 2 <= x0 + x2 <= 3, x1 free, x2 <= 1/2. x0 >= 3/2, so the
  // value is x0 + x0 - 1 = 2.
  m = numeric::make_model({{0., 10., 0, 1.}, {-inf, inf, 0, 1.}, {-inf, 0.5, 0, 0.}},
                          {{1., 1., {{0, 1.}, {1, -1.}}}, {2., 3., {{0, 1.}, {2, 1.}}}});
  s = numeric::exact_solve(numeric::exact_model(m));
  GPRS_REQUIRE(s.outcome == outcome_t::optimal);
  GPRS_CHECK(s.value == q("2") && s.x[0] == q("3/2") && s.x[1] == q("1/2") && s.x[2] == q("1/2"));
  // Infeasible: x >= 2 and x <= 1 as rows; unbounded: min -x with x >= 0 alone.
  m = numeric::make_model({{0., 10., 0, 1.}}, {{2., inf, {{0, 1.}}}, {-inf, 1., {{0, 1.}}}});
  GPRS_CHECK(numeric::exact_solve(numeric::exact_model(m)).outcome == outcome_t::infeasible);
  m = numeric::make_model({{0., inf, 0, -1.}}, {{-inf, inf, {{0, 1.}}}});
  GPRS_CHECK(numeric::exact_solve(numeric::exact_model(m)).outcome == outcome_t::unbounded);
  // Crossing bounds and an empty row beyond its side are infeasible; a degenerate vertex
  // (three rows through one point) ends by Bland's rule.
  m = numeric::make_model({{1., 0., 0, 1.}}, {});
  GPRS_CHECK(numeric::exact_solve(numeric::exact_model(m)).outcome == outcome_t::infeasible);
  m = numeric::make_model({{2., 2., 0, 1.}}, {{-inf, 1., {{0, 1.}}}});
  GPRS_CHECK(numeric::exact_solve(numeric::exact_model(m)).outcome == outcome_t::infeasible);
  m = numeric::make_model({{0., inf, 0, -1.}, {0., inf, 0, -1.}},
                          {{-inf, 2., {{0, 1.}, {1, 1.}}},
                           {-inf, 1., {{0, 1.}}},
                           {-inf, 1., {{1, 1.}}},
                           {-inf, 3., {{0, 2.}, {1, 1.}}}});
  s = numeric::exact_solve(numeric::exact_model(m));
  GPRS_CHECK(s.outcome == outcome_t::optimal && s.value == q("-2"));
}

GPRS_TEST(numeric_exact_branch_and_bound)
{
  // The integer points of the two rows: (1, 1), (2, 0), (0, 2) and below; the optimum is -2.
  exact_solution_t s = numeric::exact_solve(numeric::exact_model(two_rows(true)));
  GPRS_REQUIRE(s.outcome == outcome_t::optimal);
  GPRS_CHECK(s.value == q("-2"));
  GPRS_CHECK(s.x[0].is_integer() && s.x[1].is_integer());
  // The bounds of an integer column are rounded inward first: x in [0.5, 2.5] is 1 or 2.
  model_t m = numeric::make_model({{0.5, 2.5, 1, 1.}}, {});
  s         = numeric::exact_solve(numeric::exact_model(m));
  GPRS_CHECK(s.outcome == outcome_t::optimal && s.value == q("1"));
  // 1e4 x >= 20000.004 with x integer in [0, 10] (B2 of the catalogue): 3.
  m = numeric::make_model({{0., 10., 1, 1.}}, {{20000.004, inf, {{0, 1e4}}}});
  s = numeric::exact_solve(numeric::exact_model(m));
  GPRS_CHECK(s.outcome == outcome_t::optimal && s.value == q("3"));
  // No integer point: 2 x = 3. With another objective the model stays what it is.
  m = numeric::make_model({{0., 10., 1, 1.}}, {{3., 3., {{0, 2.}}}});
  GPRS_CHECK(numeric::exact_solve(numeric::exact_model(m)).outcome == outcome_t::infeasible);
  std::vector<rational_t> cost = {q("-1"), q("0")};
  s                            = numeric::exact_solve(numeric::exact_model(two_rows(true)), &cost);
  GPRS_CHECK(s.outcome == outcome_t::optimal && s.value == q("-2") && s.x[0] == q("2"));
  // The node limit.
  GPRS_CHECK(numeric::exact_solve(numeric::exact_model(two_rows(true)), nullptr, 1).outcome ==
             outcome_t::limit);
}

GPRS_TEST(numeric_exact_violations_and_readings)
{
  model_t m              = two_rows(true);
  exact_model_t e        = numeric::exact_model(m);
  numeric::violation_t v = numeric::violations(e, {q("5/2"), q("1")});
  // 5/2 + 2 = 9/2 against 4, 15/2 + 1 = 17/2 against 6; 5/2 is half a unit from an integer.
  GPRS_CHECK(v.row == q("5/2") && v.worst_row == 1);
  GPRS_CHECK(v.bound == q("0") && v.integer == q("1/2"));
  v = numeric::violations(e, {q("-1/4"), q("0")});
  GPRS_CHECK(v.row == q("0") && v.bound == q("1/4") && v.worst_col == 0 && v.integer == q("1/4"));
  GPRS_CHECK(numeric::objective(e, {q("1/2"), q("3")}) == q("-7/2"));
  // Relaxed by 1/4: the continuous model reaches -14/5 - (1/4 + 2/4) * ... at the moved vertex
  // x + 2 y = 17/4, 3 x + y = 25/4: x = 33/20, y = 13/10, value -59/20.
  exact_solution_t s =
    numeric::exact_solve(numeric::relaxed(numeric::exact_model(two_rows(false)), q("1/4")));
  GPRS_CHECK(s.outcome == outcome_t::optimal && s.value == q("-59/20"));
}

// The judge on a model that the engine reduces to nothing, and on its checks.
GPRS_TEST(numeric_exact_judge)
{
  model_t m           = two_rows(true);
  numeric::judged_t j = numeric::judge(m, options_t());
  GPRS_CHECK(j.exact.outcome == outcome_t::optimal && j.exact.value == q("-2"));
  GPRS_REQUIRE(j.carries);
  GPRS_CHECK(j.reduced.outcome == outcome_t::optimal && j.reduced.value == q("-2"));
  GPRS_CHECK(j.points >= 1);
  GPRS_CHECK(j.worst.row == q("0") && j.worst.bound == q("0") && j.worst.integer == q("0"));
  GPRS_CHECK(j.structure_silent);
  int before = test::failure_count();
  numeric::expect_exact(j, outcome_t::optimal, "-2", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
  GPRS_CHECK_EQ(test::failure_count(), before);
  // Each check sees a result that is off: counted here, and not printed.
  std::vector<std::string> reports;
  std::vector<std::string>* outer = test::captured();
  test::captured()                = &reports;
  numeric::expect_exact(j, outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_exact(j, outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2.00000001", GPRS_NUMERIC_AT);
  numeric::expect_infeasible(j, GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::judged_t off = j;
  off.worst.row         = q("1/999999");
  numeric::expect_points(off, GPRS_NUMERIC_AT);
  off.structure_silent = false;
  numeric::expect_structure(off, GPRS_NUMERIC_AT);
  off.carries       = false;
  off.result.status = status_t::infeasible;
  numeric::expect_feasible(off, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(off, "-2", GPRS_NUMERIC_AT);
  test::captured() = outer;
  // What the checks above counted comes off before this test checks it, not behind: a check
  // of this test that fails has to stay counted. A stated optimum that is off is reported
  // twice, for the reduced optimum and for the objective of its postsolved point.
  int counted           = test::failure_count() - before;
  test::failure_count() = before;
  GPRS_CHECK_EQ(counted, 10);
  GPRS_CHECK_EQ(reports.size(), size_t(10));
  GPRS_CHECK(!reports.empty() &&
             reports[0].find("the exact optimum of the model is -2, the test says -3") !=
               std::string::npos);
  // Within the tolerance of the comparison: 1e-9 relative to the optimum.
  numeric::expect_reduced_optimum(j, "-2.000000001", GPRS_NUMERIC_AT);
  GPRS_CHECK_EQ(test::failure_count(), before);
}

// The reduced optimum is checked with the objective of its postsolved point. A model with one
// integer column x in [0, 3] and the cost 1 is reduced to the empty model with the offset 0
// and the point x = 0. Judged as the result of the model with the cost -1 and the offset 3,
// whose optimum is also 0 (at x = 3), the reduced optimum is right and the point is not: it
// costs 3. That is what a reduced model with a wrong offset or wrong costs looks like (the
// wrong engine obj_fix_bound of check/make_mutants.py: the test of A1 two_stage_b passed on it).
GPRS_TEST(numeric_exact_judge_reads_the_objective_of_the_postsolved_point)
{
  model_t m       = numeric::make_model({{0., 3., 1, 1.}}, {});
  model_t other   = numeric::make_model({{0., 3., 1, -1.}}, {}, 3.);
  result_t result = presolve(m, options_t());
  GPRS_REQUIRE(result.status == status_t::reduced_to_empty);
  GPRS_REQUIRE(result.reduced.objective_offset == 0.);

  numeric::judged_t right = numeric::judge_result(m, options_t(), result);
  GPRS_CHECK(right.has_optimal_point);
  GPRS_CHECK(right.optimal_objective == q("0"));
  int before = test::failure_count();
  numeric::expect_exact(right, outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(right, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(right, GPRS_NUMERIC_AT);
  GPRS_CHECK_EQ(test::failure_count(), before);

  numeric::judged_t wrong = numeric::judge_result(other, options_t(), result);
  GPRS_CHECK(wrong.exact.outcome == outcome_t::optimal && wrong.exact.value == q("0"));
  GPRS_CHECK(wrong.reduced.outcome == outcome_t::optimal && wrong.reduced.value == q("0"));
  GPRS_CHECK(wrong.optimal_objective == q("3"));
  std::vector<std::string> reports;
  std::vector<std::string>* outer = test::captured();
  test::captured()                = &reports;
  numeric::expect_exact(wrong, outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(wrong, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(wrong, "0", GPRS_NUMERIC_AT);
  test::captured()      = outer;
  test::failure_count() = before;
  GPRS_CHECK_EQ(reports.size(), size_t(1));
  GPRS_CHECK(reports.size() == 1 &&
             reports[0].find("the postsolved optimal point of the reduced model has the "
                             "objective 3, the optimum is 0") != std::string::npos);
}

// What a pending test may not do (tests/harness.hpp): name a milestone that the repair does
// not have, and fail at a requirement. The stated outcome of a model (expect_exact) and
// GPRS_REQUIRE are requirements; the checks of a result are not.
GPRS_TEST(numeric_pending_milestones_and_requirements)
{
  GPRS_CHECK_EQ(test::pending_milestone("M1"), 0);
  GPRS_CHECK_EQ(test::pending_milestone("M7"), 6);
  GPRS_CHECK_EQ(test::pending_milestone("M1b"), 7);
  for (const char* none : {"", "M0", "M8", "M22", "m2", "M2 ", "S0", "M1a", "M2b"}) {
    GPRS_CHECK_EQ(test::pending_milestone(none), -1);
  }

  int failures = test::failure_count();
  int premises = test::premise_failure_count();
  // The premise count behind each step, checked when the reports go to the output again.
  std::vector<int> seen;
  auto note = [&]() { seen.push_back(test::premise_failure_count() - premises); };
  std::vector<std::string> reports;
  std::vector<std::string>* outer = test::captured();
  test::captured()                = &reports;
  bool check_held                 = test::check(false, "a check", "file", 1);
  note();
  bool requirement_held = test::require(false, "a requirement", "file", 2);
  note();
  bool holds = test::require(true, "a requirement that holds", "file", 3);
  note();

  model_t m           = numeric::make_model({{0., 3., 1, 1.}}, {});
  numeric::judged_t j = numeric::judge(m, options_t());
  numeric::expect_exact(j, outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  note();
  numeric::expect_exact(j, outcome_t::optimal, "1", GPRS_NUMERIC_AT);
  note();
  numeric::expect_exact(j, outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  note();
  numeric::expect_reduced_optimum(j, "1", GPRS_NUMERIC_AT);
  numeric::expect_infeasible(j, GPRS_NUMERIC_AT);
  note();
  test::captured()      = outer;
  int counted           = test::failure_count() - failures;
  test::failure_count() = failures;
  GPRS_CHECK(!check_held && !requirement_held && holds);
  GPRS_CHECK(seen == std::vector<int>({0, 1, 1, 1, 2, 3, 3}));
  // a check, a requirement, two outcomes, the optimum twice (its value and its point), infeasible
  GPRS_CHECK_EQ(reports.size(), size_t(7));
  GPRS_CHECK_EQ(counted, 7);
}
