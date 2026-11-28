/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Simple probing on an equation (rules.hpp (g)), the tests of its validity review: the two
// models on which the forcing test let a continuous column sit off the bound that its alias
// put it on, the models of the design reviews through the engine, and what the tolerance of
// the rule does next to a continuous column.

#include "../check/structure_check.hpp"
#include "harness.hpp"
#include "oracle.hpp"
#include "test_columns_support.hpp"

#include <gprs/presolve.hpp>
#include <gprs/rules.hpp>

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace gprs;
using columns_test::binary;
using columns_test::silent;
using columns_test::unit;
using gprs_check::structure_report_t;
using rule_test::col_t;
using rule_test::row_t;

namespace {

constexpr rule_outcome_t ok = rule_outcome_t::ok;

// One call of the family on the state of a model.
struct call_t {
  model_t model;
  state_t st;
  postsolve_t ps;
  options_t opt;
  work_budget_t budget;
  simple_probing_t family;
  rule_result_t result;

  call_t(const std::vector<col_t>& cols, const std::vector<row_t>& rows)
    : model(rule_test::make_model(cols, rows)), st(model, tolerances_t())
  {
    GPRS_CHECK(well_formed(model));
    ps.init(model);
    budget.limit       = rule_test::unlimited;
    budget.stall_limit = rule_test::unlimited;
  }

  call_t& run()
  {
    result = family.run(st, budget, ps, opt);
    if (result.outcome == ok) { GPRS_CHECK_EQ(st.consistency_error(), std::string()); }
    return *this;
  }
};

int64_t probing_aliases(const result_t& result)
{
  int64_t n = 0;
  for (const alias_record_t& r : result.postsolve.aliases) {
    n += r.origin == alias_origin_t::probing;
  }
  return n;
}

// A point of the model that satisfies it is, crushed, a point of the reduced model of a
// primal-only presolve, and comes back as a point of the model.
void check_point_survives(const model_t& m, const std::vector<double>& x, const options_t& options)
{
  GPRS_REQUIRE(options.primal_only);
  tolerances_t tol;
  GPRS_REQUIRE(point_feasible(check_point(m, x), tol));
  result_t result = presolve(m, options);
  GPRS_REQUIRE(gprs_check::carries_model(result.status));
  std::vector<double> crushed, back;
  result.postsolve.crush(x, crushed);
  point_check_t reduced = check_point(result.reduced, crushed);
  GPRS_CHECK(point_feasible(reduced, tol));
  if (!point_feasible(reduced, tol)) {
    std::printf("    crushed point: row violation %.3e, bound violation %.3e\n",
                reduced.row_violation,
                reduced.bound_violation);
  }
  result.postsolve.postsolve(crushed, back);
  GPRS_CHECK(point_feasible(check_point(m, back), tol));
  structure_report_t s = gprs_check::structure_check(m, result, true);
  GPRS_CHECK_EQ(s.stack_error, std::string());
  GPRS_CHECK(silent(s));
}

// The model of the first wrong reduction of the review.
//   A:  (4e7 + 100) p + 100 x1 + 100 x2 = 4e7 + 100     x1 in [0, 4e5 + k ulp], x2 in [0, 1]
//   B1: c x2 + c z <= c (2 - k ulp)                      z in [0, 2]
//   B2: c x2 - c z <= 0
// The maximum activity of A without p is its side plus 100 k ulp(4e5), which is rounding of
// the term of x1 (4e7) and 3.5e-10 for x2. With p = 0 the points of A have
// x2 >= 1 - k ulp, and B1 + B2 need x2 <= 1 - k ulp / 2.
struct small_term_t {
  double ulp = std::nextafter(4e5, inf) - 4e5;
  std::vector<col_t> cols;
  std::vector<row_t> rows;
  // p = 0, x1 at its upper bound, x2 = z = 1 - k ulp.
  std::vector<double> point;

  explicit small_term_t(double k = 6., double c = 1e7)
  {
    double u1 = 4e5 + k * ulp;
    cols      = {binary, {0., u1, false}, unit, {0., 2., false}};
    rows      = {{{{0, 4e7 + 100.}, {1, 100.}, {2, 100.}}, 4e7 + 100., 4e7 + 100.},
                 {{{2, c}, {3, c}}, -inf, c * (2. - k * ulp)},
                 {{{2, c}, {3, -c}}, -inf, 0.}};
    point     = {0., u1, 1. - k * ulp, 1. - k * ulp};
  }
};

// The model of the second one.
//   A:  2 p + x1 + x2 + F f1 - F f2 = 2 + g     f1 = f2 = 1, fixed; x1 and x2 in [0, 1]
//   B1: c x1 + c z >= c (1 + g / 2)              z in [0, 2]
//   B2: c x1 - c z >= -c
// The two fixed terms leave both activities exact and raise their error bounds to about
// 7e-13, above the gap g. With p = 1 the points of A have x1 + x2 = g, and B1 + B2 need
// x1 >= g / 4.
struct huge_terms_t {
  double big = 1e19;
  double g   = 5e-13;
  double c   = 5e7;
  std::vector<col_t> cols;
  std::vector<row_t> rows;
  std::vector<double> point;

  huge_terms_t()
  {
    double side = 2. + g;
    cols        = {binary, unit, unit, {1., 1., false}, {1., 1., false}, {0., 2., false}};
    rows        = {{{{0, 2.}, {1, 1.}, {2, 1.}, {3, big}, {4, -big}}, side, side},
                   {{{1, c}, {5, c}}, c * (1. + g / 2.), inf},
                   {{{1, c}, {5, -c}}, -c, inf}};
    point       = {1., side - 2., 0., 1., 1., 1. - g / 2.};
  }
};

}  // namespace

// The forcing test allows a gap of rounding size in units of the sum of the terms: next to the
// term 4e7 of x1 that is 3.5e-8, and x2, whose coefficient is 100, sits up to 3.5e-10 below its
// bound. The alias x2 = 1 - p puts it on the bound, and a row that holds x2 with 1e7 moves by
// 3.5e-3. The row is left.
GPRS_TEST(columns_probing_review_slack_next_to_a_large_term)
{
  small_term_t t;
  {
    call_t c(t.cols, t.rows);
    c.run();
    GPRS_CHECK_EQ(c.result.findings, 0);
    GPRS_CHECK(c.st.row_alive[0]);
#ifndef GPRS_REVIEW_BEFORE_REPAIR
    GPRS_CHECK_EQ(c.result.columns.probing_slack_refused, 1);
    GPRS_CHECK_EQ(c.result.columns.probing_size_refused, 0);
    GPRS_CHECK_EQ(c.result.columns.probing_narrow_refused, 0);
    // The test reads the other rows of x2: nothing lists row 0 again when they change.
    GPRS_CHECK(c.result.limited);
#endif
  }
  model_t m = rule_test::make_model(t.cols, t.rows);
  m.cost    = {1., 0., 0., 0.};
  options_t options;
  options.primal_only = true;
  check_point_survives(m, t.point, options);
#ifndef GPRS_REVIEW_BEFORE_REPAIR
  result_t result = presolve(m, options);
  GPRS_CHECK_EQ(probing_aliases(result), 0);
  GPRS_CHECK(result.columns.probing_slack_refused >= 1);
  GPRS_CHECK(!result.fixed_point);
#endif
}

#ifndef GPRS_REVIEW_BEFORE_REPAIR
// What decides: the coefficient of x2 in its other rows, its coefficient in the probing row,
// and the option.
GPRS_TEST(columns_probing_review_slack_is_measured_in_the_other_rows)
{
  auto findings = [](double c, double k, double slack) {
    small_term_t t(k, c);
    call_t call(t.cols, t.rows);
    call.opt.probing_slack = slack;
    call.run();
    GPRS_CHECK_EQ(call.result.limited, call.result.columns.probing_slack_refused == 1);
    return call.result.findings;
  };
  // With the exact upper bound 4e5 the gap is zero and the row is taken whatever holds x2. The
  // absolute part covers the error bound of the activity, which is never zero: without it no
  // column passes at a bound of 0.
  GPRS_CHECK_EQ(findings(1e7, 0., 1.), 2);
  GPRS_CHECK_EQ(findings(1e7, 0., 0.), 0);
  // A gap of one rounding step of 4e5 times 100, 5.8e-9: x2 sits up to 5.8e-11 off its bound.
  // Its largest coefficient is 100, in the probing row itself, when the other rows hold it
  // with less: the rows move by 5.8e-9 at most, far above the rounding of the term 100 and
  // above 1e-15.
  GPRS_CHECK_EQ(findings(1., 1., 1.), 0);
  GPRS_CHECK_EQ(findings(1e7, 1., 1.), 0);
  // The option in units of tol.zero * tol.feasibility: 5.8e-9 is within 1e7 of them, and the
  // same slack under a coefficient of 1e7 is not.
  GPRS_CHECK_EQ(findings(1., 1., 1e7), 2);
  GPRS_CHECK_EQ(findings(1e7, 1., 1e7), 0);
  GPRS_CHECK_EQ(findings(1e7, 6., inf), 2);
}

// A gap of rounding size in units of the term of the column itself is taken: 0.1 + 0.2 is one
// rounding step above 0.3, and both columns sit within a step of their bounds.
GPRS_TEST(columns_probing_review_slack_of_rounding_in_the_column_is_taken)
{
  //   0.3 p + 0.1 x + 0.2 y = 0.3, x and y in [0, 1]; a second row holds x with 1000.
  call_t c({binary, unit, unit, unit},
           {{{{0, 0.3}, {1, 0.1}, {2, 0.2}}, 0.3, 0.3}, {{{1, 1000.}, {3, 1.}}, -inf, 2000.}});
  c.run();
  GPRS_CHECK_EQ(c.result.findings, 2);
  GPRS_CHECK_EQ(c.result.columns.probing_slack_refused, 0);
  GPRS_CHECK(!c.result.limited);
  // The same with x in [-1, 0] and the side one step below 0.2: at the maximum activity x sits
  // at 0, where no rounding of its term covers the step, and its other row holds it with 1000.
  const double side = std::nextafter(0.2, 0.);
  call_t d({binary, {-1., 0., false}, unit, unit},
           {{{{0, 0.3}, {1, 0.1}, {2, 0.2}}, side, side}, {{{1, 1000.}, {3, 1.}}, -inf, 2000.}});
  d.run();
  GPRS_CHECK_EQ(d.result.findings, 0);
  GPRS_CHECK_EQ(d.result.columns.probing_slack_refused, 1);
  GPRS_CHECK(d.result.limited);
}
#endif

// The error bound of an activity is an allowance of the forcing test as well: two fixed
// columns with terms of 1e19 and -1e19 raise it to 7e-13, a gap of 5e-13 passes, and x1 sits
// up to 5e-13 above the bound that its alias puts it on; a row that holds x1 with 5e7 moves by
// 2.5e-5.
GPRS_TEST(columns_probing_review_error_bound_next_to_huge_fixed_terms)
{
  huge_terms_t t;
  {
    call_t c(t.cols, t.rows);
    fix_column(c.st, c.ps, 3, 1.);
    fix_column(c.st, c.ps, 4, 1.);
    c.run();
    GPRS_CHECK_EQ(c.result.findings, 0);
    GPRS_CHECK(c.st.row_alive[0]);
#ifndef GPRS_REVIEW_BEFORE_REPAIR
    GPRS_CHECK_EQ(c.result.columns.probing_slack_refused, 1);
    GPRS_CHECK(c.result.limited);
#endif
  }
  model_t m = rule_test::make_model(t.cols, t.rows);
  m.cost    = {-1., 0., 0., 0., 0., 0.};
  options_t options;
  options.primal_only = true;
  check_point_survives(m, t.point, options);
  // Without the fixed terms the error bound is far below the gap, and the forcing test leaves
  // the row by itself.
  {
    std::vector<row_t> rows = t.rows;
    rows[0].entries         = {{0, 2.}, {1, 1.}, {2, 1.}};
    call_t c(t.cols, rows);
    c.run();
    GPRS_CHECK_EQ(c.result.findings, 0);
    GPRS_CHECK_EQ(c.result.columns.probing_size_refused, 0);
    GPRS_CHECK(!c.result.limited);
  }
}

// Fixed model 7 of the design as it is written, through the engine in every mode and through
// the oracle: 2 p + x1 + x2 = 2 + 2e-7 with x1 continuous in [0, 1] and x2 binary, a cost that
// prefers p = 1 and the row 1000 x1 >= 1.5e-4. The only point has p = 1 and x1 = 2e-7.
GPRS_TEST(columns_probing_review_fixed_model_7_through_the_engine)
{
  model_t base = rule_test::make_model(
    {binary, unit, binary},
    {{{{0, 2.}, {1, 1.}, {2, 1.}}, 2. + 2e-7, 2. + 2e-7}, {{{1, 1000.}}, 1.5e-4, inf}});
  base.cost        = {-1., 0., 0.};
  oracle::case_t c = oracle::make_case(base, {}, {});
  for (int32_t mode = 0; mode < 4; ++mode) {
    options_t options;
    options.primal_only = mode == 1;
    if (mode == 2) {
      options.enabled[rule::propagation] = false;
      options.enabled[rule::row_rules]   = false;
    }
    if (mode == 3) {
      options.enabled.fill(false);
      options.enabled[rule::simple_probing] = true;
    }
    result_t result     = presolve(c.model, options);
    oracle::verdict_t v = oracle::check_result(c, options, result);
    GPRS_CHECK(v.ok);
    if (!v.ok) { std::printf("    mode %d: %s\n", mode, v.message.c_str()); }
    GPRS_CHECK_EQ(probing_aliases(result), 0);
  }
  options_t options;
  options.primal_only = true;
  check_point_survives(base, {1., (2. + 2e-7) - 2., 0.}, options);
}

// The side of a row next to a continuous column, moved by up to 3e-7 either way, and a bound
// of that column moved inward: what the rule takes and what it does to the points.
GPRS_TEST(columns_probing_review_tolerance_next_to_a_continuous_column)
{
  //   2 p + x1 + x2 = 2 + d, x1 continuous in [low, high], x2 binary.
  auto run = [](double d, double low, double high) {
    call_t c({binary, {low, high, false}, binary}, {{{{0, 2.}, {1, 1.}, {2, 1.}}, 2. + d, 2. + d}});
    c.run();
    GPRS_CHECK(!c.result.limited);
    return c.result.findings;
  };
  GPRS_CHECK_EQ(run(0., 0., 1.), 2);
  // A side that is off, either way, leaves one of the two conditional rows with room for x1.
  for (double d : {1e-12, 1e-9, 1e-7, 3e-7, -1e-12, -1e-9, -1e-7, -3e-7}) {
    GPRS_CHECK_EQ(run(d, 0., 1.), 0);
  }
  // A bound that is off inward shortens the range of the other terms below the step of the
  // binary: at one value of the binary the row has no point at all, and with the columns at
  // their bounds it is violated by what the bound is off, within the tolerance. The rule takes
  // the row (a forcing row of the row rules does the same), and the reduced model keeps that
  // value of the binary with the row off by 3e-7.
  GPRS_CHECK_EQ(run(0., 0., 1. - 3e-7), 2);
  GPRS_CHECK_EQ(run(0., 3e-7, 1.), 2);
  // Outward, the row has room at one value of the binary.
  GPRS_CHECK_EQ(run(0., 0., 1. + 3e-7), 0);
  GPRS_CHECK_EQ(run(0., -3e-7, 1.), 0);
  // Beyond the tolerance nothing is taken.
  GPRS_CHECK_EQ(run(0., 0., 1. - 2e-6), 0);

  // The case that is taken, through the engine: with x1 in [0, 1 - 3e-7] the model has the
  // one point p = 1, x1 = x2 = 0. The reduced model keeps p = 0 as well, which postsolves to
  // x1 = 1 - 3e-7, x2 = 1 with the row off by 3e-7.
  model_t m = rule_test::make_model({binary, {0., 1. - 3e-7, false}, binary},
                                    {{{{0, 2.}, {1, 1.}, {2, 1.}}, 2., 2.}});
  m.cost    = {1., 0., 0.};
  options_t options;
  options.primal_only = true;
  check_point_survives(m, {1., 0., 0.}, options);
  result_t result = presolve(m, options);
  GPRS_REQUIRE(result.reduced.ncols == 1);
  std::vector<double> x;
  result.postsolve.postsolve({0.}, x);
  point_check_t at_zero = check_point(m, x);
  GPRS_CHECK(at_zero.row_violation > 2.9e-7 && at_zero.row_violation < 3.1e-7);
  GPRS_CHECK(point_feasible(at_zero, options.tol));
}

// The model of the review of the design for the row of an alias, with every family on: row B
// keeps its cut edge, its alias names no row, and the parallel rows or the doubleton equations
// may name B afterwards.
GPRS_TEST(columns_probing_review_cut_edge_with_every_family)
{
  //   A:  2 p1 + x + w = 2
  //   B:  2 p2 + x + y = 2
  //   C:  p2 - p1 + s <= 1, s a singleton column
  // w and y are binaries, so that every row holds one continuous column and the oracle can
  // judge; x is continuous, which cuts the edge from x to p2.
  std::vector<col_t> cols = {binary, binary, unit, binary, binary, {0., 5., false}};
  std::vector<row_t> rows = {{{{0, 2.}, {2, 1.}, {3, 1.}}, 2., 2.},
                             {{{1, 2.}, {2, 1.}, {4, 1.}}, 2., 2.},
                             {{{0, -1.}, {1, 1.}, {5, 1.}}, -inf, 1.}};
  for (int32_t mode = 0; mode < 3; ++mode) {
    model_t m = rule_test::make_model(cols, rows);
    m.cost    = {1., -2., 3., 0., 1., mode == 2 ? -1. : 1.};
    options_t options;
    options.primal_only = mode == 1;
    result_t result     = presolve(m, options);
    GPRS_REQUIRE(gprs_check::carries_model(result.status));
    structure_report_t s = gprs_check::structure_check(m, result, options.primal_only);
    GPRS_CHECK_EQ(s.stack_error, std::string());
    GPRS_CHECK(silent(s));
    GPRS_CHECK_EQ(probing_aliases(result), 3);
    int32_t without_row = 0;
    for (const alias_record_t& r : result.postsolve.aliases) {
      if (r.origin != alias_origin_t::probing) { continue; }
      // Row 0 is deleted by the batch; row 1 stays in it.
      GPRS_CHECK(r.row == 0 || r.row == -1);
      without_row += r.row == -1;
    }
    GPRS_CHECK_EQ(without_row, 1);
    oracle::case_t c    = oracle::make_case(m, {}, {});
    oracle::verdict_t v = oracle::check_result(c, options, result);
    GPRS_CHECK(v.ok);
    if (!v.ok) { std::printf("    mode %d: %s\n", mode, v.message.c_str()); }
    if (result.fixed_point) {
      GPRS_CHECK_EQ(presolve(result.reduced, options).status, status_t::unchanged);
    }
  }
}

// Fixed model 10 of the design through the engine and the oracle: the chain
// x[k] + y[k] - 2 x[k + 1] = 0 with x[1] in further rows. One call of the family takes every
// row of the chain, and each entry of x[1] changes once.
GPRS_TEST(columns_probing_review_fixed_model_10_through_the_engine)
{
  const int32_t links = 5, further = 20;
  std::vector<col_t> cols(2 * links + 2, binary);
  cols.back() = {0., 4., false};
  int32_t w   = 2 * links + 1;
  std::vector<row_t> rows;
  for (int32_t k = 0; k < links; ++k) {
    rows.push_back({{{k, 1.}, {k + 1, -2.}, {links + 1 + k, 1.}}, 0., 0.});
  }
  // (1 + k) x[1] + w <= 3 + k: with x[1] = 1 the row holds w at 2, so that it is not redundant.
  for (int32_t k = 0; k < further; ++k) {
    rows.push_back({{{0, 1. + k}, {w, 1.}}, -inf, 3. + k});
  }
  model_t m = rule_test::make_model(cols, rows);
  for (int32_t j = 0; j < m.ncols; ++j) {
    m.cost[j] = j % 3 == 0 ? -1. : 1.;
  }
  // w is held from above by its rows and pulled up by its cost: the lock rule leaves it, and
  // x[1] keeps its further rows.
  m.cost[w] = -1.;
  for (bool primal : {false, true}) {
    options_t options;
    options.primal_only = primal;
    result_t result     = presolve(m, options);
    GPRS_REQUIRE(gprs_check::carries_model(result.status));
    GPRS_CHECK_EQ(result.stats[rule::simple_probing].findings, 2 * links);
    GPRS_CHECK_EQ(result.columns.probing_rows, links);
    GPRS_CHECK_EQ(result.columns.probing_rows_deleted, links);
    // x[1] is an integer column with the most entries: it is the root, and nothing of it moves.
    GPRS_CHECK_EQ(result.columns.probing_entry_changes, 0);
    GPRS_CHECK_EQ(result.columns.alias_depth, links + 1);
    structure_report_t s = gprs_check::structure_check(m, result, primal);
    GPRS_CHECK(silent(s));
    oracle::case_t c    = oracle::make_case(m, {}, {});
    oracle::verdict_t v = oracle::check_result(c, options, result);
    GPRS_CHECK(v.ok);
    if (!v.ok) { std::printf("    %s\n", v.message.c_str()); }
  }
}

// The model of the design of the further rules for the edge test of the alias forest:
// x - 1.0000000005 y = 0 with x and y integer and y in [0, 2000000]. The ratio is an integer
// within tol.zero, and x = y would leave the row off by 1e-3 at the upper bound of y: neither
// the doubleton equations nor the free singleton column take it.
GPRS_TEST(columns_probing_review_forest_edge_with_a_drifting_ratio)
{
  model_t m = rule_test::make_model(
    {{0., 2000000., true}, {0., 2000000., true}, unit},
    {{{{0, 1.}, {1, -1.0000000005}}, 0., 0.}, {{{1, 1.}, {2, 1.}}, -inf, 3000000.}});
  m.cost = {1., -1., 0.};
  for (bool primal : {false, true}) {
    options_t options;
    options.primal_only = primal;
    result_t result     = presolve(m, options);
    GPRS_REQUIRE(gprs_check::carries_model(result.status));
    GPRS_CHECK(result.postsolve.aliases.empty());
    GPRS_CHECK(result.postsolve.col_from_rows.empty());
    structure_report_t s = gprs_check::structure_check(m, result, primal);
    GPRS_CHECK(silent(s));
  }
  // The exact ratio is taken.
  m.value[1]      = -1.;
  result_t result = presolve(m, options_t());
  GPRS_CHECK_EQ(result.postsolve.aliases.size() + result.postsolve.col_from_rows.size(), (size_t)1);
}
