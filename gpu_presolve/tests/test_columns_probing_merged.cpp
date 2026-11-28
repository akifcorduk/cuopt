/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// A row that simple probing (rules.hpp (g)) and the parallel rows (rules.hpp (e)) both want:
// found by the attack on the merge of the two works. Each takes a part of the tolerance from
// the row, and the row that left for it pays both.

#include "../check/structure_check.hpp"
#include "harness.hpp"
#include "test_columns_support.hpp"

#include <gprs/presolve.hpp>
#include <gprs/rules.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace gprs;
using columns_test::silent;
using rule_test::col_t;
using rule_test::row_t;

namespace {

//   E:  2 p + x1 + x2 = 2              p, x2 binary, x1 continuous in [0, 1 - gap]
//   E2: 2 p + x1 + x2 >= 2 + crossing
// With p = 1 the others are 0: E holds, and E2 is off by `crossing`. With p = 0 the others are
// at their upper bounds: E is off by `gap`, and E2 by gap + crossing. The costs keep every
// column out of the dual rules that would take x1 first.
struct model_of_t {
  model_t m;
  // p = 1, x1 = x2 = 0.
  std::vector<double> point = {1., 0., 0.};

  model_of_t(double gap, double crossing, bool second_row)
  {
    std::vector<row_t> rows = {{{{0, 2.}, {1, 1.}, {2, 1.}}, 2., 2.}};
    if (second_row) { rows.push_back({{{0, 2.}, {1, 1.}, {2, 1.}}, 2. + crossing, inf}); }
    m      = rule_test::make_model({{0., 1., true}, {0., 1. - gap, false}, {0., 1., true}}, rows);
    m.cost = {1., 0.25, 0.125};
  }
};

// The largest violation of the model at the postsolved images of the points of the reduced
// model that have every column at a bound and violate nothing there; -1 without such a point.
double worst_image(const model_t& m, const result_t& result)
{
  const model_t& q = result.reduced;
  double worst     = -1.;
  std::vector<double> z(q.ncols), back;
  for (int32_t corner = 0; corner < (1 << q.ncols); ++corner) {
    for (int32_t j = 0; j < q.ncols; ++j) {
      z[j] = (corner >> j) & 1 ? q.col_upper[j] : q.col_lower[j];
    }
    point_check_t at = check_point(q, z);
    if (at.row_violation != 0. || at.bound_violation != 0.) { continue; }
    result.postsolve.postsolve(z, back);
    point_check_t c = check_point(m, back);
    worst           = std::fmax(worst, std::fmax(c.row_violation, c.bound_violation));
  }
  return worst;
}

options_t options_of(int32_t mode)
{
  options_t options;
  options.primal_only = mode == 1;
  if (mode == 2) {
    options.enabled.fill(false);
    options.enabled[rule::parallel_rows]  = true;
    options.enabled[rule::simple_probing] = true;
  }
  return options;
}

}  // namespace

// The parallel rows remove E2 into E, 8e-7 off. Simple probing would take E with its gap of
// 9.5e-7, which the forcing test passes, and p = 0 would then stand for a point at which E2 is
// off by 1.75e-6. A kept row is taken only without a gap.
GPRS_TEST(columns_probing_merged_gap_on_a_kept_row)
{
  tolerances_t tol;
  model_of_t t(9.5e-7, 8e-7, true);
  GPRS_REQUIRE(point_feasible(check_point(t.m, t.point), tol));
  for (int32_t mode = 0; mode < 3; ++mode) {
    options_t options = options_of(mode);
    result_t result   = presolve(t.m, options);
    GPRS_REQUIRE(gprs_check::carries_model(result.status));
    GPRS_CHECK_EQ(result.postsolve.parallel_rows.size(), (size_t)1);
    GPRS_CHECK_EQ(result.stats[rule::simple_probing].findings, 0);
    GPRS_CHECK_EQ(result.columns.probing_kept_refused, 1);
    // The reduced model does not hold what the row stands for: its presolve would take the
    // row, so the result is no fixed point.
    GPRS_CHECK(!result.fixed_point);
    GPRS_CHECK(silent(gprs_check::structure_check(t.m, result, options)));
    double worst = worst_image(t.m, result);
    GPRS_CHECK(worst <= tol.feasibility);
    if (!(worst <= tol.feasibility)) {
      std::printf("    mode %d: a point off by %g\n", mode, worst);
    }
    // The point of the model is a point of the reduced model.
    std::vector<double> crushed, back;
    result.postsolve.crush(t.point, crushed);
    GPRS_CHECK(point_feasible(check_point(result.reduced, crushed), tol));
    result.postsolve.postsolve(crushed, back);
    GPRS_CHECK(point_feasible(check_point(t.m, back), tol));

    // With the option the row is taken as any other, and the row that left is off by both.
    options.probing_kept_row_gaps = true;
    result_t loose                = presolve(t.m, options);
    GPRS_REQUIRE(gprs_check::carries_model(loose.status));
    GPRS_CHECK_EQ(loose.stats[rule::simple_probing].findings, 2);
    GPRS_CHECK_EQ(loose.columns.probing_kept_refused, 0);
    double off = worst_image(t.m, loose);
    GPRS_CHECK(off > 1.7e-6 && off < 1.8e-6);
  }
}

// What the guard leaves as it was: a kept row without a gap is taken (the row behind it stays
// 8e-7 off), and a row with a gap that stands for no other row is taken with the gap.
GPRS_TEST(columns_probing_merged_kept_row_without_a_gap_and_gap_without_a_kept_row)
{
  tolerances_t tol;
  for (int32_t mode = 0; mode < 3; ++mode) {
    options_t options = options_of(mode);
    model_of_t exact(0., 8e-7, true);
    result_t result = presolve(exact.m, options);
    GPRS_REQUIRE(gprs_check::carries_model(result.status));
    GPRS_CHECK_EQ(result.postsolve.parallel_rows.size(), (size_t)1);
    GPRS_CHECK_EQ(result.stats[rule::simple_probing].findings, 2);
    GPRS_CHECK_EQ(result.columns.probing_kept_refused, 0);
    double worst = worst_image(exact.m, result);
    GPRS_CHECK(worst >= 0. && worst <= tol.feasibility);

    model_of_t alone(9.5e-7, 0., false);
    result_t single = presolve(alone.m, options);
    GPRS_REQUIRE(gprs_check::carries_model(single.status));
    GPRS_CHECK_EQ(single.stats[rule::simple_probing].findings, 2);
    GPRS_CHECK_EQ(single.columns.probing_kept_refused, 0);
    worst = worst_image(alone.m, single);
    GPRS_CHECK(worst >= 0. && worst <= tol.feasibility);
  }
}
