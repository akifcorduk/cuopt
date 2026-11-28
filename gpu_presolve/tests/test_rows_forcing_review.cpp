/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The forcing row (rules.hpp (a)) on a row whose slack is rounding of its largest term and not
// of a continuous column with a small term: found by the validity review of simple probing,
// which shares the forcing test (src/forcing.hpp).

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
using columns_test::unit;
using rule_test::col_t;
using rule_test::row_t;

namespace {

//   A:  100 x1 + 100 x2 >= 4e7 + 100      x1 in [0, 4e5 + k ulp(4e5)], x2 in [0, 1]
//   B1: c x2 + c z <= c (2 - k ulp)        z in [0, 2]
//   B2: c x2 - c z <= 0
// The maximum activity of A is its side plus 100 k ulp, which is rounding of the term 4e7 of
// x1 for k up to 6. The points of A have x2 >= 1 - k ulp, and B1 + B2 need x2 <= 1 - k ulp / 2.
struct model_of_t {
  double ulp = std::nextafter(4e5, inf) - 4e5;
  double c   = 1e7;
  model_t m;
  // x1 at its upper bound, x2 = z = 1 - k ulp.
  std::vector<double> point;

  explicit model_of_t(double k)
  {
    double u1 = 4e5 + k * ulp;
    m         = rule_test::make_model({{0., u1, false}, unit, {0., 2., false}},
                                      {{{{0, 100.}, {1, 100.}}, 4e7 + 100., inf},
                                       {{{1, c}, {2, c}}, -inf, c * (2. - k * ulp)},
                                       {{{1, c}, {2, -c}}, -inf, 0.}});
    m.cost    = {1., 0., 0.};
    point     = {u1, 1. - k * ulp, 1. - k * ulp};
  }
};

}  // namespace

// With k = 6 the model has points, all with x2 below 1 by 1.7e-10 or more. Fixing x2 at 1, as a
// forcing row does, leaves B1 and B2 off by 3.5e-3 together: the model was reported infeasible.
GPRS_TEST(rows_review_forcing_slack_next_to_a_large_term)
{
  tolerances_t tol;
  model_of_t t(6.);
  GPRS_REQUIRE(point_feasible(check_point(t.m, t.point), tol));
  for (int32_t mode = 0; mode < 3; ++mode) {
    options_t options;
    options.primal_only = mode == 1;
    if (mode == 2) {
      options.enabled.fill(false);
      options.enabled[rule::row_rules] = true;
    }
    result_t result = presolve(t.m, options);
    GPRS_CHECK(gprs_check::carries_model(result.status));
    if (!gprs_check::carries_model(result.status)) {
      std::printf("    mode %d: status %s\n", mode, status_name(result.status));
      continue;
    }
    GPRS_CHECK(silent(gprs_check::structure_check(t.m, result, options.primal_only)));
    if (mode == 0) { continue; }
    // Without a dual reduction the point of the model is a point of the reduced model.
    std::vector<double> crushed, back;
    result.postsolve.crush(t.point, crushed);
    GPRS_CHECK(point_feasible(check_point(result.reduced, crushed), tol));
    result.postsolve.postsolve(crushed, back);
    GPRS_CHECK(point_feasible(check_point(t.m, back), tol));
  }
}

// With the exact bound (k = 0) the row is forcing: x1 = 4e5 and x2 = 1 are its only point, and
// both columns are fixed. A slack of one rounding step of the bound of the column whose term is
// the smallest one is rounding and is taken as well.
GPRS_TEST(rows_review_forcing_row_with_rounding_of_its_columns)
{
  model_of_t t(0.);
  options_t options;
  options.enabled.fill(false);
  options.enabled[rule::row_rules] = true;
  result_t result                  = presolve(t.m, options);
  GPRS_REQUIRE(gprs_check::carries_model(result.status));
  bool first = false, second_col = false;
  for (const fixed_col_record_t& r : result.postsolve.fixed_cols) {
    first      = first || (r.col == 0 && r.value == 4e5);
    second_col = second_col || (r.col == 1 && r.value == 1.);
  }
  GPRS_CHECK(first && second_col);

  //   x + y >= 7 - one rounding step, x in [0, 4], y in [0, 3]: both terms are 3 and more.
  model_t m       = rule_test::make_model({{0., 4., false}, {0., 3., false}},
                                          {{{{0, 1.}, {1, 1.}}, std::nextafter(7., 0.), inf}});
  result_t second = presolve(m, options);
  GPRS_REQUIRE(gprs_check::carries_model(second.status));
  GPRS_CHECK_EQ(second.postsolve.fixed_cols.size(), (size_t)2);
}
