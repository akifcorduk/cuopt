/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The internal code that the column rules share with bound propagation (src/implied.hpp) and
// with the doubleton equations (src/saved_row.hpp).

#include "../src/implied.hpp"
#include "../src/saved_row.hpp"
#include "harness.hpp"
#include "test_engine_support.hpp"
#include "test_rows_support.hpp"

#include <gprs/state.hpp>

#include <cmath>
#include <vector>

using namespace gprs;
using namespace gprs::engine_test;

namespace {

// The two positions of options_t::rest_error. They differ only where the term of the column is
// the largest of its activity and the error bound of that activity matters
// (own_term_decides), which the tests that say `today` do not reach.
constexpr rest_error_t today     = rest_error_t::with_own_term;
constexpr rest_error_t rest_only = rest_error_t::rest_only;

//   r0:  x0 + 2 x1 - x2        <= 10
//   r1:  x0        + x2 + 4 x3 >= -3
//   x0 in [0, 4], x1 in [0, 10], x2 in [1, inf), x3 in [-2, 2].
model_t two_rows()
{
  return make_model({{1., 2., -1., 0.}, {1., 0., 1., 4.}},
                    {-inf, -3.},
                    {10., inf},
                    {0., 0., 1., -2.},
                    {4., 10., inf, 2.},
                    {0., 0., 0., 0.},
                    {0, 0, 0, 0});
}

}  // namespace

// The rest of an activity is the stored activity less the term of the column, or the stored
// activity when that term is its one infinite term; an infinite term elsewhere gives none.
GPRS_TEST(columns_row_rest)
{
  state_t st(two_rows(), tolerances_t());
  row_rest_t rest;
  // Minimum activity of r0: 0 + 0 - inf. Its one infinite term is that of x2 at slot 2.
  GPRS_CHECK_EQ(st.min_act.inf_count[0], 1);
  GPRS_CHECK(!rest_finite(st.min_act, 0, 0));
  GPRS_CHECK(rest_finite(st.min_act, 0, 2));
  GPRS_CHECK(!row_rest(st, 0, 0, true, rest, inf, today));
  GPRS_CHECK(!row_rest(st, 0, 1, true, rest, inf, today));
  GPRS_REQUIRE(row_rest(st, 0, 2, true, rest, inf, today));
  GPRS_CHECK_EQ(dd_value(rest.sum), 0.);
  GPRS_CHECK_EQ(rest.error, activity_error(st.min_act.updates[0], st.min_act.max_term[0]));
  // Maximum activity of r0: 4 + 20 - 1 = 23, no infinite term.
  GPRS_REQUIRE(row_rest(st, 0, 0, false, rest, inf, today));
  GPRS_CHECK_EQ(dd_value(rest.sum), 19.);
  GPRS_REQUIRE(row_rest(st, 0, 1, false, rest, inf, today));
  GPRS_CHECK_EQ(dd_value(rest.sum), 3.);
  GPRS_REQUIRE(row_rest(st, 0, 2, false, rest, inf, today));
  GPRS_CHECK_EQ(dd_value(rest.sum), 24.);
  GPRS_CHECK_EQ(rest.error, activity_error(st.max_act.updates[0] + 1, st.max_act.max_term[0]));
  // Two infinite terms: none for any entry.
  st.set_col_upper(1, inf);
  st.set_col_lower(2, -inf);
  for (int64_t e = st.csr.begin(0); e < st.csr.end(0); ++e) {
    GPRS_CHECK(!row_rest(st, 0, e, false, rest, inf, today));
  }
  // The term of a fixed column stays in the rest: r1 without x2, which is free by now, is
  // x0 + 4 * 2 with x0 at a bound.
  st.fix_col(3, 2.);
  GPRS_REQUIRE(row_rest(st, 1, st.csr.begin(1) + 1, true, rest, inf, today));
  GPRS_CHECK_EQ(dd_value(rest.sum), 8.);
  GPRS_REQUIRE(row_rest(st, 1, st.csr.begin(1) + 1, false, rest, inf, today));
  GPRS_CHECK_EQ(dd_value(rest.sum), 12.);
}

// candidate() is the bound of bound propagation: side less rest over the coefficient.
GPRS_TEST(columns_candidate)
{
  state_t st(two_rows(), tolerances_t());
  candidate_t k;
  bool guarded = false;
  // The upper side of r0 with its minimum activity gives a candidate to x2 alone, whose term
  // is the infinite one: -x2 <= 10 - 0, so x2 >= -10.
  GPRS_CHECK(!candidate(st, st.tol, 0, 0, true, k, guarded, today));
  GPRS_CHECK(!guarded);
  GPRS_REQUIRE(candidate(st, st.tol, 0, 2, true, k, guarded, today));
  GPRS_CHECK_EQ(k.bound, -10.);
  GPRS_CHECK_EQ(k.a, -1.);
  GPRS_CHECK_EQ(k.side, 10.);
  GPRS_CHECK_EQ(candidate_slack(k), 0.);
  // The lower side of r1 with its maximum activity, which x2 makes infinite: only x2.
  GPRS_CHECK(!candidate(st, st.tol, 1, st.csr.begin(1), false, k, guarded, today));
  GPRS_REQUIRE(candidate(st, st.tol, 1, st.csr.begin(1) + 1, false, k, guarded, today));
  GPRS_CHECK_EQ(k.bound, -3. - 4. - 8.);
  // With x2 <= 5 every column of r1 has one: x3 >= (-3 - 4 - 5) / 4.
  st.set_col_upper(2, 5.);
  GPRS_REQUIRE(candidate(st, st.tol, 1, st.csr.begin(1) + 2, false, k, guarded, today));
  GPRS_CHECK_EQ(k.bound, -3.);
  GPRS_CHECK_EQ(candidate_slack(k), 0.);
  GPRS_CHECK(!guarded);

  // A candidate that the division rounds is moved outward by its slack.
  model_t thirds = make_model({{3., 1.}}, {-inf}, {1.}, {0., 0.}, {1., 1.}, {0., 0.}, {0, 0});
  state_t rounded(thirds, tolerances_t());
  GPRS_REQUIRE(candidate(rounded, rounded.tol, 0, 0, true, k, guarded, today));
  GPRS_CHECK_EQ(k.bound, 1. / 3.);
  GPRS_CHECK(candidate_slack(k) > 0. && candidate_slack(k) < 1e-12);
  tolerances_t tol;
  GPRS_CHECK(candidate_slack(k) < implied_tolerance(tol, k.bound));
  GPRS_CHECK_EQ(implied_tolerance(tol, 0.), 2. * tol.activity_error_share * tol.feasibility);
  GPRS_CHECK_EQ(implied_tolerance(tol, -4.),
                2. * (bound_rounding(4.) + tol.activity_error_share * tol.feasibility));
}

// The band of the implied-bound test (options_t::implied_band): the rounding of the bound,
// eight rounding units of its size, or what two candidates of one bound can differ by, which
// has a share of the tolerance in it. The default is the second, the engine before the option:
// it is held there until milestone M2 of the numerical repair is merged (presolve.hpp).
GPRS_TEST(columns_implied_band)
{
  tolerances_t tol;
  GPRS_CHECK(options_t().implied_band == implied_band_t::tolerance_share);
  for (double bound : {0., 1., -4., 1e-7, 3e19, -5e-324}) {
    double rounding = implied_band(implied_band_t::rounding, tol, bound);
    GPRS_CHECK_EQ(rounding, 8. * rounding_unit * std::fabs(bound));
    GPRS_CHECK_EQ(rounding, 2. * bound_rounding(bound));
    double share = implied_band(implied_band_t::tolerance_share, tol, bound);
    GPRS_CHECK_EQ(share, implied_tolerance(tol, bound));
    GPRS_CHECK(share >= rounding + 1.9e-7);
  }
  // No tolerance enters the band of rounding.
  tol.feasibility          = 1e-3;
  tol.activity_error_share = 1.;
  GPRS_CHECK_EQ(implied_band(implied_band_t::rounding, tol, 1.), 0x1p-50);
  GPRS_CHECK_EQ(implied_band(implied_band_t::tolerance_share, tol, 1.), 2. * (0x1p-51 + 1e-3));
}

// The step that a bound of a continuous column must improve on in bound propagation keeps its
// floor, what two candidates of one bound can differ by (implied_tolerance), in both positions
// of options_t::implied_band: the option is the band of a test of the singleton-column rules,
// and the floor is no band. With tol.implied_bound_step at 0 the floor is the whole step: a
// candidate 1e-7 inside the bound is recorded and is no improvement of the bound, one 3e-7
// inside is.
GPRS_TEST(columns_implied_band_is_no_step_of_bound_propagation)
{
  for (implied_band_t band : {implied_band_t::rounding, implied_band_t::tolerance_share}) {
    rule_test::fixture_t f({{0., 5., false}, {0., 5., false}},
                           {{{{0, 1.}}, -inf, 5. - 1e-7}, {{{1, 1.}}, -inf, 5. - 3e-7}});
    f.opt.implied_band           = band;
    f.opt.tol.implied_bound_step = 0.;
    bound_propagation_t rule;
    GPRS_CHECK_EQ(rule.run(f.st, f.budget, f.ps, f.opt).records, 2);
    GPRS_CHECK_EQ(rule.make_explicit(f.st, f.ps, f.opt).findings, 1);
    GPRS_CHECK_EQ(f.st.col_upper[0], 5.);
    GPRS_CHECK_EQ(f.st.col_upper[1], 5. - 3e-7);
  }
}

// The error guard: a coefficient so small that the error bound of the rest, divided by it,
// would use more than its share of the tolerance. Next to a term of 1e15 that is 1e-12.
GPRS_TEST(columns_candidate_guard)
{
  model_t m = make_model({{1e-12, 1.}}, {-5.}, {inf}, {0., 0.}, {1., 1e15}, {0., 0.}, {0, 0});
  state_t st(m, tolerances_t());
  candidate_t k;
  bool guarded = false;
  GPRS_CHECK(!candidate(st, st.tol, 0, 0, false, k, guarded, today));
  GPRS_CHECK(guarded);
  guarded = false;
  GPRS_REQUIRE(candidate(st, st.tol, 0, 1, false, k, guarded, today));
  GPRS_CHECK(!guarded);
  GPRS_CHECK_EQ(k.bound, -5. - 1e-12);
}

// No bound is derived from a side b with |b| * tol.side_error > tol.feasibility
// (tolerances_t::side_error): the side itself is rounded by more than a bound may be off. Bound
// propagation tests that once per row before it asks for a candidate; candidate() answers a
// column rule for one entry and tests it itself.
GPRS_TEST(columns_candidate_leaves_a_side_beyond_the_size_guard)
{
  tolerances_t tol;
  double limit = tol.feasibility / tol.side_error;
  for (double size : {0.5 * limit, 2. * limit, 1e19}) {
    //   x0 + x1 <= size   and   x0 + x1 >= -size, x1 in [0, 1].
    model_t m = make_model(
      {{1., 1.}, {1., 1.}}, {-inf, -size}, {size, inf}, {-inf, 0.}, {inf, 1.}, {0., 0.}, {0, 0});
    state_t st(m, tol);
    candidate_t k;
    bool guarded  = false;
    bool readable = size <= limit;
    GPRS_CHECK_EQ(candidate(st, tol, 0, 0, true, k, guarded, today), readable);
    if (readable) { GPRS_CHECK_EQ(k.bound, size); }
    GPRS_CHECK_EQ(candidate(st, tol, 1, st.csr.begin(1), false, k, guarded, today), readable);
    if (readable) { GPRS_CHECK_EQ(k.bound, -size - 1.); }
    GPRS_CHECK(!guarded);
    // The sides that are infinite give none either.
    GPRS_CHECK(!candidate(st, tol, 0, 0, false, k, guarded, today));
    GPRS_CHECK(!candidate(st, tol, 1, st.csr.begin(1), true, k, guarded, today));
  }
}

// Where the rest of an activity is finite, candidate() is candidate_of_finite_rest(), which
// bound propagation calls, and both compute on the rest and the error bound of row_rest() for
// the same side, in either position of options_t::rest_error.
GPRS_TEST(columns_candidate_agrees_with_row_rest)
{
  for (rest_error_t mode : {today, rest_only}) {
    state_t st(two_rows(), tolerances_t());
    int32_t compared = 0, refused = 0;
    for (int32_t step = 0; step < 2; ++step) {
      for (int32_t row = 0; row < 2; ++row) {
        for (bool upper_side : {true, false}) {
          double side = upper_side ? st.row_upper[row] : st.row_lower[row];
          if (std::isinf(side)) { continue; }
          const activity_t& act = upper_side ? st.min_act : st.max_act;
          for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
            candidate_t a, b;
            bool guarded_a = false, guarded_b = false;
            row_rest_t rest;
            bool finite = rest_finite(act, row, e);
            GPRS_CHECK_EQ(row_rest(st, row, e, upper_side, rest, side, mode), finite);
            bool has = candidate(st, st.tol, row, e, upper_side, a, guarded_a, mode);
            if (!finite) {
              GPRS_CHECK(!has && !guarded_a);
              ++refused;
              continue;
            }
            GPRS_CHECK_EQ(
              candidate_of_finite_rest(st, st.tol, row, e, upper_side, b, guarded_b, mode), has);
            GPRS_CHECK_EQ(guarded_a, guarded_b);
            GPRS_CHECK_EQ(a.rest.hi, rest.sum.hi);
            GPRS_CHECK_EQ(a.rest.lo, rest.sum.lo);
            GPRS_CHECK_EQ(a.error, rest.error);
            GPRS_CHECK_EQ(b.rest.hi, rest.sum.hi);
            GPRS_CHECK_EQ(b.error, rest.error);
            if (has) { GPRS_CHECK_EQ(a.bound, b.bound); }
            ++compared;
          }
        }
      }
      // The second time without an infinite term.
      if (step == 0) { st.set_col_upper(2, 5.); }
    }
    GPRS_CHECK_EQ(compared, 2 + 6);
    GPRS_CHECK_EQ(refused, 4);
  }
}

// rest_error_t::rest_only: x0 + x1 + x2 <= 7 with x0 >= -3e19, x1 in [1, 3], x2 in [2, 5].
// The minimum activity is -3e19 + 3, and its error bound counts the term of x0: 1.5e-12 after
// four updates. The rest that bounds x0 is 1 + 2, two terms of at most 2. With with_own_term
// it is the stored activity less the term with the error bound of the activity; with rest_only
// it is summed by itself, since the term of x0 is the largest of the activity and that error
// bound is above the rounding of the candidate 4. The candidate of x1 keeps the error bound of
// the activity in both positions: its rest holds the term of 3e19.
GPRS_TEST(columns_rest_without_the_own_term)
{
  model_t m = make_model(
    {{1., 1., 1.}}, {-inf}, {7.}, {-3e19, 1., 2.}, {10., 3., 5.}, {0., 0., 0.}, {0, 0, 0});
  state_t st(m, tolerances_t());
  double stored = activity_error(st.min_act.updates[0] + 1, 3e19);
  GPRS_CHECK(stored > 1e-12);
  for (rest_error_t mode : {today, rest_only}) {
    candidate_t k;
    bool guarded = false;
    GPRS_REQUIRE(candidate(st, st.tol, 0, 0, true, k, guarded, mode));
    GPRS_CHECK_EQ(k.bound, 4.);
    GPRS_CHECK_EQ(dd_value(k.rest), 3.);
    GPRS_CHECK_EQ(k.error, mode == today ? stored : activity_error(2, 2.));
    row_rest_t rest;
    GPRS_REQUIRE(row_rest(st, 0, 0, true, rest, 7., mode));
    GPRS_CHECK_EQ(rest.sum.hi, k.rest.hi);
    GPRS_CHECK_EQ(rest.sum.lo, k.rest.lo);
    GPRS_CHECK_EQ(rest.error, k.error);
    // A caller that reads the range and no side gets the stored activity less the term.
    GPRS_REQUIRE(row_rest(st, 0, 0, true, rest, inf, mode));
    GPRS_CHECK_EQ(rest.error, stored);
    GPRS_REQUIRE(candidate(st, st.tol, 0, 1, true, k, guarded, mode));
    GPRS_CHECK_EQ(k.error, stored);
    GPRS_CHECK(!guarded);
  }
  // Its own sum, to the bit: the terms of the other entries in the lanes of a fresh sum.
  rest_sum_t alone = sum_rest(st, 0, 0, true);
  GPRS_CHECK_EQ(alone.sum.hi, 3.);
  GPRS_CHECK_EQ(alone.sum.lo, 0.);
  GPRS_CHECK_EQ(alone.terms, 2u);
  GPRS_CHECK_EQ(alone.max_term, 2.);

  // The guard of the candidate reads that error bound: with the coefficient 2^-20 and a term
  // of 2^66 the error bound of the activity, 3.6e-12, is above a tenth of the tolerance times
  // the coefficient, and the candidate is dropped. The rest alone gives it: 4 * 2^20.
  model_t small = make_model(
    {{0x1p-20, 1., 1.}}, {-inf}, {7.}, {-0x1p86, 1., 2.}, {10., 3., 5.}, {0., 0., 0.}, {0, 0, 0});
  state_t guarded_state(small, tolerances_t());
  candidate_t k;
  bool guarded = false;
  GPRS_CHECK(!candidate(guarded_state, guarded_state.tol, 0, 0, true, k, guarded, today));
  GPRS_CHECK(guarded);
  guarded = false;
  GPRS_REQUIRE(candidate(guarded_state, guarded_state.tol, 0, 0, true, k, guarded, rest_only));
  GPRS_CHECK(!guarded);
  GPRS_CHECK_EQ(k.bound, 0x1p22);
  GPRS_CHECK_EQ(candidate_slack(k), 0.);
}

// sum_rest adds the other terms in the lanes of a fresh sum of the activity with the term of
// the entry left out. Where that term is zero, the fresh sum of the state holds the same
// lanes: the two agree bit for bit, for rows of every lane count and at every entry, for the
// minimum activity and for the maximum activity (the second by the review of the milestone:
// a wrong engine that summed the rest of a maximum activity over the bounds of the minimum
// one was caught by generated models only).
GPRS_TEST(columns_rest_sum_is_a_fresh_sum_without_the_term)
{
  rng_t rng(11);
  auto real       = [&rng] { return (rng.next() >> 11) * 0x1p-53; };
  int32_t checked = 0, rounded = 0, apart = 0;
  for (bool minimum : {true, false}) {
    for (int32_t n : {1, 2, 3, 4, 5, 9, 17, 40, 64, 65, 130, 300}) {
      for (int32_t at : {0, n / 3, n - 1}) {
        std::vector<double> row(n), lower(n), upper(n), cost(n, 0.);
        std::vector<uint8_t> type(n, 0);
        for (int32_t j = 0; j < n; ++j) {
          row[j]   = (rng.chance(0.5) ? 1. : -1.) * (0.1 + real());
          lower[j] = 1e6 * real() - 3e5;
          upper[j] = lower[j] + 1. + 1e3 * real();
        }
        // The term of the entry in the activity that is read is a * 0.
        row[at]   = 0.7;
        lower[at] = minimum ? 0. : -5.;
        upper[at] = minimum ? 5. : 0.;
        model_t m = make_model({row}, {-inf}, {1.}, lower, upper, cost, type);
        state_t st(m, tolerances_t());
        const activity_t& act = minimum ? st.min_act : st.max_act;
        rest_sum_t rest       = sum_rest(st, 0, st.csr.begin(0) + at, minimum);
        GPRS_CHECK_EQ(rest.sum.hi, act.hi[0]);
        GPRS_CHECK_EQ(rest.sum.lo, act.lo[0]);
        GPRS_CHECK_EQ(rest.terms, (uint32_t)(n - 1));
        GPRS_CHECK_EQ(rest.max_term, act.max_term[0]);
        rounded += rest.sum.lo != 0.;
        apart += n > 1 && st.min_act.hi[0] != st.max_act.hi[0];
        ++checked;
      }
    }
  }
  GPRS_CHECK_EQ(checked, 72);
  // The sums are rounded, so their order shows, and the two activities are not one.
  GPRS_CHECK(rounded > 50);
  GPRS_CHECK_EQ(apart, 66);
}

// scan_row visits the free entries in storage order and sums the terms of the fixed columns;
// save_row keeps what its predicate accepts, with the sides less those terms.
GPRS_TEST(columns_saved_row)
{
  //   r0:  2 x0 + 3 x1 - x2 + 5 x3 in [-4, 20]
  //   r1:    x0             +   x3 <= 7
  model_t m = make_model({{2., 3., -1., 5.}, {1., 0., 0., 1.}},
                         {-4., -inf},
                         {20., 7.},
                         {0., 0., 0., 0.},
                         {4., 4., 4., 4.},
                         {0., 0., 0., 0.},
                         {0, 0, 0, 0});
  state_t st(m, tolerances_t());
  std::vector<int32_t> cols;
  std::vector<double> values;
  auto collect = [&](int32_t col, double value) {
    cols.push_back(col);
    values.push_back(value);
  };
  dd_t fixed = scan_row(st, 0, collect);
  GPRS_CHECK(cols == std::vector<int32_t>({0, 1, 2, 3}));
  GPRS_CHECK(values == std::vector<double>({2., 3., -1., 5.}));
  GPRS_CHECK_EQ(dd_value(fixed), 0.);

  st.fix_col(1, 2.);
  st.fix_col(2, 0.5);
  cols.clear();
  values.clear();
  fixed = scan_row(st, 0, collect);
  GPRS_CHECK(cols == std::vector<int32_t>({0, 3}));
  GPRS_CHECK(values == std::vector<double>({2., 5.}));
  GPRS_CHECK_EQ(dd_value(fixed), 3. * 2. - 0.5);
  GPRS_CHECK_EQ(free_side(20., fixed), 14.5);
  GPRS_CHECK_EQ(free_side(-4., fixed), -9.5);
  GPRS_CHECK_EQ(free_side(inf, fixed), inf);
  GPRS_CHECK_EQ(free_side(-inf, fixed), -inf);

  row_pool_t pool;
  saved_row_t all = save_row(st, 0, pool, [](int32_t) { return true; });
  GPRS_CHECK_EQ(all.row, 0);
  GPRS_CHECK_EQ(all.lower, -9.5);
  GPRS_CHECK_EQ(all.upper, 14.5);
  GPRS_CHECK_EQ(all.begin, 0);
  GPRS_CHECK_EQ(all.end, 2);
  // A second row goes behind the first, here without its column 3.
  saved_row_t part = save_row(st, 1, pool, [](int32_t col) { return col != 3; });
  GPRS_CHECK_EQ(part.row, 1);
  GPRS_CHECK_EQ(part.lower, -inf);
  GPRS_CHECK_EQ(part.upper, 7.);
  GPRS_CHECK_EQ(part.begin, 2);
  GPRS_CHECK_EQ(part.end, 3);
  GPRS_CHECK(pool.col == std::vector<int32_t>({0, 3, 0}));
  GPRS_CHECK(pool.value == std::vector<double>({2., 5., 1.}));

  // Storage order, not column order: the entry of x3 in r0 becomes one of x1, in its slot.
  state_t moved(m, tolerances_t());
  moved.delete_entry(moved.find_entry(0, 1));
  moved.move_entry(moved.find_entry(0, 3), 1, 7.);
  cols.clear();
  values.clear();
  scan_row(moved, 0, collect);
  GPRS_CHECK(cols == std::vector<int32_t>({0, 2, 1}));
  GPRS_CHECK(values == std::vector<double>({2., -1., 7.}));

  // A column fixed at a huge value: the side of the free part is one double, and holds
  // nothing of the side it was.
  model_t huge = make_model({{1., 1.}}, {3.}, {3.}, {0., 0.}, {1., 1e20}, {0., 0.}, {0, 0});
  state_t swallowed(huge, tolerances_t());
  swallowed.fix_col(1, 1e20);
  pool          = row_pool_t();
  saved_row_t s = save_row(swallowed, 0, pool, [](int32_t) { return true; });
  GPRS_CHECK_EQ(s.lower, -1e20);
  GPRS_CHECK_EQ(s.upper, -1e20);
  GPRS_CHECK(std::fabs(s.upper) * swallowed.tol.side_error > swallowed.tol.feasibility);
}
