/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The postsolve part of the structure check (check/structure_check.hpp) on an integer forcing
// column whose value hangs on the rounding of its row: the undo rounds the value that the
// saved row leaves the column, the check rounds the value that the composed row leaves it,
// and the two sums are not one sum.
//
// Where the sums come apart. Row tightening divides an integer row by the common factor of
// its free coefficients while the row still holds the entries of fixed columns:
// 3 k - 3 a - z - 2 w <= -1 with z = w = 1 fixed becomes k - a - fl(1/3) z - fl(2/3) w <= -1.
// The free part is k - a <= 0, and what the stored numbers say is k - a <= -2^-54: the terms
// of the fixed columns are -(1 - 2^-54) as they are stored. The forcing column k leaves with
// the saved row "-a <= -2^-54". Read as it is, that row leaves k the value -1 at a = 0; the
// band of the undo is 8 rounding units of the side and the term of a, which are 2^-54 and 0.
// A record that follows can give `a` a constant: a = -3 b - 3. The check composes the saved
// row with it into 3 b + k <= -3, in which the 2^-54 is lost, and at b = -1 that row leaves k
// the value 0. Both values are right: k is free to go down and costs nothing.
// The models are those of two results of a campaign with singleton_cols_early (seeds
// 2000296343710 and 2000233967891), shrunk, and two that reach the same at the defaults.

#include "test_columns_support.hpp"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace gprs;
using columns_test::binary;
using columns_test::call_t;
using columns_test::silent;
using rule_test::col_t;
using rule_test::row_t;

namespace {

const col_t free_integer{-inf, inf, true};
const col_t to_three{0., 3., true};

struct forcing_t {
  const col_from_rows_record_t* record = nullptr;
  size_t position                      = 0;
};

// The one forcing record of the stack and its place in the order.
forcing_t forcing_record(const postsolve_t& ps)
{
  forcing_t found;
  size_t from_rows = 0;
  int32_t count    = 0;
  for (size_t k = 0; k < ps.order.size(); ++k) {
    if (ps.order[k] != record_kind_t::col_from_rows) { continue; }
    const col_from_rows_record_t& r = ps.col_from_rows[from_rows++];
    if (r.kind == col_from_rows_kind_t::forcing) {
      found = forcing_t{&r, k};
      ++count;
    }
  }
  GPRS_CHECK_EQ(count, 1);
  return found;
}

// An alias record follows the position.
bool alias_after(const postsolve_t& ps, size_t position)
{
  for (size_t k = position + 1; k < ps.order.size(); ++k) {
    if (ps.order[k] == record_kind_t::alias) { return true; }
  }
  return false;
}

// The reduced point with the given values of the columns that are left, named by their
// original index; 0 for the others.
std::vector<double> reduced_point(const result_t& r,
                                  const std::vector<std::pair<int32_t, double>>& left)
{
  std::vector<double> reduced(r.reduced.ncols, 0.);
  for (const auto& value : left) {
    bool found = false;
    for (int32_t k = 0; k < r.reduced.ncols; ++k) {
      if (r.postsolve.col_origin[k] == value.first) {
        reduced[k] = value.second;
        found      = true;
      }
    }
    GPRS_CHECK(found);
  }
  return reduced;
}

// The point of the model that the stack gives for that reduced point.
std::vector<double> postsolved(const result_t& r,
                               const std::vector<std::pair<int32_t, double>>& left)
{
  std::vector<double> x;
  r.postsolve.postsolve(reduced_point(r, left), x);
  return x;
}

bool feasible(const model_t& m, const std::vector<double>& x)
{
  return point_feasible(check_point(m, x), tolerances_t());
}

// The result has one forcing record, of column `col`, with one saved row whose side is the
// residue, and an alias record after it.
void check_residue(const result_t& r, int32_t col, double residue)
{
  const postsolve_t& ps = r.postsolve;
  forcing_t f           = forcing_record(ps);
  GPRS_REQUIRE(f.record != nullptr);
  GPRS_CHECK_EQ(ps.record_cols[f.record->cols_begin].col, col);
  GPRS_CHECK_EQ(f.record->rows_end - f.record->rows_begin, 1);
  GPRS_CHECK_EQ(ps.saved_rows[f.record->rows_begin].upper, residue);
  GPRS_CHECK(alias_after(ps, f.position));
}

}  // namespace

// Seed 2000296343710 of the campaign, shrunk. With the singleton columns as the first phase
// the forcing column k leaves before the doubleton equation a + 3 b = -3 is substituted. At
// b = -1 (a = 0) the undo gives k = -1 and the composed row 0; both points are feasible.
GPRS_TEST(e2e_forcing_side_residue_before_an_alias_early_phase)
{
  constexpr int32_t k = 0, a = 1, c = 2, b = 5;
  model_t m =
    rule_test::make_model({free_integer, to_three, free_integer, binary, binary, free_integer},
                          {{{{a, 1.}, {c, 1.}}, 0., 1.},
                           {{{k, 3.}, {a, -3.}, {3, -1.}, {4, -2.}}, -inf, -1.},
                           {{{a, 1.}, {b, 3.}}, -3., -3.}});
  options_t o;
  o.singleton_cols_early = true;
  result_t r             = presolve(m, o);
  GPRS_REQUIRE(r.status == status_t::reduced);
  check_residue(r, k, -0x1p-54);
  std::vector<double> x = postsolved(r, {{c, 1.}, {b, -1.}});
  GPRS_CHECK_EQ(x[a], 0.);
  GPRS_CHECK_EQ(x[k], -1.);
  GPRS_CHECK(feasible(m, x));
  x[k] = 0.;
  GPRS_CHECK(feasible(m, x));
  GPRS_CHECK(silent(gprs_check::structure_check(m, r, o)));
  // At the defaults the equation is substituted first, and the saved row holds the constant.
  result_t late = presolve(m, options_t());
  GPRS_CHECK_EQ(postsolved(late, {{c, 1.}, {b, -1.}})[k], 0.);
  GPRS_CHECK(silent(gprs_check::structure_check(m, late, options_t())));
}

// Which values of postsolve() the second computation lets stand, on the model above: `given`
// is the value of k in the point that is handed to the replay as that of postsolve().
// At b = -1 the rule gives -1 on the saved row and the composed row gives 0: both stand, and
// -2 and 1 do not. At b = -2 both give 3, and the value 2 is one that the composed row could
// round to (3 less the rounding of the two sums is below 3) but not the rule on the saved row:
// an undo that stops a unit short does not stand.
GPRS_TEST(e2e_forcing_value_of_the_rule_stands_and_no_other)
{
  constexpr int32_t k = 0, a = 1, c = 2, b = 5;
  model_t m =
    rule_test::make_model({free_integer, to_three, free_integer, binary, binary, free_integer},
                          {{{{a, 1.}, {c, 1.}}, 0., 1.},
                           {{{k, 3.}, {a, -3.}, {3, -1.}, {4, -2.}}, -inf, -1.},
                           {{{a, 1.}, {b, 3.}}, -3., -3.}});
  options_t o;
  o.singleton_cols_early = true;
  result_t r             = presolve(m, o);
  GPRS_REQUIRE(r.status == status_t::reduced);
  gprs_check::system_t sys;
  std::string error;
  GPRS_REQUIRE(gprs_check::compose_records(m, r, false, false, false, sys, error));
  int32_t own = sys.map[k].root;
  GPRS_REQUIRE(own >= sys.reduced_cols);
  // The value of the variable of k in the replay when postsolve() is said to have given `given`.
  auto replayed = [&](double at_b, double given) {
    std::vector<double> point = reduced_point(r, {{c, 1.}, {b, at_b}}), x;
    r.postsolve.postsolve(point, x);
    x[k] = given;
    gprs_check::replay_t at;
    gprs_check::replay(r, sys, point, at, &x);
    return at.value[own];
  };
  GPRS_CHECK_EQ(postsolved(r, {{c, 1.}, {b, -1.}})[k], -1.);
  GPRS_CHECK_EQ(replayed(-1., -1.), -1.);
  GPRS_CHECK_EQ(replayed(-1., 0.), 0.);
  GPRS_CHECK_EQ(replayed(-1., -2.), 0.);
  GPRS_CHECK_EQ(replayed(-1., 1.), 0.);
  GPRS_CHECK_EQ(replayed(-1., -0.5), 0.);
  GPRS_CHECK_EQ(postsolved(r, {{c, 1.}, {b, -2.}})[k], 3.);
  GPRS_CHECK_EQ(replayed(-2., 3.), 3.);
  GPRS_CHECK_EQ(replayed(-2., 2.), 3.);
  GPRS_CHECK_EQ(replayed(-2., 4.), 3.);
}

// Seed 2000233967891, shrunk. The column that the saved row names becomes a constant (an alias
// whose rep is fixed in the next round), so the composed row keeps the side -2^-53 and the two
// computations differ in their bands alone: that of the check counts the 24 that the constant
// 2 * 6 - 12 is made of.
GPRS_TEST(e2e_forcing_side_residue_before_a_constant_early_phase)
{
  constexpr int32_t a = 2, k = 3;
  model_t m = rule_test::make_model({free_integer, to_three, {0., 2., true}, free_integer},
                                    {{{{0, -2.}, {a, 1.}}, -12., inf},
                                     {{{0, -2.}, {a, 1.}}, -inf, -12.},
                                     {{{1, -2.}, {a, -3.}, {k, 3.}}, -inf, -4.}});
  options_t o;
  o.singleton_cols_early = true;
  result_t r             = presolve(m, o);
  GPRS_REQUIRE(r.status == status_t::reduced_to_empty);
  check_residue(r, k, -0x1p-53);
  std::vector<double> x = postsolved(r, {});
  GPRS_CHECK_EQ(x[a], 0.);
  GPRS_CHECK_EQ(x[k], -1.);
  GPRS_CHECK(feasible(m, x));
  x[k] = 0.;
  GPRS_CHECK(feasible(m, x));
  GPRS_CHECK(silent(gprs_check::structure_check(m, r, o)));
}

// The same at the defaults. The rows a + 3 b - t >= -3 and a + 3 b <= -3 are no equation
// while t is free; t is held down by the row of k alone, so it is fixed at 0 in the round
// after k left, the two rows are merged into an equation, and `a` is substituted after the
// forcing record.
GPRS_TEST(e2e_forcing_side_residue_before_an_alias_at_the_defaults)
{
  constexpr int32_t k = 0, a = 1, c = 2, b = 5, t = 6;
  model_t m = rule_test::make_model(
    {free_integer, to_three, free_integer, binary, binary, free_integer, binary},
    {{{{a, 1.}, {c, 1.}}, 0., 1.},
     {{{k, 3.}, {a, -3.}, {3, -1.}, {4, -2.}, {t, -3.}}, -inf, -1.},
     {{{a, 1.}, {b, 3.}, {t, -1.}}, -3., inf},
     {{{a, 1.}, {b, 3.}}, -inf, -3.}});
  m.cost[t] = 1.;
  options_t o;
  result_t r = presolve(m, o);
  GPRS_REQUIRE(r.status == status_t::reduced);
  check_residue(r, k, -0x1p-54);
  std::vector<double> x = postsolved(r, {{c, 1.}, {b, -1.}});
  GPRS_CHECK_EQ(x[a], 0.);
  GPRS_CHECK_EQ(x[t], 0.);
  GPRS_CHECK_EQ(x[k], -1.);
  GPRS_CHECK(feasible(m, x));
  x[k] = 0.;
  GPRS_CHECK(feasible(m, x));
  GPRS_CHECK(silent(gprs_check::structure_check(m, r, o)));
}

// The other way round, at the defaults: the saved row "-a + d <= -2^-54" and then d = a. At
// a = d = 1 the undo sums two terms of size 1, its band takes the value as 0, and k = 0. The
// composed row has no entry left, its band is that of the side alone, and it leaves k the
// value -1. The band of the undo is the wider one here.
GPRS_TEST(e2e_forcing_band_of_the_undo_is_the_wider_one)
{
  constexpr int32_t k = 0, a = 1, d = 2, c = 5, t = 6;
  model_t m =
    rule_test::make_model({free_integer, to_three, to_three, binary, binary, free_integer, binary},
                          {{{{k, 3.}, {a, -3.}, {d, 3.}, {3, -1.}, {4, -2.}, {t, -3.}}, -inf, -1.},
                           {{{a, 1.}, {d, -1.}, {t, -1.}}, 0., inf},
                           {{{a, 1.}, {d, -1.}}, -inf, 0.},
                           {{{a, 1.}, {d, 1.}, {c, 1.}}, 0., 2.}});
  m.cost[t] = 1.;
  for (bool early : {false, true}) {
    options_t o;
    o.singleton_cols_early = early;
    result_t r             = presolve(m, o);
    GPRS_REQUIRE(r.status == status_t::reduced);
    check_residue(r, k, -0x1p-54);
    std::vector<double> x = postsolved(r, {{a, 1.}, {c, 0.}});
    GPRS_CHECK_EQ(x[d], 1.);
    GPRS_CHECK_EQ(x[k], 0.);
    GPRS_CHECK(feasible(m, x));
    x[k] = -1.;
    GPRS_CHECK(feasible(m, x));
    GPRS_CHECK(silent(gprs_check::structure_check(m, r, o)));
  }
}

// The second condition alone, added by the review: the value of postsolve() stands only where
// the composed computation can reach it within the rounding of the two. On the first model a
// point is handed to the replay in which `a` is 1 where the records give 0, and k is 1, the
// value of the rule on the saved row "-a <= -2^-54" at that `a`. The first condition holds
// and the value does not stand: the composed row leaves k the value 0 there.
GPRS_TEST(e2e_forcing_value_of_the_rule_at_other_values_does_not_stand)
{
  constexpr int32_t k = 0, a = 1, c = 2, b = 5;
  model_t m =
    rule_test::make_model({free_integer, to_three, free_integer, binary, binary, free_integer},
                          {{{{a, 1.}, {c, 1.}}, 0., 1.},
                           {{{k, 3.}, {a, -3.}, {3, -1.}, {4, -2.}}, -inf, -1.},
                           {{{a, 1.}, {b, 3.}}, -3., -3.}});
  options_t o;
  o.singleton_cols_early = true;
  result_t r             = presolve(m, o);
  GPRS_REQUIRE(r.status == status_t::reduced);
  forcing_t f = forcing_record(r.postsolve);
  GPRS_REQUIRE(f.record != nullptr);
  gprs_check::system_t sys;
  std::string error;
  GPRS_REQUIRE(gprs_check::compose_records(m, r, false, false, false, sys, error));
  int32_t own = sys.map[k].root;
  GPRS_REQUIRE(own >= sys.reduced_cols);
  std::vector<double> point = reduced_point(r, {{c, 1.}, {b, -1.}}), x;
  r.postsolve.postsolve(point, x);
  GPRS_CHECK_EQ(x[a], 0.);
  GPRS_CHECK_EQ(x[k], -1.);
  x[a] = 1.;
  x[k] = 1.;
  GPRS_CHECK_EQ(gprs_check::stored_forcing_value(r.postsolve, *f.record, x), 1.);
  gprs_check::replay_t at;
  gprs_check::replay(r, sys, point, at, &x);
  GPRS_CHECK_EQ(at.value[own], 0.);
}

// The mirror, added by the review: a column that is free to go up. 3 k + 3 a + z + 2 w >= 1
// with z = w = 1 fixed is k + a >= 0, stored as k + a >= 2^-54. At b = -1 (a = 0) the undo
// rounds the value 2^-54 up to 1 and the composed row -3 b + k >= 3 leaves 0. Both are
// feasible. One unit beyond the rule does not stand, and neither does a value below the row.
GPRS_TEST(e2e_forcing_side_residue_of_a_column_that_is_free_to_go_up)
{
  constexpr int32_t k = 0, a = 1, c = 2, b = 5;
  model_t m =
    rule_test::make_model({free_integer, to_three, free_integer, binary, binary, free_integer},
                          {{{{a, 1.}, {c, 1.}}, 0., 1.},
                           {{{k, 3.}, {a, 3.}, {3, 1.}, {4, 2.}}, 1., inf},
                           {{{a, 1.}, {b, 3.}}, -3., -3.}});
  options_t o;
  o.singleton_cols_early = true;
  result_t r             = presolve(m, o);
  GPRS_REQUIRE(r.status == status_t::reduced);
  const postsolve_t& ps = r.postsolve;
  forcing_t f           = forcing_record(ps);
  GPRS_REQUIRE(f.record != nullptr);
  GPRS_CHECK_EQ(ps.record_cols[f.record->cols_begin].col, k);
  GPRS_CHECK_EQ(ps.record_cols[f.record->cols_begin].upper, inf);
  GPRS_CHECK_EQ(f.record->rows_end - f.record->rows_begin, 1);
  GPRS_CHECK_EQ(ps.saved_rows[f.record->rows_begin].lower, 0x1p-54);
  GPRS_CHECK(alias_after(ps, f.position));
  std::vector<double> x = postsolved(r, {{c, 1.}, {b, -1.}});
  GPRS_CHECK_EQ(x[a], 0.);
  GPRS_CHECK_EQ(x[k], 1.);
  GPRS_CHECK(feasible(m, x));
  x[k] = 0.;
  GPRS_CHECK(feasible(m, x));
  x[k] = -1.;
  GPRS_CHECK(!feasible(m, x));
  GPRS_CHECK(silent(gprs_check::structure_check(m, r, o)));

  gprs_check::system_t sys;
  std::string error;
  GPRS_REQUIRE(gprs_check::compose_records(m, r, false, false, false, sys, error));
  int32_t own = sys.map[k].root;
  GPRS_REQUIRE(own >= sys.reduced_cols);
  auto replayed = [&](double at_b, double given) {
    std::vector<double> point = reduced_point(r, {{c, 1.}, {b, at_b}}), z;
    r.postsolve.postsolve(point, z);
    z[k] = given;
    gprs_check::replay_t at;
    gprs_check::replay(r, sys, point, at, &z);
    return at.value[own];
  };
  GPRS_CHECK_EQ(replayed(-1., 1.), 1.);
  GPRS_CHECK_EQ(replayed(-1., 0.), 0.);
  GPRS_CHECK_EQ(replayed(-1., 2.), 0.);
  GPRS_CHECK_EQ(replayed(-1., -1.), 0.);
  GPRS_CHECK_EQ(postsolved(r, {{c, 1.}, {b, -2.}})[k], -3.);
  GPRS_CHECK_EQ(replayed(-2., -3.), -3.);
  GPRS_CHECK_EQ(replayed(-2., -2.), -3.);
  GPRS_CHECK_EQ(replayed(-2., -4.), -3.);
}

// Two rows of one forcing column, added by the review: the row k - e <= 0, with e = -3 b - 3
// from an equation of its own, and after it the residue row of the first model. The column
// leaves with both rows; e then leaves as a free singleton column and `a` as an alias. At
// b = -1 both rows leave k the value 0 in the composed computation; as they are stored the
// first leaves 0 and the second -2^-54, and the undo takes the smaller one: k = -1. The rule
// read from the first saved row alone would say 0.
GPRS_TEST(e2e_forcing_side_residue_in_the_second_of_two_rows)
{
  constexpr int32_t k = 0, a = 1, c = 2, b = 5, e = 6;
  model_t m = rule_test::make_model(
    {free_integer, to_three, free_integer, binary, binary, free_integer, to_three},
    {{{{a, 1.}, {c, 1.}}, 0., 1.},
     {{{k, 1.}, {e, -1.}}, -inf, 0.},
     {{{k, 3.}, {a, -3.}, {3, -1.}, {4, -2.}}, -inf, -1.},
     {{{a, 1.}, {b, 3.}}, -3., -3.},
     {{{b, 3.}, {e, 1.}}, -3., -3.}});
  options_t o;
  o.singleton_cols_early = true;
  result_t r             = presolve(m, o);
  GPRS_REQUIRE(r.status == status_t::reduced);
  const postsolve_t& ps = r.postsolve;
  forcing_t f           = forcing_record(ps);
  GPRS_REQUIRE(f.record != nullptr);
  GPRS_CHECK_EQ(ps.record_cols[f.record->cols_begin].col, k);
  GPRS_REQUIRE(f.record->rows_end - f.record->rows_begin == 2);
  GPRS_CHECK_EQ(ps.saved_rows[f.record->rows_begin].upper, 0.);
  GPRS_CHECK_EQ(ps.saved_rows[f.record->rows_begin + 1].upper, -0x1p-54);
  GPRS_CHECK(alias_after(ps, f.position));
  std::vector<double> x = postsolved(r, {{c, 1.}, {b, -1.}});
  GPRS_CHECK_EQ(x[a], 0.);
  GPRS_CHECK_EQ(x[e], 0.);
  GPRS_CHECK_EQ(x[k], -1.);
  GPRS_CHECK(feasible(m, x));
  x[k] = 0.;
  GPRS_CHECK(feasible(m, x));
  x[k] = 1.;
  GPRS_CHECK(!feasible(m, x));
  GPRS_CHECK(silent(gprs_check::structure_check(m, r, o)));

  gprs_check::system_t sys;
  std::string error;
  GPRS_REQUIRE(gprs_check::compose_records(m, r, false, false, false, sys, error));
  int32_t own = sys.map[k].root;
  GPRS_REQUIRE(own >= sys.reduced_cols);
  auto replayed = [&](double at_b, double given) {
    std::vector<double> point = reduced_point(r, {{c, 1.}, {b, at_b}}), z;
    r.postsolve.postsolve(point, z);
    z[k] = given;
    gprs_check::replay_t at;
    gprs_check::replay(r, sys, point, at, &z);
    return at.value[own];
  };
  GPRS_CHECK_EQ(replayed(-1., -1.), -1.);
  GPRS_CHECK_EQ(replayed(-1., 0.), 0.);
  GPRS_CHECK_EQ(replayed(-1., -2.), 0.);
  GPRS_CHECK_EQ(replayed(-1., 1.), 0.);
  GPRS_CHECK_EQ(postsolved(r, {{c, 1.}, {b, -2.}})[k], 3.);
  GPRS_CHECK_EQ(replayed(-2., 3.), 3.);
  GPRS_CHECK_EQ(replayed(-2., 2.), 3.);
}

// A generated model at the default options, added by the review (gprs_fuzz with --columns,
// profile open_ends, integer line columns and forcing columns drawn more often, seed
// 5400002342511 of the review's run). The forcing column x6 is free to go up and leaves with
// two rows: 3 x0 (+ 2 x6) >= 0 and -x0 (- x6) <= -2^-53. The second is x0 + x6 >= 0 in the
// model: -3 x0 - 2 x2 - 3 x6 <= -6 was divided by 3 next to the fixed x2 = 3. Afterwards
// x0 = -2 x3 + 4 and x3 = 2, so x0 = 0. The undo gives x6 = 1 and the composed rows 0. Both
// are feasible, and -1 is not.
GPRS_TEST(e2e_forcing_side_residue_at_the_defaults_in_a_generated_model)
{
  const col_t fixed_three{3., 3., true};
  model_t m          = rule_test::make_model({{0., 3., true},
                                              {0., 2., true},
                                              fixed_three,
                                              {-1., 2., true},
                                              {2., 3., true},
                                              {-3., inf, true},
                                              free_integer,
                                              {-inf, 4., true}},
                                             {{{{1, 2.}, {2, -2.}, {4, 1.}, {5, 3.}}, -inf, -9.},
                                              {{{0, 3.}, {3, 2.}, {7, 2.}}, 12., 12.},
                                              {{{0, 3.}, {2, 2.}, {6, 2.}}, 6., inf},
                                              {{{0, -3.}, {2, -2.}, {6, -3.}}, -inf, -6.},
                                              {{{2, 1.}, {3, -2.}, {7, 1.}}, 3., 3.}});
  m.cost             = {3., -2., -3., -2., 0., 0., 0., 0.};
  m.objective_offset = -11.;
  options_t o;
  result_t r = presolve(m, o);
  GPRS_REQUIRE(r.status == status_t::reduced_to_empty);
  const postsolve_t& ps = r.postsolve;
  forcing_t f           = forcing_record(ps);
  GPRS_REQUIRE(f.record != nullptr);
  GPRS_CHECK_EQ(ps.record_cols[f.record->cols_begin].col, 6);
  GPRS_CHECK_EQ(ps.record_cols[f.record->cols_begin].upper, inf);
  GPRS_REQUIRE(f.record->rows_end - f.record->rows_begin == 2);
  GPRS_CHECK_EQ(ps.saved_rows[f.record->rows_begin].lower, 0.);
  GPRS_CHECK_EQ(ps.saved_rows[f.record->rows_begin + 1].upper, -0x1p-53);
  GPRS_CHECK(alias_after(ps, f.position));
  std::vector<double> x = postsolved(r, {});
  GPRS_CHECK_EQ(x[0], 0.);
  GPRS_CHECK_EQ(x[6], 1.);
  GPRS_CHECK(feasible(m, x));
  x[6] = 0.;
  GPRS_CHECK(feasible(m, x));
  x[6] = -1.;
  GPRS_CHECK(!feasible(m, x));
  GPRS_CHECK(silent(gprs_check::structure_check(m, r, o)));
}

// What the check must still see: a value that is past its row by more than the rounding of
// the two computations. k + y <= 1e8 and the upper bound 49999999.00000105 of y, which is one
// of the points of the check: the row leaves k the value 50000000.99999895, 63 rounding units
// of its terms below 50000001, and k = 50000000. An undo that takes 64 units where the stack
// says 8 (the wrong engine fc_band_wide) gives 50000001, misses the row by 1.05e-6 and fails
// here. A stack that names a band above 8 is no stack of the engine.
GPRS_TEST(e2e_forcing_value_past_the_rounding_of_its_row_fails)
{
  double y                = 49999999.00000105;
  std::vector<row_t> rows = {{{{0, 1.}, {1, 1.}}, -inf, 1e8}, {{{1, 1.}, {2, 1.}}, 3., inf}};
  call_t c({{-inf, 1e9, true}, {0., y, false}, binary}, rows, {0., 1., 1.});
  c.opt.sub_enabled[sub_rule::free_singleton]      = false;
  c.opt.sub_enabled[sub_rule::free_singleton_dual] = false;
  c.opt.sub_enabled[sub_rule::zero_cost_singleton] = false;
  c.run();
  GPRS_CHECK_EQ(c.result.sub_findings[sub_rule::forcing_column], 1);
  GPRS_CHECK_EQ(c.postsolved({{1, y}, {2, 1.}})[0], 50000000.);
  gprs_check::structure_report_t s = c.structure();
  GPRS_CHECK(silent(s));
  GPRS_CHECK_EQ(s.postsolve_failures, 0);
  for (double units : {0., 4.}) {
    c.ps.forcing_rounding_units = units;
    GPRS_CHECK(silent(c.structure()));
  }
  for (double units : {-1., 8.5, 64., inf, std::nan("")}) {
    c.ps.forcing_rounding_units = units;
    GPRS_CHECK(!c.structure().stack_error.empty());
  }
}

// Between the band and the window, added by the review. k + y <= 1e8 with the upper bound
// 49999999.0000002 of y: the row leaves k the value 50000000.9999998, 12 rounding units of
// its terms below 50000001. That is more than the 8 units of the rule and less than the 16 by
// which the second condition lets the two computations differ: the value 50000001 lies inside
// the window and is not the value of the rule, so it does not stand. The undo gives 50000000.
// An undo that takes 16 units where the stack says 8 gives 50000001, misses the row by 2e-7
// and fails here.
GPRS_TEST(e2e_forcing_value_between_the_band_and_the_window_is_that_of_the_rule)
{
  double y                = 49999999.0000002;
  std::vector<row_t> rows = {{{{0, 1.}, {1, 1.}}, -inf, 1e8}, {{{1, 1.}, {2, 1.}}, 3., inf}};
  call_t c({{-inf, 1e9, true}, {0., y, false}, binary}, rows, {0., 1., 1.});
  c.opt.sub_enabled[sub_rule::free_singleton]      = false;
  c.opt.sub_enabled[sub_rule::free_singleton_dual] = false;
  c.opt.sub_enabled[sub_rule::zero_cost_singleton] = false;
  c.run();
  GPRS_CHECK_EQ(c.result.sub_findings[sub_rule::forcing_column], 1);
  std::vector<double> x = c.postsolved({{1, y}, {2, 1.}});
  GPRS_CHECK_EQ(x[0], 50000000.);
  gprs_check::structure_report_t s = c.structure();
  GPRS_CHECK(silent(s));
  GPRS_CHECK_EQ(s.postsolve_failures, 0);

  result_t r;
  r.status        = status_t::reduced;
  r.reduced       = c.reduced;
  r.postsolve     = c.ps;
  r.dual_findings = c.result.dual_findings;
  gprs_check::system_t sys;
  std::string error;
  GPRS_REQUIRE(gprs_check::compose_records(c.model, r, false, false, false, sys, error));
  int32_t own = sys.map[0].root;
  GPRS_REQUIRE(own >= sys.reduced_cols);
  std::vector<double> point = reduced_point(r, {{1, y}, {2, 1.}});
  gprs_check::replay_t at;
  gprs_check::replay(r, sys, point, at, &x);
  GPRS_CHECK_EQ(at.value[own], 50000000.);
  x[0] = 50000001.;
  gprs_check::replay(r, sys, point, at, &x);
  GPRS_CHECK_EQ(at.value[own], 50000000.);
}
