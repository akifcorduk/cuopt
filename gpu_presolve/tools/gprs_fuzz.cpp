/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// gprs_fuzz <first seed> <seeds per profile> [--singletons] [--columns] [--probing]
//           [--probing-wide] [--profile <name>] [--switches] [--pin <value>]
// Long random runs of the engine, for every rule change (tools/run_campaign.sh splits one run
// over processes). For each seed and each generator profile: one generated model, the presolve
// with options chosen by the seed, and three verdicts.
//   oracle     tests/oracle.hpp, exact by enumeration: status, optimal value, postsolved points,
//              and crushed points of the base model, which must be feasible for the reduced
//              model and cost the same there, or no more when the result has a dual finding.
//              The line "crush" counts the results where that test ran and those among them
//              with a dual finding.
//   second     On one seed in four: when the result is a fixed point (result_t::fixed_point),
//              the presolve of its reduced model returns unchanged.
//   structure  check/structure_check.hpp on a result that carries a reduced model. It is the
//              check that runs on real instances without a solver, and it sees relaxations
//              and, with its objective part, a cost or an offset that a reduction lost.
//              Its summary line ends with the results that have a row addition record
//              (subtracted), the rows that are made of equations as well (added), those tested
//              against the reduced row of such an equation and those not tested, and the
//              largest multiplier of an equation in those tests.
//   The line "columns" counts what the singleton-column rules reached: the results with a
//   finding of each of their reductions and the findings, the results with a col_from_rows
//   record of each kind (defined, defined with the dual flag, interval, forcing), the box ends
//   and snapshots that the structure check tested, and the results that the family left as
//   limited.
//   The line "probing" counts what simple probing reached: the results with an alias of origin
//   probing, those aliases, and those of them that name no row; the rows that entered a batch,
//   those that a batch deleted and those that stayed with a cut edge; the visits of a row that
//   was left because two of its columns were connected, for a column with bounds one apart
//   that are not 0 and 1, for the limit on the scale, for a continuous column whose range is
//   rounding, or for the size of an offset; the calls with an alias depth above 1, and the
//   largest depth; last, the visits of a row that was left for the slack of a continuous
//   column.
// With the engine as it is, all three must be silent. A structure failure that the oracle does
// not share is a false alarm of the structure check (or a relaxation without effect on the
// optimum); an oracle failure that the structure check does not share is, on a result with a
// reduced model, a restriction, which the structure check cannot see by design, or a
// relaxation or an objective error that it missed. The two are told apart on the feasible
// points of the reduced model, all that the solver of the oracle lists and not the sample that
// the oracle takes: a result is relaxed when one of them postsolves to a point that the model
// rejects.
// --singletons adds columns with one entry to the generated model (rows parallel up to singleton
// columns). --columns makes the generator draw what the singleton-column rules act on: up to
// two singleton columns per row, most of them line columns and half of them without a cost,
// and forcing columns (oracle.hpp). --probing makes it draw up to three probing rows per model,
// equations in which a binary carries half of the activity range, and their near misses.
// --probing-wide does the same with generator_options_t::probing_wide: coefficients and sides
// of 1e7 among the small integers, a set of cases that is not part of a campaign (oracle.hpp).
// GPRS_FUZZ_SHOW=<n> prints the first n models of each kind
// of disagreement. GPRS_FUZZ_OFF=<rule family> switches that family off for every seed, on top
// of the options of the seed: with a family off the run can be compared, line by line, with
// that of an engine that does not have it.
// --switches draws the choices of the singleton-column rules as well (options_t, from
// dual_integer_pivots on), from a random stream of the seed that nothing else reads: a seed
// has the model and the other options that it has without --switches. Six seeds in ten give
// one choice another value, three give each choice another value with probability 0.3, one
// keeps the defaults. Every result is then compared with that of the presolve without the
// drawn choices: the reduced model, the record stack and the postsolved images of two points
// of the reduced model. The line "switches" lists, per other value, the models that ran with
// it alone and those among them whose result it changed, and the models that ran with it
// next to other drawn values.
// --pin <value> gives every seed that one other value (a name of the line "switches") and
// draws nothing: the run of one value on every model, compared with the defaults as above.
// The profiles are those of tests/test_e2e_presolve.cpp and seven more. Three of them are for
// parallel rows of very different scale. parallel_scale: generated models whose multiples of a
// row carry one more row factor up to 2^20 (oracle.hpp, p_parallel_scale); the three verdicts
// judge them. scale_pair: the models of scale_pair_case, where a column leaves a row that took
// the sides of such a multiple; they lie outside the class of the oracle, the profile options
// do not change them, and they have a verdict of their own:
//   sides      A point that satisfies the reduced model with violation 0, with one of its rows
//              at a side, postsolves to a point that the model accepts (side_points). The line
//              "sides" counts the results tested, the points, the results with a point that
//              failed and the largest violation.
// scale_chain: the models of scale_chain_case, parallel rows whose sides cross by parts of the
// feasibility tolerance; outside the class of the oracle as well. They are judged on presolves
// with the parallel rows alone, since every other rule that takes a side of such a row as
// exact (a doubleton substitution, a bound) may report them infeasible, which most of them are
// in exact arithmetic: one with default options and, for the kinds that the limits of that
// mode are made for, one with options_t::parallel_unequal_sides. The verdicts are sides,
// second (on every such result that is a fixed point) and, where the generator knows a point
// that the model accepts, with the larger rows exact,
//   accepted   A model with a point that satisfies every row within the feasibility tolerance
//              is not reported infeasible by the parallel rows, and a point that satisfies
//              every row exactly is, crushed, a point of the reduced model within the
//              tolerance. The line "accepted" counts the presolves of models with such a
//              point, those that reported infeasible, those of models with an exact point
//              and those whose reduced model rejects it.
// Exit code 1 when the oracle, the second presolve, the structure check, the side points or
// the accepted points failed on any model.

#include "../check/structure_check.hpp"
#include "../tests/oracle.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace gprs;
using oracle::case_t;
using oracle::generator_options_t;
using oracle::verdict_t;

namespace {

struct profile_t {
  const char* name;
  generator_options_t options;
};

// How a model of scale_chain_case is judged on the presolve that takes the sides of rows of
// unequal size: not at all, by the verdicts sides and second, or by accepted as well.
enum class taken_t { no, sides, all };

// The profiles whose models come from scale_pair_case and scale_chain_case and not from the
// generator.
constexpr const char* scale_pair_profile  = "scale_pair";
constexpr const char* scale_chain_profile = "scale_chain";

std::vector<profile_t> profiles()
{
  std::vector<profile_t> list;
  generator_options_t o;
  list.push_back({"default", o});

  o               = generator_options_t();
  o.max_line_cols = 0;
  o.max_enum_cols = 6;
  o.max_rows      = 6;
  list.push_back({"integer", o});

  o                      = generator_options_t();
  o.p_doubleton_equation = 0.45;
  o.p_equation           = 0.4;
  o.p_singleton_row      = 0.05;
  o.p_empty_row          = 0.02;
  o.p_zero_cost          = 0.5;
  list.push_back({"equations", o});

  o                = generator_options_t();
  o.p_parallel_row = 0.5;
  o.max_rows       = 7;
  list.push_back({"parallel", o});

  o          = generator_options_t();
  o.p_scaled = 1.;
  list.push_back({"scaled", o});

  o                  = generator_options_t();
  o.max_line_cols    = 3;
  o.p_infinite_bound = 0.7;
  o.p_huge_bound     = 0.6;
  o.p_zero_cost      = 0.5;
  list.push_back({"open_ends", o});

  o                 = generator_options_t();
  o.density         = 0.9;
  o.max_rows        = 8;
  o.max_enum_cols   = 4;
  o.max_width       = 2;
  o.p_singleton_row = 0.05;
  o.p_empty_row     = 0.02;
  o.p_forcing_side  = 0.3;
  list.push_back({"dense", o});

  o                 = generator_options_t();
  o.max_width       = 1;
  o.max_side        = 6;
  o.max_coefficient = 4;
  o.max_line_cols   = 1;
  o.p_common_factor = 0.4;
  o.p_fixed_col     = 0.05;
  list.push_back({"binary", o});

  // Not in the test file: parallel rows among equations, and continuous columns with finite
  // bounds in rows of binaries (implied bounds, coefficient strengthening on them).
  o                 = generator_options_t();
  o.p_parallel_row  = 0.6;
  o.p_equation      = 0.5;
  o.max_rows        = 6;
  o.max_enum_cols   = 4;
  o.max_line_cols   = 1;
  o.max_width       = 1;
  o.p_singleton_row = 0.03;
  o.p_empty_row     = 0.01;
  list.push_back({"parallel_equations", o});

  o                  = generator_options_t();
  o.max_width        = 1;
  o.max_line_cols    = 3;
  o.p_continuous     = 1.;
  o.p_infinite_bound = 0.25;
  o.p_huge_bound     = 0.1;
  o.max_rows         = 7;
  o.p_singleton_row  = 0.05;
  o.p_empty_row      = 0.01;
  o.p_forcing_side   = 0.25;
  list.push_back({"bounded_continuous", o});

  // Huge finite bounds on most line columns, with parallel rows and equations: columns fixed at
  // a huge bound stay in their rows as huge constants.
  o                  = generator_options_t();
  o.max_line_cols    = 3;
  o.max_enum_cols    = 4;
  o.p_infinite_bound = 0.2;
  o.p_huge_bound     = 0.9;
  o.p_parallel_row   = 0.45;
  o.p_zero_cost      = 0.6;
  o.max_rows         = 6;
  list.push_back({"huge_parallel", o});

  o                      = generator_options_t();
  o.max_line_cols        = 3;
  o.max_enum_cols        = 4;
  o.p_infinite_bound     = 0.2;
  o.p_huge_bound         = 0.9;
  o.p_equation           = 0.45;
  o.p_doubleton_equation = 0.3;
  o.p_parallel_row       = 0.2;
  o.p_zero_cost          = 0.6;
  o.max_rows             = 6;
  list.push_back({"huge_equations", o});

  // Parallel rows of very different scale: a multiple of an earlier row, or that row, with one
  // more row factor up to 2^20, equations and ranged rows among them.
  o                  = generator_options_t();
  o.p_parallel_row   = 0.5;
  o.p_parallel_scale = 0.8;
  o.p_scaled         = 0.;
  o.p_equation       = 0.3;
  o.p_ranged_row     = 0.3;
  o.max_rows         = 7;
  list.push_back({"parallel_scale", o});

  // The models of scale_pair_case, which no options of the generator make.
  list.push_back({scale_pair_profile, generator_options_t()});
  // The models of scale_chain_case.
  list.push_back({scale_chain_profile, generator_options_t()});
  return list;
}

// A model of the profile scale_pair: two or three ranged rows a_s s + a_y y + a_z z in
// [lower, upper], multiples of one another by factors up to 2^20 (powers of two and other
// integers, one row without a factor, at a random place), over a continuous column s without
// cost that no other row holds, with a range up to 9e7 / a_s, a continuous y that reaches
// -1e8 and a z in [0, 1]. The sides are tenths: lower less a_s times the range of s has no
// double. Two more rows, y - z <= -1 and y - 2 z <= -3 / 2, hold y and z and are never
// redundant, so that the only column that leaves through the multiples is s.
// The row has two columns with a wide range and is outside the class of the oracle: the
// verdict of these models is side_points.
// What they are for: once the multiples have gone into one row, s is a singleton column of that
// row and leaves it with its range in a side of the row, where its term fits the sides of that
// row. The rounding of that side reaches a row that went times the ratio of the two rows: a
// multiple that is kept takes it as it is, a row that was kept in place of a multiple 2^20
// times as large hands on a million times as much.
case_t scale_pair_case(uint64_t seed)
{
  static const double ranges[] = {9e7, 3e7, 12345678., 1e6, 65536., 1000.};
  static const double others[] = {
    3., 5., 6., 7., 10., 100., 1000., 12345., 65537., 999999., 1000003.};
  oracle::rng_t rng(seed * 0x9e3779b97f4a7c15ull + 777);
  int32_t multiples = rng.chance(0.3) ? 3 : 2;
  double a_s = rng.uniform(1, 3), a_y = rng.uniform(1, 2), a_z = rng.uniform(1, 3);
  if (rng.chance(0.3)) { a_z = -a_z; }
  double lower = rng.uniform(1, 9) / 10.;
  double upper = lower + rng.uniform(1, 60) / 10.;
  model_t b;
  b.ncols     = 3;
  b.col_lower = {0., -1e8, 0.};
  b.col_upper = {std::floor(ranges[rng.uniform(0, 5)] / a_s), 10., 1.};
  b.cost      = {0., (double)rng.uniform(-1, 1), (double)rng.uniform(-1, 1)};
  b.col_type  = {0, 0, (uint8_t)(rng.chance(0.5) ? 1 : 0)};
  b.row_start.push_back(0);
  std::vector<double> row_scale;
  int32_t plain = rng.uniform(0, multiples - 1);
  for (int32_t k = 0; k < multiples; ++k) {
    // One multiple in five has the other sign.
    double sign = k != plain && rng.chance(0.2) ? -1. : 1.;
    b.col_index.insert(b.col_index.end(), {0, 1, 2});
    b.value.insert(b.value.end(), {sign * a_s, sign * a_y, sign * a_z});
    b.row_start.push_back(b.value.size());
    b.row_lower.push_back(sign > 0 ? lower : -upper);
    b.row_upper.push_back(sign > 0 ? upper : -lower);
    double factor = 1.;
    if (k != plain) {
      factor = std::ldexp(1., rng.uniform(1, 20));
      if (rng.chance(0.4)) { factor = others[rng.uniform(0, 10)]; }
    }
    row_scale.push_back(factor);
  }
  for (double a : {1., 2.}) {
    b.col_index.insert(b.col_index.end(), {1, 2});
    b.value.insert(b.value.end(), {1., -a});
    b.row_start.push_back(b.value.size());
    b.row_lower.push_back(-inf);
    b.row_upper.push_back(-0.5 - a / 2.);
    row_scale.push_back(1.);
  }
  b.nrows = multiples + 2;
  return oracle::make_case(b, row_scale, {});
}

// A model of the profile scale_chain: rows f (y + a_z z) with a continuous y that reaches -1e8
// and a continuous z in [0, 1], multiples of one another, whose sides cross by parts of the
// feasibility tolerance, and the two rows of scale_pair_case that hold y and z. Every side is an
// integer number of steps of 2^-36 next to a small integer, times a factor with which the product
// is exact, so that a crossing is what the generator made it. Two models in seven are pairs: a row
// with a lower side and a row with an upper side, in either order, with factors up to 2^20, that
// cross by up to 0.95 of the tolerance in the units of the smaller one, which is far more than the
// tolerance in those of the larger one. `accepted` gets a point that satisfies both within the
// tolerance: the pair is not infeasible. Two in seven are chains: a row with a lower side and two
// or three rows with an upper side, of rising size by index, each of which crosses the one before
// by up to 0.95 of the tolerance in the units of that one, or not at all. Merged one into the
// next, the first row is off by the sum of the steps, each in its units: more than the tolerance
// for most of them. In half of the chains the steps are all in the units of the first row and a
// row can have the size of the one before: a row that is closed onto its own side for the first
// row is then crossed by the next one by far more than the tolerance in their units (not judged
// with the sides of rows of unequal size taken, `taken`; the other chains are judged there by
// the verdict sides alone). `accepted` gets the point of the smallest upper side where the
// first row holds there within the tolerance. One in seven is an
// equation whose side is a number of tenths near -1e4, which has no
// double, with two multiples of it by a factor near 1e6, in any order: one with a wide side, and an
// equation whose side is the nearest double of the product. The image of the first side in the
// units of the multiples is often another double, 1.9e-6 from that side: taken into the wide
// multiple, it makes the two multiples infeasible. `accepted` gets the point of the larger
// equation, where the smaller one is off by 1e-12.
// One in seven is an equation with a wide multiple and a second multiple that is an equation,
// 2^10 to 2^20 times as large, in any order, whose side is that of the first equation moved by
// up to 0.85 of the tolerance in the units of that equation: all sides and their images are
// exact. Taken into the wide multiple, the side of the first equation makes the two multiples
// infeasible. `accepted` gets the point of the larger equation. This kind is not judged with
// the sides of rows of unequal size taken (`taken`), where no limit keeps that side out.
// One in seven is the same with an equation that is no exact multiple: its coefficient of z is
// a_z (1 + 2^-31), and the side of the larger equation is that of a point with z = 1, 1 / 2 or
// 1 / 4, which satisfies both equations exactly: `accepted`. Taken into the wide multiple,
// the side of the first equation is off by up to 2^-11 a_z in the units of that row.
// Outside the class of the oracle, as scale_pair_case.
case_t scale_chain_case(uint64_t seed, std::vector<double>& accepted, taken_t& taken)
{
  static const double small_factors[] = {1., 2., 3., 4., 5., 6., 7., 8., 10., 100., 1000.};
  static const double steps[]         = {0.3, 0.6, 0.85, 0.95};
  constexpr double grid               = 0x1p-36;
  const double tolerance              = tolerances_t().feasibility;
  oracle::rng_t rng(seed * 0x9e3779b97f4a7c15ull + 4242);
  accepted.clear();
  double a_z = rng.uniform(1, 3);
  if (rng.chance(0.3)) { a_z = -a_z; }
  model_t b;
  b.ncols     = 2;
  b.col_lower = {-1e8, 0.};
  b.col_upper = {10., 1.};
  b.cost      = {(double)rng.uniform(-1, 1), (double)rng.uniform(-1, 1)};
  b.col_type  = {0, 0};
  b.row_start.push_back(0);
  std::vector<double> row_scale;
  // A row factor * (y + a_z z) with the sides lower and upper of y + a_z z, written with either
  // sign.
  auto add_row = [&](double factor, double lower, double upper) {
    double sign = rng.chance(0.2) ? -1. : 1.;
    b.col_index.insert(b.col_index.end(), {0, 1});
    b.value.insert(b.value.end(), {sign, sign * a_z});
    b.row_start.push_back(b.value.size());
    b.row_lower.push_back(sign > 0 ? lower : -upper);
    b.row_upper.push_back(sign > 0 ? upper : -lower);
    row_scale.push_back(factor);
  };
  // The side of the row with a lower side: below -3 / 2, where z = 0 is a point of the rows
  // that hold y and z.
  double from  = -(double)rng.uniform(2, 9) + grid * rng.uniform(-1000, 1000);
  int32_t kind = rng.uniform(0, 6);
  taken        = kind == 5 ? taken_t::no : taken_t::all;
  if (kind >= 5) {
    constexpr double off = 0x1p-31;
    double factor        = std::ldexp(1., rng.uniform(10, 20));
    bool exact           = kind == 5;
    if (!exact) { a_z = std::fabs(a_z); }
    double z      = exact ? 0. : std::ldexp(1., -(int)rng.uniform(0, 2));
    double step   = grid * std::floor(steps[rng.uniform(0, 2)] * tolerance / grid);
    double side   = exact ? from + (rng.chance(0.5) ? step : -step) : from - a_z * off * z;
    int32_t plain = rng.uniform(0, 2), wide = (plain + 1 + rng.uniform(0, 1)) % 3;
    for (int32_t k = 0; k < 3; ++k) {
      if (k == plain) {
        b.col_index.insert(b.col_index.end(), {0, 1});
        b.value.insert(b.value.end(), {1., exact ? a_z : a_z * (1. + off)});
        b.row_start.push_back(b.value.size());
        b.row_lower.push_back(from);
        b.row_upper.push_back(from);
        row_scale.push_back(1.);
      } else {
        add_row(factor, k == wide ? -inf : side, k == wide ? 0. : side);
      }
    }
    accepted = {exact ? side : from - a_z * (1. + off) * z, z};
  } else if (kind == 0) {
    static const double factors[] = {1000003., 999999., 65537., 1000000.};
    double factor                 = factors[rng.uniform(0, 3)];
    double tenths                 = 100000. + rng.uniform(1, 99999);
    int32_t plain = rng.uniform(0, 2), wide = (plain + 1 + rng.uniform(0, 1)) % 3;
    for (int32_t k = 0; k < 3; ++k) {
      bool multiple = k != plain;
      b.col_index.insert(b.col_index.end(), {0, 1});
      b.value.insert(b.value.end(), {multiple ? factor : 1., multiple ? factor * a_z : a_z});
      b.row_start.push_back(b.value.size());
      // The product of the factor and the tenths is an integer below 2^53.
      double side = multiple ? -(factor * tenths) / 10. : -tenths / 10.;
      b.row_lower.push_back(k == wide ? -inf : side);
      b.row_upper.push_back(k == wide ? 0. : side);
      row_scale.push_back(1.);
    }
    accepted = {-(factor * tenths) / 10. / factor, 0.};
  } else if (kind <= 2) {
    double of_lower =
      rng.chance(0.5) ? std::ldexp(1., rng.uniform(0, 20)) : small_factors[rng.uniform(0, 10)];
    double of_upper =
      rng.chance(0.5) ? std::ldexp(1., rng.uniform(0, 20)) : small_factors[rng.uniform(0, 10)];
    double share    = rng.chance(0.2) ? 0. : steps[rng.uniform(0, 3)];
    double crossing = grid * std::floor(share * tolerance / (grid * std::fmin(of_lower, of_upper)));
    double to       = from - crossing;
    bool lower_first = rng.chance(0.5);
    for (bool is_lower : {lower_first, !lower_first}) {
      if (is_lower) {
        add_row(of_lower, from, rng.chance(0.3) ? from + 5. : inf);
      } else {
        add_row(of_upper, rng.chance(0.3) ? to - 5. : -inf, to);
      }
    }
    // At the side of the larger row the smaller one is off by the crossing in its units.
    accepted = {of_lower <= of_upper ? to : from, 0.};
  } else {
    int32_t rows  = rng.uniform(3, 4);
    double first  = small_factors[rng.uniform(0, 2)];
    double factor = first;
    add_row(factor, from, rng.chance(0.3) ? from + 5. : inf);
    // The steps in the units of the row before, or all of them in those of the first row.
    // With those sides taken, a row that was closed onto its own side for the first row meets
    // a far larger row with that side and is reported infeasible where the point is accepted.
    bool of_first = rng.chance(0.5);
    taken         = of_first ? taken_t::no : taken_t::sides;
    double to     = from;
    for (int32_t k = 1; k < rows; ++k) {
      // A row in the middle without a crossing takes the sides of the row before it.
      bool crosses = k == 1 || k + 1 == rows || !rng.chance(0.3);
      double unit  = of_first ? first : factor;
      double step  = grid * std::floor(steps[rng.uniform(0, 3)] * tolerance / (grid * unit));
      factor *= small_factors[rng.uniform(of_first ? 0 : 1, 4)];
      if (crosses) { to -= step; }
      add_row(factor, rng.chance(0.3) ? to - 5. : -inf, crosses ? to : to + 1.);
    }
    // At the smallest upper side the first row is off by all the steps.
    if (first * (from - to) <= 0.999 * tolerance) { accepted = {to, 0.}; }
  }
  for (double a : {1., 2.}) {
    b.col_index.insert(b.col_index.end(), {0, 1});
    b.value.insert(b.value.end(), {1., -a});
    b.row_start.push_back(b.value.size());
    b.row_lower.push_back(-inf);
    b.row_upper.push_back(-0.5 - a / 2.);
    row_scale.push_back(1.);
  }
  b.nrows = row_scale.size();
  return oracle::make_case(b, row_scale, {});
}

// What the verdict sides found on one result.
struct sides_t {
  int64_t points = 0;
  int64_t failed = 0;
  double worst   = 0.;
};

// The verdict of the profile scale_pair on a result with a reduced model: a point that
// satisfies the reduced model with violation 0 postsolves to a point that the model accepts
// (check_point, tol). Tested at the points with one row of the reduced model at one of its
// sides: for every row, finite side and continuous column of the row, with the other columns
// at their lower bounds and then at their upper bounds (0 for an infinite one), the column
// takes what the side leaves it, moved by single doubles until the reduced point violates
// nothing. `worst` is the largest violation of a row or a bound among the points that failed.
sides_t side_points(const model_t& model, const result_t& result, const tolerances_t& tol)
{
  const model_t& q = result.reduced;
  sides_t report;
  std::vector<double> x(q.ncols), back;
  auto clean = [&]() {
    point_check_t c = check_point(q, x);
    return c.row_violation == 0. && c.bound_violation == 0. && c.integrality_violation == 0.;
  };
  for (bool at_upper : {false, true}) {
    for (int32_t i = 0; i < q.nrows; ++i) {
      for (double side : {q.row_lower[i], q.row_upper[i]}) {
        if (!std::isfinite(side)) { continue; }
        for (int64_t e = q.row_start[i]; e < q.row_start[i + 1]; ++e) {
          int32_t col = q.col_index[e];
          if (q.col_type[col] != 0) { continue; }
          for (int32_t j = 0; j < q.ncols; ++j) {
            double bound = at_upper ? q.col_upper[j] : q.col_lower[j];
            x[j]         = std::isfinite(bound) ? bound : 0.;
          }
          dd_t rest;
          for (int64_t k = q.row_start[i]; k < q.row_start[i + 1]; ++k) {
            if (k != e) { dd_add_product(rest, q.value[k], x[q.col_index[k]]); }
          }
          double value = dd_residual(side, rest) / q.value[e];
          bool found   = false;
          for (double towards : {inf, -inf}) {
            x[col] = value;
            for (int32_t step = 0; step < 4 && !(found = clean()); ++step) {
              x[col] = std::nextafter(x[col], towards);
            }
            if (found) { break; }
          }
          if (!found) { continue; }
          ++report.points;
          result.postsolve.postsolve(x, back);
          point_check_t c = check_point(model, back);
          if (point_feasible(c, tol)) { continue; }
          ++report.failed;
          report.worst = std::fmax(report.worst, std::fmax(c.row_violation, c.bound_violation));
        }
      }
    }
  }
  return report;
}

// Up to three new columns with one entry each, at the end of rows that have entries. A row that
// has a line column gets a narrow integer column; any other row a narrow integer column or a
// line column.
case_t add_singletons(const case_t& c, uint64_t seed, const generator_options_t& g)
{
  oracle::rng_t rng(seed * 0x9e3779b97f4a7c15ull + 12345);
  const model_t& b = c.base;
  std::vector<uint8_t> line;
  if (!oracle::classify(b, g.max_width, line)) { return c; }
  model_t m;
  m.nrows            = b.nrows;
  m.ncols            = b.ncols;
  m.row_lower        = b.row_lower;
  m.row_upper        = b.row_upper;
  m.col_lower        = b.col_lower;
  m.col_upper        = b.col_upper;
  m.cost             = b.cost;
  m.col_type         = b.col_type;
  m.objective_offset = b.objective_offset;
  m.row_start.push_back(0);
  std::vector<double> col_scale = c.col_scale;
  int32_t added                 = 0;
  for (int32_t i = 0; i < b.nrows; ++i) {
    bool has_line = false;
    for (int64_t e = b.row_start[i]; e < b.row_start[i + 1]; ++e) {
      m.col_index.push_back(b.col_index[e]);
      m.value.push_back(b.value[e]);
      has_line = has_line || line[b.col_index[e]];
    }
    if (b.row_start[i + 1] > b.row_start[i] && added < 3 && rng.chance(0.6)) {
      ++added;
      int32_t a = rng.uniform(1, g.max_coefficient);
      if (rng.chance(0.5)) { a = -a; }
      m.col_index.push_back(m.ncols++);
      m.value.push_back(a);
      double cost = rng.chance(0.4) ? 0. : rng.uniform(-3, 3);
      m.cost.push_back(cost);
      if (!has_line && rng.chance(0.4)) {
        bool integer = rng.chance(0.3);
        double lower = rng.chance(0.3) ? -INFINITY : rng.uniform(-3, 3);
        double upper = rng.chance(0.4)
                         ? INFINITY
                         : (std::isinf(lower) ? 0. : lower) + g.max_width + 1 + rng.uniform(0, 6);
        m.col_type.push_back(integer ? 1 : 0);
        m.col_lower.push_back(lower);
        m.col_upper.push_back(upper);
      } else {
        double lower = rng.uniform(-2, 2);
        m.col_type.push_back(1);
        m.col_lower.push_back(lower);
        m.col_upper.push_back(lower + rng.uniform(1, g.max_width < 2 ? 1 : 2));
      }
      col_scale.push_back(1.);
    }
    m.row_start.push_back(m.col_index.size());
  }
  if (added == 0 || !well_formed(m)) { return c; }
  return oracle::make_case(m, c.row_scale, col_scale);
}

// --columns: the knobs of the generator that draw singleton columns and forcing columns.
generator_options_t with_columns(generator_options_t o)
{
  o.p_singleton_col       = std::fmax(o.p_singleton_col, 0.5);
  o.p_singleton_line      = 0.7;
  o.p_singleton_zero_cost = 0.5;
  o.max_singleton_cols    = 4;
  o.max_row_singletons    = 2;
  o.p_forcing_col         = 0.5;
  return o;
}

// --probing: the knob of the generator that draws probing rows.
generator_options_t with_probing(generator_options_t o, bool wide)
{
  o.p_probing_row    = 0.7;
  o.max_probing_rows = 3;
  o.probing_wide     = wide;
  return o;
}

// The options of a seed: three seeds in ten keep the defaults; one each has primal-only mode;
// one family or one reduction of the column rules switched off; a random subset of the families
// and of those reductions (each on with probability 3/4), a random mode and a random setting of
// merge_integers; a rebuild after every phase; no rebuild; tiny budgets; few rounds and passes,
// half of them with the two limits of the singleton-column rules at their tightest.
// Whatever the variant is, three seeds in eight change a setting of simple probing: the limit
// on the scale of an alias at 2, so that rows are left for it; the same at 1e8, so that a column
// with the smallest huge bound passes it and the size of its offset decides; the balance test
// with two tolerances.
options_t variant(uint64_t seed)
{
  options_t o;
  uint64_t v = seed % 10, w = seed / 10;
  switch (v) {
    case 3: o.primal_only = true; break;
    case 4: {
      uint64_t pick = w % (rule::count + sub_rule::count);
      if (pick < rule::count) {
        o.enabled[pick] = false;
      } else {
        o.sub_enabled[pick - rule::count] = false;
      }
      break;
    }
    case 5: {
      oracle::rng_t rng(w);
      for (int32_t r = 0; r < rule::count; ++r) {
        o.enabled[r] = rng.chance(0.75);
      }
      for (int32_t s = 0; s < sub_rule::count; ++s) {
        o.sub_enabled[s] = rng.chance(0.75);
      }
      o.primal_only    = rng.chance(0.5);
      o.merge_integers = (merge_integers_t)rng.uniform(0, 2);
      break;
    }
    case 6:
      o.rebuild_dead_fraction  = 0.;
      o.rebuild_fixed_fraction = 0.;
      break;
    case 7:
      o.rebuild_dead_fraction  = 2.;
      o.rebuild_fixed_fraction = 2.;
      break;
    case 8:
      for (budget_t& b : o.budget) {
        b = (w & 1) ? budget_t{0.25, 0.125, 0} : budget_t{0., 0., 20};
      }
      break;
    case 9:
      o.max_rounds            = 1 + (w & 1);
      o.max_cascade_passes    = 1 + ((w >> 1) & 1);
      o.parallel_bucket_limit = 1;
      if ((w >> 2) & 1) {
        o.pivot_growth_limit = 1.;
        o.saved_row_factor   = 0.;
      }
      break;
    default: break;
  }
  uint64_t probing = (seed * 0xd6e8feb86659fd93ull) >> 61;
  if (probing == 0) { o.alias_scale_limit = 2.; }
  if (probing == 1) { o.alias_scale_limit = 1e8; }
  if (probing == 2) { o.probing_balance = 2.; }
  return o;
}

// The other values of the choices of the singleton-column rules that --switches draws.
struct switch_value_t {
  const char* name;
  void (*set)(options_t&);
};

const switch_value_t switch_values[] = {
  {"no_dual_integer_pivots", [](options_t& o) { o.dual_integer_pivots = false; }},
  {"primal_projections", [](options_t& o) { o.primal_projections = true; }},
  {"growth_ratio_continuous",
   [](options_t& o) { o.growth_ratio = growth_ratio_t::continuous_columns; }},
  {"growth_ratio_integer_exempt",
   [](options_t& o) { o.growth_ratio = growth_ratio_t::integer_pivot_exempt; }},
  {"zero_cost_one_sided", [](options_t& o) { o.zero_cost_one_sided = true; }},
  {"zero_cost_whole_row", [](options_t& o) { o.zero_cost_whole_row = true; }},
  {"order_largest_pivot",
   [](options_t& o) { o.singleton_order = singleton_order_t::largest_pivot; }},
  {"order_zero_cost_first",
   [](options_t& o) { o.singleton_order = singleton_order_t::zero_cost_first; }},
  {"order_single_pass", [](options_t& o) { o.singleton_order = singleton_order_t::single_pass; }},
  {"interval_start_upper", [](options_t& o) { o.interval_start = interval_start_t::upper; }},
  {"interval_start_nearest_zero",
   [](options_t& o) { o.interval_start = interval_start_t::nearest_zero; }},
  {"interval_start_middle", [](options_t& o) { o.interval_start = interval_start_t::middle; }},
  {"interval_order_descending",
   [](options_t& o) { o.interval_order = interval_order_t::descending; }},
  {"forcing_rounding_units_0", [](options_t& o) { o.forcing_rounding_units = 0.; }},
  // The generator has no side beyond 1e8: a small guard is one that its sides can reach, next
  // to the term of a column that was fixed at a huge bound.
  {"side_guard_scale_0.01", [](options_t& o) { o.side_guard_scale = 0.01; }},
  {"side_guard_scale_8", [](options_t& o) { o.side_guard_scale = 8.; }},
  {"singleton_cols_early", [](options_t& o) { o.singleton_cols_early = true; }},
};
constexpr int32_t switch_count = sizeof(switch_values) / sizeof(switch_values[0]);

// The values of switch_values that the seed draws, applied to o and marked in `drawn`. Two
// values of one choice can both be drawn: the later one of the table stands.
void draw_switches(uint64_t seed, options_t& o, std::vector<uint8_t>& drawn)
{
  oracle::rng_t rng(seed * 0xd6e8feb86659fd93ull + 0x2545f4914f6cdd1dull);
  drawn.assign(switch_count, 0);
  int32_t kind = rng.uniform(0, 9);
  if (kind < 6) {
    drawn[rng.uniform(0, switch_count - 1)] = 1;
  } else if (kind < 9) {
    for (int32_t k = 0; k < switch_count; ++k) {
      drawn[k] = rng.chance(0.3);
    }
  }
  for (int32_t k = 0; k < switch_count; ++k) {
    if (drawn[k]) { switch_values[k].set(o); }
  }
}

// The two results are one: the reduced model, the record stack, and the images of two points
// of the reduced model (every column at its lower bound, or its upper bound, or 0; and the
// same from the upper bound), which is where the choices of the undo show.
bool same_result(const result_t& a, const result_t& b)
{
  if (a.status != b.status || a.hash != b.hash ||
      postsolve_hash(a.postsolve) != postsolve_hash(b.postsolve)) {
    return false;
  }
  if (!gprs_check::carries_model(a.status)) { return true; }
  const model_t& m = a.reduced;
  std::vector<double> point(m.ncols), x, y;
  for (int32_t from_upper = 0; from_upper < 2; ++from_upper) {
    for (int32_t j = 0; j < m.ncols; ++j) {
      double first = from_upper ? m.col_upper[j] : m.col_lower[j];
      double other = from_upper ? m.col_lower[j] : m.col_upper[j];
      point[j]     = std::isfinite(first) ? first : std::isfinite(other) ? other : 0.;
    }
    a.postsolve.postsolve(point, x);
    b.postsolve.postsolve(point, y);
    if (x != y) { return false; }
  }
  return true;
}

// One seed in four, whatever its variant is: the reduced model of its result is presolved again.
bool sampled(uint64_t seed) { return ((seed * 0x9e3779b97f4a7c15ull) >> 62) == 0; }

// A feasible point of the reduced model, or its far point, postsolves to a point that the model
// rejects. The stack keeps its contract. False for a reduced model outside the oracle class.
bool relaxed(const case_t& c, const options_t& options, const result_t& result)
{
  std::vector<uint8_t> line;
  model_t in_class;
  if (!well_formed(result.reduced) ||
      !oracle::into_class(result.reduced, oracle::check_max_assignments, in_class, line)) {
    return false;
  }
  oracle::solution_t red = oracle::solve(in_class, line, (int32_t)oracle::check_max_assignments);
  std::vector<double> x;
  auto rejected = [&](const std::vector<double>& point) {
    result.postsolve.postsolve(point, x);
    return !point_feasible(check_point(c.model, x), options.tol);
  };
  if (red.outcome == oracle::outcome_t::optimal && rejected(red.x)) { return true; }
  for (size_t k = 0; k < red.feasible.size(); ++k) {
    if (rejected(red.feasible[k]) || rejected(red.far[k])) { return true; }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: gprs_fuzz <first seed> <seeds per profile> [--singletons] [--columns] "
                 "[--probing] [--probing-wide] [--profile <name>] [--switches] "
                 "[--pin <value>]\n");
    return 2;
  }
  uint64_t first   = std::strtoull(argv[1], nullptr, 10);
  uint64_t count   = std::strtoull(argv[2], nullptr, 10);
  bool singletons  = false;
  bool columns     = false;
  bool probing     = false;
  bool wide        = false;
  bool switches    = false;
  int32_t pin      = -1;
  const char* only = nullptr;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--singletons")) { singletons = true; }
    if (!std::strcmp(argv[i], "--columns")) { columns = true; }
    if (!std::strcmp(argv[i], "--probing")) { probing = true; }
    if (!std::strcmp(argv[i], "--probing-wide")) { probing = wide = true; }
    if (!std::strcmp(argv[i], "--switches")) { switches = true; }
    if (!std::strcmp(argv[i], "--profile") && i + 1 < argc) { only = argv[++i]; }
    if (!std::strcmp(argv[i], "--pin") && i + 1 < argc) {
      ++i;
      for (int32_t k = 0; k < switch_count; ++k) {
        if (!std::strcmp(argv[i], switch_values[k].name)) { pin = k; }
      }
      if (pin < 0) {
        std::fprintf(stderr, "gprs_fuzz: %s is no value of --pin\n", argv[i]);
        return 2;
      }
      switches = true;
    }
  }
  std::map<std::string, int64_t> tally;
  int64_t models = 0, outside = 0, base_outside = 0, failures = 0, reduced = 0, mutated = 0;
  int64_t findings[rule::count] = {};
  int64_t dual_findings         = 0;
  int64_t crush_results = 0, crush_dual = 0, crush_points = 0, crush_skipped = 0;
  int64_t second_runs = 0, second_changed = 0;
  int64_t o_only_carried = 0, carried = 0, s_fail = 0, s_only = 0, s_outside = 0, both = 0,
          o_only = 0, missed_relaxed = 0;
  int64_t rows_tested = 0, kept_tested = 0, kept_parallel = 0, kept_untested = 0;
  int64_t subtracted = 0, added_rows = 0, added_tested = 0, added_untested = 0;
  double worst = 0., multiplier = 0.;
  // By reduction of the singleton-column rules: results with a finding, and findings.
  const int32_t reductions[4] = {sub_rule::free_singleton,
                                 sub_rule::free_singleton_dual,
                                 sub_rule::zero_cost_singleton,
                                 sub_rule::forcing_column};
  int64_t sub_results[4] = {}, sub_found[4] = {};
  // Results with a record of the kind: defined, defined with the dual flag, interval, forcing.
  int64_t kind_results[4] = {};
  int64_t box_tested = 0, snapshot_tested = 0, snapshot_untested = 0, limited_results = 0;
  int64_t probing_results = 0, probing_aliases = 0, probing_no_row = 0, probing_depth = 0;
  column_stats_t probing_sum;
  // By value of switch_values: models with it alone, those of them whose result it changed,
  // and models with it next to other drawn values.
  int64_t switch_alone[switch_count] = {}, switch_changed[switch_count] = {},
          switch_combined[switch_count] = {};
  int64_t switch_models = 0, switch_differ = 0;
  std::vector<uint8_t> drawn;
  int64_t side_results = 0, side_tested = 0, side_failed = 0;
  double side_worst       = 0.;
  int64_t accepted_models = 0, accepted_infeasible = 0, accepted_exact = 0, accepted_rejected = 0;
  std::vector<double> accepted, crushed;
  taken_t taken = taken_t::no;
  std::map<std::string, int64_t> parts;
  int64_t show_missed =
    std::getenv("GPRS_FUZZ_SHOW") ? std::atoll(std::getenv("GPRS_FUZZ_SHOW")) : 0;
  int32_t off = -1;
  if (const char* name = std::getenv("GPRS_FUZZ_OFF")) {
    for (int32_t r = 0; r < rule::count; ++r) {
      if (!std::strcmp(name, rule_name(r))) { off = r; }
    }
    if (off < 0) {
      std::fprintf(stderr, "GPRS_FUZZ_OFF: %s is no rule family\n", name);
      return 2;
    }
  }
  for (const profile_t& profile : profiles()) {
    if (only && std::strcmp(only, profile.name)) { continue; }
    generator_options_t generator = columns ? with_columns(profile.options) : profile.options;
    bool pairs                    = !std::strcmp(profile.name, scale_pair_profile);
    bool chains                   = !std::strcmp(profile.name, scale_chain_profile);
    if (probing) { generator = with_probing(generator, wide); }
    for (uint64_t seed = first; seed < first + count; ++seed) {
      case_t c = pairs    ? scale_pair_case(seed)
                 : chains ? scale_chain_case(seed, accepted, taken)
                          : oracle::generate(seed, generator);
      if (singletons && !pairs && !chains) {
        case_t d = add_singletons(c, seed, profile.options);
        mutated += d.model.ncols != c.model.ncols;
        c = d;
      }
      options_t options = variant(seed);
      if (off >= 0) { options.enabled[off] = false; }
      options_t without = options;
      if (pin >= 0) {
        drawn.assign(switch_count, 0);
        drawn[pin] = 1;
        switch_values[pin].set(options);
      } else if (switches) {
        draw_switches(seed, options, drawn);
      }
      result_t result = presolve(c.model, options);
      // The drawn values, for the lines that report a failure.
      std::string with;
      if (switches) {
        int32_t count = 0, last = -1;
        for (int32_t k = 0; k < switch_count; ++k) {
          if (drawn[k]) {
            ++count;
            last = k;
            with += std::string(with.empty() ? " switches " : ",") + switch_values[k].name;
          }
        }
        bool differs = count > 0 && !same_result(result, presolve(c.model, without));
        ++switch_models;
        switch_differ += differs;
        if (count == 1) {
          ++switch_alone[last];
          switch_changed[last] += differs;
        } else {
          for (int32_t k = 0; k < switch_count; ++k) {
            switch_combined[k] += drawn[k];
          }
        }
      }
      verdict_t v = oracle::check_result(c, options, result);
      ++models;
      dual_findings += result.dual_findings;
      for (int32_t k = 0; k < 4; ++k) {
        sub_results[k] += result.sub_findings[reductions[k]] > 0;
        sub_found[k] += result.sub_findings[reductions[k]];
      }
      bool has_kind[4] = {};
      for (const col_from_rows_record_t& r : result.postsolve.col_from_rows) {
        has_kind[r.kind == col_from_rows_kind_t::defined    ? (r.dual ? 1 : 0)
                 : r.kind == col_from_rows_kind_t::interval ? 2
                                                            : 3] = true;
      }
      for (int32_t k = 0; k < 4; ++k) {
        kind_results[k] += has_kind[k];
      }
      limited_results += result.columns.growth_refused + result.columns.saved_row_refused > 0;
      int64_t aliases = 0;
      for (const alias_record_t& r : result.postsolve.aliases) {
        if (r.origin != alias_origin_t::probing) { continue; }
        ++aliases;
        probing_no_row += r.row == -1;
      }
      probing_results += aliases > 0;
      probing_aliases += aliases;
      probing_sum.probing_rows += result.columns.probing_rows;
      probing_sum.probing_rows_deleted += result.columns.probing_rows_deleted;
      probing_sum.probing_rows_cut += result.columns.probing_rows_cut;
      probing_sum.probing_connected += result.columns.probing_connected;
      probing_sum.probing_unit_refused += result.columns.probing_unit_refused;
      probing_sum.probing_scale_refused += result.columns.probing_scale_refused;
      probing_sum.probing_narrow_refused += result.columns.probing_narrow_refused;
      probing_sum.probing_size_refused += result.columns.probing_size_refused;
      probing_sum.probing_slack_refused += result.columns.probing_slack_refused;
      probing_sum.probing_deep_batches += result.columns.probing_deep_batches;
      if (result.columns.alias_depth > probing_depth) {
        probing_depth = result.columns.alias_depth;
      }
      // The verdicts sides, second and accepted on one result of a presolve with the options
      // `ran`; `how` names that presolve in a failure line.
      auto judge =
        [&](const result_t& judged, const options_t& ran, const char* how, bool with_accepted) {
          if (with_accepted && !accepted.empty() &&
              point_feasible(check_point(c.model, accepted), options.tol)) {
            ++accepted_models;
            if (judged.status == status_t::infeasible && ++accepted_infeasible <= show_missed + 3) {
              std::printf(
                "ACCEPTED profile %s seed %llu variant %llu%s: reported infeasible, and the model "
                "accepts the point y = %.17g, z = %.17g\n%s\n",
                profile.name,
                (unsigned long long)seed,
                (unsigned long long)(seed % 10),
                how,
                accepted[0],
                accepted[1],
                accepted_infeasible <= show_missed + 1 ? oracle::to_code(c).c_str() : "");
            }
            point_check_t at = check_point(c.model, accepted);
            if (gprs_check::carries_model(judged.status) && at.row_violation == 0. &&
                at.bound_violation == 0.) {
              ++accepted_exact;
              judged.postsolve.crush(accepted, crushed);
              if (!point_feasible(check_point(judged.reduced, crushed), options.tol) &&
                  ++accepted_rejected <= show_missed + 3) {
                std::printf(
                  "ACCEPTED profile %s seed %llu variant %llu%s: the reduced model rejects the "
                  "point y = %.17g, z = %.17g, which satisfies the model exactly\n%s\n",
                  profile.name,
                  (unsigned long long)seed,
                  (unsigned long long)(seed % 10),
                  how,
                  accepted[0],
                  accepted[1],
                  accepted_rejected <= show_missed + 1 ? oracle::to_code(c).c_str() : "");
              }
            }
          }
          if (!gprs_check::carries_model(judged.status)) { return; }
          sides_t s = side_points(c.model, judged, options.tol);
          ++side_results;
          side_tested += s.points;
          if (s.failed > 0) {
            if (s.worst > side_worst) { side_worst = s.worst; }
            if (++side_failed <= show_missed + 3) {
              std::printf(
                "SIDES profile %s seed %llu variant %llu%s: %lld of %lld points of the reduced "
                "model with a row at a side postsolve to a point that the model rejects, by up "
                "to %g\n%s\n",
                profile.name,
                (unsigned long long)seed,
                (unsigned long long)(seed % 10),
                how,
                (long long)s.failed,
                (long long)s.points,
                s.worst,
                side_failed <= show_missed + 1 ? oracle::to_code(c).c_str() : "");
            }
          }
          if (!chains || !judged.fixed_point) { return; }
          ++second_runs;
          if (presolve(judged.reduced, ran).status != status_t::unchanged) {
            if (++second_changed <= show_missed + 3) {
              std::printf(
                "SECOND profile %s seed %llu variant %llu%s: the presolve of the reduced "
                "model of a fixed point changes it\n%s\n",
                profile.name,
                (unsigned long long)seed,
                (unsigned long long)(seed % 10),
                how,
                second_changed <= show_missed ? oracle::to_code(c).c_str() : "");
            }
          }
        };
      if (pairs) { judge(result, options, with.c_str(), false); }
      if (chains) {
        options_t alone;
        alone.enabled.fill(false);
        alone.enabled[rule::parallel_rows] = true;
        judge(presolve(c.model, alone), alone, ", parallel rows alone", true);
        if (taken != taken_t::no) {
          alone.parallel_unequal_sides = true;
          judge(presolve(c.model, alone),
                alone,
                ", parallel rows alone with unequal sides",
                taken == taken_t::all);
        }
      }
      if (v.ok && v.crushed_points > 0) {
        ++crush_results;
        crush_dual += result.dual_findings > 0;
        crush_points += v.crushed_points;
      }
      crush_skipped += v.skipped_points;
      if (result.fixed_point && gprs_check::carries_model(result.status) && sampled(seed)) {
        ++second_runs;
        if (presolve(result.reduced, options).status != status_t::unchanged) {
          if (++second_changed <= show_missed + 3) {
            std::printf(
              "SECOND profile %s seed %llu variant %llu%s: the presolve of the reduced "
              "model of a fixed point changes it\n%s\n",
              profile.name,
              (unsigned long long)seed,
              (unsigned long long)(seed % 10),
              with.c_str(),
              second_changed <= show_missed ? oracle::to_code(c).c_str() : "");
          }
        }
      }
      bool s_bad = false;
      std::string part;
      if (gprs_check::carries_model(result.status)) {
        ++carried;
        gprs_check::structure_report_t s = gprs_check::structure_check(c.model, result, options);
        rows_tested += s.rows_tested;
        kept_tested += s.kept_tested;
        kept_parallel += s.kept_parallel;
        kept_untested += s.kept_untested;
        subtracted += !result.postsolve.row_additions.empty();
        added_rows += s.added_rows;
        added_tested += s.added_tested;
        added_untested += s.added_untested;
        if (s.added_multiplier > multiplier) { multiplier = s.added_multiplier; }
        box_tested += s.box_tested;
        snapshot_tested += s.snapshot_tested;
        snapshot_untested += s.snapshot_untested;
        if (!s.stack_error.empty()) { part += " stack"; }
        if (s.lost_integers) { part += " types"; }
        if (s.bound_failures) { part += " bounds"; }
        if (s.row_failures) { part += " rows"; }
        if (s.kept_failures) { part += " kept_rows"; }
        if (s.added_failures) { part += " added_rows"; }
        if (s.box_failures || s.integral_failures || s.snapshot_failures) { part += " columns"; }
        if (s.objective_failures) { part += " objective"; }
        if (s.postsolve_failures) { part += " postsolve"; }
        s_bad = !part.empty();
        double w =
          std::fmax(std::fmax(s.bound_worst, s.row_worst), std::fmax(s.kept_worst, s.added_worst));
        w = std::fmax(w, std::fmax(s.box_worst, s.snapshot_worst));
        if (!s_bad && w > worst) { worst = w; }
        if (s_bad) {
          ++s_fail;
          ++parts[part];
          bool o_bad = !v.ok && v.message.find("outside the oracle class") == std::string::npos;
          bool o_out = !v.ok && !o_bad;
          both += o_bad;
          s_outside += o_out;
          if (v.ok) {
            if (++s_only <= show_missed) {
              std::printf(
                "STRUCTURE-ONLY profile %s seed %llu variant %llu%s:%s | %s | bound %g col %d "
                "row %g row %d kept %g row %d added %g row %d box %g col %d integral %lld col %d "
                "snapshot %g row %d objective %g col %d constant %g "
                "post %g col %d\n%s\n",
                profile.name,
                (unsigned long long)seed,
                (unsigned long long)(seed % 10),
                with.c_str(),
                part.c_str(),
                s.stack_error.c_str(),
                s.bound_worst,
                s.bound_worst_col,
                s.row_worst,
                s.row_worst_row,
                s.kept_worst,
                s.kept_worst_row,
                s.added_worst,
                s.added_worst_row,
                s.box_worst,
                s.box_worst_col,
                (long long)s.integral_failures,
                s.first_integral_col,
                s.snapshot_worst,
                s.snapshot_worst_row,
                s.objective_worst,
                s.objective_worst_col,
                s.objective_constant,
                s.postsolve_worst,
                s.postsolve_worst_col,
                oracle::to_code(c).c_str());
            }
          }
        }
      }
      if (!s_bad && !v.ok && v.message.find("outside the oracle class") == std::string::npos) {
        ++o_only;
        if (gprs_check::carries_model(result.status)) {
          ++o_only_carried;
          bool is_relaxed = relaxed(c, options, result);
          missed_relaxed += is_relaxed;
          if (is_relaxed ? missed_relaxed <= show_missed : o_only_carried <= show_missed) {
            std::printf("%s profile %s seed %llu variant %llu%s status %s: %s\n%s\n",
                        is_relaxed ? "MISSED-RELAXED" : "MISSED",
                        profile.name,
                        (unsigned long long)seed,
                        (unsigned long long)(seed % 10),
                        with.c_str(),
                        status_name(result.status),
                        v.message.c_str(),
                        oracle::to_code(c).c_str());
          }
        }
      }
      reduced += result.status == status_t::reduced || result.status == status_t::reduced_to_empty;
      for (int32_t r = 0; r < rule::count; ++r) {
        findings[r] += result.stats[r].findings;
      }
      if (v.ok) { continue; }
      if (v.message == "the reduced model is outside the oracle class") {
        ++outside;
        continue;
      }
      if (v.message == "the base model is outside the oracle class") {
        ++base_outside;
        continue;
      }
      ++failures;
      ++tally[v.message.substr(0, 48)];
      if (failures <= 6) {
        std::printf("FAIL profile %s seed %llu variant %llu%s: %s\n%s\n",
                    profile.name,
                    (unsigned long long)seed,
                    (unsigned long long)(seed % 10),
                    with.c_str(),
                    v.message.c_str(),
                    failures <= 2 ? oracle::to_code(c).c_str() : "");
      }
    }
  }
  std::printf(
    "models %lld mutated %lld reduced %lld failures %lld reduced-outside-class %lld "
    "base-outside-class %lld | findings",
    (long long)models,
    (long long)mutated,
    (long long)reduced,
    (long long)failures,
    (long long)outside,
    (long long)base_outside);
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld", rule_name(r), (long long)findings[r]);
  }
  std::printf("\n");
  // carried: results with a reduced model; alone: failed while the oracle passed; missed: the
  // oracle failed and the structure check passed, with and without a reduced model; worst: the
  // largest violation that passed; undecided: failed on a model the oracle cannot decide;
  // missed_relaxed: of the missed with a reduced model, the relaxed ones.
  std::printf(
    "structure carried %lld failed %lld alone %lld missed %lld missed_no_model %lld "
    "worst %g both %lld undecided %lld rows %lld kept %lld parallel %lld untested %lld "
    "subtracted %lld added %lld added_tested %lld added_untested %lld multiplier %g "
    "missed_relaxed %lld\n",
    (long long)carried,
    (long long)s_fail,
    (long long)s_only,
    (long long)o_only_carried,
    (long long)(o_only - o_only_carried),
    worst,
    (long long)both,
    (long long)s_outside,
    (long long)rows_tested,
    (long long)kept_tested,
    (long long)kept_parallel,
    (long long)kept_untested,
    (long long)subtracted,
    (long long)added_rows,
    (long long)added_tested,
    (long long)added_untested,
    multiplier,
    (long long)missed_relaxed);
  // results: those whose crush test ran and passed; with_dual: of them, the results with a dual
  // finding, where a crushed point need only cost no more; points: base points crushed;
  // skipped: base points that the scaled model rejects. second: presolves of the reduced model
  // of a sampled fixed point; changed: those that did not return unchanged.
  std::printf(
    "crush results %lld with_dual %lld points %lld skipped %lld dual_findings %lld "
    "second %lld changed %lld\n",
    (long long)crush_results,
    (long long)crush_dual,
    (long long)crush_points,
    (long long)crush_skipped,
    (long long)dual_findings,
    (long long)second_runs,
    (long long)second_changed);
  // Per reduction of the singleton-column rules the results with a finding and the findings;
  // the results with a record of each kind; what the structure check tested of them; the
  // results in which a limit of the family refused a reduction.
  std::printf(
    "columns free_singleton %lld %lld free_singleton_dual %lld %lld zero_cost_singleton %lld "
    "%lld forcing_column %lld %lld | records defined %lld defined_dual %lld interval %lld "
    "forcing %lld | box_tested %lld snapshot_tested %lld snapshot_untested %lld limited %lld\n",
    (long long)sub_results[0],
    (long long)sub_found[0],
    (long long)sub_results[1],
    (long long)sub_found[1],
    (long long)sub_results[2],
    (long long)sub_found[2],
    (long long)sub_results[3],
    (long long)sub_found[3],
    (long long)kind_results[0],
    (long long)kind_results[1],
    (long long)kind_results[2],
    (long long)kind_results[3],
    (long long)box_tested,
    (long long)snapshot_tested,
    (long long)snapshot_untested,
    (long long)limited_results);
  std::printf(
    "probing results %lld aliases %lld without_row %lld | rows %lld deleted %lld cut %lld | "
    "connected %lld unit_refused %lld scale_refused %lld narrow_refused %lld "
    "size_refused %lld | deep_batches %lld depth %lld | slack_refused %lld\n",
    (long long)probing_results,
    (long long)probing_aliases,
    (long long)probing_no_row,
    (long long)probing_sum.probing_rows,
    (long long)probing_sum.probing_rows_deleted,
    (long long)probing_sum.probing_rows_cut,
    (long long)probing_sum.probing_connected,
    (long long)probing_sum.probing_unit_refused,
    (long long)probing_sum.probing_scale_refused,
    (long long)probing_sum.probing_narrow_refused,
    (long long)probing_sum.probing_size_refused,
    (long long)probing_sum.probing_deep_batches,
    (long long)probing_depth,
    (long long)probing_sum.probing_slack_refused);
  if (switches) {
    // Per other value: models with it alone, of them those whose result differs from the
    // result without it, and models with it among several drawn values.
    std::printf(
      "switches models %lld differ %lld |", (long long)switch_models, (long long)switch_differ);
    for (int32_t k = 0; k < switch_count; ++k) {
      std::printf(" %s %lld %lld %lld",
                  switch_values[k].name,
                  (long long)switch_alone[k],
                  (long long)switch_changed[k],
                  (long long)switch_combined[k]);
    }
    std::printf("\n");
  }
  // The verdict sides: the results of the profiles scale_pair and scale_chain with a reduced
  // model, the points tested, the results with a point that failed, and the largest violation
  // of such a point.
  std::printf("sides results %lld points %lld failed %lld worst %g\n",
              (long long)side_results,
              (long long)side_tested,
              (long long)side_failed,
              side_worst);
  // The verdict accepted: the presolves of models of the profile scale_chain with a point that
  // they accept, and those of them that reported infeasible.
  std::printf("accepted models %lld infeasible %lld exact %lld rejected %lld\n",
              (long long)accepted_models,
              (long long)accepted_infeasible,
              (long long)accepted_exact,
              (long long)accepted_rejected);
  for (const auto& t : parts) {
    std::printf("  part %lld x%s\n", (long long)t.second, t.first.c_str());
  }
  for (const auto& t : tally) {
    std::printf("  %lld x %s\n", (long long)t.second, t.first.c_str());
  }
  return failures != 0 || s_fail != 0 || second_changed != 0 || side_failed != 0 ||
         accepted_infeasible != 0 || accepted_rejected != 0;
}
