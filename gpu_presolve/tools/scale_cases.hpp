/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The models of the campaign profiles scale_pair and scale_chain, which no options of the
// generator make (tools/gprs_fuzz.cpp has the verdicts that judge them). Shared with
// tools/gprs_ident.cpp, so that the two tools run one set of models.
// As in tests/oracle.cpp, two draws never stand in one expression whose operands the language
// does not sequence (the two sides of + or *, two arguments of a call): a seed has to give one
// model with every compiler. tools/draw_order_scan.py lists such places, and
// tests/test_generator_models.cpp holds the models of a list of seeds.

#include "../tests/oracle.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace gprs_tools {

using namespace gprs;
using oracle::case_t;

// How a model of scale_chain_case is judged on the presolve that takes the sides of rows of
// unequal size: not at all, by the verdicts sides and second, or by accepted as well.
enum class taken_t { no, sides, all };

// The profiles whose models come from scale_pair_case and scale_chain_case and not from the
// generator.
constexpr const char* scale_pair_profile  = "scale_pair";
constexpr const char* scale_chain_profile = "scale_chain";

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
inline case_t scale_pair_case(uint64_t seed)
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
inline case_t scale_chain_case(uint64_t seed, std::vector<double>& accepted, taken_t& taken)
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
  // that hold y and z. The two draws were the operands of one sum until 2026-11-29, where the
  // compiler chooses their order: Apple clang drew the integer first and GCC 14 the steps. The
  // order of clang, which is that of the text, is what a seed stands for.
  int32_t from_integer = rng.uniform(2, 9);
  int32_t from_steps   = rng.uniform(-1000, 1000);
  double from          = -(double)from_integer + grid * from_steps;
  int32_t kind         = rng.uniform(0, 6);
  taken                = kind == 5 ? taken_t::no : taken_t::all;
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

}  // namespace gprs_tools
