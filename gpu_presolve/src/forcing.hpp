/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The forcing test (rules.hpp (a)) on a set of free entries: an activity of the entries meets
// its side, so every one of their columns sits at the bound that gives that activity. Shared by
// the forcing row, which evaluates it on the free entries of a row, and by simple probing
// (rules.hpp (g)), which evaluates it on the free entries of an equation other than its binary,
// once for each value of the binary.

#include <gprs/numerics.hpp>

#include <cmath>

namespace gprs {

// A bound of a continuous column lies up to 4 rounding units of its size outside the value that
// its row gives (bound propagation), so a column of a row that is forcing in exact terms sits
// up to that many units of its bound off it; twice that is allowed.
// Not options_t::forcing_rounding_units, which is the band of the undo of a forcing column
// (postsolve.hpp) and does not reach this test: the forcing test has no option.
constexpr double forcing_rounding_units = 8.;

// What the test reads of the entries: the smallest and the largest magnitude of their
// coefficients, whether one of the columns is continuous, and the smallest |a * value| among
// the continuous ones, value being the bound of the column that gives the activity.
struct forcing_entries_t {
  double smallest      = inf;
  double largest       = 0.;
  bool continuous      = false;
  double smallest_term = inf;

  GPRS_HD void add(double a, double value, bool is_continuous)
  {
    double magnitude = std::fabs(a);
    if (magnitude < smallest) { smallest = magnitude; }
    if (magnitude > largest) { largest = magnitude; }
    continuous = continuous || is_continuous;
    if (is_continuous && std::fabs(a * value) < smallest_term) {
      smallest_term = std::fabs(a * value);
    }
  }
};

// The part of the test that needs no entry: no set of entries is forcing with a gap beyond the
// feasibility tolerance.
GPRS_HD inline bool forcing_possible(const tolerances_t& tol, double gap, double error)
{
  return std::fabs(gap) + error <= tol.feasibility;
}

// gap is side - activity, error the error bound of the activity, and the activity is the minimum
// (at_minimum) or the maximum one of the entries. They are forcing when the gap is zero within
// feasibility / dynamism. That alone keeps a feasible point within feasibility / max|a| of the
// fixed one, which is above the tolerance when every coefficient is below 1, so the tolerance
// is feasibility * min|a| / max(1, max|a|).
// An integer column has no point between its bound and that distance. A continuous column has:
// the points lie up to slack / |a| off the bound, where the slack is what the activity can
// still move towards the side, and putting the column on the bound moves them all onto it.
// Another row that holds the column with a larger coefficient is then violated by more than the
// slack; with bounds that propagation left a step short of their limit that makes a feasible
// model infeasible. So entries with a continuous column are forcing only when the slack is
// rounding for every one of them: the error bound of the activity and forcing_rounding_units
// rounding units of the smallest term of a continuous column, so that no such column sits
// further off its bound than that many rounding units of the bound. (In units of the sum of the
// terms, a slack of 3.5e-8 next to a term of 4e7 lets a column with the coefficient 100 and
// the bound 1 sit 3.5e-10 off it, which a row that holds the column with 1e7 reads as 3.5e-3.)
// An activity beyond the side, within the tolerance, has no such point and is forcing as
// before.
GPRS_HD inline bool forcing(
  const tolerances_t& tol, const forcing_entries_t& f, double gap, double error, bool at_minimum)
{
  double tolerance = tol.feasibility * f.smallest / (f.largest > 1. ? f.largest : 1.);
  if (!(std::fabs(gap) + error <= tolerance)) { return false; }
  double slack = at_minimum ? gap : -gap;
  return !(f.continuous &&
           slack > error + forcing_rounding_units * rounding_unit * f.smallest_term);
}

}  // namespace gprs
