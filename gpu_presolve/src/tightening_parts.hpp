/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The tests of row tightening (rules.hpp (c)) that read a row and change nothing: the factor
// that makes the coefficients of an integer row integral, and the rounding of a side. Shared by
// the family (src/rules_tightening.cpp) and by its start filter (src/filters.cpp).

#include <gprs/assert.hpp>
#include <gprs/state.hpp>

#include <cmath>
#include <cstdint>

namespace gprs {
namespace tighten_parts {

// Largest factor that a row is multiplied with to make its coefficients integral.
constexpr int64_t max_integral_scale = 1000;
// Scaled coefficients above this are not taken as integers: a * (scale / gcd) must round to the
// integer that a * scale divided by the gcd is.
constexpr double max_integral_coefficient = 1e12;
// Share of the feasibility tolerance by which rounding the scaled coefficients to integers may
// move the activity of the row over the bounds of its columns.
constexpr double coefficient_rounding_share = 0.1;
// A side above this, in the row scaled to integers, is not rounded: below it the division of
// the rounded side by the gcd, both integers, gives a quotient whose floor and ceiling are exact.
constexpr double max_exact_side = 0x1p52;

// Denominator q <= limit of a continued-fraction convergent of x >= 0 with x * q integral
// within eps, or 0 when there is none.
GPRS_HD inline int64_t integral_denominator(double x, double eps, int64_t limit)
{
  double rest      = x - std::floor(x);
  int64_t previous = 0, q = 1;
  while (true) {
    double scaled = x * q;
    if (std::fabs(scaled - std::round(scaled)) <= eps) { return q; }
    rest         = 1. / rest;
    double digit = std::floor(rest);
    rest -= digit;
    // Also the end of an expansion whose last convergent missed eps by rounding (rest was 0).
    if (!(digit <= limit)) { return 0; }
    int64_t next = (int64_t)digit * q + previous;
    if (next > limit) { return 0; }
    previous = q;
    q        = next;
  }
}

// A side or a fixed term of this size is stored, as one double, with an error far below the
// feasibility tolerance (2^-53 / side_error of it). Above it the error can exceed the tolerance,
// and an edit that writes such a value changes the row by more than it proves.
GPRS_HD inline bool holds_tolerance(double size, const tolerances_t& tol)
{
  return size * tol.side_error <= tol.feasibility;
}

// The greatest common divisor of a >= 0 and b >= 0, not both 0; what std::gcd gives, as a
// function that a device kernel can call.
GPRS_HD inline int64_t common_divisor(int64_t a, int64_t b)
{
  if (a == 1 || b == 1) { return 1; }
  while (b != 0) {
    int64_t rest = a % b;
    a            = b;
    b            = rest;
  }
  return a;
}

// Factor scale / divisor that turns the free coefficients of the row into integers without a
// common divisor; rounding is set when a product is not an integer exactly. False when the row
// has no such factor within the limits above.
// `st` is a state_t or a view of its arrays with the same names (filter_view_t,
// src/filter_tests.hpp), which a device kernel passes.
template <typename state_like_t>
GPRS_HD inline bool integral_factor(const state_like_t& st,
                                    const tolerances_t& tol,
                                    int32_t row,
                                    double& scale,
                                    int64_t& divisor,
                                    bool& rounding)
{
  int64_t product = 1;
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!st.csr.live(e) || !st.is_live(st.csr.index[e])) { continue; }
    int64_t q =
      integral_denominator(std::fabs(st.csr.value[e]) * product, tol.zero, max_integral_scale);
    if (q == 0 || product * q > max_integral_scale) { return false; }
    product *= q;
  }
  scale        = product;
  divisor      = 0;
  rounding     = false;
  double drift = 0.;
  for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
    if (!st.csr.live(e)) { continue; }
    int32_t col = st.csr.index[e];
    if (!st.is_live(col)) { continue; }
    double scaled  = st.csr.value[e] * scale;
    double nearest = std::round(scaled);
    double delta   = std::fabs(scaled - nearest);
    if (delta > tol.zero || nearest == 0. || std::fabs(nearest) > max_integral_coefficient) {
      return false;
    }
    if (delta != 0.) {
      rounding = true;
      drift += delta * std::fmax(std::fabs(st.col_lower[col]), std::fabs(st.col_upper[col]));
    }
    divisor = common_divisor(divisor, (int64_t)std::fabs(nearest));
  }
  gprs_hd_assert(divisor >= 1);
  // Infinite when a rounded coefficient belongs to a column without a finite bound.
  return drift <= coefficient_rounding_share * tol.feasibility;
}

// One side of the free part of an integer row: scaled to integral coefficients, rounded within
// the feasibility tolerance of that row, divided by the gcd and rounded again, exactly.
struct rounded_side_t {
  double value = 0.;
  bool exact   = true;   // the scaled side is small enough for an exact division
  bool moved   = false;  // by more than the tolerance
};

GPRS_HD inline rounded_side_t round_side(
  double side, dd_t fixed_terms, double scale, int64_t divisor, bool is_lower, double feas)
{
  rounded_side_t r;
  double scaled   = dd_residual(side, fixed_terms) * scale;
  double integral = is_lower ? std::ceil(scaled - feas) : std::floor(scaled + feas);
  r.exact         = std::fabs(integral) <= max_exact_side;
  r.value         = is_lower ? std::ceil(integral / divisor) : std::floor(integral / divisor);
  r.moved         = std::fabs(r.value * divisor - scaled) > feas;
  return r;
}

}  // namespace tighten_parts
}  // namespace gprs
