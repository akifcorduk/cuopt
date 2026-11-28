/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The cases of the bit test (value_bits_test.cpp): every value function of the shared headers,
// the operations and library calls they are made of, and copies of four pieces of arithmetic
// that are still inside functions that take the state. One function, eval, runs a case on one
// input; the host loop (bits_host.cpp) and the device kernel (bits_device.cu) call it, so both
// sides run the same source and differ only in the compiler.

#include "../../src/implied.hpp"
#include "../../src/integral.hpp"

#include <gprs/numerics.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace gprs {
namespace bits {

constexpr int max_in  = 8;
constexpr int max_out = 8;

enum case_t : int {
  // Operations and library calls.
  prim_arith = 0,
  prim_fma,
  prim_round,
  prim_minmax,
  prim_minmax_zeros,
  prim_class,
  prim_grid,
  prim_convert,
  prim_to_integer,
  // include/gprs/numerics.hpp
  num_two_sum,
  num_two_prod,
  num_dd_value,
  num_dd_add_product,
  num_dd_sub_product,
  num_dd_add,
  num_dd_residual,
  num_is_infinite_term,
  num_activity_bound,
  num_activity_error,
  num_round_integer,
  num_activity_lanes,
  // src/implied.hpp
  imp_bound_rounding,
  imp_implied_tolerance,
  imp_side_readable,
  imp_candidate_slack,
  // src/integral.hpp
  int_integral_term,
  int_integral_side,
  int_drift_within,
  // Copies of arithmetic that is inside functions that take the state.
  copy_candidate,
  copy_alias_edge,
  copy_alias_compose,
  copy_implied_step,
  case_count
};

struct case_info_t {
  const char* name;
  // What the case calls.
  const char* calls;
  int n_in;
  int n_out;
  // Bit o set: output o is the bit image of a double (two NaNs with different bits are counted
  // apart from two different values).
  uint32_t double_outputs;
  // One of the functions that got GPRS_HD.
  bool header_function;
  // A difference is reported and does not fail the test: what the case computes is not defined
  // to the bit by the language, and no value function depends on it.
  bool informative;
};

inline const case_info_t& info(int fn)
{
  static const case_info_t table[case_count] = {
    {"prim_arith", "a + b, a - b, a * b, a / b", 2, 4, 0xf, false, false},
    {"prim_fma", "std::fma(a, b, c), std::fma(a, b, -c)", 3, 2, 0x3, false, false},
    {"prim_round", "std::fabs, std::ceil, std::floor, std::round", 1, 4, 0xf, false, false},
    {"prim_minmax",
     "std::fmax(a, b), std::fmin(a, b), without two zeros of opposite sign",
     2,
     2,
     0x3,
     false,
     false},
    {"prim_minmax_zeros",
     "std::fmax and std::fmin of two zeros with the signs of a and b, for finite a and b",
     2,
     2,
     0x3,
     false,
     true},
    {"prim_class",
     "std::isinf, std::isfinite, std::isnan, <, <=, ==, !(<=), > 0, !=",
     2,
     1,
     0x0,
     false,
     false},
    {"prim_grid",
     "std::frexp, std::ldexp, std::llround (rules_parallel_rows.cpp entry_hash)",
     1,
     4,
     0x5,
     false,
     false},
    {"prim_convert", "(double)uint32_t, (double)int32_t, (double)int64_t", 1, 3, 0x7, false, false},
    {"prim_to_integer",
     "(int64_t)x and (int64_t)std::fabs(std::round(x)) for |x| < 2^62 (rules_tightening.cpp:141)",
     1,
     2,
     0x0,
     false,
     false},
    {"two_sum", "numerics.hpp two_sum", 2, 2, 0x3, true, false},
    {"two_prod", "numerics.hpp two_prod (explicit fused multiply-add)", 2, 2, 0x3, true, false},
    {"dd_value", "numerics.hpp dd_value", 2, 1, 0x1, true, false},
    {"dd_add_product", "numerics.hpp dd_add_product", 4, 2, 0x3, true, false},
    {"dd_sub_product", "numerics.hpp dd_sub_product", 4, 2, 0x3, true, false},
    {"dd_add", "numerics.hpp dd_add", 4, 2, 0x3, true, false},
    {"dd_residual", "numerics.hpp dd_residual", 3, 1, 0x1, true, false},
    {"is_infinite_term", "numerics.hpp is_infinite_term", 2, 1, 0x0, true, false},
    {"activity_bound",
     "numerics.hpp min_activity_bound, max_activity_bound",
     3,
     2,
     0x3,
     true,
     false},
    {"activity_error", "numerics.hpp activity_error", 2, 1, 0x1, true, false},
    {"round_integer",
     "numerics.hpp round_lower_integer, round_upper_integer",
     1,
     2,
     0x3,
     true,
     false},
    {"activity_lanes", "numerics.hpp activity_lanes", 1, 1, 0x0, true, false},
    {"bound_rounding", "implied.hpp bound_rounding", 1, 1, 0x1, true, false},
    {"implied_tolerance", "implied.hpp implied_tolerance", 1, 1, 0x1, true, false},
    {"side_readable", "implied.hpp side_readable", 1, 1, 0x0, true, false},
    {"candidate_slack",
     "implied.hpp candidate_slack (explicit fused multiply-add)",
     6,
     1,
     0x1,
     true,
     false},
    {"integral_term", "integral.hpp integral_term", 5, 2, 0x2, true, false},
    {"integral_side", "integral.hpp integral_side", 2, 2, 0x2, true, false},
    {"drift_within", "integral.hpp drift_within, both units", 4, 2, 0x0, true, false},
    {"copy_candidate",
     "the arithmetic of implied.hpp candidate_of_finite_rest with candidate_slack",
     7,
     7,
     0x57,
     false,
     false},
    {"copy_alias_edge", "the arithmetic of alias_forest.cpp read_edge", 5, 8, 0x6f, false, false},
    {"copy_alias_compose",
     "alias_forest.cpp:196-197, scale and offset to the root",
     4,
     2,
     0x3,
     false,
     false},
    {"copy_implied_step",
     "rules_propagation.cpp:55-57, the step of an implied bound",
     1,
     1,
     0x1,
     false,
     false},
  };
  return table[fn];
}

GPRS_HD inline uint64_t to_bits(double x)
{
  uint64_t u;
  memcpy(&u, &x, sizeof(u));
  return u;
}

GPRS_HD inline double from_bits(uint64_t u)
{
  double x;
  memcpy(&x, &u, sizeof(x));
  return x;
}

// A count of updates from the bits of an input: the low 16 bits, or the low 32 when the sign
// bit is set.
GPRS_HD inline uint32_t count_of(double x)
{
  uint64_t u = to_bits(x);
  return (u >> 63) ? (uint32_t)u : (uint32_t)(u & 0xffff);
}

GPRS_HD inline void eval(int fn, const tolerances_t& tol, const double* in, uint64_t* out)
{
  switch (fn) {
    case prim_arith: {
      out[0] = to_bits(in[0] + in[1]);
      out[1] = to_bits(in[0] - in[1]);
      out[2] = to_bits(in[0] * in[1]);
      out[3] = to_bits(in[0] / in[1]);
      break;
    }
    case prim_fma: {
      out[0] = to_bits(std::fma(in[0], in[1], in[2]));
      out[1] = to_bits(std::fma(in[0], in[1], -in[2]));
      break;
    }
    case prim_round: {
      out[0] = to_bits(std::fabs(in[0]));
      out[1] = to_bits(std::ceil(in[0]));
      out[2] = to_bits(std::floor(in[0]));
      out[3] = to_bits(std::round(in[0]));
      break;
    }
    case prim_minmax: {
      // The standard leaves open which of +0 and -0 is the larger one: that pair is the case
      // prim_minmax_zeros, and here the second zero takes the sign of the first.
      double a = in[0], b = in[1];
      if (a == 0. && b == 0.) { b = a; }
      out[0] = to_bits(std::fmax(a, b));
      out[1] = to_bits(std::fmin(a, b));
      break;
    }
    case prim_minmax_zeros: {
      // The zeros are made at run time (x * 0 has the sign of a finite x): a compiler that
      // sees two constants folds the call, and its folding is not the library's answer
      // (g++ -O3 folded this case when the zeros were chosen by a test of the sign bit).
      if (std::isfinite(in[0]) && std::isfinite(in[1])) {
        double a = in[0] * 0.;
        double b = in[1] * 0.;
        out[0]   = to_bits(std::fmax(a, b));
        out[1]   = to_bits(std::fmin(a, b));
      }
      break;
    }
    case prim_class: {
      double a = in[0], b = in[1];
      uint64_t r = 0;
      r |= (uint64_t)(std::isinf(a) ? 1 : 0) << 0;
      r |= (uint64_t)(std::isfinite(a) ? 1 : 0) << 1;
      r |= (uint64_t)(std::isnan(a) ? 1 : 0) << 2;
      r |= (uint64_t)(a < b) << 3;
      r |= (uint64_t)(a <= b) << 4;
      r |= (uint64_t)(a == b) << 5;
      r |= (uint64_t)(!(a <= b)) << 6;
      r |= (uint64_t)(a > 0) << 7;
      r |= (uint64_t)(a != b) << 8;
      out[0] = r;
      break;
    }
    case prim_grid: {
      // As entry_hash of rules_parallel_rows.cpp, for the inputs it gives to the library.
      constexpr int mantissa_bits = 40;
      double x                    = in[0];
      int exponent                = 0;
      double mantissa             = 0.;
      double scaled               = 0.;
      int64_t grid                = 0;
      if (std::isfinite(x) && x != 0.) {
        mantissa = std::frexp(x, &exponent);
        scaled   = std::ldexp(mantissa, mantissa_bits);
        grid     = std::llround(scaled);
      }
      out[0] = to_bits(mantissa);
      out[1] = (uint64_t)(int64_t)exponent;
      out[2] = to_bits(scaled);
      out[3] = (uint64_t)grid;
      break;
    }
    case prim_convert: {
      uint64_t u = to_bits(in[0]);
      out[0]     = to_bits((double)(uint32_t)u);
      out[1]     = to_bits((double)(int32_t)(uint32_t)u);
      out[2]     = to_bits((double)(int64_t)u);
      break;
    }
    case prim_to_integer: {
      // A conversion out of the range of the integer is undefined in the language and is no
      // input of the engine: it gives 0 here.
      double x    = in[0];
      bool inside = std::fabs(x) < 0x1p+62;
      out[0]      = inside ? (uint64_t)(int64_t)x : 0;
      out[1]      = inside ? (uint64_t)(int64_t)std::fabs(std::round(x)) : 0;
      break;
    }
    case num_two_sum: {
      double error;
      out[0] = to_bits(two_sum(in[0], in[1], error));
      out[1] = to_bits(error);
      break;
    }
    case num_two_prod: {
      double error;
      out[0] = to_bits(two_prod(in[0], in[1], error));
      out[1] = to_bits(error);
      break;
    }
    case num_dd_value: {
      out[0] = to_bits(dd_value(dd_t{in[0], in[1]}));
      break;
    }
    case num_dd_add_product: {
      dd_t s{in[0], in[1]};
      dd_add_product(s, in[2], in[3]);
      out[0] = to_bits(s.hi);
      out[1] = to_bits(s.lo);
      break;
    }
    case num_dd_sub_product: {
      dd_t s{in[0], in[1]};
      dd_sub_product(s, in[2], in[3]);
      out[0] = to_bits(s.hi);
      out[1] = to_bits(s.lo);
      break;
    }
    case num_dd_add: {
      dd_t s = dd_add(dd_t{in[0], in[1]}, dd_t{in[2], in[3]});
      out[0] = to_bits(s.hi);
      out[1] = to_bits(s.lo);
      break;
    }
    case num_dd_residual: {
      out[0] = to_bits(dd_residual(in[0], dd_t{in[1], in[2]}));
      break;
    }
    case num_is_infinite_term: {
      out[0] = is_infinite_term(in[0], in[1], tol);
      break;
    }
    case num_activity_bound: {
      out[0] = to_bits(min_activity_bound(in[0], in[1], in[2]));
      out[1] = to_bits(max_activity_bound(in[0], in[1], in[2]));
      break;
    }
    case num_activity_error: {
      out[0] = to_bits(activity_error(count_of(in[0]), in[1]));
      break;
    }
    case num_round_integer: {
      out[0] = to_bits(round_lower_integer(in[0], tol));
      out[1] = to_bits(round_upper_integer(in[0], tol));
      break;
    }
    case num_activity_lanes: {
      out[0] = (uint64_t)(int64_t)activity_lanes((int32_t)(to_bits(in[0]) & 0x7fffffff));
      break;
    }
    case imp_bound_rounding: {
      out[0] = to_bits(bound_rounding(in[0]));
      break;
    }
    case imp_implied_tolerance: {
      out[0] = to_bits(implied_tolerance(tol, in[0]));
      break;
    }
    case imp_side_readable: {
      out[0] = side_readable(tol, in[0]);
      break;
    }
    case imp_candidate_slack: {
      candidate_t k;
      k.bound = in[0];
      k.side  = in[1];
      k.rest  = dd_t{in[2], in[3]};
      k.a     = in[4];
      k.error = in[5];
      out[0]  = to_bits(candidate_slack(k));
      break;
    }
    case int_integral_term: {
      integral_form_t f;
      f.drift = in[4];
      integral_term(tol, in[0], in[1], in[2], in[3], f);
      out[0] = f.integral;
      out[1] = to_bits(f.drift);
      break;
    }
    case int_integral_side: {
      integral_form_t f;
      integral_side(tol, in[0], in[1], f);
      out[0] = f.integral;
      out[1] = to_bits(f.side_error);
      break;
    }
    case int_drift_within: {
      integral_form_t f;
      f.drift      = in[1];
      f.side_error = in[2];
      out[0]       = drift_within(tol, in[3], in[0], f, drift_units_t::row);
      out[1]       = drift_within(tol, in[3], in[0], f, drift_units_t::column);
      break;
    }
    case copy_candidate: {
      // candidate_of_finite_rest: in = side, act.hi, act.lo, a, own bound, max_term, updates.
      // Bit 62 of the last input says whether the row has no infinite term, so that the own
      // term is taken out of the activity.
      candidate_t k;
      k.side           = in[0];
      k.rest           = dd_t{in[1], in[2]};
      k.a              = in[3];
      uint32_t updates = count_of(in[6]);
      if ((to_bits(in[6]) >> 62) & 1) {
        dd_sub_product(k.rest, k.a, in[4]);
        ++updates;
      }
      k.error      = activity_error(updates, in[5]);
      bool guarded = k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a);
      k.bound      = dd_residual(k.side, k.rest) / k.a;
      out[0]       = to_bits(k.rest.hi);
      out[1]       = to_bits(k.rest.lo);
      out[2]       = to_bits(k.error);
      out[3]       = guarded;
      out[4]       = to_bits(k.bound);
      out[5]       = std::isfinite(k.bound);
      out[6]       = to_bits(candidate_slack(k));
      break;
    }
    case copy_alias_edge: {
      // read_edge: in = child coefficient, parent coefficient, right-hand side, bounds of the
      // parent. Both forms of the map: for a continuous child and for an integer child.
      double child_coef = in[0], parent_coef = in[1], rhs = in[2];
      double scale  = -parent_coef / child_coef;
      double offset = rhs / child_coef;
      integral_form_t form;
      integral_term(tol, child_coef, parent_coef, in[3], in[4], form);
      integral_side(tol, child_coef, rhs, form);
      out[0] = to_bits(scale);
      out[1] = to_bits(offset);
      out[2] = to_bits(std::round(scale));
      out[3] = to_bits(std::round(offset));
      out[4] = form.integral;
      out[5] = to_bits(form.drift);
      out[6] = to_bits(form.side_error);
      out[7] = drift_within(tol, tol.integral_drift_share, child_coef, form, drift_units_t::row);
      break;
    }
    case copy_alias_compose: {
      // in = scale and offset of the edge, scale and offset of the parent to the root.
      out[0] = to_bits(in[0] * in[2]);
      out[1] = to_bits(in[0] * in[3] + in[1]);
      break;
    }
    case copy_implied_step: {
      double bound = in[0];
      double step =
        tol.implied_bound_step * std::fmax(tol.feasibility, tol.side_error * std::fabs(bound));
      out[0] = to_bits(std::fmax(step, implied_tolerance(tol, bound)));
      break;
    }
    default: break;
  }
}

}  // namespace bits
}  // namespace gprs
