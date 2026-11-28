/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Reaches integral_denominator and round_side of rules_tightening.cpp, which live in an
// anonymous namespace, by including the engine source: m0_host_check compares them with the
// copies in m0_ops.hpp. For the check only.

#include "../../src/rules_tightening.cpp"

namespace gprs {
namespace m0 {

int64_t engine_integral_denominator(double x, double eps, int64_t limit)
{
  return integral_denominator(x, eps, limit);
}

void engine_round_side(double side,
                       dd_t fixed_terms,
                       double scale,
                       int64_t divisor,
                       bool is_lower,
                       double feas,
                       double& value,
                       bool& exact,
                       bool& moved)
{
  rounded_side_t r = round_side(side, fixed_terms, scale, divisor, is_lower, feas);
  value            = r.value;
  exact            = r.exact;
  moved            = r.moved;
}

}  // namespace m0
}  // namespace gprs
