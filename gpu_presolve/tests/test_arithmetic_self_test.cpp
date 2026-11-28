/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// src/arithmetic_self_test.hpp: the stored result bits are the ones of this build, and each
// thing the self-test is there to notice gives other bits on its inputs.

#include "../src/arithmetic_self_test.hpp"
#include "harness.hpp"

#include <cfenv>
#include <cmath>
#include <cstring>

#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

using namespace gprs;

namespace {

// The inputs, read through memory that the compiler does not see through.
void inputs(double* in)
{
  self_test_fill_inputs(in);
  volatile double opaque[self_test_inputs];
  for (int32_t i = 0; i < self_test_inputs; ++i) {
    opaque[i] = in[i];
  }
  for (int32_t i = 0; i < self_test_inputs; ++i) {
    in[i] = opaque[i];
  }
}

uint64_t image(double x)
{
  uint64_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

}  // namespace

GPRS_TEST(arithmetic_self_test_passes)
{
  GPRS_CHECK_EQ(run_arithmetic_self_test(), 0u);
  double in[self_test_inputs];
  inputs(in);
  GPRS_CHECK_EQ(arithmetic_self_test(in), 0u);
}

GPRS_TEST(arithmetic_self_test_sees_a_fused_product_and_sum)
{
  // What a compiler that contracts makes of the sums: the product enters the sum unrounded.
  double in[self_test_inputs];
  inputs(in);
  uint64_t stored[self_test_results];
  self_test_compute(in, stored);

  // dd_add_product and dd_sub_product: hi + a * b.
  GPRS_CHECK(image(std::fma(in[7], in[8], in[5])) != stored[2]);
  GPRS_CHECK(image(std::fma(-in[11], in[12], in[9])) != stored[4]);
  // The rest of the candidate: activity - a * own.
  GPRS_CHECK(image(std::fma(-in[16], in[17], in[14])) != stored[6]);
  // The alias offset.
  GPRS_CHECK(image(std::fma(in[22], in[23], in[24])) != stored[12]);
  // The drift of integral_term: drift + delta * reach.
  double ratio = in[26] / in[25];
  double delta = std::fabs(ratio - std::round(ratio));
  double reach = std::fmax(std::fabs(in[27]), std::fabs(in[28]));
  GPRS_CHECK(image(std::fma(delta, reach, in[29])) != stored[14]);
  // implied_tolerance: rounding + share * feasibility.
  double rounding = candidate_rounding_units * rounding_unit * std::fabs(in[30]);
  GPRS_CHECK(image(2. * std::fma(in[2], in[0], rounding)) != stored[15]);
  // The fold: the second term of lane 0.
  double first = in[31] * in[32];
  GPRS_CHECK(image(std::fma(in[39], in[40], first)) != image(first + in[39] * in[40]));
}

GPRS_TEST(arithmetic_self_test_sees_a_multiply_add_that_is_not_fused)
{
  // A fused multiply-add computed as a product and a sum gives no rounding error of a product.
  double in[self_test_inputs];
  inputs(in);
  uint64_t stored[self_test_results];
  self_test_compute(in, stored);
  double product = in[3] * in[4];
  GPRS_CHECK(image(product - product) != stored[1]);
  // candidate_slack on 1 / 3: three thirds are 1 in double arithmetic, and the slack would be 0.
  double third = in[20] / in[21];
  GPRS_CHECK_EQ(third * in[21] - in[20], 0.);
  GPRS_CHECK(stored[11] != image(0.));
}

GPRS_TEST(arithmetic_self_test_sees_the_rounding_mode)
{
  const int modes[3] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  for (int mode : modes) {
    std::fesetround(mode);
    uint32_t failed = run_arithmetic_self_test();
    std::fesetround(FE_TONEAREST);
    GPRS_CHECK((failed & self_test_rounding_mode) != 0);
  }
  GPRS_CHECK_EQ(run_arithmetic_self_test(), 0u);
}

GPRS_TEST(arithmetic_self_test_sees_flush_to_zero)
{
#if defined(__x86_64__)
  // Flush to zero and denormals are zero.
  unsigned int saved = _mm_getcsr();
  _mm_setcsr(saved | 0x8040);
  uint32_t failed = run_arithmetic_self_test();
  _mm_setcsr(saved);
  GPRS_CHECK((failed & self_test_subnormal) != 0);
#elif defined(FE_DFL_DISABLE_DENORMS_ENV)
  std::fenv_t saved;
  std::fegetenv(&saved);
  std::fesetenv(FE_DFL_DISABLE_DENORMS_ENV);
  uint32_t failed = run_arithmetic_self_test();
  std::fesetenv(&saved);
  GPRS_CHECK((failed & self_test_subnormal) != 0);
#endif
  GPRS_CHECK_EQ(run_arithmetic_self_test(), 0u);
}
