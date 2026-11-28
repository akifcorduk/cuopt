/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The self-test of the shared arithmetic: a handful of inputs with the result bits that the
// engine's value functions give for them when products and sums are not fused, the fused
// multiply-add is one, the thread rounds to nearest and subnormal numbers are kept. A library
// that was built or is run otherwise gets other bits for at least one of them.
//
// Nothing calls it yet. It is meant to run once per process in the host library (at the first
// presolve call) and once per device context in the device library (one thread of one kernel),
// and to fail hard on a result other than 0. The tests of it are tests/
// test_arithmetic_self_test.cpp (host) and device/test/value_bits_test.cpp (device).

#include "implied.hpp"
#include "integral.hpp"

#include <gprs/numerics.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace gprs {

constexpr int32_t self_test_inputs  = 48;
constexpr int32_t self_test_results = 23;

// One bit of the result of arithmetic_self_test per group of results.
enum self_test_case_t : uint32_t {
  self_test_fma               = 1u << 0,  // two_prod: the fused multiply-add is one
  self_test_dd_add_product    = 1u << 1,  // sum and product are not fused
  self_test_dd_sub_product    = 1u << 2,
  self_test_candidate         = 1u << 3,  // the rest of an activity, its error bound, the bound
  self_test_candidate_slack   = 1u << 4,  // the fused multiply-add of candidate_slack
  self_test_alias_offset      = 1u << 5,  // scale * offset + offset of a composed alias
  self_test_integral_term     = 1u << 6,
  self_test_implied_tolerance = 1u << 7,
  self_test_fold              = 1u << 8,  // five terms in four lanes and their merge
  self_test_rounding_mode     = 1u << 9,  // round to nearest, ties to even
  self_test_subnormal         = 1u << 10  // no flush to zero, subnormal inputs are not zero
};

// The inputs. A caller hands them to arithmetic_self_test through memory that the compiler
// cannot see through (run_arithmetic_self_test below; an uploaded array on the device): a
// compiler folds constants without fusing, whatever it does to the code it emits.
inline void self_test_fill_inputs(double* in)
{
  static const double table[self_test_inputs] = {
    // 0-2: feasibility, zero and activity_error_share of tolerances_t.
    1e-6,
    1e-9,
    0.1,
    // 3-4: two_prod.
    0x1.199879f417625p+1,
    0x1.d063810a2fd1fp-2,
    // 5-8: dd_add_product: hi, lo, a, b.
    -0x1.bba58162199dbp+4,
    0x1.5a2ce7e487a3ep-49,
    0x1.8d719f35e4606p+2,
    0x1.a193b4bec0221p+3,
    // 9-12: dd_sub_product: hi, lo, a, b.
    0x1.34ed722b08684p+6,
    0x1.33f1d3aa9ec47p-49,
    0x1.9f8948eee1502p+3,
    -0x1.83e217c52ebf8p+1,
    // 13-19: candidate: side, activity hi and lo, a, own bound, largest term, updates.
    0x1.61bd78b92b4f2p+5,
    0x1.7f4c07102e80dp+8,
    0x1.6f143461705a1p-46,
    0x1.d2c107b0bd6e1p+2,
    0x1.0285d527fba8cp+2,
    0x1.f4p+8,
    12.,
    // 20-21: candidate_slack on side 1, an empty rest and a = 3: the bound 1 / 3 times 3 is 1
    // in double arithmetic and is not 1.
    1.,
    3.,
    // 22-24: alias offset: scale, offset of the parent, offset of the edge.
    0x1.05c52d493fc9dp+2,
    0x1.0eed4495bbf3fp+4,
    0x1.53a950a204531p+1,
    // 25-29: integral_term: a, b, lower, upper, the drift before.
    0x1.05b870800d1f5p+1,
    0x1.ca02c4e030035p+3,
    -0x1.b10c66a394e53p+5,
    0x1.a886b5afcdab5p+6,
    0x1.31b282133c387p-28,
    // 30: implied_tolerance: the bound.
    0x1.1fb0b9ebd575dp+27,
    // 31-40: the fold: five pairs of coefficient and bound.
    -0x1.bc7ee92999023p+0,
    0x1.d40c611f0a5aep+2,
    -0x1.0b7bba931d1ap+0,
    0x1.2be179369c18fp+3,
    0x1.4620cece90993p+4,
    0x1.8b1bce5be34aep+2,
    0x1.e6729b7fb54f2p+1,
    0x1.70c24d4ed687ap+4,
    -0x1.3734c4cea2e8cp+4,
    -0x1.091a9dd950f65p+1,
    // 41-43: rounding mode: 1, half a unit in the last place of 1, three quarters of it.
    1.,
    0x1p-53,
    0x1.8p-53,
    // 44-47: subnormal numbers: the smallest normal number, 1 / 2, the smallest subnormal
    // number, 2^60.
    0x1p-1022,
    0.5,
    0x1p-1074,
    0x1p+60};
  for (int32_t i = 0; i < self_test_inputs; ++i) {
    in[i] = table[i];
  }
}

// The results for the inputs, as the bit images of doubles (result 13 is a flag, 1 or 0).
GPRS_HD inline void self_test_compute(const double* in, uint64_t* out)
{
  double r[self_test_results];
  tolerances_t tol;
  tol.feasibility          = in[0];
  tol.zero                 = in[1];
  tol.activity_error_share = in[2];

  double error;
  r[0] = two_prod(in[3], in[4], error);
  r[1] = error;

  dd_t s{in[5], in[6]};
  dd_add_product(s, in[7], in[8]);
  r[2] = s.hi;
  r[3] = s.lo;

  s = dd_t{in[9], in[10]};
  dd_sub_product(s, in[11], in[12]);
  r[4] = s.hi;
  r[5] = s.lo;

  // As candidate_of_finite_rest for a row without an infinite term.
  candidate_t k;
  k.side = in[13];
  k.rest = dd_t{in[14], in[15]};
  k.a    = in[16];
  dd_sub_product(k.rest, k.a, in[17]);
  k.error = activity_error((uint32_t)in[19] + 1, in[18]);
  k.bound = dd_residual(k.side, k.rest) / k.a;
  r[6]    = k.rest.hi;
  r[7]    = k.rest.lo;
  r[8]    = k.error;
  r[9]    = k.bound;
  r[10]   = candidate_slack(k);

  candidate_t third;
  third.side  = in[20];
  third.rest  = dd_t{0., 0.};
  third.a     = in[21];
  third.error = 0.;
  third.bound = dd_residual(third.side, third.rest) / third.a;
  r[11]       = candidate_slack(third);

  // As alias_forest.cpp: offset[v] = map.scale * offset[u] + map.offset.
  r[12] = in[22] * in[23] + in[24];

  integral_form_t form;
  form.drift = in[29];
  integral_term(tol, in[25], in[26], in[27], in[28], form);
  r[13] = form.integral ? 1. : 0.;
  r[14] = form.drift;

  r[15] = implied_tolerance(tol, in[30]);

  dd_t lane[4];
  for (int32_t t = 0; t < 5; ++t) {
    dd_add_product(lane[t & 3], in[31 + 2 * t], in[32 + 2 * t]);
  }
  lane[0] = dd_add(lane[0], lane[2]);
  lane[1] = dd_add(lane[1], lane[3]);
  lane[0] = dd_add(lane[0], lane[1]);
  r[16]   = lane[0].hi;
  r[17]   = lane[0].lo;

  r[18] = in[41] + in[42];
  r[19] = in[41] + in[43];
  r[20] = -in[41] - in[43];

  r[21] = in[44] * in[45];
  r[22] = in[46] * in[47];

  memcpy(out, r, sizeof(r));
}

// 0, or the cases (self_test_case_t) with a result that is not the stored one.
GPRS_HD inline uint32_t arithmetic_self_test(const double* in)
{
  // Bits that the host engine gives (aarch64 with clang and x86-64 with gcc, -ffp-contract=off)
  // and that the device gives with --fmad=false.
  const uint64_t expected[self_test_results] = {
    0x3fefed1d0f29dc9f, 0xbc832d23c7988214, 0x404aa78a48030b46, 0x3d0509c10acd3156,
    0x405d25453ed424d0, 0x3d058d2fa9f3130a, 0x40761d65e45648ac, 0x3d2b94a65104832e,
    0x3a19640000000000, 0xc0453a2365000e3f, 0x3d18a20682287e3b, 0x3ca5555555555555,
    0x4051fa5ddf4ba34d, 0x3ff0000000000000, 0x3e4dde55db858a2c, 0x3e96697f1cbd0352,
    0x406ce70442daa5c6, 0xbd11b0bb1bca1346, 0x3ff0000000000000, 0x3ff0000000000001,
    0xbff0000000000001, 0x0008000000000000, 0x0090000000000000};
  const uint32_t group[self_test_results] = {self_test_fma,
                                             self_test_fma,
                                             self_test_dd_add_product,
                                             self_test_dd_add_product,
                                             self_test_dd_sub_product,
                                             self_test_dd_sub_product,
                                             self_test_candidate,
                                             self_test_candidate,
                                             self_test_candidate,
                                             self_test_candidate,
                                             self_test_candidate_slack,
                                             self_test_candidate_slack,
                                             self_test_alias_offset,
                                             self_test_integral_term,
                                             self_test_integral_term,
                                             self_test_implied_tolerance,
                                             self_test_fold,
                                             self_test_fold,
                                             self_test_rounding_mode,
                                             self_test_rounding_mode,
                                             self_test_rounding_mode,
                                             self_test_subnormal,
                                             self_test_subnormal};
  uint64_t out[self_test_results];
  self_test_compute(in, out);
  uint32_t failed = 0;
  for (int32_t i = 0; i < self_test_results; ++i) {
    if (out[i] != expected[i]) { failed |= group[i]; }
  }
  return failed;
}

// The self-test on the host.
inline uint32_t run_arithmetic_self_test()
{
  double in[self_test_inputs];
  self_test_fill_inputs(in);
  volatile double opaque[self_test_inputs];
  for (int32_t i = 0; i < self_test_inputs; ++i) {
    opaque[i] = in[i];
  }
  for (int32_t i = 0; i < self_test_inputs; ++i) {
    in[i] = opaque[i];
  }
  return arithmetic_self_test(in);
}

}  // namespace gprs
