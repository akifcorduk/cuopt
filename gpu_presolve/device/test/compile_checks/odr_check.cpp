/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Why every source that includes the engine's headers needs -ffp-contract=off, not only the
// engine: an inline function that is not inlined at a call is one symbol of the program, and
// the linker keeps one copy of it, from whichever object comes first. odr_check.sh compiles
// this file twice, as the engine is compiled (ODR_ENGINE) and as cuOpt compiles a source of its
// own, links the two objects in both orders and runs both programs.
// The function is integral_term: its drift is a product added to a sum, which g++ and clang
// both fuse. (g++ 14 and nvcc 12.9 leave the products of two_prod and dd_add_product alone,
// because they are used twice; in implied_tolerance g++ fuses the product by a power of two,
// which changes nothing, where clang and nvcc fuse the other one.)

#include "../../../src/integral.hpp"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

typedef void (*term_t)(
  const gprs::tolerances_t&, double, double, double, double, gprs::integral_form_t&);

#ifdef ODR_ENGINE

// A call that is not inlined: through a pointer the compiler cannot see through.
int main()
{
  volatile term_t term = gprs::integral_term;
  // Inputs 25 to 29 of the self-test (src/arithmetic_self_test.hpp), with its stored result 14.
  gprs::tolerances_t tol;
  volatile double in[5] = {0x1.05b870800d1f5p+1,
                           0x1.ca02c4e030035p+3,
                           -0x1.b10c66a394e53p+5,
                           0x1.a886b5afcdab5p+6,
                           0x1.31b282133c387p-28};
  gprs::integral_form_t form;
  form.drift = in[4];
  term(tol, in[0], in[1], in[2], in[3], form);
  uint64_t bits;
  std::memcpy(&bits, &form.drift, sizeof(bits));
  bool stored = form.integral && bits == 0x3e4dde55db858a2cull;
  std::printf(
    "\"engine_bits\": \"%016" PRIx64 "\", \"as_stored\": %s", bits, stored ? "true" : "false");
  return 0;
}

#else

// A source of another library that includes the header and keeps a copy of the function.
volatile term_t gprs_odr_other_copy = gprs::integral_term;

#endif
