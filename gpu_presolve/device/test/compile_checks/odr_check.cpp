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
// The function is implied_tolerance: a product that is added once, which g++ fuses. (The
// products of two_prod and dd_add_product are used twice, and g++ 14 and nvcc 12.9 leave them
// alone.)

#include "../../../src/implied.hpp"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifdef ODR_ENGINE

// A call that is not inlined: through a pointer the compiler cannot see through.
int main()
{
  double (*volatile tolerance)(const gprs::tolerances_t&, double) = gprs::implied_tolerance;
  // Input 30 of the self-test (src/arithmetic_self_test.hpp), with its stored result 15.
  gprs::tolerances_t tol;
  volatile double bound = 0x1.1fb0b9ebd575dp+27;
  double result         = tolerance(tol, bound);
  uint64_t bits;
  std::memcpy(&bits, &result, sizeof(bits));
  bool stored = bits == 0x3e96697f1cbd0352ull;
  std::printf(
    "\"engine_bits\": \"%016" PRIx64 "\", \"as_stored\": %s", bits, stored ? "true" : "false");
  return 0;
}

#else

// A source of another library that includes the header and keeps a copy of the function.
double (*volatile gprs_odr_other_copy)(const gprs::tolerances_t&, double) = gprs::implied_tolerance;

#endif
