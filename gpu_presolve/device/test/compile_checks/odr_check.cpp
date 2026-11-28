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

#include <gprs/numerics.hpp>

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifdef ODR_ENGINE

// A call that is not inlined: through a pointer the compiler cannot see through.
int main()
{
  void (*volatile add_product)(gprs::dd_t&, double, double) = gprs::dd_add_product;
  // The inputs of the self-test (src/arithmetic_self_test.hpp), with their stored result.
  gprs::dd_t s{-0x1.bba58162199dbp+4, 0x1.5a2ce7e487a3ep-49};
  add_product(s, 0x1.8d719f35e4606p+2, 0x1.a193b4bec0221p+3);
  uint64_t hi;
  std::memcpy(&hi, &s.hi, sizeof(hi));
  bool stored = hi == 0x404aa78a48030b46ull;
  std::printf(
    "\"engine_bits\": \"%016" PRIx64 "\", \"as_stored\": %s", hi, stored ? "true" : "false");
  return 0;
}

#else

// A source of another library that includes the header and keeps a copy of the function.
void (*volatile gprs_odr_other_copy)(gprs::dd_t&, double, double) = gprs::dd_add_product;

#endif
