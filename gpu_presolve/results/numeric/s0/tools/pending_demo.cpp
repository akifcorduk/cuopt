/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The pending mechanism of tests/harness.hpp on four tests: one that passes, one that fails, a
// pending one that fails and, with -DPASSING, a pending one that passes.
#include "harness.hpp"

GPRS_TEST(demo_a_test_that_passes) { GPRS_CHECK(1 + 1 == 2); }

GPRS_PENDING_TEST(demo_pending_that_fails, "M9", "Z1") { GPRS_CHECK_EQ(1 + 1, 3); }

#ifdef PASSING
GPRS_PENDING_TEST(demo_pending_that_passes, "M9", "Z2") { GPRS_CHECK(1 + 1 == 2); }
#endif

#ifdef FAILING
GPRS_TEST(demo_a_test_that_fails) { GPRS_CHECK_EQ(1 + 1, 3); }
#endif

int main(int argc, char** argv) { return gprs::test::run_all(argc, argv); }
