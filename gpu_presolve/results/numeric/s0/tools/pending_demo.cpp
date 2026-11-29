/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The pending mechanism of tests/harness.hpp on small tests: one that passes, a pending one
// that fails as it should, and, by a define each, a pending one that passes (PASSING), a test
// that fails (FAILING), a pending one whose milestone is mistyped (MISTYPED), and pending ones
// that fail at a requirement, alone or next to a failed check (REQUIREMENT).
#include "harness.hpp"

GPRS_TEST(demo_a_test_that_passes) { GPRS_CHECK(1 + 1 == 2); }

GPRS_PENDING_TEST(demo_pending_that_fails, "M2", "Z1") { GPRS_CHECK_EQ(1 + 1, 3); }

#ifdef PASSING
GPRS_PENDING_TEST(demo_pending_that_passes, "M2", "Z2") { GPRS_CHECK(1 + 1 == 2); }
#endif

#ifdef FAILING
GPRS_TEST(demo_a_test_that_fails) { GPRS_CHECK_EQ(1 + 1, 3); }
#endif

#ifdef MISTYPED
GPRS_PENDING_TEST(demo_pending_with_a_mistyped_milestone, "M22", "Z3") { GPRS_CHECK_EQ(1 + 1, 3); }
GPRS_PENDING_TEST(demo_pending_without_a_milestone, "", "Z4") { GPRS_CHECK_EQ(1 + 1, 3); }
#endif

#ifdef REQUIREMENT
GPRS_PENDING_TEST(demo_pending_that_fails_at_a_requirement, "M3", "Z5")
{
  GPRS_REQUIRE(1 + 1 == 3);
  GPRS_CHECK_EQ(2 + 2, 5);
}
GPRS_PENDING_TEST(demo_pending_with_a_failed_check_and_requirement, "M3", "Z6")
{
  GPRS_CHECK_EQ(2 + 2, 5);
  GPRS_REQUIRE(1 + 1 == 3);
}
GPRS_PENDING_TEST(demo_pending_of_another_milestone, "M3", "Z7") { GPRS_CHECK_EQ(2 + 2, 5); }
#endif

int main(int argc, char** argv) { return gprs::test::run_all(argc, argv); }
