/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The comparison of a host-built and a device-built state, array by array (section 6.2 of
// the M2 spec).
// Created without a test by the build rules (task T12 of the M2 spec), so that the test list of
// CMakeLists.txt is complete; task T8 writes it. Until then CTest reports it as skipped:
// exit code 77 is the SKIP_RETURN_CODE of every test of the project.

#include <cstdio>

int main()
{
  printf("gprs_state_compare: not written yet (task T8), skipped\n");
  return 77;
}
