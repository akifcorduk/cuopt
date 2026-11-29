/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// launch_fills() against the host (section 4.8 of the M2 spec).
// Created without a test by the build rules (task T12 of the M2 spec), so that the test list of
// CMakeLists.txt is complete; task T11 writes it. Until then CTest reports it as skipped:
// exit code 77 is the SKIP_RETURN_CODE of every test of the project.

#include <cstdio>

int main()
{
  printf("fills_test: not written yet (task T11), skipped\n");
  return 77;
}
