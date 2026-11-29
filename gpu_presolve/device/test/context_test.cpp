/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device context and the image memory on both paths (task T7 of the M2 spec); with
// --warm-up the warm-up test of section 3.4 (task T8).
// Created without a test by the build rules (task T12 of the M2 spec), so that the test list of
// CMakeLists.txt is complete; task T7 writes it. Until then CTest reports it as skipped:
// exit code 77 is the SKIP_RETURN_CODE of every test of the project.

#include <cstdio>

int main()
{
  printf("context_test: not written yet (task T7), skipped\n");
  return 77;
}
