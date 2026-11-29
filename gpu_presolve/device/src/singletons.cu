/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The singleton counts of the rows on the device (section 4.5 of the M2 spec).
// Created with an empty body by the build rules (task T12 of the M2 spec); task T9 writes
// the kernel and lets singletons_kernel_built() return true.

#include "kernels.hpp"

namespace gprs {
namespace device {

bool singletons_kernel_built() { return false; }

void launch_singletons(
  void*, int32_t, int32_t, const int32_t*, const int64_t*, const int32_t*, int32_t*)
{
}

}  // namespace device
}  // namespace gprs
