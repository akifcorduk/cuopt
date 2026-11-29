/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The constants and the derived sizes of a state on the device (section 4.8 of the M2
// spec).
// Created with an empty body by the build rules (task T12 of the M2 spec); task T11 writes
// the kernel and lets fills_kernel_built() return true.

#include "kernels.hpp"

namespace gprs {
namespace device {

bool fills_kernel_built() { return false; }

void launch_fills(void*, int32_t, int32_t, const int64_t*, const int32_t*, const derived_out_t&) {}

}  // namespace device
}  // namespace gprs
