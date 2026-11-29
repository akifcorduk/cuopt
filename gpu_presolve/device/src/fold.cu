/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The fold of both activities in lane order on the device (section 4.6 of the M2 spec).
// Created with an empty body by the build rules (task T12 of the M2 spec); task T10 writes
// the kernel and lets fold_kernel_built() return true.

#include "kernels.hpp"

namespace gprs {
namespace device {

bool fold_kernel_built() { return false; }

size_t fold_scratch_bytes(int32_t, const build_variants_t&) { return 0; }

void launch_fold(void*,
                 int32_t,
                 int64_t,
                 const int64_t*,
                 const int32_t*,
                 const double*,
                 const double*,
                 const double*,
                 tolerances_t,
                 const int32_t*,
                 activity_out_t,
                 activity_out_t,
                 int32_t*,
                 void*,
                 size_t,
                 const build_variants_t&)
{
}

}  // namespace device
}  // namespace gprs
