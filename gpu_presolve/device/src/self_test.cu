/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The call site of the arithmetic self-test at context creation (section 3.4 of the M2 spec;
// amendment AM-44 (d) of the GPU plan): the test "runs at the first host call and at device
// context creation and fails hard". The test itself is the work of milestone M1 of the GPU
// plan, which is not in this tree: the function is empty and says that no test ran. Whichever
// of M1 and M2 is merged second fills it.

#include "runtime.hpp"

namespace gprs {
namespace device {

bool arithmetic_self_test() { return false; }

}  // namespace device
}  // namespace gprs
