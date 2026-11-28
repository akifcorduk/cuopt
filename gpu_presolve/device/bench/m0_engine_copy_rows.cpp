/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Reaches row_key of rules_parallel_rows.cpp, which lives in an anonymous namespace, by
// including the engine source: m0_host_check compares it with the copy in m0_ops.hpp. The
// object file of this translation unit stands in for the library's object of the same source
// at link time. For the check only.

#include "../../src/rules_parallel_rows.cpp"

namespace gprs {
namespace m0 {

void engine_row_key(const state_t& st, int32_t row, uint64_t& hash, int32_t& length)
{
  row_key_t key = row_key(st, row, true);
  hash          = key.hash;
  length        = key.length;
}

}  // namespace m0
}  // namespace gprs
