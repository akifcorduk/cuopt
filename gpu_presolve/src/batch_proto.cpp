/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/batch_proto.hpp>

#include <cstdlib>

namespace gprs {
namespace proto {
namespace detail {

bool mode_from_env = std::getenv("GPRS_BATCH") != nullptr;
int mode_value     = mode_from_env ? std::atoi(std::getenv("GPRS_BATCH")) : 0;
counters_t counter_values;

}  // namespace detail

void set_mode(int bits) { detail::mode_value = bits; }

void note_call(int family, int64_t rounds)
{
  counters_t& c = counters();
  ++c.calls[family];
  c.rounds[family] += rounds;
  if (rounds > c.max_rounds[family]) { c.max_rounds[family] = rounds; }
  int bin = rounds <= 1      ? 0
            : rounds == 2    ? 1
            : rounds == 3    ? 2
            : rounds <= 10   ? 3
            : rounds <= 32   ? 4
            : rounds <= 100  ? 5
            : rounds <= 1000 ? 6
                             : 7;
  ++c.hist[family][bin];
}

}  // namespace proto
}  // namespace gprs
