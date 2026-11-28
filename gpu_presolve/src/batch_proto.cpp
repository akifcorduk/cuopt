/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Batch prototype of milestone M0 of the Stage 1 GPU plan. Scratch code behind the environment
// variable GPRS_BATCH, a sum of bits (the full text is at the top of gprs/batch_proto.hpp):
//    1  bound propagation as batch rounds        2  row rules as batch rounds, repaired
//    4  work lists in ascending index            8  AM-1: no verdict from a crossing (row rules)
//   16  AM-2: integer rounding per candidate    32  row rules without the repair (designer's form)
// Unset or 0: the engine of the project branch. 7: the form the design round measured.
// 31: 7 with both amendments. The rounds themselves are in rules_rows_batch.cpp and
// rules_propagation_batch.cpp (files of their own, so that the sequential loops compile as on
// the project branch), the sorted lists in gprs/state.hpp (frontier_set_t::take).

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
