/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Batch prototype of the Stage 1 GPU plan (design round "one algorithm, two executors",
// milestone M0). Scratch code behind a switch, not part of the engine: with GPRS_BATCH unset or
// 0 every rule runs as on the project branch, bit for bit.
//
// The switch is the environment variable GPRS_BATCH, read once when the library is loaded. Its
// value is a sum of bits:
//
//    1  Bound propagation runs as batch rounds (rules_propagation.cpp, run_batch): the
//       candidates of every listed row are computed on the state as the round found it, reduced
//       per column and side to the tightest one, and applied in ascending column index. The
//       budget is tested between two rounds.
//    2  The row rules run as batch rounds (rules_rows.cpp, run_batch): every listed row is
//       tested on the state as the round found it; rows are deleted and bounds written after
//       the last test. With the repair of the validity critique: a row that gives a bound
//       (singleton row, forcing row) is deleted in its round only when the bounds written to
//       its columns are at least as tight as its own, rounded, candidates; otherwise it stays
//       and is listed again.
//    4  Every work list is served in ascending index (frontier_set_t::take sorts).
//    8  Amendment AM-1 of the plan, for bit 2: a crossing between two candidates of one round
//       gives no infeasible verdict, whatever its size. The column takes the upper candidate,
//       the row whose candidate was cut stays (the repair above) and its next visit decides
//       with today's tests in its own units. Propagation keeps its verdict in column units.
//   16  Amendment AM-2 of the plan, for bits 1 and 2: the candidate of an integer column is
//       rounded (round_lower_integer / round_upper_integer) before the reduction, which then
//       runs on the rounded values; among equal values the first candidate in the order of the
//       round wins. Without the bit the reduction runs on the unrounded values and its result
//       is rounded.
//   32  For bit 2, the round without the repair (the designer's form): a row that gives a
//       bound is always deleted in its round. Only to reproduce the validity critique.
//
// 7 is the form that the design round measured on the 240 benchmark dumps. 31 adds both
// amendments. Bits 8, 16 and 32 do nothing without the bits they refer to.
//
// A second switch, GPRS_STEP_DUMP, writes single steps of the batch rounds to files
// (gprs/step_dump.hpp).

#include <cstdint>

namespace gprs {
namespace proto {

constexpr int batch_propagation = 1;
constexpr int batch_row_rules   = 2;
constexpr int ascending_lists   = 4;
constexpr int am1_no_verdict    = 8;
constexpr int am2_round_first   = 16;
constexpr int no_repair         = 32;

struct counters_t {
  // index 0 row rules, 1 propagation
  int64_t calls[2]        = {0, 0};
  int64_t rounds[2]       = {0, 0};
  int64_t max_rounds[2]   = {0, 0};
  int64_t visits[2]       = {0, 0};
  int64_t rounds_small[2] = {0, 0};  // rounds with fewer than 1000 listed rows
  // calls by rounds: 1, 2, 3, 4-10, 11-32, 33-100, 101-1000, more
  int64_t hist[2][8] = {{0}, {0}};
  // Row rules, bit 2: rows that gave a bound and were not deleted in their round.
  int64_t kept_givers = 0;
  // Row rules, bits 2 and 8: columns whose two candidates crossed by more than the tolerance
  // and got the upper candidate instead of an infeasible verdict.
  int64_t crossings_cut = 0;
};

namespace detail {
extern int mode_value;
extern bool mode_from_env;
extern counters_t counter_values;
}  // namespace detail

inline int mode() { return detail::mode_value; }
// True when GPRS_BATCH was set in the environment, to any value: the tools then report the
// counters.
inline bool reported() { return detail::mode_from_env; }
// For tests and tools that run more than one position in one process. Not for the engine.
void set_mode(int bits);

inline counters_t& counters() { return detail::counter_values; }
void note_call(int family, int64_t rounds);

}  // namespace proto
}  // namespace gprs
