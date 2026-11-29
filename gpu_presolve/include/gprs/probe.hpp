/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Scratch probes of milestone M0 of the Stage 1 GPU plan (stage1_gpu_design/PLAN.md, sections
// 3.5 to 3.9 and amendments AM-4, AM-5, AM-10, AM-11). Not part of the engine: every probe is
// behind a bit of the environment variable GPRS_PROBE, and with the variable unset or 0 the
// engine is the one of the project branch, bit for bit.

#include <cstdint>

namespace gprs {
namespace probe {

// Parallel rows: every row of a bucket that holds a listed row is compared with the leader of
// its bucket in up to parallel_bucket_limit rounds; a merge step per class, then a subtraction
// step with one pivot per target (AM-5).
constexpr int parallel_leaders = 1;
// Doubleton equations: all trees of a call in one step. Edges in ascending row, bound transfer
// by the combine rule, a map whose transferred bound was cut not applied (AM-4), terms into one
// cell folded in ascending substituted column with one cancellation test, touched rows
// rewritten in column order.
constexpr int alias_batch = 2;
// Singleton columns: two steps per pass. Row units on the state as the pass found it, costs
// folded per column, the saved-entry limit as a prefix rule (AM-10); then forcing columns on
// the state after them with a reservation on their rows.
constexpr int singleton_steps = 4;
// Row tightening: a row that a step scales, or whose sides it rounds, is strengthened in the
// next step (AM-11); the budget is tested between steps.
constexpr int tightening_step = 8;
// The cascade as fused waves: row rules, propagation, tightening and dual fixing evaluated per
// wave. Uses the batch forms below whatever their bits say.
constexpr int fused_cascade = 16;
// Row rules and bound propagation as batch rounds (the prototype of the design round with the
// crossing rule of the validity critic), and every list served in ascending index.
constexpr int rows_batch        = 32;
constexpr int propagation_batch = 64;
constexpr int ascending_lists   = 128;
// alias_batch without the rewrite of the touched rows.
constexpr int alias_keep_order = 256;
// parallel_leaders: the target of a subtraction is rewritten in column order.
constexpr int rewrite_rows = 512;
// fused_cascade: budgets of a cascade 100 times those of a call.
constexpr int fused_wide_budget = 2048;
// tightening_step with the budget tested between two rows, as today: the deferred
// strengthening alone.
constexpr int tightening_row_budget = 4096;
// fused_cascade: dual fixing reads the locks and bounds that the wave found, before the
// deletions and the bounds of the other families of the wave are written. Without the bit it
// reads them after those writes, as the wave of the device-native design does.
constexpr int fused_dual_first = 8192;

// parallel_leaders: the kept row of a class is the one the repair in review keeps (commit
// 5b87457a5): the row with the largest coefficient in the smallest core column, the smallest
// index among equals. Only the choice of the row; the tests of that repair are not here.
constexpr int leaders_keep_larger = 16384;

// Scratch switch of the timing run after M0 (branch m0b/batch-time), not a probe mode: the cap
// of explicit moves of one bound of a continuous column in bound propagation
// (rules_propagation.cpp). Environment variable GPRS_STEP_CAP: unset = 16, the engine's value;
// 0 = no cap; any other number is the cap.
extern uint32_t g_step_cap;
uint32_t init_step_cap();
inline uint32_t step_cap() { return g_step_cap != 0 ? g_step_cap : init_step_cap(); }
// For a tool that runs two caps in one process; 0 = no cap.
void set_step_cap(uint32_t value);

extern int g_mode;
int init_mode();
inline int mode() { return g_mode >= 0 ? g_mode : init_mode(); }
inline bool on(int bit) { return (mode() & bit) != 0; }
// For a tool that runs two modes in one process.
void set_mode(int value);

// Named counters of one process, for the report of gprs_presolve. A counter is found by the
// address of its name first, so a call site passes a string literal.
constexpr int max_counters = 160;
int64_t& counter(const char* name);
inline void count(const char* name, int64_t events = 1) { counter(name) += events; }
void reset_counters();
int counters(const char** names, int64_t* values, int capacity);

}  // namespace probe
}  // namespace gprs
