/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device phase of a presolve call (options_t::device_rounds): reductions applied in bulk
// on the device before any host state exists.

#pragma once

#include <gprs/device/context.hpp>
#include <gprs/device/state_build.hpp>
#include <gprs/presolve.hpp>

namespace gprs {
namespace device {

// presolve(model, options, &source) with the device phase in front of it.
// The model goes to the device once. Rounds of sub-steps run on the device arrays, each "find
// on the state as it is, then apply every finding of the sub-step", with the free sizes, the
// activities (the fold of the state build) and the locks computed again in between:
//   the start step of presolve() (the first round only changes something);
//   empty, redundant and singleton rows: rows deleted, the bounds from the singleton rows as
//     the largest lower and the smallest upper candidate per column;
//   forcing rows: the row deleted, its free columns fixed at the bounds that give the activity;
//   bound propagation: the candidates of every entry, per integer column the best of them
//     (the bounds of continuous columns are left to the engine, which records them first);
//   row tightening: an integer row scaled to integers with its sides rounded, or the
//     coefficients of a row with one finite side strengthened; each row is edited alone;
//   dual fixing on the locks of that state.
// Every test is the engine's (src/bulk_tests.hpp, filter_tests.hpp, implied.hpp, forcing.hpp,
// tightening_parts.hpp of the host project). What several findings of one sub-step give a
// column is merged by a maximum, a minimum or an or, and counts are integer sums, so the
// result is the same bits in every run.
// A round that deleted a row or fixed a column ends with a compaction on the device (prefix
// sums): the terms of the fixed columns leave the finite sides of their rows as one
// compensated sum per row (the fold on the fixed values), rows, columns and entries move up,
// and the maps to the input model and the fixed columns with their values are kept. A row
// whose sides or fixed terms are too large to take the terms within the tolerance keeps its
// fixed columns in the model, and the rounds end there.
// The rounds end when a round finds less than options.device_round_share of the rows and
// columns of its model, or after options.device_round_limit rounds. Then the state build of
// `source` runs on the device arrays of the reduced model without an upload, the engine runs
// on the reduced model as on any input, and the result is composed in the indices of `model`
// (compose_result, gprs/device_rounds.hpp).
// Nothing of the phase is kept (result_t::device_rounds.dropped), and the call goes on as
// presolve(model, options, &source), when the first round finds less than that share (the
// state build then reads the arrays of `model` that are on the device already), when a
// sub-step sees an infeasible row or column or an unbounded column (the engine reports the
// status on the input model), when two findings contradict each other, or when the device
// has not the memory.
// Without options.device_rounds, with phase_hashes, on the managed path or with 2^31
// nonzeros or more it is presolve(model, options, &source).
result_t presolve_rounds(context_t& context,
                         state_source_t& source,
                         const model_t& model,
                         const options_t& options);

}  // namespace device
}  // namespace gprs
