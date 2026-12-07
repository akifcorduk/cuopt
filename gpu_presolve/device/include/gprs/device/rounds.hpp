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
// activities (the fold of the state build) and the locks computed again in between, in the
// order of a round of the engine:
//   the start step of presolve() (the first round only changes something);
//   empty, redundant and singleton rows: rows deleted, the bounds from the singleton rows as
//     the largest lower and the smallest upper candidate per column;
//   forcing rows: the row deleted, its free columns fixed at the bounds that give the activity;
//     in the same pass the side of a ranged row that the bounds imply becomes infinite
//     (options.implied_sides);
//   bound propagation of the integer columns: the candidates of every entry, per column the
//     best of them;
//   row tightening: an integer row scaled to integers with its sides rounded, or the
//     coefficients of a row with one finite side strengthened; each row is edited alone;
//   dual fixing on the locks of that state;
//   parallel rows (options.device_parallel_rows): every row whose entries are all in live
//     columns gets the key of the engine (the hash of its coefficients over the first one, and
//     its length); one stable sort puts the rows of a bucket next to each other in index
//     order; every row of a bucket is compared entry by entry with the first row of the
//     bucket (the tolerance test of the engine, and b * af = a * bf without rounding); one
//     thread per bucket then merges the rows that are multiples of that row as stored, pair by
//     pair in index order with the decisions of the engine (src/parallel_tests.hpp: which row
//     stays, the images of the sides, the limits, infeasible), and writes the parallel_row
//     records in that order. Applied when the rows that leave reach the share of a round;
//     called in the first round, and in a later one when the findings since its last call
//     that change rows (edits, fixed columns, substitutions), with the merges it left then,
//     reach that share.
//     Left to the engine: rows that are parallel within tol.zero and not as stored, a merge
//     that takes from the tolerance (a crossing that is closed, a rounded image), a row with
//     a term of a fixed column, and the subtraction of an equation from a row that is
//     parallel to it up to singleton columns;
//   doubleton equations (options.device_doubleton): every equation with two entries names the
//     column that leaves (the root choice and the map of the alias forest for a tree of one
//     edge), a column leaves by the smallest row that names it, and of the chains that this
//     gives the columns at an odd distance from their end leave, so that no leaving column
//     is the target of another one of the sub-step; a chain is taken over several rounds.
//     The entries of a leaving column become entries of its target (one sort of the entries
//     by row and column, equal keys in their old order, joined one after the other with the
//     cancellation rule of the engine), bounds go over as candidates, costs are added per
//     target in increasing index of the leaving column, sides take the offsets as one
//     compensated sum per row, and the alias records are written in that index order;
//   singleton columns (options.device_singleton_cols; with the options of the family at their
//     defaults): one decision per row, the free singleton column of an equation with the
//     smallest index that passes the tests of the engine, else the zero-cost singleton
//     columns of a row with two finite sides together; col_from_rows records with their saved
//     rows in the order of the rows; the costs that pivots move onto a column are added in
//     the order of their rows. The free singleton column of an inequality (the dual pivot)
//     and the forcing column are left to the engine, and so is a row that holds a term of a
//     fixed column;
//   bound propagation of the continuous columns with at least
//     options.device_continuous_min_entries entries, after the singleton columns: an explicit
//     bound that another row gave a column keeps that sub-step from taking it.
// Every test is the engine's (src/bulk_tests.hpp, filter_tests.hpp, implied.hpp, integral.hpp,
// forcing.hpp, tightening_parts.hpp of the host project). What several findings of one
// sub-step give a column is merged by a maximum, a minimum or an or, counts are integer sums,
// floating sums have one order (a compensated sum per row, or one thread over a sorted
// range), and the sorts are stable, so the result is the same bits in every run.
// A sub-step that deleted a row or fixed a column is followed by a compaction on the device
// before the next sub-step that needs it and at the end of the round (prefix sums): the terms
// of the fixed columns leave the finite sides of their rows as one compensated sum per row
// (the fold on the fixed values), rows, columns and entries move up, and the maps to the
// input model and the fixed columns with their values and costs are kept. A row whose sides
// or fixed terms are too large to take the terms within the tolerance keeps its fixed columns
// in the model; the rounds go on, and the doubleton and the singleton sub-step leave such a
// row alone.
// The rounds end when a round finds less than options.device_round_share of the rows and
// columns of its model and takes less than that share of its entries out, or after
// options.device_round_limit rounds. Then the state build of `source` runs on the device
// arrays of the reduced model without an upload, the engine runs on the reduced model as on
// any input, and the result is composed in the indices of `model` (compose_result,
// gprs/device_rounds.hpp): the records of the phase in application order, batch after batch,
// then those of the engine.
// Nothing of the phase is kept (result_t::device_rounds.dropped), and the call goes on as
// presolve(model, options, &source), when the first round finds less than that share (the
// state build then reads the arrays of `model` that are on the device still), when a
// sub-step sees an infeasible row or column or an unbounded column (the engine reports the
// status on the input model), when two findings contradict each other or a value is not
// finite, or when the device has not the memory.
// Without options.device_rounds, with phase_hashes, on the managed path or with 2^31
// nonzeros or more it is presolve(model, options, &source).
result_t presolve_rounds(context_t& context,
                         state_source_t& source,
                         const model_t& model,
                         const options_t& options);

}  // namespace device
}  // namespace gprs
