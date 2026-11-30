/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The host side of the device phase (options_t::device_rounds): the result of a presolve that
// ran on a model which an earlier step had reduced, composed in the indices of the model
// before that step. The device library makes the earlier step (device::presolve_rounds); this
// part needs no device and is tested without one.

#include <gprs/presolve.hpp>

#include <cstdint>
#include <vector>

namespace gprs {

// Records of one kind that a step pushed one after the other.
struct pre_batch_t {
  record_kind_t kind;
  int64_t count;
};

// What a step that ran before the engine did to a model, beyond the model it left: where the
// rows and columns of that model come from, and its records. Rows that it deleted (empty,
// redundant, singleton, forcing) and bounds, sides and coefficients that it changed leave no
// record, as in the engine; a row that it merged into a parallel one leaves a parallel_row
// record. Every index is one of the model before the step.
struct pre_reduction_t {
  // Row and column of the model before the step, by row and column of the model it left;
  // increasing.
  std::vector<int32_t> row_origin;
  std::vector<int32_t> col_origin;
  // The records in application order: batch after batch, each kind in the order of its own
  // arrays below. Empty stands for one batch of all the fixed columns.
  std::vector<pre_batch_t> batches;
  // fixed_col records: the column, its value, and its cost when it was fixed (empty: the cost
  // of the model before the step, which holds when the step moved no cost).
  std::vector<int32_t> fixed_col;
  std::vector<double> fixed_value;
  std::vector<double> fixed_cost;
  // alias records of origin doubleton: x[col] = scale * x[rep] + offset, the equation `row`
  // left with it; and the cost of the column when it left.
  std::vector<int32_t> alias_col;
  std::vector<int32_t> alias_rep;
  std::vector<int32_t> alias_row;
  std::vector<double> alias_scale;
  std::vector<double> alias_offset;
  std::vector<double> alias_cost;
  // parallel_row records: removed = ratio * kept, entry by entry, and the kept row took the
  // sides of the removed one. In the order of the merges.
  std::vector<int32_t> parallel_removed;
  std::vector<int32_t> parallel_kept;
  std::vector<double> parallel_ratio;
  // col_from_rows records with their parts, laid out as in postsolve_t (ranges into these
  // arrays), and per record what it adds to the objective offset as a product of two factors
  // (the cost of a substituted column over its coefficient, and the side of its row).
  std::vector<col_from_rows_record_t> from_rows;
  std::vector<record_col_t> record_cols;
  std::vector<saved_row_t> saved_rows;
  std::vector<double> record_coefficients;
  row_pool_t saved_entries;
  std::vector<double> from_rows_factor;
  std::vector<double> from_rows_side;
  // The objective offset of the model that the step left is the pair (its objective_offset,
  // offset_low), as result_t::objective_offset_low says of a result.
  double offset_low = 0.;
  // Of the records: those that rest on a lock or cost argument (result_t::dual_findings).
  int64_t dual_findings = 0;
};

// The objective offset of the model that a step leaves which pushed the records of `pre` on
// `original`: the offset of `original` and what each record adds (the cost of a fixed column
// times its value, the cost of an aliased column times its offset, the two factors of a
// col_from_rows record), one compensated sum in the order of the records. Returns the nearest
// double and sets pre.offset_low to what it leaves. A parallel_row record adds nothing.
double fixed_offset(const model_t& original, pre_reduction_t& pre);

// `inner` is the result of presolve() on the model that the step `pre` left of `original`.
// Afterwards it is a result for `original`: the record stack holds the records of the step
// first, in their order, and then those of `inner` with their rows and columns in the indices
// of `original`
// (sizes, column types, col_removed and the two origin maps as well), dual_findings and the
// low part of the offset include the step's, and the status says what happened to `original`
// (unchanged becomes reduced, or reduced_to_empty for a model without rows and columns). The
// reduced model, its hash and the statistics of the engine stay as they are.
// A result without a reduced model (infeasible, unbounded_or_infeasible, failed) keeps its
// status and gets the sizes of `original` in its stack.
void compose_result(const model_t& original, const pre_reduction_t& pre, result_t& inner);
// The same; the arrays of the col_from_rows records of `pre` move into the result.
void compose_result(const model_t& original, pre_reduction_t&& pre, result_t& inner);

}  // namespace gprs
