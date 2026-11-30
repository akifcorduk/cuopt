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

// What a step that ran before the engine did to a model, beyond the model it left: where the
// rows and columns of that model come from, and the columns it fixed. Rows that it deleted
// (empty, redundant, singleton, forcing) and bounds, sides and coefficients that it changed
// leave no record, as in the engine.
struct pre_reduction_t {
  // Row and column of the model before the step, by row and column of the model it left;
  // increasing.
  std::vector<int32_t> row_origin;
  std::vector<int32_t> col_origin;
  // The columns that the step fixed, in the indices of the model before it, with their values:
  // the fixed_col records of the step, in this order.
  std::vector<int32_t> fixed_col;
  std::vector<double> fixed_value;
  // The objective offset of the model that the step left is the pair (its objective_offset,
  // offset_low), as result_t::objective_offset_low says of a result.
  double offset_low = 0.;
  // Of the fixed columns: those fixed by a lock argument (result_t::dual_findings).
  int64_t dual_findings = 0;
};

// The objective offset of the model that a step leaves which fixed `pre.fixed_col` in
// `original`: the offset of `original` and the costs of the fixed columns times their values,
// one compensated sum in the order of the records. Returns the nearest double and sets
// pre.offset_low to what it leaves.
double fixed_offset(const model_t& original, pre_reduction_t& pre);

// `inner` is the result of presolve() on the model that the step `pre` left of `original`.
// Afterwards it is a result for `original`: the record stack holds the records of the step
// first and then those of `inner` with their rows and columns in the indices of `original`
// (sizes, column types, col_removed and the two origin maps as well), dual_findings and the
// low part of the offset include the step's, and the status says what happened to `original`
// (unchanged becomes reduced, or reduced_to_empty for a model without rows and columns). The
// reduced model, its hash and the statistics of the engine stay as they are.
// A result without a reduced model (infeasible, unbounded_or_infeasible, failed) keeps its
// status and gets the sizes of `original` in its stack.
void compose_result(const model_t& original, const pre_reduction_t& pre, result_t& inner);

}  // namespace gprs
