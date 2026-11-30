/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/assert.hpp>
#include <gprs/device_rounds.hpp>

#include <utility>

namespace gprs {

const char* rounds_step_name(int32_t step)
{
  static const char* const names[rounds_step::count] = {
    "start", "refresh", "rows", "forcing", "propagation", "tightening", "dual_fixing"};
  gprs_assert(step >= 0 && step < rounds_step::count);
  return names[step];
}

const char* rounds_dropped_name(rounds_dropped_t dropped)
{
  switch (dropped) {
    case rounds_dropped_t::none: return "none";
    case rounds_dropped_t::off: return "off";
    case rounds_dropped_t::below_share: return "below_share";
    case rounds_dropped_t::infeasible: return "infeasible";
    case rounds_dropped_t::unbounded: return "unbounded";
    case rounds_dropped_t::unsure: return "unsure";
    case rounds_dropped_t::memory: return "memory";
  }
  gprs_assert(false && "rounds_dropped_name: not a value");
  return "";
}

double fixed_offset(const model_t& original, pre_reduction_t& pre)
{
  gprs_assert(pre.fixed_col.size() == pre.fixed_value.size());
  dd_t offset{original.objective_offset, 0.};
  for (size_t k = 0; k < pre.fixed_col.size(); ++k) {
    double cost = original.cost[pre.fixed_col[k]];
    // As state_t::add_objective_offset: a column without a cost adds nothing.
    if (cost != 0.) { dd_add_product(offset, cost, pre.fixed_value[k]); }
  }
  pre.offset_low = dd_low(offset);
  return dd_value(offset);
}

void compose_result(const model_t& original, const pre_reduction_t& pre, result_t& inner)
{
  postsolve_t& in = inner.postsolve;
  postsolve_t out;
  out.init(original);
  out.interval_descending    = in.interval_descending;
  out.forcing_rounding_units = in.forcing_rounding_units;
  gprs_assert(pre.fixed_col.size() == pre.fixed_value.size());
  for (size_t k = 0; k < pre.fixed_col.size(); ++k) {
    out.push_fixed_col(pre.fixed_col[k], pre.fixed_value[k]);
  }
  inner.dual_findings += pre.dual_findings;

  bool has_model = inner.status == status_t::reduced || inner.status == status_t::unchanged ||
                   inner.status == status_t::reduced_to_empty || inner.status == status_t::limit;
  if (!has_model) {
    inner.postsolve = std::move(out);
    return;
  }
  const std::vector<int32_t>& rows = pre.row_origin;
  const std::vector<int32_t>& cols = pre.col_origin;
  gprs_assert((int32_t)rows.size() == in.nrows && (int32_t)cols.size() == in.ncols);

  // The two arrays that the step has records in: those of the engine are mapped where they are
  // and take the records of the step in front (the engine fixes millions of columns on some
  // models, and a second array of that size would be made of new pages).
  in.order.insert(in.order.begin(), out.order.begin(), out.order.end());
  out.order = std::move(in.order);
  for (fixed_col_record_t& r : in.fixed_cols) {
    r.col = cols[r.col];
  }
  in.fixed_cols.insert(in.fixed_cols.begin(), out.fixed_cols.begin(), out.fixed_cols.end());
  out.fixed_cols = std::move(in.fixed_cols);
  out.aliases    = std::move(in.aliases);
  for (alias_record_t& r : out.aliases) {
    r.col = cols[r.col];
    r.rep = cols[r.rep];
    if (r.row >= 0) { r.row = rows[r.row]; }
  }
  out.parallel_rows = std::move(in.parallel_rows);
  for (parallel_row_record_t& r : out.parallel_rows) {
    r.removed_row = rows[r.removed_row];
    r.kept_row    = rows[r.kept_row];
  }
  out.row_additions = std::move(in.row_additions);
  for (row_addition_record_t& r : out.row_additions) {
    r.row          = rows[r.row];
    r.equation_row = rows[r.equation_row];
  }
  // The step pushed fixed_col records only, so the three arrays of the col_from_rows records
  // and the pool of the saved entries start where those of `inner` do: its ranges stay.
  out.col_from_rows = std::move(in.col_from_rows);
  out.record_cols   = std::move(in.record_cols);
  for (record_col_t& c : out.record_cols) {
    c.col = cols[c.col];
  }
  out.saved_rows = std::move(in.saved_rows);
  for (saved_row_t& r : out.saved_rows) {
    r.row = rows[r.row];
  }
  out.record_coefficients = std::move(in.record_coefficients);
  out.saved_entries       = std::move(in.saved_entries);
  for (int32_t& col : out.saved_entries.col) {
    col = cols[col];
  }
  for (int32_t j = 0; j < in.ncols; ++j) {
    if (in.col_removed[j]) { out.col_removed[cols[j]] = 1; }
  }
  out.row_origin = std::move(in.row_origin);
  for (int32_t& row : out.row_origin) {
    row = rows[row];
  }
  out.col_origin = std::move(in.col_origin);
  for (int32_t& col : out.col_origin) {
    col = cols[col];
  }
  inner.postsolve = std::move(out);
  inner.objective_offset_low += pre.offset_low;
  if (inner.status == status_t::unchanged || inner.status == status_t::reduced) {
    inner.status = inner.reduced.nrows == 0 && inner.reduced.ncols == 0 ? status_t::reduced_to_empty
                                                                        : status_t::reduced;
  }
}

}  // namespace gprs
