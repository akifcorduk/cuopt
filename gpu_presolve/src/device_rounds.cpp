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
  static const char* const names[rounds_step::count] = {"start",
                                                        "refresh",
                                                        "rows",
                                                        "forcing",
                                                        "propagation",
                                                        "tightening",
                                                        "dual_fixing",
                                                        "doubleton",
                                                        "singletons",
                                                        "parallel_rows"};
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

namespace {

// The batches of the step; without any, one batch of its fixed columns.
std::vector<pre_batch_t> batches_of(const pre_reduction_t& pre)
{
  if (!pre.batches.empty() || pre.fixed_col.empty()) { return pre.batches; }
  return {pre_batch_t{record_kind_t::fixed_col, (int64_t)pre.fixed_col.size()}};
}

}  // namespace

double fixed_offset(const model_t& original, pre_reduction_t& pre)
{
  gprs_assert(pre.fixed_col.size() == pre.fixed_value.size());
  gprs_assert(pre.fixed_cost.empty() || pre.fixed_cost.size() == pre.fixed_col.size());
  dd_t offset{original.objective_offset, 0.};
  size_t fixed = 0, alias = 0, from_rows = 0;
  for (const pre_batch_t& batch : batches_of(pre)) {
    // A merge of two parallel rows moves no cost.
    if (batch.kind == record_kind_t::parallel_row) { continue; }
    for (int64_t k = 0; k < batch.count; ++k) {
      // As state_t::add_objective_offset: a column without a cost adds nothing.
      if (batch.kind == record_kind_t::fixed_col) {
        double cost =
          pre.fixed_cost.empty() ? original.cost[pre.fixed_col[fixed]] : pre.fixed_cost[fixed];
        if (cost != 0.) { dd_add_product(offset, cost, pre.fixed_value[fixed]); }
        ++fixed;
      } else if (batch.kind == record_kind_t::alias) {
        double cost = pre.alias_cost[alias];
        if (cost != 0.) { dd_add_product(offset, cost, pre.alias_offset[alias]); }
        ++alias;
      } else {
        gprs_assert(batch.kind == record_kind_t::col_from_rows);
        double factor = pre.from_rows_factor[from_rows];
        if (factor != 0.) { dd_add_product(offset, factor, pre.from_rows_side[from_rows]); }
        ++from_rows;
      }
    }
  }
  gprs_assert(fixed == pre.fixed_col.size() && alias == pre.alias_col.size() &&
              from_rows == pre.from_rows.size());
  pre.offset_low = dd_low(offset);
  return dd_value(offset);
}

void compose_result(const model_t& original, const pre_reduction_t& pre, result_t& inner)
{
  compose_result(original, pre_reduction_t(pre), inner);
}

void compose_result(const model_t& original, pre_reduction_t&& pre, result_t& inner)
{
  postsolve_t& in = inner.postsolve;
  postsolve_t out;
  out.init(original);
  out.interval_descending    = in.interval_descending;
  out.forcing_rounding_units = in.forcing_rounding_units;
  gprs_assert(pre.fixed_col.size() == pre.fixed_value.size());
  gprs_assert(pre.parallel_removed.size() == pre.parallel_kept.size() &&
              pre.parallel_removed.size() == pre.parallel_ratio.size());
  // The records of the step in their order. The parts of its col_from_rows records are laid
  // out as a stack holds them, so they are taken as they are.
  {
    size_t fixed = 0, alias = 0, parallel = 0, from_rows = 0;
    out.order.reserve(pre.fixed_col.size() + pre.alias_col.size() + pre.parallel_removed.size() +
                      pre.from_rows.size() + in.order.size());
    out.fixed_cols.reserve(pre.fixed_col.size() + in.fixed_cols.size());
    out.aliases.reserve(pre.alias_col.size() + in.aliases.size());
    out.parallel_rows.reserve(pre.parallel_removed.size() + in.parallel_rows.size());
    for (const pre_batch_t& batch : batches_of(pre)) {
      for (int64_t k = 0; k < batch.count; ++k) {
        if (batch.kind == record_kind_t::fixed_col) {
          out.push_fixed_col(pre.fixed_col[fixed], pre.fixed_value[fixed]);
          ++fixed;
        } else if (batch.kind == record_kind_t::parallel_row) {
          out.push_parallel_row(pre.parallel_removed[parallel],
                                pre.parallel_kept[parallel],
                                pre.parallel_ratio[parallel]);
          ++parallel;
        } else if (batch.kind == record_kind_t::alias) {
          out.push_alias(pre.alias_col[alias],
                         pre.alias_rep[alias],
                         pre.alias_row[alias],
                         pre.alias_scale[alias],
                         pre.alias_offset[alias],
                         alias_origin_t::doubleton);
          ++alias;
        } else {
          gprs_assert(batch.kind == record_kind_t::col_from_rows);
          const col_from_rows_record_t& r = pre.from_rows[from_rows++];
          for (int32_t c = r.cols_begin; c < r.cols_end; ++c) {
            gprs_assert(!out.col_removed[pre.record_cols[c].col]);
            out.col_removed[pre.record_cols[c].col] = 1;
          }
          out.order.push_back(record_kind_t::col_from_rows);
        }
      }
    }
    gprs_assert(fixed == pre.fixed_col.size() && alias == pre.alias_col.size() &&
                parallel == pre.parallel_removed.size() && from_rows == pre.from_rows.size());
  }
  out.col_from_rows       = std::move(pre.from_rows);
  out.record_cols         = std::move(pre.record_cols);
  out.saved_rows          = std::move(pre.saved_rows);
  out.record_coefficients = std::move(pre.record_coefficients);
  out.saved_entries       = std::move(pre.saved_entries);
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

  // The arrays that the step has records in were reserved for both parts: the records of the
  // engine follow, mapped.
  out.order.insert(out.order.end(), in.order.begin(), in.order.end());
  for (const fixed_col_record_t& r : in.fixed_cols) {
    out.fixed_cols.push_back(fixed_col_record_t{cols[r.col], r.value});
  }
  for (const alias_record_t& r : in.aliases) {
    out.aliases.push_back(alias_record_t{
      cols[r.col], cols[r.rep], r.row >= 0 ? rows[r.row] : r.row, r.scale, r.offset, r.origin});
  }
  for (const parallel_row_record_t& r : in.parallel_rows) {
    out.parallel_rows.push_back(
      parallel_row_record_t{rows[r.removed_row], rows[r.kept_row], r.ratio});
  }
  out.row_additions = std::move(in.row_additions);
  for (row_addition_record_t& r : out.row_additions) {
    r.row          = rows[r.row];
    r.equation_row = rows[r.equation_row];
  }
  // The col_from_rows records of `inner` follow those of the step: their ranges move behind
  // the parts of the step.
  int32_t cols_shift    = (int32_t)out.record_cols.size();
  int32_t rows_shift    = (int32_t)out.saved_rows.size();
  int64_t coef_shift    = (int64_t)out.record_coefficients.size();
  int64_t entries_shift = (int64_t)out.saved_entries.col.size();
  for (col_from_rows_record_t& r : in.col_from_rows) {
    r.cols_begin += cols_shift;
    r.cols_end += cols_shift;
    r.rows_begin += rows_shift;
    r.rows_end += rows_shift;
    r.coefficients += coef_shift;
  }
  for (record_col_t& c : in.record_cols) {
    c.col = cols[c.col];
  }
  for (saved_row_t& r : in.saved_rows) {
    r.row = rows[r.row];
    r.begin += entries_shift;
    r.end += entries_shift;
  }
  for (int32_t& col : in.saved_entries.col) {
    col = cols[col];
  }
  auto append = [](auto& to, auto& from) {
    if (to.empty()) {
      to = std::move(from);
    } else {
      to.insert(to.end(), from.begin(), from.end());
    }
  };
  append(out.col_from_rows, in.col_from_rows);
  append(out.record_cols, in.record_cols);
  append(out.saved_rows, in.saved_rows);
  append(out.record_coefficients, in.record_coefficients);
  append(out.saved_entries.col, in.saved_entries.col);
  append(out.saved_entries.value, in.saved_entries.value);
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
