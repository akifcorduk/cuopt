/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "forcing.hpp"
#include "implied.hpp"
#include "parallel_key.hpp"
#include "tightening_parts.hpp"

#include <gprs/assert.hpp>
#include <gprs/filters.hpp>
#include <gprs/rules.hpp>

#include <chrono>
#include <cmath>

namespace gprs {

namespace start_filter {

namespace {

// refresh_activity would sum the row again before a family tests it: what the family then
// reads is not what the state holds, so the row is listed. No row of a freshly built state.
inline bool sums_again(const state_t& st, int32_t row)
{
  double limit = st.tol.zero * st.tol.feasibility;
  return (st.min_activity_error(row) > limit && !activity_fresh(st, st.min_act, row)) ||
         (st.max_activity_error(row) > limit && !activity_fresh(st, st.max_act, row));
}

// The candidate of one side of the row for the column of its live entry e changes a bound:
// propagate_entry (src/rules_propagation.cpp) without its writes.
inline bool candidate_counts(const state_t& st, int32_t row, int64_t e, bool upper_side)
{
  const tolerances_t& tol = st.tol;
  candidate_t k;
  bool guarded = false;
  if (!candidate_of_finite_rest(st, tol, row, e, upper_side, k, guarded)) {
    // The family sums an activity that is not fresh again and asks once more.
    return guarded && !activity_fresh(st, upper_side ? st.min_act : st.max_act, row);
  }
  int32_t col   = st.csr.index[e];
  bool is_upper = (st.csr.value[e] > 0) == upper_side;
  double bound  = k.bound;
  if (st.is_integer(col)) {
    double rounding = bound_rounding(bound);
    return is_upper ? round_upper_integer(bound + rounding, tol) < st.col_upper[col]
                    : round_lower_integer(bound - rounding, tol) > st.col_lower[col];
  }
  double slack = candidate_slack(k);
  bound        = is_upper ? bound + slack : bound - slack;
  double step  = improvement_step(tol, bound);
  return is_upper ? bound < st.col_upper[col] - step : bound > st.col_lower[col] + step;
}

inline bool side_counts(const state_t& st, int32_t row, bool upper_side)
{
  const tolerances_t& tol = st.tol;
  double side             = upper_side ? st.row_upper[row] : st.row_lower[row];
  if (std::isinf(side) || std::fabs(side) * tol.side_error > tol.feasibility) { return false; }
  const activity_t& act = upper_side ? st.min_act : st.max_act;
  if (act.inf_count[row] > 1) { return false; }
  const line_store_t& csr = st.csr;
  if (act.inf_count[row] == 1) {
    int64_t e = act.inf_slot[row];
    return st.is_live(csr.index[e]) && candidate_counts(st, row, e, upper_side);
  }
  for (int64_t e = csr.begin(row); e < csr.end(row); ++e) {
    if (!csr.live(e) || !st.is_live(csr.index[e])) { continue; }
    if (candidate_counts(st, row, e, upper_side)) { return true; }
  }
  return false;
}

// integer_row (src/rules_tightening.cpp) would edit the row or report it infeasible. The row
// has no term of a fixed column.
inline bool integer_row_counts(const state_t& st, int32_t row)
{
  using namespace tighten_parts;
  const tolerances_t& tol = st.tol;
  double scale;
  int64_t divisor;
  bool rounding;
  if (!integral_factor(st, tol, row, scale, divisor, rounding)) { return false; }
  if (scale != 1. || divisor != 1 || rounding) { return true; }
  double lower = st.row_lower[row], upper = st.row_upper[row];
  bool has_lower = lower > -inf, has_upper = upper < inf;
  rounded_side_t low, up;
  if (has_lower) { low = round_side(lower, dd_t(), scale, divisor, true, tol.feasibility); }
  if (has_upper) { up = round_side(upper, dd_t(), scale, divisor, false, tol.feasibility); }
  if (!low.exact || !up.exact) { return false; }
  if (has_lower && has_upper && low.value > up.value) { return true; }
  return (has_lower && low.value != lower) || (has_upper && up.value != upper);
}

// strengthen_row (src/rules_tightening.cpp) finds a coefficient to reduce.
inline bool strengthening_counts(const state_t& st, int32_t row)
{
  const tolerances_t& tol = st.tol;
  bool upper_side         = st.row_upper[row] < inf;
  if (upper_side == (st.row_lower[row] > -inf)) { return false; }
  if (sums_again(st, row)) { return true; }
  const activity_t& act = upper_side ? st.max_act : st.min_act;
  if (act.inf_count[row] != 0) { return false; }
  double side  = upper_side ? st.row_upper[row] : st.row_lower[row];
  double error = activity_error(act.updates[row], act.max_term[row]);
  double d     = dd_residual(side, dd_t{act.hi[row], act.lo[row]});
  if (upper_side) { d = -d; }
  if (!(d - error > tol.feasibility)) { return false; }
  double threshold        = d + error + tol.feasibility;
  const line_store_t& csr = st.csr;
  for (int64_t e = csr.begin(row); e < csr.end(row); ++e) {
    if (!csr.live(e)) { continue; }
    int32_t col = csr.index[e];
    if (st.is_live(col) && st.is_integer(col) && std::fabs(csr.value[e]) > threshold) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool row_rules(const state_t& st, int32_t row)
{
  if (!st.row_alive[row]) { return false; }
  if (st.row_free_size[row] <= 1 || sums_again(st, row)) { return true; }
  const tolerances_t& tol = st.tol;
  double lower            = st.row_lower[row];
  double upper            = st.row_upper[row];
  double feas             = tol.feasibility;
  bool min_finite         = st.min_act.inf_count[row] == 0;
  bool max_finite         = st.max_act.inf_count[row] == 0;
  dd_t min_sum{st.min_act.hi[row], st.min_act.lo[row]};
  dd_t max_sum{st.max_act.hi[row], st.max_act.lo[row]};
  double min_error = st.min_activity_error(row);
  double max_error = st.max_activity_error(row);
  double upper_gap = upper < inf && min_finite ? dd_residual(upper, min_sum) : inf;
  double lower_gap = lower > -inf && max_finite ? dd_residual(lower, max_sum) : -inf;
  // Infeasible.
  if (upper_gap < -(feas + min_error) || lower_gap > feas + max_error) { return true; }
  // Redundant.
  bool upper_redundant =
    upper == inf || (max_finite && dd_residual(upper, max_sum) >= max_error - feas);
  bool lower_redundant =
    lower == -inf || (min_finite && dd_residual(lower, min_sum) <= feas - min_error);
  if (upper_redundant && lower_redundant) { return true; }
  // Forcing: what the test asks of the gap before it reads an entry.
  return (upper_gap < inf && forcing_possible(tol, upper_gap, min_error)) ||
         (lower_gap > -inf && forcing_possible(tol, lower_gap, max_error));
}

bool propagation(const state_t& st, int32_t row)
{
  if (!st.row_alive[row]) { return false; }
  return side_counts(st, row, true) || side_counts(st, row, false);
}

bool tightening(const state_t& st, int32_t row)
{
  if (!st.row_alive[row]) { return false; }
  const line_store_t& csr = st.csr;
  int32_t free_entries    = 0;
  bool all_integer        = true;
  bool has_fixed          = false;
  for (int64_t e = csr.begin(row); e < csr.end(row); ++e) {
    if (!csr.live(e)) { continue; }
    int32_t col = csr.index[e];
    if (st.is_live(col)) {
      ++free_entries;
      all_integer = all_integer && st.is_integer(col);
    } else {
      has_fixed = true;
    }
  }
  if (free_entries == 0) { return false; }
  // The family reads the sides of such a row less the term: no row of a freshly built state.
  if (has_fixed) { return true; }
  return (all_integer && integer_row_counts(st, row)) || strengthening_counts(st, row);
}

bool doubleton(const state_t& st, int32_t row)
{
  double rhs = st.row_upper[row];
  return st.row_alive[row] && st.row_free_size[row] == 2 && st.row_lower[row] == rhs &&
         std::isfinite(rhs);
}

bool simple_probing(const state_t& st, const options_t& opt, int32_t row)
{
  if (!st.row_alive[row]) { return false; }
  double side = st.row_upper[row];
  if (st.row_free_size[row] < 3 || st.row_lower[row] != side || !side_readable(opt.tol, side)) {
    return false;
  }
  const activity_t& min = st.min_act;
  const activity_t& max = st.max_act;
  if (min.inf_count[row] != 0 || max.inf_count[row] != 0) { return false; }
  if (sums_again(st, row)) { return true; }
  dd_t ends      = dd_add(dd_t{min.hi[row], min.lo[row]}, dd_t{max.hi[row], max.lo[row]});
  double balance = dd_residual(2. * side, ends);
  double error   = st.min_activity_error(row) + st.max_activity_error(row);
  return std::fabs(balance) - error <= opt.probing_balance * opt.tol.feasibility;
}

bool dual_fixing(const state_t& st, int32_t col)
{
  if (!st.is_live(col)) { return false; }
  double cost = st.cost[col];
  return (cost >= 0 && st.down_locks[col] == 0) || (cost <= 0 && st.up_locks[col] == 0);
}

bool singleton_cols(const state_t& st, int32_t col)
{
  if (!st.is_live(col)) { return false; }
  if (st.csc.size[col] == 1) { return true; }
  if (st.cost[col] != 0.) { return false; }
  return (st.down_locks[col] == 0 && st.col_lower[col] == -inf && st.up_locks[col] >= 1) ||
         (st.up_locks[col] == 0 && st.col_upper[col] == inf && st.down_locks[col] >= 1);
}

}  // namespace start_filter

namespace {

using filter_clock_t = std::chrono::steady_clock;

inline double seconds_since(filter_clock_t::time_point start)
{
  return std::chrono::duration<double>(filter_clock_t::now() - start).count();
}

// One filter as a map over the indices: the bit of its list stays where the test holds.
template <typename test_t>
void map_filter(
  start_filters_t& f, std::vector<list_mask_t>& lists, int32_t rule, int32_t list, test_t test)
{
  filter_clock_t::time_point begin = filter_clock_t::now();
  list_mask_t bit                  = list_bit(list);
  int32_t n                        = lists.size();
  int64_t listed                   = 0;
  for (int32_t i = 0; i < n; ++i) {
    bool on = test(i);
    listed += on;
    if (!on) { lists[i] &= ~bit; }
  }
  f.filtered[rule] = 1;
  f.listed[rule]   = listed;
  f.seconds[rule]  = seconds_since(begin);
}

// The keys of the rows as parallel_rows_t::work_t::key_rows sets them at the first call, their
// order, and on the list every row that shares a bucket.
void parallel_rows_filter(start_filters_t& f, const state_t& st, bool near)
{
  using namespace parallel_key;
  filter_clock_t::time_point begin = filter_clock_t::now();
  f.keys                           = true;
  f.near                           = near;
  f.key_hash.assign(st.nrows, 0);
  f.key_length.assign(st.nrows, 0);
  std::vector<start_key_t>& keys = f.sorted_keys;
  keys.clear();
  for (int32_t row = 0; row < st.nrows; ++row) {
    if (!st.row_alive[row] || st.row_free_size[row] < 2) { continue; }
    row_key_t key = row_key(st, row, near);
    // A core of one entry has no partner.
    if (key.length < 2) { continue; }
    f.key_hash[row]   = key.hash;
    f.key_length[row] = key.length;
    keys.push_back(start_key_t{key.hash, key.length, row});
  }
  filter_clock_t::time_point sort_begin = filter_clock_t::now();
  sort_keys(keys);
  f.seconds_sort  = seconds_since(sort_begin);
  list_mask_t bit = list_bit(row_list::parallel_rows);
  for (list_mask_t& lists : f.row_lists) {
    lists &= ~bit;
  }
  int64_t listed = 0;
  for (size_t i = 1; i < keys.size(); ++i) {
    if (!same_bucket(keys[i - 1], keys[i])) { continue; }
    for (int32_t row : {keys[i - 1].row, keys[i].row}) {
      listed += !(f.row_lists[row] & bit);
      f.row_lists[row] |= bit;
    }
  }
  f.filtered[rule::parallel_rows] = 1;
  f.listed[rule::parallel_rows]   = listed;
  f.seconds[rule::parallel_rows]  = seconds_since(begin);
}

}  // namespace

start_filters_t start_filters(const state_t& st, const options_t& opt)
{
  start_filters_t f;
  f.row_lists.assign(st.nrows, row_event::construction);
  f.col_lists.assign(st.ncols, col_event::locks);
  const std::array<bool, rule::count>& on = opt.enabled;
  if (on[rule::row_rules]) {
    map_filter(f, f.row_lists, rule::row_rules, row_list::row_rules, [&st](int32_t row) {
      return start_filter::row_rules(st, row);
    });
  }
  if (on[rule::propagation]) {
    map_filter(f, f.row_lists, rule::propagation, row_list::propagation, [&st](int32_t row) {
      return start_filter::propagation(st, row);
    });
  }
  if (on[rule::tightening]) {
    map_filter(f, f.row_lists, rule::tightening, row_list::tightening, [&st](int32_t row) {
      return start_filter::tightening(st, row);
    });
  }
  if (on[rule::doubleton]) {
    map_filter(f, f.row_lists, rule::doubleton, row_list::doubleton, [&st](int32_t row) {
      return start_filter::doubleton(st, row);
    });
  }
  if (on[rule::parallel_rows]) { parallel_rows_filter(f, st, opt.near_parallel_rows); }
  if (on[rule::simple_probing]) {
    map_filter(
      f, f.row_lists, rule::simple_probing, row_list::simple_probing, [&st, &opt](int32_t row) {
        return start_filter::simple_probing(st, opt, row);
      });
  }
  if (on[rule::dual_fixing] && !opt.primal_only) {
    map_filter(f, f.col_lists, rule::dual_fixing, col_list::dual_fixing, [&st](int32_t col) {
      return start_filter::dual_fixing(st, col);
    });
  }
  if (on[rule::singleton_cols]) {
    map_filter(f, f.col_lists, rule::singleton_cols, col_list::singleton_cols, [&st](int32_t col) {
      return start_filter::singleton_cols(st, col);
    });
  }
  return f;
}

void apply_start_filters(state_t& st, const start_filters_t& filters)
{
  gprs_assert(filters.row_lists.size() == (size_t)st.nrows &&
              filters.col_lists.size() == (size_t)st.ncols);
  st.row_frontier.init(row_list::count, filters.row_lists);
  st.col_frontier.init(col_list::count, filters.col_lists);
}

}  // namespace gprs
