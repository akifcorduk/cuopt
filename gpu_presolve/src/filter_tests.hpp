/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The tests of the start filters (gprs/filters.hpp), one row or one column at a time, on raw
// pointers to the arrays of a freshly built state: the one source of the host filters
// (src/filters.cpp) and of the device kernels (device/src/filters.cu), so that both give the
// same bits. Every function is GPRS_HD: host code in the host library, host and device code
// under nvcc. They read no list and no result of another row or column.

#include "forcing.hpp"
#include "implied.hpp"
#include "parallel_key.hpp"
#include "tightening_parts.hpp"

#include <gprs/numerics.hpp>
#include <gprs/presolve.hpp>
#include <gprs/state.hpp>

#include <cmath>
#include <cstdint>

namespace gprs {

// What the tests read of a state, with the names of state_t, as pointers: the arrays of a
// state_t on the host (filter_view), device blocks with the same content in a kernel.
struct filter_view_t {
  struct lines_t {
    const int64_t* start = nullptr;
    const int32_t* used  = nullptr;
    const int32_t* size  = nullptr;
    const int32_t* index = nullptr;
    const double* value  = nullptr;

    GPRS_HD int64_t begin(int32_t line) const { return start[line]; }
    GPRS_HD int64_t end(int32_t line) const { return start[line] + used[line]; }
    GPRS_HD bool live(int64_t slot) const { return index[slot] != dead_index; }
  };
  struct activity_view_t {
    const double* hi         = nullptr;
    const double* lo         = nullptr;
    const int32_t* inf_count = nullptr;
    const int64_t* inf_slot  = nullptr;
    const double* max_term   = nullptr;
    const uint32_t* updates  = nullptr;
  };

  int32_t nrows = 0;
  int32_t ncols = 0;
  tolerances_t tol;
  // options_t::probing_balance, near_parallel_rows and implied_sides.
  double probing_balance = 1.;
  bool near              = true;
  bool implied_sides     = true;

  lines_t csr;  // start, used, size, index, value
  lines_t csc;  // size
  const double* row_lower      = nullptr;
  const double* row_upper      = nullptr;
  const uint8_t* row_alive     = nullptr;
  const int32_t* row_free_size = nullptr;
  activity_view_t min_act;
  activity_view_t max_act;
  const double* col_lower        = nullptr;
  const double* col_upper        = nullptr;
  const double* cost             = nullptr;
  const col_type_t* col_type     = nullptr;
  const col_status_t* col_status = nullptr;
  const int32_t* down_locks      = nullptr;
  const int32_t* up_locks        = nullptr;

  GPRS_HD bool is_integer(int32_t col) const { return col_type[col] == col_type_t::integer; }
  GPRS_HD bool is_live(int32_t col) const { return col_status[col] == col_status_t::live; }
  GPRS_HD double min_activity_error(int32_t row) const
  {
    return activity_error(min_act.updates[row], min_act.max_term[row]);
  }
  GPRS_HD double max_activity_error(int32_t row) const
  {
    return activity_error(max_act.updates[row], max_act.max_term[row]);
  }
};

inline filter_view_t::activity_view_t filter_view(const activity_t& act)
{
  filter_view_t::activity_view_t v;
  v.hi        = act.hi.data();
  v.lo        = act.lo.data();
  v.inf_count = act.inf_count.data();
  v.inf_slot  = act.inf_slot.data();
  v.max_term  = act.max_term.data();
  v.updates   = act.updates.data();
  return v;
}

// The view of a state on the host. Valid while no array of the state is reallocated.
inline filter_view_t filter_view(const state_t& st, const options_t& opt)
{
  filter_view_t v;
  v.nrows           = st.nrows;
  v.ncols           = st.ncols;
  v.tol             = st.tol;
  v.probing_balance = opt.probing_balance;
  v.near            = opt.near_parallel_rows;
  v.implied_sides   = opt.implied_sides;
  v.csr.start       = st.csr.start.data();
  v.csr.used        = st.csr.used.data();
  v.csr.size        = st.csr.size.data();
  v.csr.index       = st.csr.index.data();
  v.csr.value       = st.csr.value.data();
  v.csc.size        = st.csc.size.data();
  v.row_lower       = st.row_lower.data();
  v.row_upper       = st.row_upper.data();
  v.row_alive       = st.row_alive.data();
  v.row_free_size   = st.row_free_size.data();
  v.min_act         = filter_view(st.min_act);
  v.max_act         = filter_view(st.max_act);
  v.col_lower       = st.col_lower.data();
  v.col_upper       = st.col_upper.data();
  v.cost            = st.cost.data();
  v.col_type        = st.col_type.data();
  v.col_status      = st.col_status.data();
  v.down_locks      = st.down_locks.data();
  v.up_locks        = st.up_locks.data();
  return v;
}

// Bit r: family r (rule::) has a start filter with these options.
inline uint32_t filter_families(const options_t& opt)
{
  uint32_t families = 0;
  for (int32_t r : {rule::row_rules,
                    rule::propagation,
                    rule::tightening,
                    rule::doubleton,
                    rule::parallel_rows,
                    rule::simple_probing,
                    rule::singleton_cols}) {
    if (opt.enabled[r]) { families |= 1u << r; }
  }
  if (opt.enabled[rule::dual_fixing] && !opt.primal_only) { families |= 1u << rule::dual_fixing; }
  return families;
}

namespace filter_test {

// refresh_activity would sum the row again before a family tests it: what the family then
// reads is not what the state holds, so the row is listed. No row of a freshly built state.
GPRS_HD inline bool sums_again(const filter_view_t& st, int32_t row)
{
  double limit = st.tol.zero * st.tol.feasibility;
  return (st.min_activity_error(row) > limit && !summed_activity(st, st.min_act, row)) ||
         (st.max_activity_error(row) > limit && !summed_activity(st, st.max_act, row));
}

// The candidate of one side of the row for the column of its live entry e changes a bound:
// propagate_entry (src/rules_propagation.cpp) without its writes.
GPRS_HD inline bool candidate_counts(const filter_view_t& st,
                                     int32_t row,
                                     int64_t e,
                                     bool upper_side)
{
  const tolerances_t& tol = st.tol;
  candidate_t k;
  bool guarded = false;
  if (!candidate_of_finite_rest(st, tol, row, e, upper_side, k, guarded)) {
    // The family sums an activity that is not fresh again and asks once more.
    return guarded && !summed_activity(st, upper_side ? st.min_act : st.max_act, row);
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

// A test that reads the entries of a row takes them as a range [e_begin, e_end) of its slots:
// the host passes the whole row, a device kernel the part of the row that one thread owns, and
// the row has the property when one part of a partition of its entries has it.

// One side of the row gives a candidate that counts, among the entries of the range.
GPRS_HD inline bool side_counts(
  const filter_view_t& st, int32_t row, bool upper_side, int64_t e_begin, int64_t e_end)
{
  const tolerances_t& tol = st.tol;
  double side             = upper_side ? st.row_upper[row] : st.row_lower[row];
  if (std::isinf(side) || std::fabs(side) * tol.side_error > tol.feasibility) { return false; }
  const filter_view_t::activity_view_t& act = upper_side ? st.min_act : st.max_act;
  if (act.inf_count[row] > 1) { return false; }
  const filter_view_t::lines_t& csr = st.csr;
  if (act.inf_count[row] == 1) {
    int64_t e = act.inf_slot[row];
    return e_begin <= e && e < e_end && st.is_live(csr.index[e]) &&
           candidate_counts(st, row, e, upper_side);
  }
  for (int64_t e = e_begin; e < e_end; ++e) {
    if (!csr.live(e) || !st.is_live(csr.index[e])) { continue; }
    if (candidate_counts(st, row, e, upper_side)) { return true; }
  }
  return false;
}

// What the entries of a range give the tests of bound propagation and of row tightening, as
// bits; the bits of the parts of a partition of the row's entries, or-ed, are those of the row.
namespace entry_flag {
constexpr uint32_t has_free    = 1;   // an entry of a live column
constexpr uint32_t not_integer = 2;   // an entry of a live continuous column
constexpr uint32_t has_fixed   = 4;   // an entry of a column that is not live
constexpr uint32_t strengthens = 8;   // strengthening_counts
constexpr uint32_t propagates  = 16;  // a side gives a candidate that counts
// The integral factor of the row (tighten_parts::integral_factor) without its loops. Where
// every free coefficient is an integer as it stands (not_plain clear), the denominator of each
// is 1 and each product with the scale 1 is exact, so the factor is the scale 1 without
// rounding and the gcd of the coefficients, which a range gives as its divisor (the gcd of the
// divisors of a partition is that of the row); factor_fails: a coefficient above the limit
// of integral_factor, which then refuses the row.
constexpr uint32_t not_plain    = 32;
constexpr uint32_t factor_fails = 64;
}  // namespace entry_flag

// integer_row (src/rules_tightening.cpp) would edit the row or report it infeasible. The row
// has no term of a fixed column; `flags` and `divisor` are the entry_flags of the whole row.
GPRS_HD inline bool integer_row_counts(const filter_view_t& st,
                                       int32_t row,
                                       uint32_t flags,
                                       int64_t row_divisor)
{
  using namespace tighten_parts;
  const tolerances_t& tol = st.tol;
  double scale;
  int64_t divisor;
  bool rounding;
  if (flags & entry_flag::not_plain) {
    if (!integral_factor(st, tol, row, scale, divisor, rounding)) { return false; }
  } else {
#if !defined(__CUDA_ARCH__) && defined(GPRS_ASSERT) && GPRS_ASSERT
    bool has = integral_factor(st, tol, row, scale, divisor, rounding);
    gprs_assert(has == !(flags & entry_flag::factor_fails));
    gprs_assert(!has || (scale == 1. && divisor == row_divisor && !rounding));
#endif
    if (flags & entry_flag::factor_fails) { return false; }
    scale    = 1.;
    divisor  = row_divisor;
    rounding = false;
  }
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

// strengthen_row (src/rules_tightening.cpp) finds a coefficient to reduce, among the entries of
// the range.
GPRS_HD inline bool strengthening_counts(const filter_view_t& st,
                                         int32_t row,
                                         int64_t e_begin,
                                         int64_t e_end)
{
  const tolerances_t& tol = st.tol;
  bool upper_side         = st.row_upper[row] < inf;
  if (upper_side == (st.row_lower[row] > -inf)) { return false; }
  if (sums_again(st, row)) { return true; }
  const filter_view_t::activity_view_t& act = upper_side ? st.max_act : st.min_act;
  if (act.inf_count[row] != 0) { return false; }
  double side  = upper_side ? st.row_upper[row] : st.row_lower[row];
  double error = activity_error(act.updates[row], act.max_term[row]);
  double d     = dd_residual(side, dd_t{act.hi[row], act.lo[row]});
  if (upper_side) { d = -d; }
  if (!(d - error > tol.feasibility)) { return false; }
  double threshold                  = d + error + tol.feasibility;
  const filter_view_t::lines_t& csr = st.csr;
  for (int64_t e = e_begin; e < e_end; ++e) {
    if (!csr.live(e)) { continue; }
    int32_t col = csr.index[e];
    if (st.is_live(col) && st.is_integer(col) && std::fabs(csr.value[e]) > threshold) {
      return true;
    }
  }
  return false;
}

// The flags of the entries of a range for the families of `families` that read entries (bound
// propagation, row tightening), and in `divisor` the gcd of the free coefficients of the
// range that are integers as they stand (0 without one).
GPRS_HD inline uint32_t entry_flags(const filter_view_t& st,
                                    uint32_t families,
                                    int32_t row,
                                    int64_t e_begin,
                                    int64_t e_end,
                                    int64_t& divisor)
{
  uint32_t flags = 0;
  divisor        = 0;
  if (!st.row_alive[row]) { return flags; }
  if (((families >> rule::propagation) & 1) &&
      (side_counts(st, row, true, e_begin, e_end) || side_counts(st, row, false, e_begin, e_end))) {
    flags |= entry_flag::propagates;
  }
  if ((families >> rule::tightening) & 1) {
    const filter_view_t::lines_t& csr = st.csr;
    for (int64_t e = e_begin; e < e_end; ++e) {
      if (!csr.live(e)) { continue; }
      int32_t col = csr.index[e];
      if (!st.is_live(col)) {
        flags |= entry_flag::has_fixed;
        continue;
      }
      flags |= entry_flag::has_free;
      if (!st.is_integer(col)) { flags |= entry_flag::not_integer; }
      double a       = csr.value[e];
      double nearest = std::round(a);
      if (a != nearest) {
        flags |= entry_flag::not_plain;
      } else if (nearest == 0. || std::fabs(nearest) > tighten_parts::max_integral_coefficient) {
        flags |= entry_flag::factor_fails;
      } else {
        divisor = tighten_parts::common_divisor(divisor, (int64_t)std::fabs(nearest));
      }
    }
    if (strengthening_counts(st, row, e_begin, e_end)) { flags |= entry_flag::strengthens; }
  }
  return flags;
}

// The tests of the two families on the flags of the whole row.
GPRS_HD inline bool propagation_of(uint32_t flags) { return (flags & entry_flag::propagates) != 0; }

GPRS_HD inline bool tightening_of(const filter_view_t& st,
                                  int32_t row,
                                  uint32_t flags,
                                  int64_t divisor)
{
  if (!st.row_alive[row] || !(flags & entry_flag::has_free)) { return false; }
  // The family reads the sides of such a row less the term: no row of a freshly built state.
  if (flags & entry_flag::has_fixed) { return true; }
  return (!(flags & entry_flag::not_integer) && integer_row_counts(st, row, flags, divisor)) ||
         (flags & entry_flag::strengthens) != 0;
}

// The tests of gprs/filters.hpp (start_filter::), by their names there.

GPRS_HD inline bool row_rules(const filter_view_t& st, int32_t row)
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
  // A side of a ranged row that the bounds imply (bulk::row_gaps).
  if (st.implied_sides && lower > -inf && upper < inf && lower < upper &&
      (upper_redundant || lower_redundant)) {
    return true;
  }
  // Forcing: what the test asks of the gap before it reads an entry.
  return (upper_gap < inf && forcing_possible(tol, upper_gap, min_error)) ||
         (lower_gap > -inf && forcing_possible(tol, lower_gap, max_error));
}

GPRS_HD inline bool propagation(const filter_view_t& st, int32_t row)
{
  int64_t divisor;
  return propagation_of(
    entry_flags(st, 1u << rule::propagation, row, st.csr.begin(row), st.csr.end(row), divisor));
}

GPRS_HD inline bool tightening(const filter_view_t& st, int32_t row)
{
  int64_t divisor;
  uint32_t flags =
    entry_flags(st, 1u << rule::tightening, row, st.csr.begin(row), st.csr.end(row), divisor);
  return tightening_of(st, row, flags, divisor);
}

GPRS_HD inline bool doubleton(const filter_view_t& st, int32_t row)
{
  double rhs = st.row_upper[row];
  return st.row_alive[row] && st.row_free_size[row] == 2 && st.row_lower[row] == rhs &&
         std::isfinite(rhs);
}

GPRS_HD inline bool simple_probing(const filter_view_t& st, int32_t row)
{
  if (!st.row_alive[row]) { return false; }
  double side = st.row_upper[row];
  if (st.row_free_size[row] < 3 || st.row_lower[row] != side || !side_readable(st.tol, side)) {
    return false;
  }
  const filter_view_t::activity_view_t& min = st.min_act;
  const filter_view_t::activity_view_t& max = st.max_act;
  if (min.inf_count[row] != 0 || max.inf_count[row] != 0) { return false; }
  if (sums_again(st, row)) { return true; }
  dd_t ends      = dd_add(dd_t{min.hi[row], min.lo[row]}, dd_t{max.hi[row], max.lo[row]});
  double balance = dd_residual(2. * side, ends);
  double error   = st.min_activity_error(row) + st.max_activity_error(row);
  return std::fabs(balance) - error <= st.probing_balance * st.tol.feasibility;
}

GPRS_HD inline bool dual_fixing(const filter_view_t& st, int32_t col)
{
  if (!st.is_live(col)) { return false; }
  double cost = st.cost[col];
  return (cost >= 0 && st.down_locks[col] == 0) || (cost <= 0 && st.up_locks[col] == 0);
}

GPRS_HD inline bool singleton_cols(const filter_view_t& st, int32_t col)
{
  if (!st.is_live(col)) { return false; }
  if (st.csc.size[col] == 1) { return true; }
  if (st.cost[col] != 0.) { return false; }
  return (st.down_locks[col] == 0 && st.col_lower[col] == -inf && st.up_locks[col] >= 1) ||
         (st.up_locks[col] == 0 && st.col_upper[col] == inf && st.down_locks[col] >= 1);
}

// The key that the parallel rows give the row at their first reading, from the number and the
// hash of its core entries (parallel_key::row_key); length 0 for a row without one: a dead
// row, a row with fewer than two free entries, a core of one entry.
GPRS_HD inline parallel_key::row_key_t start_key_of(const filter_view_t& st,
                                                    int32_t row,
                                                    int32_t length,
                                                    uint64_t hash)
{
  parallel_key::row_key_t key;
  // A core of one entry has no partner.
  if (!st.row_alive[row] || st.row_free_size[row] < 2 || length < 2) { return key; }
  key.hash   = hash;
  key.length = length;
  return key;
}

GPRS_HD inline parallel_key::row_key_t start_key(const filter_view_t& st, int32_t row)
{
  if (!st.row_alive[row] || st.row_free_size[row] < 2) { return parallel_key::row_key_t(); }
  parallel_key::row_key_t key = parallel_key::row_key(st, row, st.near);
  return start_key_of(st, row, key.length, key.hash);
}

// The lists of a row at the start but for row_list::parallel_rows, whose bit is clear when the
// family has a filter and set by its sorted keys: the lists of the construction without those
// of the families in `families` (filter_families) whose test fails. `flags` and `divisor`
// are the entry_flags of the whole row for these families.
GPRS_HD inline list_mask_t row_start_lists(
  const filter_view_t& st, uint32_t families, int32_t row, uint32_t flags, int64_t divisor)
{
  list_mask_t lists = row_event::construction;
  if (((families >> rule::row_rules) & 1) && !row_rules(st, row)) {
    lists &= ~list_bit(row_list::row_rules);
  }
  if (((families >> rule::propagation) & 1) && !propagation_of(flags)) {
    lists &= ~list_bit(row_list::propagation);
  }
  if (((families >> rule::tightening) & 1) && !tightening_of(st, row, flags, divisor)) {
    lists &= ~list_bit(row_list::tightening);
  }
  if (((families >> rule::doubleton) & 1) && !doubleton(st, row)) {
    lists &= ~list_bit(row_list::doubleton);
  }
  if ((families >> rule::parallel_rows) & 1) { lists &= ~list_bit(row_list::parallel_rows); }
  if (((families >> rule::simple_probing) & 1) && !simple_probing(st, row)) {
    lists &= ~list_bit(row_list::simple_probing);
  }
  return lists;
}

GPRS_HD inline list_mask_t col_start_lists(const filter_view_t& st, uint32_t families, int32_t col)
{
  list_mask_t lists = col_event::locks;
  if (((families >> rule::dual_fixing) & 1) && !dual_fixing(st, col)) {
    lists &= ~list_bit(col_list::dual_fixing);
  }
  if (((families >> rule::singleton_cols) & 1) && !singleton_cols(st, col)) {
    lists &= ~list_bit(col_list::singleton_cols);
  }
  return lists;
}

}  // namespace filter_test
}  // namespace gprs
