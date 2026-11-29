/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The bound that one row implies for one of its columns over the explicit bounds of its other
// columns, in O(1) from the stored activities. Shared by bound propagation, which writes such
// bounds, and by the column rules, which test whether a bound of a column is implied by a row.
// Every function reads the state as it is and no recorded implied bound.

#include <gprs/assert.hpp>
#include <gprs/numerics.hpp>
#include <gprs/presolve.hpp>
#include <gprs/rules.hpp>
#include <gprs/state.hpp>

#include <cmath>

namespace gprs {

// A candidate is rounded twice, in the residual and in the division, by up to this many rounding
// units of its size in all.
constexpr double candidate_rounding_units = 4.;

inline double bound_rounding(double bound)
{
  return candidate_rounding_units * rounding_unit * std::fabs(bound);
}

// What two candidates of one bound can differ by: each is moved outward by its rounding and by
// the error bound of its activity, which the guard of candidate() keeps below a share of the
// tolerance and which is another one in every presolve. Bound propagation takes no step of a
// continuous bound that is smaller (improvement_step), whatever the band below is.
inline double implied_tolerance(const tolerances_t& tol, double bound)
{
  return 2. * (bound_rounding(bound) + tol.activity_error_share * tol.feasibility);
}

// The band of the implied-bound test (options_t::implied_band): a bound of a column counts as
// implied by a row when the candidate of the row, moved outward by its slack, is within this
// of it.
// rounding: the rounding of the bound itself, as two candidates of one bound have it when their
// activities are exact. The column then passes its bound by rounding only, and no later
// reduction multiplies a share of the tolerance (the growth of a free singleton column, the
// scale of an alias, a coefficient of 1e4 in a row that gave the bound). What a later reduction
// multiplies is the rounding of the bound, four to eight units in its last place, and that is no
// rounding in the units of a column that is restored as a difference of larger terms: the bound
// times the growth and the scales behind it must stay below about 1e9 for the tolerance
// (tests/test_numeric_band.cpp, the two pending tests of the review of the milestone).
// tolerance_share: implied_tolerance, which gives the test one answer before and after the
// candidate has become the explicit bound whatever the error bounds of the two activities
// are, and takes 2e-7 in the units of the column for it.
inline double implied_band(implied_band_t band, const tolerances_t& tol, double bound)
{
  return band == implied_band_t::rounding ? 2. * bound_rounding(bound)
                                          : implied_tolerance(tol, bound);
}

// The activity of the row has no infinite term outside entry e: its rest, the activity without
// the term of the column of e, is finite.
inline bool rest_finite(const activity_t& act, int32_t row, int64_t e)
{
  int32_t infinite = act.inf_count[row];
  return infinite == 0 || (infinite == 1 && act.inf_slot[row] == e);
}

// The bound that one side of the row implies for the column of entry e: the upper side with
// the minimum activity (upper_side) or the lower side with the maximum activity. It is the same
// for every entry of the row: a candidate changes the bound of its column that this activity
// does not hold, and a column fixed by its candidate is fixed at the bound that the activity
// holds.
struct candidate_t {
  double bound;
  // What it was computed from: bound = dd_residual(side, rest) / a, with the error bound of rest.
  double side;
  dd_t rest;
  double a;
  double error;
  // rest_error_t::rest_only: rest and error are those of a sum of the rest by itself
  // (sum_rest), which read the row once more.
  bool summed = false;
};

// A side that a bound is derived from: finite, and of a size whose rounding stays below the
// feasibility tolerance (tolerances_t::side_error). A side beyond it holds little or nothing of
// a small term: 3 next to the term of a column that was fixed at 1e20 and absorbed.
inline bool side_readable(const tolerances_t& tol, double side)
{
  return !std::isinf(side) && std::fabs(side) * tol.side_error <= tol.feasibility;
}

// One activity of a row without the term of its live entry e, summed by itself, and what its
// error bound reads: the number of terms and the largest of them. For a row without an
// infinite term in that activity. The order is that of a fresh sum of the activity
// (numerics.hpp) with the term of e left out of its lane: the n live entries of the row in
// storage order, entry k in lane k mod activity_lanes(n), the lanes merged by the tree.
// O(used slots of the row).
struct rest_sum_t {
  dd_t sum;
  uint32_t terms  = 0;
  double max_term = 0.;
};

inline rest_sum_t sum_rest(const state_t& st, int32_t row, int64_t e, bool minimum)
{
  const line_store_t& csr = st.csr;
  int32_t lanes           = activity_lanes(csr.size[row]);
  dd_t lane[max_activity_lanes];
  rest_sum_t rest;
  int32_t k = 0;
  for (int64_t s = csr.begin(row); s < csr.end(row); ++s) {
    if (!csr.live(s)) { continue; }
    dd_t& into = lane[k & (lanes - 1)];
    ++k;
    if (s == e) { continue; }
    int32_t j    = csr.index[s];
    double a     = csr.value[s];
    double bound = minimum ? min_activity_bound(a, st.col_lower[j], st.col_upper[j])
                           : max_activity_bound(a, st.col_lower[j], st.col_upper[j]);
    gprs_assert(!is_infinite_term(a, bound, st.tol));
    dd_add_product(into, a, bound);
    rest.max_term = std::fmax(rest.max_term, std::fabs(a * bound));
    ++rest.terms;
  }
  gprs_assert(k == csr.size[row]);
  for (int32_t off = lanes >> 1; off > 0; off >>= 1) {
    for (int32_t l = 0; l < off && l + off < k; ++l) {
      lane[l] = dd_add(lane[l], lane[l + off]);
    }
  }
  rest.sum = lane[0];
  return rest;
}

// rest_error_t::rest_only: the term a * own of the column is the largest that the activity has
// held, so the error bound of the activity is that of this term and not of the rest, and it
// is above the rounding of the candidate that `rest`, the activity less the term, gives with
// the side. The rest is then worth a sum of its own (sum_rest).
// Only an error bound above tol.zero * tol.feasibility counts, the size from which the row
// rules sum an activity again (refresh_activity): below it the bound decides no test against
// the tolerance, and it is the first test here because almost no row passes it. Without it a
// candidate of exactly 0, whose rounding is 0, would ask for a sum of the row in every row
// whose largest term is that of the column: 4.5 million sums on the 240 benchmark instances,
// where the rule with it sums none.
inline bool own_term_decides(const tolerances_t& tol,
                             const activity_t& act,
                             int32_t row,
                             double a,
                             double own,
                             double side,
                             dd_t rest,
                             double error)
{
  return error > tol.zero * tol.feasibility && std::fabs(a * own) >= act.max_term[row] &&
         error > candidate_rounding_units * rounding_unit * std::fabs(dd_residual(side, rest));
}

// The candidate of a side of the row for the column of its live entry e, for a caller that
// knows the side to be readable (side_readable) and the rest of that activity to be finite
// (rest_finite): bound propagation, which tests the side and reads the infinite terms of a row
// before it visits an entry. False without a candidate: the error bound of the rest exceeds
// tol.activity_error_share * tol.feasibility * |a|, which sets `guarded` (a caller whose
// activity is not fresh sums it from scratch and asks again); or the division overflows, which
// says nothing about the column. O(1); with rest_error_t::rest_only O(used slots of the row)
// where the term of the column is the largest of the activity and its error bound matters
// (own_term_decides): the rest and its error bound are then those of sum_rest.
// The innermost step of bound propagation. It is written out, and takes the tolerances of its
// caller, because composed of row_rest and with the test of candidate() it made that family 4%
// slower on the largest local instance.
inline bool candidate_of_finite_rest(const state_t& st,
                                     const tolerances_t& tol,
                                     int32_t row,
                                     int64_t e,
                                     bool upper_side,
                                     candidate_t& k,
                                     bool& guarded,
                                     rest_error_t rest_error)
{
  const activity_t& act = upper_side ? st.min_act : st.max_act;
  int32_t infinite      = act.inf_count[row];
  gprs_assert(st.csr.live(e));
  gprs_assert(infinite == 0 || (infinite == 1 && act.inf_slot[row] == e));
  int32_t col = st.csr.index[e];
  k.a         = st.csr.value[e];
  k.side      = upper_side ? st.row_upper[row] : st.row_lower[row];
  k.summed    = false;
  gprs_assert(side_readable(tol, k.side));
  k.rest           = dd_t{act.hi[row], act.lo[row]};
  uint32_t updates = act.updates[row];
  double own       = 0.;
  if (infinite == 0) {
    own = upper_side ? min_activity_bound(k.a, st.col_lower[col], st.col_upper[col])
                     : max_activity_bound(k.a, st.col_lower[col], st.col_upper[col]);
    gprs_assert(!is_infinite_term(k.a, own, tol));
    dd_sub_product(k.rest, k.a, own);
    ++updates;
  }
  k.error = activity_error(updates, act.max_term[row]);
  if (rest_error == rest_error_t::rest_only && infinite == 0 &&
      own_term_decides(tol, act, row, k.a, own, k.side, k.rest, k.error)) {
    rest_sum_t rest = sum_rest(st, row, e, upper_side);
    k.rest          = rest.sum;
    k.error         = activity_error(rest.terms, rest.max_term);
    k.summed        = true;
  }
  if (k.error > tol.activity_error_share * tol.feasibility * std::fabs(k.a)) {
    guarded = true;
    return false;
  }
  k.bound = dd_residual(k.side, k.rest) / k.a;
  return std::isfinite(k.bound);
}

// The candidate of a side of the row for the column of any live entry e: false as well when
// the side is not readable (infinite, or beyond the size guard) and when the rest of the
// activity holds an infinite term. For the column rules, which ask of one row whether it
// implies a bound of one column. O(1).
inline bool candidate(const state_t& st,
                      const tolerances_t& tol,
                      int32_t row,
                      int64_t e,
                      bool upper_side,
                      candidate_t& k,
                      bool& guarded,
                      rest_error_t rest_error)
{
  if (!side_readable(tol, upper_side ? st.row_upper[row] : st.row_lower[row])) { return false; }
  if (!rest_finite(upper_side ? st.min_act : st.max_act, row, e)) { return false; }
  return candidate_of_finite_rest(st, tol, row, e, upper_side, k, guarded, rest_error);
}

// One activity of a row without the term of the column of its live entry e, as a compensated
// sum with its error bound: candidate_t::rest and candidate_t::error, for a caller that needs
// the range of the row without the column and no bound.
struct row_rest_t {
  dd_t sum;
  double error;
  // rest_error_t::rest_only: sum and error are those of sum_rest, which read the row once more.
  bool summed = false;
};

// The minimum activity of the row (minimum) or its maximum activity, over the explicit bounds
// and with the terms of the fixed columns, less the term of the column of entry e. False when
// that rest holds an infinite term (rest_finite). O(1).
// `side` is the side of the row that the caller derives a bound of the column from, as
// candidate_of_finite_rest reads its own, or infinite for a caller that reads the range alone.
// With rest_error_t::rest_only and a finite side the rest and its error bound are those of
// that function: summed by themselves, in O(used slots of the row), where the term of the
// column is the largest of the activity and its error bound matters (own_term_decides).
inline bool row_rest(const state_t& st,
                     int32_t row,
                     int64_t e,
                     bool minimum,
                     row_rest_t& rest,
                     double side,
                     rest_error_t rest_error)
{
  const activity_t& act = minimum ? st.min_act : st.max_act;
  if (!rest_finite(act, row, e)) { return false; }
  rest.sum         = dd_t{act.hi[row], act.lo[row]};
  uint32_t updates = act.updates[row];
  bool finite      = act.inf_count[row] == 0;
  double a         = st.csr.value[e];
  double own       = 0.;
  if (finite) {
    int32_t col = st.csr.index[e];
    own         = minimum ? min_activity_bound(a, st.col_lower[col], st.col_upper[col])
                          : max_activity_bound(a, st.col_lower[col], st.col_upper[col]);
    gprs_assert(!is_infinite_term(a, own, st.tol));
    dd_sub_product(rest.sum, a, own);
    ++updates;
  }
  rest.error  = activity_error(updates, act.max_term[row]);
  rest.summed = false;
  if (rest_error == rest_error_t::rest_only && finite && std::isfinite(side) &&
      own_term_decides(st.tol, act, row, a, own, side, rest.sum, rest.error)) {
    rest_sum_t alone = sum_rest(st, row, e, minimum);
    rest.sum         = alone.sum;
    rest.error       = activity_error(alone.terms, alone.max_term);
    rest.summed      = true;
  }
  return true;
}

// What the true quotient can lie beyond the candidate by: nothing when the residual and the
// division are exact for the stored sum (a candidate of 8 is 8, whatever the history of the
// sum), else their rounding and the error bound of the activity. A bound of a continuous column
// is the candidate moved outward by it, so that the bound holds for every point of the row: a
// bound that is a rounding step too tight cuts a point off, and a row with a large coefficient
// of the column carries that on, multiplied (131072 twice turns one step into 4e-6).
inline double candidate_slack(const candidate_t& k)
{
  // dd_residual(k.side, k.rest), with what its two additions round away.
  double carry, tail_rounding, residual_rounding;
  double difference = two_sum(k.side, -k.rest.hi, carry);
  double tail       = two_sum(carry, -k.rest.lo, tail_rounding);
  double residual   = two_sum(difference, tail, residual_rounding);
  if (tail_rounding == 0. && residual_rounding == 0. && std::fma(k.bound, k.a, -residual) == 0.) {
    return 0.;
  }
  return bound_rounding(k.bound) +
         (k.error + std::fabs(tail_rounding) + std::fabs(residual_rounding)) / std::fabs(k.a);
}

}  // namespace gprs
