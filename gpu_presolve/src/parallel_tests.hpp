/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The decisions of the parallel rows (rules.hpp (e)) on two rows without singleton columns, as
// GPRS_HD functions: the one source of the host rule (src/rules_parallel_rows.cpp) and of the
// parallel-rows sub-step of the device phase (device/src/rounds.cu). They read the values that
// the caller passes and change nothing: which coefficients count as parallel, which row of a
// pair stays, what the sides of the removed row are in the kept row, and what becomes of the
// pair (merged, infeasible, left).
// merge_bucket is the one function here that the host rule does not call: the merges of the
// rows of one bucket whose cores are multiples of each other as they are stored, one pair
// after the other in index order, as the rule makes them when it visits the bucket.

#include <gprs/assert.hpp>
#include <gprs/numerics.hpp>

#include <cmath>
#include <cstdint>

namespace gprs {
namespace parallel {

// ---- The comparison of two cores ----

// The row with the larger index is `ratio` times the row with the smaller index on the core,
// read from their coefficients in the smallest core column.
GPRS_HD inline double pair_ratio(double first_of_smaller, double first_of_larger)
{
  return first_of_larger / first_of_smaller;
}

GPRS_HD inline bool ratio_usable(double ratio) { return std::isfinite(ratio) && ratio != 0.; }

// One pair of core coefficients, a of the row with the smaller index and b of the other one:
// true when b is ratio * a within tol.zero. `identical` is cleared when it is not exactly.
GPRS_HD inline bool entry_parallel(
  const tolerances_t& tol, double a, double b, double ratio, bool& identical)
{
  double off = std::fabs(b - ratio * a);
  if (!(off <= tol.zero * std::fabs(b))) { return false; }
  identical = identical && off == 0.;
  return true;
}

// A side or a fixed term of this size is stored, as one double, with an error far below the
// feasibility tolerance; a larger one takes more than the tolerance from a value next to it
// (as holds_tolerance in the row tightening).
GPRS_HD inline bool holds_tolerance(double size, const tolerances_t& tol)
{
  return size * tol.side_error <= tol.feasibility;
}

// A side of the kept row is stored as one double with the fixed terms of that row in it, and
// the sides of the two rows are compared in that form.
GPRS_HD inline bool keeps_sides(dd_t fixed_terms, const tolerances_t& tol)
{
  return holds_tolerance(std::fabs(dd_value(fixed_terms)), tol);
}

// Of two parallel rows without singleton columns the one with the larger coefficients is kept,
// read from the smallest core column, and the one with the smaller index when the two are equal
// in size: the other row is then the kept one times a ratio of at most 1 in size, and what a
// later rule or the postsolve rounds in the kept row reaches it no larger. With keep_larger off
// the row with the smaller index is kept whatever the sizes.
GPRS_HD inline bool first_is_kept(
  double first_a, int32_t row_a, double first_b, int32_t row_b, bool keep_larger)
{
  double size_a = std::fabs(first_a), size_b = std::fabs(first_b);
  if (keep_larger && size_a != size_b) { return size_a > size_b; }
  return row_a < row_b;
}

// value = mantissa * 2^exponent with 1/2 <= |mantissa| < 1: a product of two mantissas neither
// overflows nor underflows, whatever the sizes of the values are.
struct parts_t {
  double mantissa;
  int exponent;
};

GPRS_HD inline parts_t parts_of(double value)
{
  parts_t parts;
  parts.mantissa = std::frexp(value, &parts.exponent);
  return parts;
}

// With a and b the coefficients of the kept and of the removed row in one core column, and af
// and bf those of the smallest core column: true when b is a * bf / af exactly, read without
// rounding from the two products b * af and a * bf. Otherwise `size` gets the difference
// b - a * bf / af, in the units of the removed row.
GPRS_HD inline bool exact_multiple(parts_t a, parts_t b, parts_t af, parts_t bf, double& size)
{
  // b * af - a * bf = (of_removed * 2^shift - of_kept) * 2^(a.exponent + bf.exponent), with
  // the errors of the two products: 0 exactly when the two are equal.
  double removed_error, kept_error;
  double of_removed = two_prod(b.mantissa, af.mantissa, removed_error);
  double of_kept    = two_prod(a.mantissa, bf.mantissa, kept_error);
  int shift         = b.exponent + af.exponent - a.exponent - bf.exponent;
  double difference =
    (std::ldexp(of_removed, shift) - of_kept) + (std::ldexp(removed_error, shift) - kept_error);
  size = 0.;
  if (difference == 0.) { return true; }
  size = std::ldexp(difference / af.mantissa, a.exponent + bf.exponent - af.exponent);
  return false;
}

// ---- The sides of the removed row in the kept row ----

// A side of the removed row as a side of the kept row.
struct image_t {
  double value = 0.;
  // What the value can be off by, in the units of the kept row; 0 for a value without rounding.
  double error = 0.;
  // False for a value that is not finite, and for one that is rounded at a size at which a
  // double does not hold the tolerance of the removed row.
  bool usable = true;
  // The only rounding is that of the fixed terms of the kept row, which can leave that row
  // without an event (state_t::absorb_fixed_terms).
  bool rounded_by_fixed_terms = false;
};

// Rounding units of its size that a rounded image can be off by: the side less the fixed
// terms, the product, the quotient with its correction, the fixed terms of the kept row as one
// double, and the sum.
constexpr double image_error_units = 8.;

// A side below this, other than zero, has a product with a mantissa whose error is no double.
constexpr double min_scaled_side = 0x1p-960;

// The side less removed_fixed, times kept_first / removed_first, plus kept_fixed. The quotient
// takes the error of the product, so that the image is exact wherever it is a double (a side
// times 3, a side of a row that is 7 / 3 of the other) and is the side itself for two rows
// with equal coefficients: a quotient by the rounded ratio of the two rows would be off the
// integer by a rounding unit there, and that reads as a crossing of two sides that meet.
GPRS_HD inline image_t image_of(double side,
                                dd_t removed_fixed,
                                dd_t kept_fixed,
                                double kept_first,
                                double removed_first,
                                const tolerances_t& tol)
{
  image_t image;
  if (!std::isfinite(side)) {
    image.value = (kept_first < 0) == (removed_first < 0) ? side : -side;
    return image;
  }
  double residual_error;
  double difference = two_sum(side, -removed_fixed.hi, residual_error);
  double rest       = residual_error - removed_fixed.lo;
  double free_side  = difference + rest;
  double scaled     = kept_first == removed_first ? free_side : -free_side;
  bool exact        = rest == 0.;
  if (std::fabs(kept_first) != std::fabs(removed_first)) {
    if (free_side != 0. && std::fabs(free_side) < min_scaled_side) {
      image.usable = false;
      return image;
    }
    parts_t numerator = parts_of(kept_first), denominator = parts_of(removed_first);
    double product_error, back_error;
    double product   = two_prod(free_side, numerator.mantissa, product_error);
    double quotient  = product / denominator.mantissa;
    double remainder = std::fma(-quotient, denominator.mantissa, product) + product_error;
    double mantissa  = quotient + remainder / denominator.mantissa;
    int exponent     = numerator.exponent - denominator.exponent;
    scaled           = std::ldexp(mantissa, exponent);
    double back      = two_prod(mantissa, denominator.mantissa, back_error);
    exact            = exact && back == product && back_error == product_error &&
            std::ldexp(scaled, -exponent) == mantissa;
  }
  double fixed = dd_value(kept_fixed);
  double sum_error;
  image.value = two_sum(scaled, fixed, sum_error);
  if (!std::isfinite(image.value)) {
    image.usable = false;
    return image;
  }
  bool exact_sum = sum_error == 0. && kept_fixed.lo == 0.;
  if (exact && exact_sum) { return image; }
  image.error  = image_error_units * rounding_unit * std::fmax(std::fabs(scaled), std::fabs(fixed));
  image.usable = holds_tolerance(std::fabs(free_side), tol);
  image.rounded_by_fixed_terms = exact;
  return image;
}

// ---- The merge of a pair ----

// What became of two parallel rows without singleton columns.
enum class merge_t : uint8_t {
  made,
  infeasible,
  // Nothing changed, and nothing would with the same rows in another presolve.
  left,
  // Nothing changed, by a test that can pass later without an event of the two rows: a bound
  // of a core column that moves, a fixed term that leaves the kept row.
  left_for_now
};

// What a row carries for the rows of the model that it stands for: those that merges removed
// into it, and the row itself as it was before subtractions.
struct carried_t {
  // What those rows can be off by, in their own units, when the row holds as it is now: the
  // crossings that were closed for them, the rounding of the images and the drifts on their
  // way. A removed row is no larger than the row it went into (opt.parallel_keep_larger), so
  // what a later step leaves the row off by reaches them no larger, on top.
  double owed = 0.;
  // What a side of the row can be off the side of such a row that it stands for, either way
  // and in the units of the row: the rounding of the images and the drifts, each divided by
  // the ratios of the merges that followed. A closed crossing is not in it: it moves a side
  // one way, towards a model with more points.
  double side_off = 0.;
};

// A crossing is computed from two sides and a ratio with three roundings.
constexpr double crossing_error_units = 4.;

GPRS_HD inline bool is_zero(dd_t value) { return value.hi == 0. && value.lo == 0.; }

// What a merge reads of one row of the pair: its coefficient in the smallest core column, the
// sum of the terms of its fixed columns, its sides as they are stored, and what it carries.
struct pair_row_t {
  int32_t row  = -1;
  double first = 0.;
  dd_t fixed_terms;
  double lower = -inf;
  double upper = inf;
  carried_t carried;
};

// The limits of a merge, from the options (options_t::parallel_*) and the tolerances.
struct pair_limits_t {
  bool keep_larger   = true;
  bool unequal_sides = false;
  // opt.parallel_drift_share * tol.feasibility.
  double drift = 0.;
  // opt.parallel_skew_units * rounding_unit.
  double skew = 0.;
  // opt.parallel_tolerance_share and opt.parallel_side_share times tol.feasibility.
  carried_t carried;
};

// A merge that was made: removed = ratio * kept on the core, the sides that the kept row has
// afterwards (its own where the merge changed none), and what it carries for the removed row.
struct merged_t {
  double ratio = 0.;
  double lower = 0.;
  double upper = 0.;
  carried_t after;
};

// What is done with two sides that cross by `crossing`, in the units of the kept row: `used`
// takes what the removed row is off by when the crossing is closed.
GPRS_HD inline merge_t close_crossing(const tolerances_t& tol,
                                      double scale,
                                      double crossing,
                                      double error,
                                      double drift,
                                      carried_t behind,
                                      carried_t ahead,
                                      double beyond,
                                      double& used)
{
  double least = scale * (crossing - error - ahead.side_off) - behind.side_off - drift;
  if (least > beyond) { return merge_t::infeasible; }
  double off = (scale * (crossing + error) + drift) * (1. + crossing_error_units * rounding_unit);
  if (!(off <= tol.feasibility)) { return merge_t::left_for_now; }
  used = std::fmax(used, off);
  return merge_t::made;
}

// removed = ratio * kept on the free entries, up to `drift` (the difference of the two cores
// over the explicit bounds of their columns): the sides of `removed` become sides of `kept`.
// The caller has tested keeps_sides(kept.fixed_terms). removed.carried is what the removed row
// carries and kept.carried what the kept row carries.
// Where two sides cross, the removed row is off by the crossing times |ratio|, in its own
// units, when the kept row holds at its side, and by the drift on top. With the rounding of
// the image added, the removed row and the rows behind it are off by that much plus
// removed.carried.owed: within limit.owed, a share of the tolerance, the new side is the
// opposite side of the kept row. The rest of the tolerance is left to the rounding that the
// sides of the two rows hold from before (a fixed term that left a row) or get later. The rows
// are infeasible when the crossing is beyond the tolerance and that rest whatever the rounding
// of the image, the drift and what the two sides are off the sides they stand for do. Between
// the two there is no merge.
// The sides that the kept row takes are off the sides they stand for, in the units of the kept
// row, by removed.carried.side_off, the rounding of the images and the drift, the first and
// the last divided by |ratio|: beyond limit.side_off there is no merge, since the rules that
// read the sides of the kept row take them as they are. out.after gets the two for the kept
// row.
// Without `unequal_sides`, two rows of unequal size are merged only where the kept row stays
// as it is: a side that it took from the removed row, or its own side onto which it was closed
// for that row, would be held to the tolerance of the kept row from then on, which is the
// tolerance of the removed row times |ratio|. Sizes that agree within tol.zero, as the entries
// of two parallel rows do, are of one size.
// Two rows that are `skewed`, no multiples of each other beyond rounding, are merged only where
// the kept row stays as it is as well. Together they describe a wedge and not a line: where an
// image crosses a side of the kept row by less than the drift, the rows meet in a set with
// points, and the kept row closed onto its side, or with the image as its side, loses those up
// to the drift off it. That is within every share of the tolerance, and it is a restriction all
// the same: a rule that reads the kept row as it is carries it on. As an equation the row gives
// an alias whose scale is off by the skew, the substitution leaves the difference as a
// coefficient where the true one cancels, and a forcing row that holds this coefficient fixes
// its column at a bound (campaign seed 1000213883241: an optimum of -10 became -8). With the
// kept row as it is, the removed row leaves a model with every point it had.
GPRS_HD inline merge_t merged_sides(const tolerances_t& tol,
                                    const pair_row_t& kept,
                                    const pair_row_t& removed,
                                    double drift,
                                    bool skewed,
                                    const carried_t& limit,
                                    bool unequal_sides,
                                    merged_t& out)
{
  gprs_hd_assert(keeps_sides(kept.fixed_terms, tol));
  carried_t behind = removed.carried, ahead = kept.carried;
  double ratio = removed.first / kept.first;
  if (!std::isfinite(ratio) || ratio == 0.) { return merge_t::left; }
  double scale = std::fabs(ratio);
  image_t lower =
    image_of(removed.lower, removed.fixed_terms, kept.fixed_terms, kept.first, removed.first, tol);
  image_t upper =
    image_of(removed.upper, removed.fixed_terms, kept.fixed_terms, kept.first, removed.first, tol);
  if (ratio < 0) {
    image_t swap = lower;
    lower        = upper;
    upper        = swap;
  }
  if (!lower.usable || !upper.usable) {
    bool for_now = (!lower.usable && lower.rounded_by_fixed_terms) ||
                   (!upper.usable && upper.rounded_by_fixed_terms);
    return for_now ? merge_t::left_for_now : merge_t::left;
  }
  gprs_hd_assert(lower.value <= upper.value);
  double kept_lower = kept.lower, kept_upper = kept.upper;
  // Without a crossing the removed row is off by the rounding of its images and the drift.
  double used      = scale * std::fmax(lower.error, upper.error) + drift;
  double beyond    = tol.feasibility + std::fmax(0., tol.feasibility - limit.owed);
  double new_lower = kept_lower, new_upper = kept_upper;
  if (lower.value > kept_lower) {
    new_lower = lower.value;
    if (lower.value > kept_upper) {
      merge_t step = close_crossing(
        tol, scale, lower.value - kept_upper, lower.error, drift, behind, ahead, beyond, used);
      if (step != merge_t::made) { return step; }
      new_lower = kept_upper;
    }
  }
  if (upper.value < kept_upper) {
    new_upper = upper.value;
    if (upper.value < new_lower) {
      merge_t step = close_crossing(
        tol, scale, new_lower - upper.value, upper.error, drift, behind, ahead, beyond, used);
      if (step != merge_t::made) { return step; }
      new_upper = new_lower;
    }
  }
  bool changes = new_lower != kept_lower || new_upper != kept_upper;
  if (changes && (skewed || (!unequal_sides && std::fabs(scale - 1.) > tol.zero))) {
    // A side that the kept row lacks is taken whatever the values are. Any other comparison of
    // an image with a side reads the fixed terms of the two rows, which can leave a row
    // without an event of the pair.
    bool lacks = (new_lower != kept_lower && kept_lower == -inf) ||
                 (new_upper != kept_upper && kept_upper == inf);
    bool for_now = !lacks && (!is_zero(kept.fixed_terms) || !is_zero(removed.fixed_terms));
    return for_now ? merge_t::left_for_now : merge_t::left;
  }
  if (!(behind.owed + used <= limit.owed)) { return merge_t::left_for_now; }
  carried_t after;
  after.owed = behind.owed + used;
  // The images that the kept row takes as its sides; a closed crossing leaves it its own.
  bool takes_lower = new_lower != kept_lower && new_lower == lower.value;
  bool takes_upper = new_upper != kept_upper && new_upper == upper.value;
  if (takes_lower || takes_upper) {
    double rounding = std::fmax(takes_lower ? lower.error : 0., takes_upper ? upper.error : 0.);
    after.side_off  = (behind.side_off + drift) / scale + rounding;
    if (!(after.side_off <= limit.side_off)) {
      bool for_now = behind.side_off > 0. || drift > 0. ||
                     (takes_lower && lower.rounded_by_fixed_terms) ||
                     (takes_upper && upper.rounded_by_fixed_terms);
      return for_now ? merge_t::left_for_now : merge_t::left;
    }
  }
  out.ratio = ratio;
  // A side is written only where its value changes: the -0 of a side does not become a 0.
  out.lower = new_lower != kept_lower ? new_lower : kept_lower;
  out.upper = new_upper != kept_upper ? new_upper : kept_upper;
  out.after = after;
  return merge_t::made;
}

// What a kept row carries after a merge that left it with `after`.
GPRS_HD inline carried_t carried_after(carried_t stays, carried_t after)
{
  stays.owed     = std::fmax(stays.owed, after.owed);
  stays.side_off = std::fmax(stays.side_off, after.side_off);
  return stays;
}

// The step of a pair of rows with parallel cores and without singleton columns.
struct pair_step_t {
  merge_t step = merge_t::left;
  // Row a is the kept one.
  bool first_kept = true;
  // With step made.
  merged_t merged;
};

// Rows a and b have parallel cores and no singleton columns: one of them is kept
// (first_is_kept) and takes the sides of the other (merged_sides). `identical`: the cores are
// equal entry by entry, or one is the negative of the other. Otherwise
// drift_of(a is kept, first of the kept row, first of the removed row, skew) is asked for what
// the removed row differs by from its multiple of the kept row over the bounds of the core
// columns, and sets `skew` to the largest difference of a coefficient relative to its size.
// left: the kept row has fixed terms too large for its sides, or a test of merged_sides that
// reads the rows as they are; left_for_now: the drift is beyond its limit, or a test of
// merged_sides that reads what can change without an event of the two rows.
template <typename drift_t>
GPRS_HD inline pair_step_t merge_pair(const tolerances_t& tol,
                                      const pair_limits_t& limits,
                                      const pair_row_t& a,
                                      const pair_row_t& b,
                                      bool identical,
                                      drift_t&& drift_of)
{
  pair_step_t result;
  result.first_kept         = first_is_kept(a.first, a.row, b.first, b.row, limits.keep_larger);
  const pair_row_t& kept    = result.first_kept ? a : b;
  const pair_row_t& removed = result.first_kept ? b : a;
  if (!keeps_sides(kept.fixed_terms, tol)) { return result; }
  double drift = 0., skew = 0.;
  if (!identical) {
    drift = drift_of(result.first_kept, kept.first, removed.first, skew);
    if (!(drift <= limits.drift)) {
      result.step = merge_t::left_for_now;
      return result;
    }
  }
  result.step = merged_sides(tol,
                             kept,
                             removed,
                             drift,
                             skew > limits.skew,
                             limits.carried,
                             limits.unequal_sides,
                             result.merged);
  return result;
}

// ---- The merges of a bucket, in bulk ----

// The drift of two cores that are multiples of each other as they are stored (exact_multiple
// for every pair of coefficients): none.
struct exact_cores_t {
  GPRS_HD double operator()(bool, double, double, double& skew) const
  {
    skew = 0.;
    return 0.;
  }
};

// The arrays of a model in compact CSR (the entries of a row in increasing column order, no
// fixed column in a row that takes part) that merge_bucket reads and, with `apply`, writes.
struct bucket_rows_t {
  const int64_t* row_start = nullptr;
  const double* value      = nullptr;
  double* row_lower        = nullptr;
  double* row_upper        = nullptr;
  uint8_t* row_alive       = nullptr;
};

// The records of the merges, one per position of the order: made is set at the position of
// the row that a merge took in, with the removed row, the kept row and removed = ratio * kept.
struct bucket_records_t {
  uint8_t* made    = nullptr;
  int32_t* removed = nullptr;
  int32_t* kept    = nullptr;
  double* ratio    = nullptr;
};

struct bucket_result_t {
  int32_t merged  = 0;
  bool infeasible = false;
};

// order[begin .. end) are the rows of one bucket in increasing index. Those of them that are
// not `unlike` (by row) have cores that are multiples of the core of order[begin] as they are
// stored, so every two of them are multiples of each other, and none has a singleton column or
// a term of a fixed column. They are merged as the host rule merges them when it visits the
// bucket: the kept row so far, which starts as order[begin], and the next row in index order
// are a pair (merge_pair with identical or exact cores); the row that the pair keeps goes on.
// A pair that is left leaves its second row in the model. A merge is made here only when it
// takes nothing from the tolerance (no crossing closed, no image rounded: merged_t::after is
// zero), so that no row of the model that leaves carries something that a later step would
// have to know; every other pair is left to the engine, which keeps that account
// (carried_t). infeasible: a pair whose sides cross beyond the tolerance; nothing more is
// read.
// Without `apply` the merges are counted and nothing is written. With it, the removed rows
// are no longer alive, the last kept row has the sides that the merges left it, and the
// records are written in the order of the merges (increasing position).
GPRS_HD inline bucket_result_t merge_bucket(const tolerances_t& tol,
                                            const pair_limits_t& limits,
                                            const uint32_t* order,
                                            const uint8_t* unlike,
                                            int64_t begin,
                                            int64_t end,
                                            bool apply,
                                            const bucket_rows_t& rows,
                                            const bucket_records_t& records)
{
  bucket_result_t result;
  pair_row_t stays;
  stays.row   = (int32_t)order[begin];
  stays.first = rows.value[rows.row_start[stays.row]];
  stays.lower = rows.row_lower[stays.row];
  stays.upper = rows.row_upper[stays.row];
  for (int64_t k = begin + 1; k < end; ++k) {
    int32_t row = (int32_t)order[k];
    if (unlike[row]) { continue; }
    pair_row_t next;
    next.row     = row;
    next.first   = rows.value[rows.row_start[row]];
    next.lower   = rows.row_lower[row];
    next.upper   = rows.row_upper[row];
    double ratio = pair_ratio(stays.first, next.first);
    if (!ratio_usable(ratio)) { continue; }
    pair_step_t step =
      merge_pair(tol, limits, stays, next, std::fabs(ratio) == 1., exact_cores_t());
    if (step.step == merge_t::infeasible) {
      result.infeasible = true;
      return result;
    }
    if (step.step != merge_t::made) { continue; }
    if (step.merged.after.owed != 0. || step.merged.after.side_off != 0.) { continue; }
    ++result.merged;
    int32_t removed = step.first_kept ? next.row : stays.row;
    if (!step.first_kept) { stays = next; }
    stays.lower = step.merged.lower;
    stays.upper = step.merged.upper;
    if (apply) {
      records.made[k]         = 1;
      records.removed[k]      = removed;
      records.kept[k]         = stays.row;
      records.ratio[k]        = step.merged.ratio;
      rows.row_alive[removed] = 0;
    }
  }
  if (apply && result.merged > 0) {
    rows.row_lower[stays.row] = stays.lower;
    rows.row_upper[stays.row] = stays.upper;
  }
  return result;
}

}  // namespace parallel
}  // namespace gprs
