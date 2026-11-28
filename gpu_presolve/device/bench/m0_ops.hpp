/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Stage 1 GPU plan, milestone M0 (amendment AM-33 (b) and (e)): one row map per family kind,
// written once as functions of values that the host and the device compile. A row map is a
// sequence of phases over the entries of one row. In every phase entry k of the row, in storage
// order, goes to lane k mod activity_lanes(n), a lane takes its entries in order, and the lanes
// are merged by the tree of numerics.hpp; the result of a phase is handed to the next one.
// With the activity fold as the map this is the fold of numerics.hpp. The other two maps (the
// scan of row tightening, the key of the parallel rows) use the same dealing for their sums, the
// form "lane fold by slot position" of amendment AM-13.
//
// Measurement code. Nothing of the engine includes this file.

#include "../test/bits_fold.hpp"

#include <gprs/numerics.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace gprs {
namespace m0 {

// Length classes of the scheduling lists (PLAN.md section 6): classes 0 to 5 hold the lines of
// up to 64 entries, class c the lines with activity_lanes(n) == 1 << c; class 6 the lines of 65
// to 8,192 entries; class 7 the longer ones.
constexpr int32_t n_classes     = 8;
constexpr int32_t light_classes = 6;
constexpr int32_t block_class   = 6;
constexpr int32_t long_class    = 7;
constexpr int32_t max_block_row = 8192;

GPRS_HD inline int32_t length_class(int32_t n)
{
  if (n > max_block_row) { return long_class; }
  if (n > max_light_row) { return block_class; }
  int32_t c = 0;
  while ((2 << c) < n) {
    ++c;
  }
  return c;
}

// The arrays a row map reads: the row store in index order, the sizes of the columns, sides,
// bounds, types and the status of the columns (0 live, 1 fixed).
struct view_t {
  int32_t nrows;
  int32_t ncols;
  const int64_t* row_start;
  const int32_t* row_size;
  const int32_t* index;
  const double* value;
  const int32_t* col_size;
  const double* row_lower;
  const double* row_upper;
  const double* col_lower;
  const double* col_upper;
  const uint8_t* col_type;
  const uint8_t* col_status;
  tolerances_t tol;
};

struct no_ctx_t {
  int32_t unused;
};

// ---- Copies of functions that the engine keeps in anonymous namespaces of .cpp files, made
// callable on the device. They are compared with the engine's own functions on the host
// (m0_engine_copy_check.cpp). ----

// rules_tightening.cpp.
constexpr int32_t max_integral_scale        = 1000;
constexpr double max_integral_coefficient   = 1e12;
constexpr double coefficient_rounding_share = 0.1;
constexpr double max_exact_side             = 0x1p52;

GPRS_HD inline int64_t integral_denominator(double x, double eps, int64_t limit)
{
  double rest      = x - std::floor(x);
  int64_t previous = 0, q = 1;
  while (true) {
    double scaled = x * q;
    if (std::fabs(scaled - std::round(scaled)) <= eps) { return q; }
    rest         = 1. / rest;
    double digit = std::floor(rest);
    rest -= digit;
    if (!(digit <= limit)) { return 0; }
    int64_t next = (int64_t)digit * q + previous;
    if (next > limit) { return 0; }
    previous = q;
    q        = next;
  }
}

GPRS_HD inline bool holds_tolerance(double size, const tolerances_t& tol)
{
  return size * tol.side_error <= tol.feasibility;
}

struct rounded_side_t {
  double value;
  bool exact;
  bool moved;
};

GPRS_HD inline rounded_side_t round_side(
  double side, dd_t fixed_terms, double scale, int64_t divisor, bool is_lower, double feas)
{
  rounded_side_t r;
  double scaled   = dd_residual(side, fixed_terms) * scale;
  double integral = is_lower ? std::ceil(scaled - feas) : std::floor(scaled + feas);
  r.exact         = std::fabs(integral) <= max_exact_side;
  r.value         = is_lower ? std::ceil(integral / divisor) : std::floor(integral / divisor);
  r.moved         = std::fabs(r.value * divisor - scaled) > feas;
  return r;
}

// rules_parallel_rows.cpp.
constexpr int32_t hash_mantissa_bits = 20;

GPRS_HD inline uint64_t mix(uint64_t x)
{
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

GPRS_HD inline uint64_t entry_hash(int32_t col, double normalised)
{
  constexpr int32_t fraction_bits = 52, sign_bit = 63, exponent_values = 2048;
  constexpr int32_t exponent_of_half = 1022;
  constexpr int32_t dropped_bits     = fraction_bits + 1 - hash_mantissa_bits;
  constexpr uint64_t one             = 1;
  int exponent                       = 0;
  int64_t grid                       = 0;
  uint64_t bits;
  memcpy(&bits, &normalised, sizeof(bits));
  int32_t biased = (bits >> fraction_bits) % exponent_values;
  if (biased != 0 && biased != exponent_values - 1) {
    uint64_t fraction = bits % (one << fraction_bits);
    grid =
      (1 << (hash_mantissa_bits - 1)) + ((fraction + (one << (dropped_bits - 1))) >> dropped_bits);
    exponent = biased - exponent_of_half;
    if (bits >> sign_bit) { grid = -grid; }
  } else if (std::isfinite(normalised) && normalised != 0.) {
    grid = std::llround(std::ldexp(std::frexp(normalised, &exponent), hash_mantissa_bits));
  }
  if (grid == 1 << hash_mantissa_bits || grid == -(1 << hash_mantissa_bits)) {
    grid /= 2;
    ++exponent;
  }
  return mix(mix(mix(col) ^ grid) ^ exponent);
}

// ---- Integer helpers ----

GPRS_HD inline int64_t gcd64(int64_t a, int64_t b)
{
  while (b != 0) {
    int64_t t = a % b;
    a         = b;
    b         = t;
  }
  return a;
}

// Least common multiple of two denominators; 0 stands for "none within the limit" and absorbs.
GPRS_HD inline int32_t lcm_capped(int32_t a, int32_t b)
{
  if (a == 0 || b == 0) { return 0; }
  int64_t l = (int64_t)a / gcd64(a, b) * b;
  return l > max_integral_scale ? 0 : (int32_t)l;
}

// ---- The activity fold ----

// Side 0 is the minimum activity, side 1 the maximum. count is not capped inside a row, the
// stored count is (amendment AM-16). rank is the sum of the ranks of the infinite entries,
// modulo 2^32: the rank of the single one when count is 1 (amendment AM-19).
struct fold_acc_t {
  double hi[2];
  double lo[2];
  double max_term[2];
  int32_t count[2];
  uint32_t rank[2];
};

struct fold_out_t {
  double* hi[2];
  double* lo[2];
  double* max_term[2];
  uint16_t* count[2];
  int32_t* rank[2];
};

struct fold_op_t {
  typedef fold_acc_t acc_t;
  typedef no_ctx_t ctx_t;
  enum { phases = 1 };
  view_t v;
  fold_out_t out;

  GPRS_HD static acc_t zero(int)
  {
    acc_t a;
    for (int s = 0; s < 2; ++s) {
      a.hi[s]       = 0.;
      a.lo[s]       = 0.;
      a.max_term[s] = 0.;
      a.count[s]    = 0;
      a.rank[s]     = 0;
    }
    return a;
  }
  GPRS_HD static bool runs(int, const ctx_t&) { return true; }
  GPRS_HD void entry(int, const ctx_t&, acc_t& acc, int32_t, int64_t slot, int32_t rank) const
  {
    int32_t j = v.index[slot];
    bits::fold_side_t side[2];
    dd_t lane[2];
    for (int s = 0; s < 2; ++s) {
      lane[s]          = dd_t{acc.hi[s], acc.lo[s]};
      side[s].max_term = acc.max_term[s];
    }
    bits::fold_entry(side[0],
                     lane[0],
                     side[1],
                     lane[1],
                     v.value[slot],
                     v.col_lower[j],
                     v.col_upper[j],
                     rank,
                     v.tol);
    for (int s = 0; s < 2; ++s) {
      acc.hi[s]       = lane[s].hi;
      acc.lo[s]       = lane[s].lo;
      acc.max_term[s] = side[s].max_term;
      acc.count[s] += side[s].inf_count;
      acc.rank[s] += (uint32_t)side[s].inf_rank;
    }
  }
  GPRS_HD static void merge(int, acc_t& a, const acc_t& b)
  {
    for (int s = 0; s < 2; ++s) {
      dd_t merged   = dd_add(dd_t{a.hi[s], a.lo[s]}, dd_t{b.hi[s], b.lo[s]});
      a.hi[s]       = merged.hi;
      a.lo[s]       = merged.lo;
      a.max_term[s] = b.max_term[s] > a.max_term[s] ? b.max_term[s] : a.max_term[s];
      a.count[s] += b.count[s];
      a.rank[s] += b.rank[s];
    }
  }
  GPRS_HD void finish(int, int32_t row, int64_t, int32_t, const acc_t& total, ctx_t&) const
  {
    for (int s = 0; s < 2; ++s) {
      out.hi[s][row]       = total.hi[s];
      out.lo[s][row]       = total.lo[s];
      out.max_term[s][row] = total.max_term[s];
      out.count[s][row]    = total.count[s] > 2 ? 2 : total.count[s];
      out.rank[s][row]     = (int32_t)total.rank[s];
    }
  }
};

// ---- The scan of row tightening ----
// What a visit of rules_tightening.cpp computes before it edits a row: the scan of the row
// (free entries, types, the terms of the fixed columns), for a row whose free columns are all
// integer the factor (scale as the least common multiple of the per-entry denominators, the
// gcd of the scaled coefficients, the drift) and the two rounded sides. The edit itself, and
// coefficient strengthening, are not part of it.

namespace scan_flag {
constexpr uint32_t has_fixed   = 1;
constexpr uint32_t not_integer = 2;
constexpr uint32_t bad         = 4;  // a scaled coefficient is no integer within the limits
constexpr uint32_t rounding    = 8;
constexpr uint32_t factor      = 16;  // the row has a factor
constexpr uint32_t sides       = 32;  // both rounded sides are exact
constexpr uint32_t low_moved   = 64;
constexpr uint32_t up_moved    = 128;
constexpr uint32_t infeasible  = 256;
constexpr uint32_t too_large   = 512;  // fixed terms too large for the edit
}  // namespace scan_flag

struct scan_acc_t {
  double fixed_hi;
  double fixed_lo;
  double fixed_size;
  double drift;
  int64_t gcd;
  int32_t free_entries;
  int32_t lcm;
  uint32_t flags;
  int32_t unused;
};

struct scan_ctx_t {
  int32_t integer_row;
  int32_t scale;
};

struct scan_out_t {
  int32_t* free_entries;
  uint16_t* flags;
  int32_t* scale;
  int64_t* divisor;
  double* fixed_hi;
  double* fixed_lo;
  double* fixed_size;
  double* drift;
  double* low_value;
  double* up_value;
};

struct scan_op_t {
  typedef scan_acc_t acc_t;
  typedef scan_ctx_t ctx_t;
  enum { phases = 3 };
  view_t v;
  scan_out_t out;

  GPRS_HD static acc_t zero(int)
  {
    acc_t a;
    a.fixed_hi     = 0.;
    a.fixed_lo     = 0.;
    a.fixed_size   = 0.;
    a.drift        = 0.;
    a.gcd          = 0;
    a.free_entries = 0;
    a.lcm          = 1;
    a.flags        = 0;
    a.unused       = 0;
    return a;
  }
  GPRS_HD static bool runs(int phase, const ctx_t& ctx)
  {
    return phase == 0 || (phase == 1 && ctx.integer_row != 0) || (phase == 2 && ctx.scale != 0);
  }
  GPRS_HD void entry(int phase, const ctx_t& ctx, acc_t& acc, int32_t, int64_t slot, int32_t) const
  {
    int32_t col = v.index[slot];
    double a    = v.value[slot];
    bool live   = v.col_status[col] == 0;
    if (phase == 0) {
      if (live) {
        ++acc.free_entries;
        if (v.col_type[col] == 0) { acc.flags |= scan_flag::not_integer; }
      } else {
        acc.flags |= scan_flag::has_fixed;
        dd_t sum{acc.fixed_hi, acc.fixed_lo};
        dd_add_product(sum, a, v.col_lower[col]);
        acc.fixed_hi = sum.hi;
        acc.fixed_lo = sum.lo;
        acc.fixed_size += std::fabs(a * v.col_lower[col]);
      }
    } else if (!live) {
      return;
    } else if (phase == 1) {
      int64_t q = integral_denominator(std::fabs(a), v.tol.zero, max_integral_scale);
      acc.lcm   = lcm_capped(acc.lcm, (int32_t)q);
    } else {
      double scaled  = a * ctx.scale;
      double nearest = std::round(scaled);
      double delta   = std::fabs(scaled - nearest);
      if (delta > v.tol.zero || nearest == 0. || std::fabs(nearest) > max_integral_coefficient) {
        acc.flags |= scan_flag::bad;
        return;
      }
      if (delta != 0.) {
        acc.flags |= scan_flag::rounding;
        double low = std::fabs(v.col_lower[col]), up = std::fabs(v.col_upper[col]);
        acc.drift += delta * (low > up ? low : up);
      }
      acc.gcd = gcd64(acc.gcd, (int64_t)std::fabs(nearest));
    }
  }
  GPRS_HD static void merge(int phase, acc_t& a, const acc_t& b)
  {
    a.flags |= b.flags;
    if (phase == 0) {
      dd_t merged = dd_add(dd_t{a.fixed_hi, a.fixed_lo}, dd_t{b.fixed_hi, b.fixed_lo});
      a.fixed_hi  = merged.hi;
      a.fixed_lo  = merged.lo;
      a.fixed_size += b.fixed_size;
      a.free_entries += b.free_entries;
    } else if (phase == 1) {
      a.lcm = lcm_capped(a.lcm, b.lcm);
    } else {
      a.drift += b.drift;
      a.gcd = gcd64(a.gcd, b.gcd);
    }
  }
  GPRS_HD void finish(
    int phase, int32_t row, int64_t, int32_t, const acc_t& total, ctx_t& ctx) const
  {
    if (phase == 0) {
      out.free_entries[row] = total.free_entries;
      out.flags[row]        = total.flags;
      out.fixed_hi[row]     = total.fixed_hi;
      out.fixed_lo[row]     = total.fixed_lo;
      out.fixed_size[row]   = total.fixed_size;
      out.scale[row]        = 0;
      out.divisor[row]      = 0;
      out.drift[row]        = 0.;
      out.low_value[row]    = 0.;
      out.up_value[row]     = 0.;
      ctx.integer_row       = total.free_entries > 0 && (total.flags & scan_flag::not_integer) == 0;
      ctx.scale             = 0;
      return;
    }
    if (phase == 1) {
      ctx.scale = ctx.integer_row != 0 ? total.lcm : 0;
      return;
    }
    if (ctx.scale == 0) { return; }
    uint32_t flags = out.flags[row] | total.flags;
    double feas    = v.tol.feasibility;
    out.drift[row] = total.drift;
    if ((total.flags & scan_flag::bad) != 0 ||
        !(total.drift <= coefficient_rounding_share * feas)) {
      out.flags[row] = flags;
      return;
    }
    flags |= scan_flag::factor;
    double scale     = ctx.scale;
    int64_t divisor  = total.gcd;
    out.scale[row]   = ctx.scale;
    out.divisor[row] = divisor;
    double lower = v.row_lower[row], upper = v.row_upper[row];
    bool has_lower = lower > -inf, has_upper = upper < inf;
    dd_t fixed{out.fixed_hi[row], out.fixed_lo[row]};
    if ((flags & scan_flag::has_fixed) != 0) {
      double size = out.fixed_size[row];
      if (has_lower && std::fabs(lower) > size) { size = std::fabs(lower); }
      if (has_upper && std::fabs(upper) > size) { size = std::fabs(upper); }
      if (!holds_tolerance(size * (scale / divisor), v.tol)) {
        out.flags[row] = flags | scan_flag::too_large;
        return;
      }
    }
    rounded_side_t low{0., true, false}, up{0., true, false};
    if (has_lower) { low = round_side(lower, fixed, scale, divisor, true, feas); }
    if (has_upper) { up = round_side(upper, fixed, scale, divisor, false, feas); }
    if (low.exact && up.exact) {
      flags |= scan_flag::sides;
      if (has_lower && has_upper && low.value > up.value) { flags |= scan_flag::infeasible; }
    }
    if (low.moved) { flags |= scan_flag::low_moved; }
    if (up.moved) { flags |= scan_flag::up_moved; }
    out.low_value[row] = low.value;
    out.up_value[row]  = up.value;
    out.flags[row]     = flags;
  }
};

// ---- The key of the parallel rows ----
// row_key of rules_parallel_rows.cpp with near set: the core of a row is its entries in live
// columns that have more than one entry. A row of fewer than two free entries or of a core of
// fewer than two entries has no key (length 0).

GPRS_HD inline bool core_column(const view_t& v, int32_t col)
{
  return v.col_status[col] == 0 && v.col_size[col] > 1;
}

struct key_acc_t {
  uint64_t first;  // smallest (core column, rank) as column * 2^32 + rank
  uint64_t hash;
  int32_t length;
  int32_t free_entries;
};

struct key_ctx_t {
  double first_value;
  int32_t keyed;
  int32_t unused;
};

struct key_out_t {
  uint64_t* hash;
  int32_t* length;
  double* first_value;
};

struct key_op_t {
  typedef key_acc_t acc_t;
  typedef key_ctx_t ctx_t;
  enum { phases = 2 };
  view_t v;
  key_out_t out;

  GPRS_HD static acc_t zero(int)
  {
    acc_t a;
    a.first        = ~(uint64_t)0;
    a.hash         = 0;
    a.length       = 0;
    a.free_entries = 0;
    return a;
  }
  GPRS_HD static bool runs(int phase, const ctx_t& ctx) { return phase == 0 || ctx.keyed != 0; }
  // What phase 0 handed to phase 1, read back from the outputs of phase 0.
  GPRS_HD ctx_t stored_ctx(int32_t row) const
  {
    ctx_t ctx;
    ctx.first_value = out.first_value[row];
    ctx.keyed       = out.length[row] != 0;
    ctx.unused      = 0;
    return ctx;
  }
  GPRS_HD void entry(
    int phase, const ctx_t& ctx, acc_t& acc, int32_t, int64_t slot, int32_t rank) const
  {
    int32_t col = v.index[slot];
    if (v.col_status[col] != 0) { return; }
    if (phase == 0) { ++acc.free_entries; }
    if (v.col_size[col] <= 1) { return; }
    if (phase == 0) {
      uint64_t mine = ((uint64_t)(uint32_t)col << 32) | (uint32_t)rank;
      acc.first     = mine < acc.first ? mine : acc.first;
      ++acc.length;
    } else {
      acc.hash += entry_hash(col, v.value[slot] / ctx.first_value);
    }
  }
  GPRS_HD static void merge(int, acc_t& a, const acc_t& b)
  {
    a.first = b.first < a.first ? b.first : a.first;
    a.hash += b.hash;
    a.length += b.length;
    a.free_entries += b.free_entries;
  }
  GPRS_HD void finish(
    int phase, int32_t row, int64_t begin, int32_t, const acc_t& total, ctx_t& ctx) const
  {
    if (phase == 0) {
      ctx.keyed       = total.free_entries >= 2 && total.length >= 2;
      ctx.first_value = ctx.keyed != 0 ? v.value[begin + (int64_t)(total.first & 0xffffffffu)] : 0.;
      ctx.unused      = 0;
      out.length[row] = ctx.keyed != 0 ? total.length : 0;
      out.first_value[row] = ctx.first_value;
      out.hash[row]        = 0;
    } else if (ctx.keyed != 0) {
      out.hash[row] = total.hash;
    }
  }
};

// One core entry (col, b) of a row against the row of its bucket leader, which has the smaller
// index: the test of compare() in rules_parallel_rows.cpp with ratio = first value of the row
// over first value of the leader. The rows are in column order, so the entry of the leader is
// found by bisection.
GPRS_HD inline bool pair_entry(
  const view_t& v, int64_t leader_begin, int32_t leader_n, double ratio, int32_t col, double b)
{
  int32_t lo = 0, hi = leader_n;
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (v.index[leader_begin + mid] < col) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo == leader_n || v.index[leader_begin + lo] != col) { return false; }
  double a = v.value[leader_begin + lo];
  return std::fabs(b - ratio * a) <= v.tol.zero * std::fabs(b);
}

GPRS_HD inline bool pair_ratio_usable(double ratio) { return std::isfinite(ratio) && ratio != 0.; }

// ---- The host executor of a row map: one thread, the lanes in an array ----

template <typename Op>
inline void host_row(const Op& op, int32_t row, typename Op::acc_t* lanes)
{
  int64_t begin = op.v.row_start[row];
  int32_t n     = op.v.row_size[row];
  int32_t count = activity_lanes(n);
  typename Op::ctx_t ctx;
  memset(&ctx, 0, sizeof(ctx));
  for (int phase = 0; phase < Op::phases; ++phase) {
    typename Op::acc_t total = Op::zero(phase);
    if (Op::runs(phase, ctx)) {
      for (int32_t l = 0; l < count; ++l) {
        lanes[l] = Op::zero(phase);
      }
      for (int32_t k = 0; k < n; ++k) {
        op.entry(phase, ctx, lanes[k & (count - 1)], row, begin + k, k);
      }
      for (int32_t off = count / 2; off > 0; off /= 2) {
        for (int32_t l = 0; l < off; ++l) {
          Op::merge(phase, lanes[l], lanes[l + off]);
        }
      }
      total = lanes[0];
    }
    op.finish(phase, row, begin, n, total, ctx);
  }
}

}  // namespace m0
}  // namespace gprs
