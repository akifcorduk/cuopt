/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "m0_host.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <unordered_set>

namespace gprs {
namespace m0 {

namespace {

uint64_t bits_of(double x)
{
  uint64_t b;
  memcpy(&b, &x, sizeof(b));
  return b;
}

// ---- The special model ----

struct builder_t {
  model_t& m;
  rng_t rng;
  int64_t finite, infinite, integer, ones;  // sizes of the column blocks
  int32_t f2, inf0, int0, ones0;            // their first columns; the first finite block is at 0

  std::vector<int32_t> cols;
  std::vector<double> vals;

  void add_row(double lower, double upper)
  {
    m.col_index.insert(m.col_index.end(), cols.begin(), cols.end());
    m.value.insert(m.value.end(), vals.begin(), vals.end());
    m.row_start.push_back(m.col_index.size());
    m.row_lower.push_back(lower);
    m.row_upper.push_back(upper);
    ++m.nrows;
  }

  void sides(double& lower, double& upper)
  {
    double x = (double)rng.below(41) - 20.;
    double y = (double)rng.below(9);
    switch (rng.below(8)) {
      case 0: lower = -inf, upper = x; break;
      case 1: lower = x, upper = inf; break;
      case 2: lower = x, upper = x; break;
      case 3: lower = x, upper = x + y; break;
      case 4: lower = -inf, upper = inf; break;
      case 5: lower = -0., upper = 0.; break;
      case 6: lower = 1e21, upper = inf; break;
      default: lower = x + 0.5 - 1e-7, upper = x + y + 0.75; break;
    }
  }

  double sign() { return rng.below(2) == 0 ? 1. : -1.; }

  double coefficient()
  {
    double s = sign();
    switch (rng.below(16)) {
      case 0:
      case 1:
      case 2:
      case 3:
      case 4:
      case 5: return s * (double)(1 + rng.below(9));
      case 6:
      case 7:
      case 8: return s * (1e-3 + 1e3 * rng.unit());
      case 9: return s * 0x1p52;
      case 10: return s * 1e-300;
      case 11: return s * 5e-324;
      case 12: return s * 1e18;
      case 13: return s * 0.5;
      case 14: return s * (1. + 0x1p-52);
      default: return s * 3e-9;
    }
  }

  // Columns v0 .. v0 + n - 1 of the two finite blocks taken as one range.
  void finite_cols(int64_t v0, int64_t n)
  {
    for (int64_t v = v0; v < v0 + n; ++v) {
      cols.push_back(v < finite ? (int32_t)v : (int32_t)(f2 + (v - finite)));
    }
  }

  void fill_coefficients()
  {
    vals.resize(cols.size());
    for (double& a : vals) {
      a = coefficient();
    }
  }

  bool row_finite(int64_t n)
  {
    if (n > 2 * finite) { return false; }
    cols.clear();
    finite_cols(rng.below(2 * finite - n + 1), n);
    fill_coefficients();
    return true;
  }

  // m entries in columns with an infinite bound (or a bound that makes the term infinite), at a
  // random rank of the row.
  bool row_infinite(int64_t n, int64_t count)
  {
    if (count > infinite || n < count) { return false; }
    int64_t rest = n - count;
    if (rest > 2 * finite) { return false; }
    int64_t low  = rest > finite ? rest - finite : 0;
    int64_t high = rest < finite ? rest : finite;
    int64_t n1   = low + rng.below(high - low + 1);
    cols.clear();
    finite_cols(finite - n1, n1);
    int64_t offset = rng.below(infinite - count + 1);
    for (int64_t i = 0; i < count; ++i) {
      cols.push_back((int32_t)(inf0 + offset + i));
    }
    finite_cols(finite, rest - n1);
    fill_coefficients();
    return true;
  }

  // Columns fixed at 1. mode 0: entries k and k + 1 cancel (neighbouring lanes); mode 1: entry k
  // and entry k - lanes cancel (the same lane).
  bool row_cancel(int64_t n, int mode)
  {
    if (n > ones || n < 2) { return false; }
    static const double pool[6] = {0x1p54, 1., 0x1p-30, 3., 1e10, 0.1};
    cols.clear();
    int64_t offset = rng.below(ones - n + 1);
    for (int64_t i = 0; i < n; ++i) {
      cols.push_back((int32_t)(ones0 + offset + i));
    }
    vals.resize(n);
    int64_t lanes = activity_lanes((int32_t)n);
    for (int64_t k = 0; k < n; ++k) {
      if (mode == 0) {
        vals[k] = k % 2 == 0 ? sign() * pool[rng.below(6)] : -vals[k - 1];
      } else {
        vals[k] = k < lanes ? sign() * pool[rng.below(6)] : -vals[k - lanes];
      }
    }
    return true;
  }

  // Integer columns. kind 0: integer coefficients; 1: one denominator for the row; 2: a
  // denominator of {2, 3, 5, 7} per entry; 3: of {7, 11, 13} per entry (least common multiple
  // 1001, above the limit); 4: any doubles.
  bool row_integer(int64_t n, int kind)
  {
    if (n > integer) { return false; }
    static const double row_q[7]   = {2., 3., 4., 5., 8., 10., 16.};
    static const double small_q[4] = {2., 3., 5., 7.};
    static const double large_q[3] = {7., 11., 13.};
    cols.clear();
    int64_t offset = rng.below(integer - n + 1);
    for (int64_t i = 0; i < n; ++i) {
      cols.push_back((int32_t)(int0 + offset + i));
    }
    vals.resize(n);
    double q = row_q[rng.below(7)];
    for (int64_t k = 0; k < n; ++k) {
      double numerator = sign() * (double)(1 + rng.below(9));
      switch (kind) {
        case 0: vals[k] = numerator; break;
        case 1: vals[k] = numerator / q; break;
        case 2: vals[k] = numerator / small_q[rng.below(4)]; break;
        case 3: vals[k] = numerator / large_q[rng.below(3)]; break;
        default: vals[k] = sign() * (1e-3 + 1e3 * rng.unit()); break;
      }
    }
    return true;
  }

  bool row_mixed(int64_t n)
  {
    if (2 * n > m.ncols) { return false; }
    cols.clear();
    int64_t gap = n > 0 ? m.ncols / n : 1;
    int64_t col = -1;
    for (int64_t i = 0; i < n; ++i) {
      col += 1 + rng.below(gap);
      cols.push_back((int32_t)col);
    }
    fill_coefficients();
    return true;
  }

  // The row just added once more as a multiple, and once with one coefficient off.
  void twins()
  {
    static const double ratios[4] = {2., -0.5, 3., 1.5};
    if (cols.size() < 2) { return; }
    std::vector<double> original = vals;
    double ratio                 = ratios[rng.below(4)];
    for (double& a : vals) {
      // A multiple that leaves the doubles (the smallest subnormal halved) keeps the value.
      double multiple = a * ratio;
      if (multiple != 0. && std::isfinite(multiple)) { a = multiple; }
    }
    double lower, upper;
    sides(lower, upper);
    add_row(lower, upper);
    vals = original;
    vals[vals.size() / 2] *= 1.001;
    sides(lower, upper);
    add_row(lower, upper);
    vals = original;
  }

  // One row of the given type. Types: 0 finite, 1 to 3 with 1, 2, 3 infinite terms, 4 and 5
  // cancellation, 6 to 10 integer rows, 11 mixed.
  bool row_of_type(int64_t n, int type)
  {
    if (type == 0) { return row_finite(n); }
    if (type <= 3) { return row_infinite(n, type); }
    if (type <= 5) { return row_cancel(n, type - 4); }
    if (type <= 10) { return row_integer(n, type - 6); }
    return row_mixed(n);
  }

  void row(int64_t n, int type, bool with_twins)
  {
    if (!row_of_type(n, type)) { return; }
    double lower, upper;
    sides(lower, upper);
    add_row(lower, upper);
    if (with_twins) { twins(); }
  }
};

void set_finite_column(model_t& m, int32_t j, int32_t pattern)
{
  double lower = 0., upper = 1.;
  uint8_t type = 0;
  switch (pattern) {
    case 0: lower = 0., upper = 1., type = 1; break;
    case 1: lower = -1., upper = 1., type = 1; break;
    case 2: lower = -0., upper = 5.; break;
    case 3: lower = 0x1p52, upper = 0x1p52 + 2., type = 1; break;
    case 4: lower = -0x1p52, upper = 0x1p52; break;
    case 5: lower = 4.9406564584124654e-324, upper = 1.; break;
    case 6: lower = -0., upper = 0., type = 1; break;
    case 7: lower = 3., upper = 3., type = 1; break;
    case 8: lower = -2.5, upper = 7.25; break;
    case 9: lower = 0., upper = -0., type = 1; break;
    case 10: lower = 1e-310, upper = 2e-310; break;
    case 11: lower = -1e15, upper = 1e15, type = 1; break;
    case 12: lower = 0., upper = 1., type = 1; break;
    case 13: lower = 0., upper = 1., type = 1; break;
    case 14: lower = 1., upper = 1.; break;
    default: lower = -1e19, upper = 1e19; break;
  }
  m.col_lower[j] = lower;
  m.col_upper[j] = upper;
  m.col_type[j]  = type;
}

}  // namespace

model_t special_model(double size_scale, uint64_t seed)
{
  model_t m;
  builder_t b{m, rng_t{seed}, 0, 0, 0, 0, 0, 0, 0, 0, {}, {}};
  b.finite   = std::max<int64_t>(2000, (int64_t)(1000000 * size_scale));
  b.infinite = 100000;
  b.integer  = std::max<int64_t>(2000, (int64_t)(1100000 * size_scale));
  b.ones     = std::max<int64_t>(1000, (int64_t)(100000 * size_scale));
  b.inf0     = (int32_t)b.finite;
  b.f2       = (int32_t)(b.finite + b.infinite);
  b.int0     = (int32_t)(2 * b.finite + b.infinite);
  b.ones0    = (int32_t)(b.int0 + b.integer);
  m.ncols    = (int32_t)(b.ones0 + b.ones);
  m.col_lower.assign(m.ncols, 0.);
  m.col_upper.assign(m.ncols, 1.);
  m.col_type.assign(m.ncols, 0);
  m.cost.assign(m.ncols, 0.);
  for (int32_t j = 0; j < m.ncols; ++j) {
    if (j % 7 == 0) { m.cost[j] = 1.; }
    if (j < b.inf0) {
      set_finite_column(m, j, j % 16);
    } else if (j < b.f2) {
      switch ((j - b.inf0) % 4) {
        case 0: m.col_lower[j] = 0., m.col_upper[j] = inf; break;
        case 1: m.col_lower[j] = -inf, m.col_upper[j] = 0.; break;
        case 2: m.col_lower[j] = -inf, m.col_upper[j] = inf; break;
        default: m.col_lower[j] = -1e30, m.col_upper[j] = 1e30; break;
      }
      m.col_type[j] = (j - b.inf0) % 8 < 4;
    } else if (j < b.int0) {
      set_finite_column(m, j, (j - b.f2) % 16);
    } else if (j < b.ones0) {
      int32_t k     = j - b.int0;
      m.col_type[j] = 1;
      if (k % 37 == 0) {
        m.col_lower[j] = 2., m.col_upper[j] = 2.;
      } else if (k % 3 == 0) {
        m.col_lower[j] = 0., m.col_upper[j] = 10.;
      } else if (k % 3 == 1) {
        m.col_lower[j] = -5., m.col_upper[j] = 5.;
      } else {
        m.col_lower[j] = 0., m.col_upper[j] = 1.;
      }
    } else {
      m.col_lower[j] = 1., m.col_upper[j] = 1.;
    }
  }
  m.row_start.push_back(0);

  static const int64_t lengths[] = {
    0,    1,     2,     3,     4,     5,      7,      8,      9,       15,     16,
    17,   31,    32,    33,    63,    64,     65,     66,     127,     128,    129,
    255,  256,   257,   511,   512,   513,    1000,   4096,   8191,    8192,   8193,
    8194, 16384, 65535, 65536, 65537, 100000, 131072, 300000, 1000000, 2000000};
  static const int64_t many[] = {100, 65535, 65536, 65537, 70000};
  for (int64_t n : lengths) {
    for (int type = 0; type <= 11; ++type) {
      bool with_twins = n <= 131072 && (type == 0 || type == 6 || type == 7 || type == 11);
      b.row(n, type, with_twins);
    }
    for (int64_t count : many) {
      // Rows far longer than the count would only repeat the finite rows.
      if (count >= 65535 && n != 100000 && n != 131072 && n != 1000000) { continue; }
      if (n > count && b.row_infinite(n, count)) {
        double lower, upper;
        b.sides(lower, upper);
        b.add_row(lower, upper);
      }
    }
  }
  int64_t short_rows = std::max<int64_t>(2000, (int64_t)(100000 * size_scale));
  for (int64_t i = 0; i < short_rows; ++i) {
    b.row(b.rng.below(81), (int)b.rng.below(12), b.rng.below(8) == 0);
  }
  int64_t block_rows = std::max<int64_t>(100, (int64_t)(1000 * size_scale));
  for (int64_t i = 0; i < block_rows; ++i) {
    int64_t n = 65 + b.rng.below(8936);
    b.row(n, (int)b.rng.below(12), b.rng.below(8) == 0);
  }
  if (!well_formed(m)) {
    fprintf(stderr, "special model is not well formed\n");
    abort();
  }
  return m;
}

// ---- Arrays ----

void fold_arrays_t::assign(size_t n, uint8_t byte)
{
  double filler;
  memset(&filler, byte, sizeof(filler));
  uint16_t filler16;
  memset(&filler16, byte, sizeof(filler16));
  int32_t filler32;
  memset(&filler32, byte, sizeof(filler32));
  for (int s = 0; s < 2; ++s) {
    hi[s].assign(n, filler);
    lo[s].assign(n, filler);
    max_term[s].assign(n, filler);
    count[s].assign(n, filler16);
    rank[s].assign(n, filler32);
  }
}

fold_out_t fold_arrays_t::out()
{
  fold_out_t o;
  for (int s = 0; s < 2; ++s) {
    o.hi[s]       = hi[s].data();
    o.lo[s]       = lo[s].data();
    o.max_term[s] = max_term[s].data();
    o.count[s]    = count[s].data();
    o.rank[s]     = rank[s].data();
  }
  return o;
}

void scan_arrays_t::assign(size_t n)
{
  free_entries.assign(n, 0);
  flags.assign(n, 0);
  scale.assign(n, 0);
  divisor.assign(n, 0);
  fixed_hi.assign(n, 0.);
  fixed_lo.assign(n, 0.);
  fixed_size.assign(n, 0.);
  drift.assign(n, 0.);
  low_value.assign(n, 0.);
  up_value.assign(n, 0.);
}

scan_out_t scan_arrays_t::out()
{
  return scan_out_t{free_entries.data(),
                    flags.data(),
                    scale.data(),
                    divisor.data(),
                    fixed_hi.data(),
                    fixed_lo.data(),
                    fixed_size.data(),
                    drift.data(),
                    low_value.data(),
                    up_value.data()};
}

void key_arrays_t::assign(size_t n)
{
  hash.assign(n, 0);
  length.assign(n, 0);
  first_value.assign(n, 0.);
}

key_out_t key_arrays_t::out() { return key_out_t{hash.data(), length.data(), first_value.data()}; }

// ---- Preparation ----

void host_schedule(const std::vector<int32_t>& size,
                   std::vector<int32_t>& list,
                   int32_t* class_begin,
                   int64_t* class_nnz)
{
  int32_t n = size.size();
  int32_t count[n_classes];
  for (int32_t c = 0; c < n_classes; ++c) {
    count[c]     = 0;
    class_nnz[c] = 0;
  }
  for (int32_t i = 0; i < n; ++i) {
    int32_t c = length_class(size[i]);
    ++count[c];
    class_nnz[c] += size[i];
  }
  class_begin[0] = 0;
  for (int32_t c = 0; c < n_classes; ++c) {
    class_begin[c + 1] = class_begin[c] + count[c];
  }
  int32_t next[n_classes];
  for (int32_t c = 0; c < n_classes; ++c) {
    next[c] = class_begin[c];
  }
  list.resize(n);
  for (int32_t i = 0; i < n; ++i) {
    list[next[length_class(size[i])]++] = i;
  }
}

void host_prepare(const model_t& model, host_model_t& h)
{
  h.model         = &model;
  double begin    = now_seconds();
  h.state         = new state_t(model, tolerances_t());
  h.state_seconds = now_seconds() - begin;
  h.row_size.resize(model.nrows);
  for (int32_t i = 0; i < model.nrows; ++i) {
    h.row_size[i] = (int32_t)(model.row_start[i + 1] - model.row_start[i]);
    if (h.longest_row < 0 || h.row_size[i] > h.row_size[h.longest_row]) { h.longest_row = i; }
  }
  h.col_size = h.state->csc.size;
  h.col_status.resize(model.ncols);
  for (int32_t j = 0; j < model.ncols; ++j) {
    h.col_status[j] = model.col_lower[j] == model.col_upper[j];
    if (h.longest_col < 0 || h.col_size[j] > h.col_size[h.longest_col]) { h.longest_col = j; }
  }
  host_schedule(h.row_size, h.row_list, h.row_class_begin, h.row_class_nnz);
  host_schedule(h.col_size, h.col_list, h.col_class_begin, h.col_class_nnz);
  h.view = view_t{model.nrows,
                  model.ncols,
                  model.row_start.data(),
                  h.row_size.data(),
                  model.col_index.data(),
                  model.value.data(),
                  h.col_size.data(),
                  model.row_lower.data(),
                  model.row_upper.data(),
                  model.col_lower.data(),
                  model.col_upper.data(),
                  model.col_type.data(),
                  h.col_status.data(),
                  tolerances_t()};
}

void host_release(host_model_t& h)
{
  delete h.state;
  h.state = nullptr;
}

double engine_fold(host_model_t& h, const std::vector<int32_t>* rows)
{
  state_t& st     = *h.state;
  double checksum = 0.;
  side_sum_t min_side, max_side;
  int32_t n = rows ? (int32_t)rows->size() : st.nrows;
  for (int32_t k = 0; k < n; ++k) {
    st.fold_row_activity(rows ? (*rows)[k] : k, min_side, max_side);
    checksum += min_side.sum.hi + max_side.max_term;
  }
  return checksum;
}

// ---- Comparisons ----

mismatch_t compare_fold_with_engine(const host_model_t& h,
                                    const fold_arrays_t& a,
                                    const std::vector<int32_t>* rows)
{
  const state_t& st = *h.state;
  mismatch_t result;
  int32_t n = rows ? (int32_t)rows->size() : st.nrows;
  for (int32_t k = 0; k < n; ++k) {
    int32_t row = rows ? (*rows)[k] : k;
    bool equal  = true;
    for (int s = 0; s < 2; ++s) {
      const activity_t& act = s == 0 ? st.min_act : st.max_act;
      int32_t capped        = act.inf_count[row] > 2 ? 2 : act.inf_count[row];
      equal                 = equal && bits_of(act.hi[row]) == bits_of(a.hi[s][row]) &&
              bits_of(act.lo[row]) == bits_of(a.lo[s][row]) &&
              bits_of(act.max_term[row]) == bits_of(a.max_term[s][row]) &&
              capped == a.count[s][row] &&
              (act.inf_count[row] != 1 || act.inf_slot[row] - st.csr.start[row] == a.rank[s][row]);
    }
    ++result.compared;
    if (!equal) {
      ++result.differ;
      if (result.first < 0) { result.first = row; }
    }
  }
  return result;
}

mismatch_t compare_fold(const fold_arrays_t& a, const fold_arrays_t& b)
{
  mismatch_t result;
  size_t n = a.hi[0].size();
  for (size_t row = 0; row < n; ++row) {
    bool equal = true;
    for (int s = 0; s < 2; ++s) {
      equal = equal && bits_of(a.hi[s][row]) == bits_of(b.hi[s][row]) &&
              bits_of(a.lo[s][row]) == bits_of(b.lo[s][row]) &&
              bits_of(a.max_term[s][row]) == bits_of(b.max_term[s][row]) &&
              a.count[s][row] == b.count[s][row] && a.rank[s][row] == b.rank[s][row];
    }
    ++result.compared;
    if (!equal) {
      ++result.differ;
      if (result.first < 0) { result.first = row; }
    }
  }
  return result;
}

mismatch_t untouched_fold(const fold_arrays_t& a, const std::vector<uint8_t>& mask, uint8_t byte)
{
  fold_arrays_t filler;
  filler.assign(1, byte);
  mismatch_t result;
  for (size_t row = 0; row < mask.size(); ++row) {
    if (mask[row]) { continue; }
    bool equal = true;
    for (int s = 0; s < 2; ++s) {
      equal = equal && bits_of(a.hi[s][row]) == bits_of(filler.hi[s][0]) &&
              bits_of(a.lo[s][row]) == bits_of(filler.lo[s][0]) &&
              bits_of(a.max_term[s][row]) == bits_of(filler.max_term[s][0]) &&
              a.count[s][row] == filler.count[s][0] && a.rank[s][row] == filler.rank[s][0];
    }
    ++result.compared;
    if (!equal) {
      ++result.differ;
      if (result.first < 0) { result.first = row; }
    }
  }
  return result;
}

mismatch_t compare_fold_values(const host_model_t& h,
                               const fold_arrays_t& a,
                               const std::vector<int32_t>& rows,
                               double& largest_relative)
{
  const state_t& st = *h.state;
  mismatch_t result;
  largest_relative = 0.;
  for (int32_t row : rows) {
    bool equal = true;
    for (int s = 0; s < 2; ++s) {
      const activity_t& act = s == 0 ? st.min_act : st.max_act;
      double engine         = act.hi[row] + act.lo[row];
      double other          = a.hi[s][row] + a.lo[s][row];
      if (engine != other) {
        equal           = false;
        double relative = std::fabs(engine - other) / act.max_term[row];
        if (relative > largest_relative) { largest_relative = relative; }
      }
    }
    ++result.compared;
    if (!equal) {
      ++result.differ;
      if (result.first < 0) { result.first = row; }
    }
  }
  return result;
}

// ---- Row maps on the host ----

namespace {

template <typename Op>
void host_map(const Op& op)
{
  std::vector<typename Op::acc_t> lanes(max_activity_lanes);
  for (int32_t row = 0; row < op.v.nrows; ++row) {
    host_row(op, row, lanes.data());
  }
}

}  // namespace

void host_fold(const view_t& v, fold_arrays_t& a)
{
  a.assign(v.nrows, 0);
  host_map(fold_op_t{v, a.out()});
}

void host_scan(const view_t& v, scan_arrays_t& a)
{
  a.assign(v.nrows);
  host_map(scan_op_t{v, a.out()});
}

void host_keys(const view_t& v, key_arrays_t& a)
{
  a.assign(v.nrows);
  host_map(key_op_t{v, a.out()});
}

scan_mismatch_t compare_scan(const scan_arrays_t& a, const scan_arrays_t& b)
{
  scan_mismatch_t result;
  result.rows = a.scale.size();
  for (int64_t row = 0; row < result.rows; ++row) {
    bool factor = a.scale[row] == b.scale[row] && a.divisor[row] == b.divisor[row];
    bool flags  = a.flags[row] == b.flags[row] && a.free_entries[row] == b.free_entries[row];
    bool sides  = bits_of(a.low_value[row]) == bits_of(b.low_value[row]) &&
                 bits_of(a.up_value[row]) == bits_of(b.up_value[row]);
    bool sums = bits_of(a.fixed_hi[row]) == bits_of(b.fixed_hi[row]) &&
                bits_of(a.fixed_lo[row]) == bits_of(b.fixed_lo[row]) &&
                bits_of(a.fixed_size[row]) == bits_of(b.fixed_size[row]) &&
                bits_of(a.drift[row]) == bits_of(b.drift[row]);
    result.scale_divisor += !factor;
    result.flags += !flags;
    result.sides += !sides;
    result.sums += !sums;
    if (!(factor && flags && sides && sums)) {
      ++result.any;
      if (result.first < 0) { result.first = row; }
    }
  }
  return result;
}

mismatch_t compare_keys(const key_arrays_t& a, const key_arrays_t& b)
{
  mismatch_t result;
  for (size_t row = 0; row < a.hash.size(); ++row) {
    ++result.compared;
    if (a.hash[row] != b.hash[row] || a.length[row] != b.length[row] ||
        bits_of(a.first_value[row]) != bits_of(b.first_value[row])) {
      ++result.differ;
      if (result.first < 0) { result.first = row; }
    }
  }
  return result;
}

scan_today_t host_scan_today(const view_t& v, const scan_arrays_t& map)
{
  scan_today_t result;
  double feas = v.tol.feasibility;
  for (int32_t row = 0; row < v.nrows; ++row) {
    int64_t begin = v.row_start[row], end = begin + v.row_size[row];
    // scan_row
    int32_t free_entries = 0;
    bool all_integer = true, has_fixed = false;
    dd_t fixed_terms;
    double fixed_size = 0.;
    for (int64_t e = begin; e < end; ++e) {
      int32_t col = v.index[e];
      if (v.col_status[col] == 0) {
        ++free_entries;
        if (v.col_type[col] == 0) { all_integer = false; }
      } else {
        has_fixed = true;
        dd_add_product(fixed_terms, v.value[e], v.col_lower[col]);
        fixed_size += std::fabs(v.value[e] * v.col_lower[col]);
      }
    }
    result.checksum += fixed_size;
    if (free_entries == 0 || !all_integer) { continue; }
    ++result.integer_rows;
    bool map_factor = (map.flags[row] & scan_flag::factor) != 0;
    result.factor_lcm += map_factor;
    // integral_factor
    int64_t product = 1;
    bool found      = true;
    for (int64_t e = begin; e < end && found; ++e) {
      if (v.col_status[v.index[e]] != 0) { continue; }
      int64_t q =
        integral_denominator(std::fabs(v.value[e]) * product, v.tol.zero, max_integral_scale);
      if (q == 0 || product * q > max_integral_scale) {
        found = false;
      } else {
        product *= q;
      }
    }
    double scale    = product;
    int64_t divisor = 0;
    double drift    = 0.;
    for (int64_t e = begin; e < end && found; ++e) {
      int32_t col = v.index[e];
      if (v.col_status[col] != 0) { continue; }
      double scaled  = v.value[e] * scale;
      double nearest = std::round(scaled);
      double delta   = std::fabs(scaled - nearest);
      if (delta > v.tol.zero || nearest == 0. || std::fabs(nearest) > max_integral_coefficient) {
        found = false;
        break;
      }
      if (delta != 0.) {
        drift += delta * std::fmax(std::fabs(v.col_lower[col]), std::fabs(v.col_upper[col]));
      }
      divisor = std::gcd(divisor, (int64_t)std::fabs(nearest));
    }
    found = found && drift <= coefficient_rounding_share * feas;
    result.factor_today += found;
    if (found != map_factor ||
        (found && (map.scale[row] != (int32_t)product || map.divisor[row] != divisor))) {
      ++result.factor_differs;
      continue;
    }
    if (!found) { continue; }
    double lower = v.row_lower[row], upper = v.row_upper[row];
    bool has_lower = lower > -inf, has_upper = upper < inf;
    if (has_fixed) {
      double size = fixed_size;
      if (has_lower) { size = std::fmax(size, std::fabs(lower)); }
      if (has_upper) { size = std::fmax(size, std::fabs(upper)); }
      if (!holds_tolerance(size * (scale / divisor), v.tol)) { continue; }
    }
    rounded_side_t low{0., true, false}, up{0., true, false};
    if (has_lower) { low = round_side(lower, fixed_terms, scale, divisor, true, feas); }
    if (has_upper) { up = round_side(upper, fixed_terms, scale, divisor, false, feas); }
    result.checksum += low.value + up.value;
    if ((map.flags[row] & scan_flag::too_large) != 0 ||
        bits_of(low.value) != bits_of(map.low_value[row]) ||
        bits_of(up.value) != bits_of(map.up_value[row])) {
      ++result.sides_differ;
    }
  }
  return result;
}

// ---- Parallel rows ----

void host_sort_keys(const key_arrays_t& keys, buckets_t& b)
{
  std::vector<int32_t> rows;
  for (size_t row = 0; row < keys.length.size(); ++row) {
    if (keys.length[row] >= 2) { rows.push_back((int32_t)row); }
  }
  std::sort(rows.begin(), rows.end(), [&](int32_t x, int32_t y) {
    if (keys.hash[x] != keys.hash[y]) { return keys.hash[x] < keys.hash[y]; }
    if (keys.length[x] != keys.length[y]) { return keys.length[x] < keys.length[y]; }
    return x < y;
  });
  size_t n = rows.size();
  b.row    = rows;
  b.hash.resize(n);
  b.length.resize(n);
  for (size_t i = 0; i < n; ++i) {
    b.hash[i]   = keys.hash[rows[i]];
    b.length[i] = keys.length[rows[i]];
  }
}

void host_buckets(buckets_t& b)
{
  size_t n = b.row.size();
  b.leader_pos.resize(n);
  b.pair_pos.clear();
  b.buckets = b.buckets_of_two = 0;
  for (size_t i = 0; i < n; ++i) {
    bool head = i == 0 || b.hash[i] != b.hash[i - 1] || b.length[i] != b.length[i - 1];
    if (head) {
      b.leader_pos[i] = (int32_t)i;
      ++b.buckets;
    } else {
      b.leader_pos[i] = b.leader_pos[i - 1];
      if (b.leader_pos[i] == (int32_t)i - 1) { ++b.buckets_of_two; }
      b.pair_pos.push_back((int32_t)i);
    }
  }
}

void host_leader_round(const view_t& v, const key_arrays_t& keys, buckets_t& b)
{
  size_t pairs = b.pair_pos.size();
  b.pair_parallel.assign(pairs, 0);
  b.parallel = 0;
  for (size_t p = 0; p < pairs; ++p) {
    int32_t row    = b.row[b.pair_pos[p]];
    int32_t leader = b.row[b.leader_pos[b.pair_pos[p]]];
    double ratio   = keys.first_value[row] / keys.first_value[leader];
    if (!pair_ratio_usable(ratio)) { continue; }
    int64_t begin = v.row_start[row], leader_begin = v.row_start[leader];
    int32_t n = v.row_size[row], leader_n = v.row_size[leader];
    bool parallel = true;
    for (int32_t k = 0; k < n && parallel; ++k) {
      int32_t col = v.index[begin + k];
      if (!core_column(v, col)) { continue; }
      parallel = pair_entry(v, leader_begin, leader_n, ratio, col, v.value[begin + k]);
    }
    b.pair_parallel[p] = parallel;
    b.parallel += parallel;
  }
}

// ---- Column merge, rebuild, status record ----

void make_renames(const model_t& model, int64_t k, uint64_t seed, renames_t& r)
{
  rng_t rng{seed};
  r.slot.clear();
  r.row.clear();
  r.new_col.clear();
  std::unordered_set<int64_t> used_slots;
  std::unordered_set<uint64_t> used_cells;
  int64_t nnz      = model.nnz();
  int64_t attempts = 0;
  while ((int64_t)r.slot.size() < k && attempts < 20 * k + 1000) {
    ++attempts;
    int64_t slot = rng.below(nnz);
    if (used_slots.count(slot)) { continue; }
    int32_t row = (int32_t)(std::upper_bound(model.row_start.begin(), model.row_start.end(), slot) -
                            model.row_start.begin()) -
                  1;
    const int32_t* begin = model.col_index.data() + model.row_start[row];
    const int32_t* end   = model.col_index.data() + model.row_start[row + 1];
    int32_t col          = (int32_t)rng.below(model.ncols);
    uint64_t cell        = ((uint64_t)(uint32_t)row << 32) | (uint32_t)col;
    if (std::binary_search(begin, end, col) || used_cells.count(cell)) { continue; }
    used_slots.insert(slot);
    used_cells.insert(cell);
    r.slot.push_back(slot);
    r.row.push_back(row);
    r.new_col.push_back(col);
  }
}

void host_columns(const model_t& model, const renames_t* renames, columns_t& c)
{
  std::vector<int32_t> col(model.col_index);
  if (renames) {
    for (size_t i = 0; i < renames->slot.size(); ++i) {
      col[renames->slot[i]] = renames->new_col[i];
    }
  }
  int64_t nnz = model.nnz();
  c.start.assign((size_t)model.ncols + 1, 0);
  for (int64_t e = 0; e < nnz; ++e) {
    ++c.start[col[e] + 1];
  }
  for (int32_t j = 0; j < model.ncols; ++j) {
    c.start[j + 1] += c.start[j];
  }
  std::vector<int64_t> fill(c.start.begin(), c.start.end() - 1);
  c.row.resize(nnz);
  c.twin.resize(nnz);
  for (int32_t i = 0; i < model.nrows; ++i) {
    for (int64_t e = model.row_start[i]; e < model.row_start[i + 1]; ++e) {
      int64_t p = fill[col[e]]++;
      c.row[p]  = i;
      c.twin[p] = e;
    }
  }
}

void host_rebuild(const model_t& model,
                  const std::vector<uint8_t>& row_dead,
                  const std::vector<uint8_t>& col_dead,
                  rebuilt_t& r)
{
  std::vector<int32_t> new_col(model.ncols, -1);
  r.ncols = 0;
  for (int32_t j = 0; j < model.ncols; ++j) {
    if (!col_dead[j]) { new_col[j] = r.ncols++; }
  }
  r.nrows = 0;
  r.row_start.assign(1, 0);
  r.col_index.clear();
  r.value.clear();
  for (int32_t i = 0; i < model.nrows; ++i) {
    if (row_dead[i]) { continue; }
    for (int64_t e = model.row_start[i]; e < model.row_start[i + 1]; ++e) {
      int32_t j = new_col[model.col_index[e]];
      if (j < 0) { continue; }
      r.col_index.push_back(j);
      r.value.push_back(model.value[e]);
    }
    r.row_start.push_back(r.col_index.size());
    ++r.nrows;
  }
  int64_t nnz = r.col_index.size();
  r.col_start.assign((size_t)r.ncols + 1, 0);
  for (int64_t e = 0; e < nnz; ++e) {
    ++r.col_start[r.col_index[e] + 1];
  }
  for (int32_t j = 0; j < r.ncols; ++j) {
    r.col_start[j + 1] += r.col_start[j];
  }
  std::vector<int64_t> fill(r.col_start.begin(), r.col_start.end() - 1);
  r.row_index.resize(nnz);
  r.col_value.resize(nnz);
  r.col_twin.resize(nnz);
  r.row_twin.resize(nnz);
  for (int32_t i = 0; i < r.nrows; ++i) {
    for (int64_t e = r.row_start[i]; e < r.row_start[i + 1]; ++e) {
      int64_t p      = fill[r.col_index[e]]++;
      r.row_index[p] = i;
      r.col_value[p] = r.value[e];
      r.col_twin[p]  = e;
      r.row_twin[e]  = p;
    }
  }
}

void host_status(const std::vector<uint32_t>& mask,
                 const std::vector<int32_t>& size,
                 const std::vector<int32_t>& findings,
                 const std::vector<uint8_t>& outcome,
                 status_record_t& record)
{
  memset(&record, 0, sizeof(record));
  size_t n             = mask.size();
  record.first_outcome = n;
  for (size_t i = 0; i < n; ++i) {
    for (int l = 0; l < 16; ++l) {
      if ((mask[i] >> l) & 1) {
        ++record.count[l];
        record.work[l] += 8 + size[i];
      }
    }
    record.findings += findings[i];
    if (outcome[i] != 0 && i < record.first_outcome) { record.first_outcome = i; }
  }
}

double now_seconds()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string machine_json()
{
  char host[256] = "";
  gethostname(host, sizeof(host) - 1);
  std::string load = "unknown", cpu = "unknown";
  {
    std::ifstream f("/proc/loadavg");
    std::string a, b, c;
    if (f >> a >> b >> c) { load = a + " " + b + " " + c; }
  }
  {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
      if (line.compare(0, 10, "model name") == 0) {
        size_t colon = line.find(':');
        if (colon != std::string::npos) { cpu = line.substr(colon + 2); }
        break;
      }
    }
  }
  char text[1024];
  snprintf(text,
           sizeof(text),
           "{\"hostname\": \"%s\", \"cpus\": %ld, \"cpu\": \"%s\", \"load\": \"%s\"}",
           host,
           sysconf(_SC_NPROCESSORS_ONLN),
           cpu.c_str(),
           load.c_str());
  return text;
}

}  // namespace m0
}  // namespace gprs
