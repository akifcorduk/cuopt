/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// M0 probe "state without history": bit tests of the probe switches (include/gprs/probe.hpp).
//
//   probe_bits [seed] [operations]
//
// Three tests, each compares bits (memcmp of doubles, integers by value):
// lists     take() by a scan of the mask and take() by a sort serve the same sequence, which
//           is the sorted sequence of the first events. Runs always.
// fold      with GPRS_PROBE_ACT set: after every state operation of a random sequence, every
//           side without a mark holds the fold of its row from scratch, and a marked side holds
//           it after ensure_activity.
// row sums  with GPRS_PROBE_ROWSUMS=lanes: row_dd_sum_t over all entries of a row is the sum of
//           state_t::fold_row_activity of that row (the lane order of numerics.hpp), with and
//           without dead entries, and row_plain_sum_t is a reference lane fold written here.
// The model holds rows of 0, 1, 2, 3, 4, 5, 63, 64, 65, 255, 256, 257, 8,192, 8,193 and 70,000
// entries; coefficients and bounds are drawn from signed zeros (bounds), subnormals, 2^52 and
// its neighbours, pairs that cancel, terms beyond the infinite-term limit and infinite bounds.
// Exit code 0 when every comparison held, 1 otherwise.

#include <gprs/presolve.hpp>
#include <gprs/state.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace gprs;

namespace {

struct rng_t {
  uint64_t s;
  uint64_t next()
  {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  }
  int64_t below(int64_t n) { return (int64_t)(next() % (uint64_t)n); }
  double unit() { return (next() >> 11) * 0x1p-53; }
};

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

int64_t failures = 0;

void fail(const char* what, int64_t where)
{
  if (failures < 20) { std::fprintf(stderr, "FAIL %s at %lld\n", what, (long long)where); }
  ++failures;
}

// With `tame` only small coefficients and bounds: the terms of fixed columns then leave their
// rows (rebuild and absorb_fixed_terms run).
bool tame = false;

// A coefficient: finite and not zero.
double coefficient(rng_t& r)
{
  static const double special[] = {1.,       -1.,       3.,      -7.,         0.1,
                                   -0.3,     4.9e-324,  -4.9e-324, 2.2250738585072014e-308,
                                   1e-310,   0x1p-52,   1. + 0x1p-52, 1e-9,   0x1p52,
                                   -0x1p52,  0x1p52 + 1., 1e16,  -1e16,       1e19,
                                   -1e19};
  if (r.below(4) != 0) { return special[r.below(tame ? 13 : 20)]; }
  double x = (r.unit() - 0.5) * std::ldexp(1., (int)r.below(tame ? 12 : 40) - (tame ? 6 : 20));
  return x == 0. ? 1. : x;
}

// A bound value; infinite with allow_infinite.

double bound(rng_t& r, bool allow_infinite)
{
  static const double special[] = {0.,   -0.,   1.,        -1.,     2.,       0.5,     4.9e-324,
                                   -4.9e-324, 1e-310, 1e5, -1e5,    0x1p52,   -0x1p52, 1e16,
                                   -1e16, 1e21, -1e21, 0x1p52 + 1., 1e19,     -1e19};
  if (allow_infinite && r.below(8) == 0) { return r.below(2) ? inf : -inf; }
  if (r.below(3) != 0) { return special[r.below(tame ? 11 : 20)]; }
  return (r.unit() - 0.5) * std::ldexp(1., (int)r.below(tame ? 12 : 30) - 10);
}

const int32_t lengths[] = {0, 1, 2, 3, 4, 5, 63, 64, 65, 255, 256, 257, 8192, 8193, 70000};

// Rows of the special lengths, `copies` of each, over `ncols` columns. With fixed_values every
// column has lower == upper, finite and with |a * value| below the infinite-term limit.
model_t make_model(rng_t& r, int32_t copies, bool fixed_values)
{
  model_t m;
  m.ncols = 70003;
  m.row_start.push_back(0);
  for (int32_t copy = 0; copy < copies; ++copy) {
    for (int32_t n : lengths) {
      // n ascending columns: a stride walk that ends inside the columns.
      int64_t col = -1;
      for (int32_t k = 0; k < n; ++k) {
        int64_t room = m.ncols - 1 - col - (n - k);
        col += 1 + (room > 0 ? r.below(room / (n - k) + 1) : 0);
        m.col_index.push_back((int32_t)col);
        double a = coefficient(r);
        if (fixed_values) {
          // Terms stay finite and below the limit: |a| <= 1e19 and |value| <= 10.
          a = std::fabs(a) > 1e18 ? 1e18 : a;
        }
        m.value.push_back(a);
      }
      m.row_start.push_back(m.value.size());
      double low  = r.below(3) == 0 ? -inf : (r.unit() - 0.5) * 100.;
      double high = r.below(3) == 0 ? inf : low + r.unit() * 100.;
      if (low == -inf && high != inf) { high = (r.unit() - 0.5) * 100.; }
      m.row_lower.push_back(low);
      m.row_upper.push_back(high);
    }
  }
  m.nrows = m.row_lower.size();
  for (int32_t j = 0; j < m.ncols; ++j) {
    double a = bound(r, !fixed_values), b = bound(r, !fixed_values);
    if (fixed_values) {
      static const double values[] = {0., -0., 1., -1., 4.9e-324, 0.5, 3., -7., 0x1p-52, 10.};
      a = b = values[r.below(sizeof(values) / sizeof(values[0]))];
    }
    if (a > b) { std::swap(a, b); }
    if (a == inf) { a = 0.; }
    if (b == -inf) { b = 0.; }
    if (a > b) { b = a; }
    m.col_lower.push_back(a);
    m.col_upper.push_back(b);
    m.cost.push_back(0.);
    m.col_type.push_back(0);
  }
  return m;
}

// ---- lists ----

void test_lists(rng_t& r)
{
  int64_t takes = 0, served = 0;
  for (int32_t n : {0, 1, 2, 65535, 65536, 65537, 200000}) {
    frontier_set_t first, scan, sort;
    first.init(row_list::count, n, 0);
    scan.init(row_list::count, n, 0);
    sort.init(row_list::count, n, 0);
    scan.order = 1;
    sort.order = 2;
    std::vector<int32_t> a, b, c;
    for (int32_t round = 0; round < 40; ++round) {
      int64_t pushes = n == 0 ? 0 : r.below(2 * (int64_t)n + 2);
      if (round % 7 == 3) { pushes = 0; }
      for (int64_t k = 0; k < pushes; ++k) {
        int32_t index     = r.below(n);
        list_mask_t lists = r.below(1 << row_list::count);
        first.push(lists, index);
        scan.push(lists, index);
        sort.push(lists, index);
      }
      for (int32_t l = 0; l < row_list::count; ++l) {
        if (r.below(3) == 0) { continue; }
        if (first.empty(l) != scan.empty(l) || first.empty(l) != sort.empty(l)) {
          fail("lists: empty() differs", n);
        }
        first.take(l, a);
        scan.take(l, b);
        sort.take(l, c);
        std::sort(a.begin(), a.end());
        ++takes;
        served += a.size();
        if (a != b || a != c) { fail("lists: the served sequences differ", n); }
        // A consumer that stops early gives a part back.
        for (size_t k = 0; k < a.size(); k += 3) {
          first.push(list_bit(l), a[k]);
          scan.push(list_bit(l), a[k]);
          sort.push(list_bit(l), a[k]);
        }
      }
      if (first.pending != scan.pending || first.pending != sort.pending) {
        fail("lists: the masks differ", n);
      }
    }
  }
  std::printf("lists: %lld takes, %lld indices served, scan == sort == sorted first events\n",
              (long long)takes,
              (long long)served);
}

// ---- fold ----

struct fold_counts_t {
  int64_t clean_sides = 0, marked_sides = 0, ensured = 0;
};

bool side_equal(const activity_t& act, int32_t row, const side_sum_t& fresh)
{
  return same_bits(act.hi[row], fresh.sum.hi) && same_bits(act.lo[row], fresh.sum.lo) &&
         act.inf_count[row] == fresh.inf_count && act.inf_slot[row] == fresh.inf_slot &&
         same_bits(act.max_term[row], fresh.max_term) && act.updates[row] == fresh.terms;
}

void check_rows(state_t& st, fold_counts_t& counts, int64_t step, rng_t& r)
{
  for (int32_t row = 0; row < st.nrows; ++row) {
    if (!st.row_alive[row]) { continue; }
    side_sum_t fresh_min, fresh_max;
    st.fold_row_activity(row, fresh_min, fresh_max);
    uint8_t marks = st.act_marks[row];
    if (!(marks & state_t::mark_min)) {
      ++counts.clean_sides;
      if (!side_equal(st.min_act, row, fresh_min)) { fail("fold: clean minimum side", step); }
    } else {
      ++counts.marked_sides;
    }
    if (!(marks & state_t::mark_max)) {
      ++counts.clean_sides;
      if (!side_equal(st.max_act, row, fresh_max)) { fail("fold: clean maximum side", step); }
    } else {
      ++counts.marked_sides;
    }
    if (marks != 0 && r.below(2) == 0) {
      uint8_t side = r.below(3) == 0 ? state_t::mark_both
                                     : r.below(2) ? state_t::mark_min : state_t::mark_max;
      st.ensure_activity(row, side);
      // The side that was asked for is clean now; the other one is clean when the row was
      // folded, and stays marked when the side that was asked for had no mark.
      marks = st.act_marks[row];
      if (marks & side) { fail("fold: a mark is left after ensure_activity", step); }
      ++counts.ensured;
      if (!(marks & state_t::mark_min) && !side_equal(st.min_act, row, fresh_min)) {
        fail("fold: minimum side after ensure_activity", step);
      }
      if (!(marks & state_t::mark_max) && !side_equal(st.max_act, row, fresh_max)) {
        fail("fold: maximum side after ensure_activity", step);
      }
    }
  }
}

// A live slot of a live row, or -1.
int64_t live_slot(const state_t& st, rng_t& r, bool live_col)
{
  for (int32_t attempt = 0; attempt < 50; ++attempt) {
    int32_t row = r.below(st.nrows);
    if (!st.row_alive[row] || st.csr.used[row] == 0) { continue; }
    int64_t e = st.csr.begin(row) + r.below(st.csr.used[row]);
    if (!st.csr.live(e)) { continue; }
    if (live_col && !st.is_live(st.csr.index[e])) { continue; }
    return e;
  }
  return -1;
}

// GPRS_PROBE_STORAGE: after normalize_storage every live row is in ascending column index
// without a dead entry and every column holds its live entries in ascending row index.
int64_t check_sorted(const state_t& st, int64_t step)
{
  int64_t lines = 0;
  for (int32_t row = 0; row < st.nrows; ++row) {
    if (!st.row_alive[row]) { continue; }
    ++lines;
    if (st.csr.used[row] != st.csr.size[row]) { fail("storage: a row holds a dead entry", step); }
    for (int64_t e = st.csr.begin(row) + 1; e < st.csr.end(row); ++e) {
      if (!(st.csr.index[e - 1] < st.csr.index[e])) {
        fail("storage: a row is out of column order", step);
        break;
      }
    }
  }
  for (int32_t col = 0; col < st.ncols; ++col) {
    int32_t last = -1;
    ++lines;
    for (int64_t p = st.csc.begin(col); p < st.csc.end(col); ++p) {
      if (!st.csc.live(p)) { continue; }
      if (!(st.csc.index[p] > last)) {
        fail("storage: a column is out of row order", step);
        break;
      }
      last = st.csc.index[p];
    }
  }
  return lines;
}

void test_fold(rng_t& r, int64_t operations)
{
  if (!probe().activities && !probe().storage) {
    std::printf("fold and storage: skipped, GPRS_PROBE_ACT and GPRS_PROBE_STORAGE are not set\n");
    return;
  }
  model_t m = make_model(r, 2, false);
  tolerances_t tol;
  state_t st(m, tol);
  fold_counts_t counts;
  int64_t done[10]    = {};
  int64_t normalized = 0, sorted_lines = 0;
  bool lazy           = st.lazy_activities;
  if (lazy) { check_rows(st, counts, -1, r); }
  for (int64_t step = 0; step < operations; ++step) {
    int32_t kind = r.below(100);
    if (kind < 40) {
      // A bound of a live column: any column, or the column of an entry of a row drawn
      // uniformly, so that the short rows get their share.
      int32_t col = r.below(st.ncols);
      if (r.below(2)) {
        int64_t e = live_slot(st, r, true);
        if (e >= 0) { col = st.csr.index[e]; }
      }
      if (!st.is_live(col)) { continue; }
      double value = bound(r, true);
      if (r.below(2)) {
        if (value < inf && value <= st.col_upper[col] && !same_bits(value, st.col_lower[col]) &&
            value != st.col_lower[col]) {
          st.set_col_lower(col, value);
          ++done[0];
        }
      } else if (value > -inf && value >= st.col_lower[col] && value != st.col_upper[col]) {
        st.set_col_upper(col, value);
        ++done[0];
      }
    } else if (kind < 50) {
      int32_t col = r.below(st.ncols);
      if (r.below(2)) {
        int64_t e = live_slot(st, r, true);
        if (e >= 0) { col = st.csr.index[e]; }
      }
      if (!st.is_live(col)) { continue; }
      double low = st.col_lower[col], high = st.col_upper[col];
      double value = std::isfinite(low) ? low : std::isfinite(high) ? high : 0.;
      if (r.below(2) && std::isfinite(high)) { value = high; }
      st.fix_col(col, value);
      ++done[1];
    } else if (kind < 62) {
      int64_t e = live_slot(st, r, true);
      if (e < 0) { continue; }
      st.set_coefficient(e, coefficient(r));
      ++done[2];
    } else if (kind < 74) {
      int64_t e = live_slot(st, r, true);
      if (e < 0) { continue; }
      st.delete_entry(e);
      ++done[3];
    } else if (kind < 84) {
      int64_t e = live_slot(st, r, true);
      if (e < 0) { continue; }
      int32_t row = st.csc.index[st.csr.twin[e]];
      int32_t col = r.below(st.ncols);
      if (!st.is_live(col) || st.find_entry(row, col) >= 0) { continue; }
      st.move_entry(e, col, coefficient(r));
      ++done[4];
    } else if (kind < 90) {
      int32_t row = r.below(st.nrows);
      if (!st.row_alive[row]) { continue; }
      // scale_row asks for products that are finite and not zero.
      double smallest = inf, largest = 0.;
      for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
        if (!st.csr.live(e)) { continue; }
        smallest = std::fmin(smallest, std::fabs(st.csr.value[e]));
        largest  = std::fmax(largest, std::fabs(st.csr.value[e]));
      }
      double factor = r.below(2) ? 2. : 3.;
      if (largest * factor > 1e300) { factor = 0.5; }
      if (smallest * factor < 4.9e-324 || largest * factor > 1e300) { continue; }
      st.scale_row(row, factor, false);
      ++done[5];
    } else if (kind < 92) {
      int32_t row = r.below(st.nrows);
      // The longest rows stay: they are the cases of more than 65,535 entries.
      if (!st.row_alive[row] || st.csr.size[row] > 60000) { continue; }
      st.delete_row(row);
      ++done[6];
    } else if (kind < 96) {
      st.compact_sparse_lines();
      ++done[7];
    } else if (kind < 98) {
      if (st.fixed_terms_absorbable()) {
        st.rebuild();
        ++done[8];
      }
    } else if (st.fixed_terms_absorbable()) {
      st.absorb_fixed_terms();
      ++done[9];
    }
    if (st.sorted_storage && r.below(3) == 0) {
      st.normalize_storage();
      ++normalized;
      sorted_lines += check_sorted(st, step);
    }
    if (lazy) { check_rows(st, counts, step, r); }
  }
  if (st.sorted_storage) {
    st.normalize_storage();
    sorted_lines += check_sorted(st, operations);
  }
  if (lazy) {
    st.fold_marked_rows();
    fold_counts_t last;
    check_rows(st, last, operations, r);
    if (last.marked_sides != 0) { fail("fold: a mark is left after fold_marked_rows", 0); }
  }
  std::string error = st.consistency_error();
  if (!error.empty()) {
    std::fprintf(stderr, "%s\n", error.c_str());
    fail("fold and storage: consistency", 0);
  }
  std::printf("storage (GPRS_PROBE_STORAGE=%s): %lld calls of normalize_storage, %lld lines "
              "checked for order and dead entries, rows sorted %lld, columns sorted %lld\n",
              st.sorted_storage ? "sorted" : "off",
              (long long)normalized,
              (long long)sorted_lines,
              (long long)st.probe_count.rows_sorted,
              (long long)st.probe_count.cols_sorted);
  std::printf("fold (GPRS_PROBE_ACT=%s): %lld bound changes, %lld fixings, %lld coefficients, "
              "%lld deleted entries, %lld moved entries, %lld scalings, %lld deleted rows, "
              "%lld compactions, %lld rebuilds, %lld absorptions; %lld clean sides compared "
              "with the fold, %lld marked sides seen, %lld ensured and compared\n",
              probe().activities == 0 ? "off" : probe().activities == 1 ? "lazy" : "lazyrow",
              (long long)done[0],
              (long long)done[1],
              (long long)done[2],
              (long long)done[3],
              (long long)done[4],
              (long long)done[5],
              (long long)done[6],
              (long long)done[7],
              (long long)done[8],
              (long long)done[9],
              (long long)counts.clean_sides,
              (long long)counts.marked_sides,
              (long long)counts.ensured);
}

// ---- row sums ----

void compare_row_sums(state_t& st, int64_t counts[5], const char* stage)
{
  const line_store_t& csr = st.csr;
  std::vector<double> lane(max_activity_lanes);
  for (int32_t row = 0; row < st.nrows; ++row) {
    if (!st.row_alive[row]) { continue; }
    int32_t n = csr.size[row];
    row_dd_sum_t lanes(n);
    row_plain_sum_t plain(n);
    dd_t running;
    double running_plain = 0.;
    int32_t width        = activity_lanes(n);
    std::fill(lane.begin(), lane.begin() + width, 0.);
    int32_t rank = -1;
    for (int64_t e = csr.begin(row); e < csr.end(row); ++e) {
      if (!csr.live(e)) { continue; }
      ++rank;
      double a = csr.value[e], value = st.col_lower[csr.index[e]];
      lanes.add_product(rank, a, value);
      plain.add(rank, std::fabs(a * value));
      dd_add_product(running, a, value);
      running_plain += std::fabs(a * value);
      lane[rank % width] += std::fabs(a * value);
    }
    for (int32_t off = width / 2; off > 0; off /= 2) {
      for (int32_t l = 0; l < off; ++l) {
        lane[l] += lane[l + off];
      }
    }
    side_sum_t fresh_min, fresh_max;
    st.fold_row_activity(row, fresh_min, fresh_max);
    dd_t sum = lanes.sum();
    ++counts[0];
    if (fresh_min.inf_count != 0 || fresh_max.inf_count != 0) { fail("row sums: an infinite term", row); }
    if (!same_bits(sum.hi, fresh_min.sum.hi) || !same_bits(sum.lo, fresh_min.sum.lo) ||
        !same_bits(sum.hi, fresh_max.sum.hi) || !same_bits(sum.lo, fresh_max.sum.lo)) {
      fail(stage, row);
    }
    if (!same_bits(plain.sum(), lane[0])) { fail("row sums: plain lane fold", row); }
    counts[1] += !same_bits(sum.hi, running.hi) || !same_bits(sum.lo, running.lo);
    counts[2] += !same_bits(dd_value(sum), dd_value(running));
    counts[3] += !same_bits(lane[0], running_plain);
    counts[4] += n > 2;
  }
}

void test_row_sums(rng_t& r)
{
  if (!probe().row_sums) {
    std::printf("row sums: skipped, GPRS_PROBE_ROWSUMS is not set\n");
    return;
  }
  model_t m = make_model(r, 6, true);
  tolerances_t tol;
  state_t st(m, tol);
  int64_t counts[5] = {};
  compare_row_sums(st, counts, "row sums: lane fold against the activity fold");
  // Dead entries: the rank of an entry is then not its slot.
  for (int32_t row = 0; row < st.nrows; ++row) {
    for (int64_t e = st.csr.begin(row); e < st.csr.end(row); ++e) {
      if (r.below(4) == 0) { st.delete_entry(e); }
    }
  }
  st.fold_marked_rows();
  compare_row_sums(st, counts, "row sums: lane fold against the activity fold, dead entries");
  std::printf("row sums: %lld rows, lane fold == activity fold in bits; against the running sum "
              "(hi, lo) differs on %lld, hi + lo on %lld, the plain sum on %lld (%lld rows with "
              "more than two entries)\n",
              (long long)counts[0],
              (long long)counts[1],
              (long long)counts[2],
              (long long)counts[3],
              (long long)counts[4]);
}

}  // namespace

int main(int argc, char** argv)
{
  uint64_t seed      = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
  int64_t operations = argc > 2 ? std::atoll(argv[2]) : 3000;
  rng_t r{seed * 0x9E3779B97F4A7C15ull + 1};
  // Odd seeds draw small bounds only.
  tame = seed % 2 == 1;
  test_lists(r);
  test_fold(r, operations);
  test_row_sums(r);
  std::printf("%s, %lld failures\n", failures == 0 ? "ok" : "FAILED", (long long)failures);
  return failures == 0 ? 0 : 1;
}
