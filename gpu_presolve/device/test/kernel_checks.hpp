/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// What the tests of the three kernels of M2 share (singletons_test, fold_test, fills_test): the
// hand-made models, one launch of each kernel on poisoned device arrays with the comparison of
// its outputs against a host state, and the check of an instance dump. Everything runs on plain
// device pointers (device_arrays.hpp): no device context and no memory interface.

#pragma once

#include "device_arrays.hpp"

#include <gprs/io.hpp>
#include <gprs/state.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace gprs {
namespace device {
namespace test {

inline double seconds_now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- The models ----

struct rng_t {
  uint64_t state;

  uint64_t next()
  {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }

  // 0 to n - 1; 0 for n <= 1.
  int32_t below(int32_t n) { return n <= 1 ? 0 : (int32_t)(next() % (uint64_t)n); }
};

struct bounds_t {
  double lower;
  double upper;
  uint8_t type;
};

// Sixteen kinds of columns: the variable types of a MIP with the bounds for which the type
// matters to a presolve (integer columns with fractional bounds, which the start step rounds
// after the build), infinite bounds on either side and on both, a fixed column, crossed bounds,
// zero bounds of both signs, denormal bounds.
inline bounds_t column_kind(int32_t kind)
{
  switch (kind & 15) {
    case 0: return {0., 1., 1};
    case 1: return {0.5, 2.5, 1};
    case 2: return {1.2, 1.9999999, 1};
    case 3: return {-0.0, 3., 0};
    case 4: return {-7.25, -0.0, 1};
    case 5: return {-inf, 4., 0};
    case 6: return {-3.5, inf, 1};
    case 7: return {-inf, inf, 0};
    case 8: return {2., 2., 0};
    case 9: return {5., -5., 1};
    case 10: return {0., 0., 0};
    case 11: return {-1e-310, 1e-310, 0};
    case 12: return {-1e15, 1e15, 0};
    case 13: return {-inf, -0.0, 1};
    case 14: return {1. / 3., 1e6 / 7., 0};
    default: return {-1e-5, inf, 0};
  }
}

struct model_maker_t {
  model_t model;
  rng_t rng;

  explicit model_maker_t(uint64_t seed) : rng{seed} { model.row_start.push_back(0); }

  int32_t ncols() const { return (int32_t)model.col_lower.size(); }
  int32_t nrows() const { return (int32_t)model.row_start.size() - 1; }

  int32_t add_column(double lower, double upper, uint8_t type)
  {
    model.col_lower.push_back(lower);
    model.col_upper.push_back(upper);
    model.col_type.push_back(type);
    model.cost.push_back((double)(rng.below(7) - 3));
    return ncols() - 1;
  }

  int32_t add_column(bounds_t bounds)
  {
    return add_column(bounds.lower, bounds.upper, bounds.type);
  }

  // n columns of the sixteen kinds in turn.
  void add_columns(int32_t n)
  {
    for (int32_t j = 0; j < n; ++j) {
      add_column(column_kind(ncols()));
    }
  }

  // A finite coefficient that is not zero, with a full mantissa and a binary exponent of -20 to
  // 20.
  double plain_value()
  {
    uint64_t r      = rng.next();
    double mantissa = 1. + (double)(rng.next() >> 11) * 0x1p-53;
    double value    = std::ldexp(mantissa, (int)((r >> 8) % 41) - 20);
    return (r >> 4) & 1 ? value : -value;
  }

  // The same, and one time in eight a round, a huge, a tiny or a denormal one.
  double value()
  {
    static const double special[16] = {1.,
                                       -1.,
                                       2.,
                                       -0.5,
                                       1. / 3.,
                                       -1e16,
                                       1e16,
                                       0.1,
                                       -0.3,
                                       1e-300,
                                       -1e300,
                                       4.9406564584124654e-324,
                                       -2.2250738585072014e-308,
                                       4.4942328371557893e+307,
                                       123456789.125,
                                       -7.};
    uint64_t r                      = rng.next();
    if (r % 8 == 0) { return special[(r >> 8) % 16]; }
    return plain_value();
  }

  // A row over ascending columns, with sides of every kind in turn.
  void add_row(const std::vector<int32_t>& cols, const std::vector<double>& values)
  {
    model.col_index.insert(model.col_index.end(), cols.begin(), cols.end());
    model.value.insert(model.value.end(), values.begin(), values.end());
    model.row_start.push_back((int64_t)model.value.size());
    switch (nrows() % 5) {
      case 0:
        model.row_lower.push_back(-inf);
        model.row_upper.push_back(4.);
        break;
      case 1:
        model.row_lower.push_back(-2.5);
        model.row_upper.push_back(inf);
        break;
      case 2:
        model.row_lower.push_back(1.);
        model.row_upper.push_back(1.);
        break;
      case 3:
        model.row_lower.push_back(-inf);
        model.row_upper.push_back(inf);
        break;
      default:
        model.row_lower.push_back(-1.);
        model.row_upper.push_back(7.);
        break;
    }
  }

  // n columns of the model, ascending: an arithmetic progression with a random start and step.
  std::vector<int32_t> random_columns(int32_t n)
  {
    std::vector<int32_t> cols(n);
    if (n == 0) { return cols; }
    int32_t max_step = n > 1 ? (ncols() - 1) / (n - 1) : 1;
    int32_t step     = 1 + rng.below(max_step);
    int32_t start    = rng.below(ncols() - (n - 1) * step);
    for (int32_t k = 0; k < n; ++k) {
      cols[k] = start + k * step;
    }
    return cols;
  }

  // A row of n entries (n at most the number of columns) with the values of value().
  void add_random_row(int32_t n)
  {
    std::vector<int32_t> cols = random_columns(n);
    std::vector<double> values(n);
    for (double& v : values) {
      v = value();
    }
    add_row(cols, values);
  }

  model_t take()
  {
    model.nrows = nrows();
    model.ncols = ncols();
    return std::move(model);
  }
};

// rows without a column, columns without a row, both without an entry.
inline model_t empty_model(int32_t nrows, int32_t ncols)
{
  model_maker_t m(100);
  m.add_columns(ncols);
  for (int32_t i = 0; i < nrows; ++i) {
    m.add_row({}, {});
  }
  return m.take();
}

// A dense matrix.
inline model_t dense_model(int32_t nrows, int32_t ncols, uint64_t seed)
{
  model_maker_t m(seed);
  m.add_columns(ncols);
  for (int32_t i = 0; i < nrows; ++i) {
    m.add_random_row(ncols);
  }
  return m.take();
}

// Row lengths at every border of the lane count and of the kernels, each twice and in an order
// that mixes the classes.
inline model_t lengths_model()
{
  static const int32_t lengths[] = {0,   1,    2,    3,     4,     5,     8,     9,
                                    16,  17,   32,   33,    64,    65,    255,   256,
                                    257, 8192, 8193, 20000, 65535, 65536, 65537, 70001};
  int32_t count                  = (int32_t)(sizeof(lengths) / sizeof(lengths[0]));
  model_maker_t m(1);
  m.add_columns(70001);
  for (int32_t k = 0; k < count; ++k) {
    m.add_random_row(lengths[k]);
  }
  for (int32_t k = count - 1; k >= 0; --k) {
    m.add_random_row(lengths[k]);
  }
  return m.take();
}

// One row of three million entries between short rows.
inline model_t long_row_model()
{
  model_maker_t m(2);
  m.add_columns(3000000);
  m.add_random_row(3);
  m.add_random_row(3000000);
  m.add_random_row(70);
  m.add_random_row(1);
  return m.take();
}

// Rows with 0, 1, 2, 65,535, 65,536, 65,537 and 100,000 infinite terms in the minimum alone, in
// the maximum alone and in both, half of them with a negative coefficient (they enter their lane
// as -0), with a finite term before every fifth; then rows in which every term is infinite. The
// later rows start above slot 2^17, and the slot sums of the long ones pass 2^32.
// expected[side][row] is the count of infinite terms with the default tolerances.
inline model_t infinite_model(std::vector<int32_t> expected[2])
{
  const int32_t groups = 100001;
  model_maker_t m(3);
  for (int32_t g = 0; g < groups; ++g) {
    m.add_column(-2., 3., 1);
    m.add_column(-inf, 5., 0);
    m.add_column(-4., inf, 1);
    m.add_column(-inf, inf, 0);
  }
  static const int32_t counts[] = {0, 1, 2, 65535, 65536, 65537, 100000};
  for (int32_t count : counts) {
    for (int32_t side = 0; side < 3; ++side) {
      std::vector<int32_t> cols;
      std::vector<double> values;
      for (int32_t t = 0; t < count; ++t) {
        if (t % 5 == 0) {
          cols.push_back(4 * t);
          values.push_back(m.plain_value());
        }
        bool negative = t % 2 == 1;
        int32_t kind  = side == 2 ? 3 : ((side == 0) != negative ? 1 : 2);
        cols.push_back(4 * t + kind);
        values.push_back(negative ? -(1. + t % 7) : 1. + t % 3);
      }
      if (count == 0) {
        cols   = {0, 4, 8};
        values = {1.5, -2., 0.25};
      }
      m.add_row(cols, values);
      expected[0].push_back(side == 1 ? 0 : count);
      expected[1].push_back(side == 0 ? 0 : count);
    }
  }
  static const int32_t all_infinite[] = {1, 2, 3, 64, 65, 300, 70000};
  for (int32_t n : all_infinite) {
    std::vector<int32_t> cols(n);
    std::vector<double> values(n);
    for (int32_t t = 0; t < n; ++t) {
      cols[t]   = 4 * t + 3;
      values[t] = t % 3 == 0 ? -2. : 1.;
    }
    m.add_row(cols, values);
    expected[0].push_back(n);
    expected[1].push_back(n);
  }
  return m.take();
}

// Every kind of column, and bounds b for which |a * b| is just below, at and just above each of
// the three limits of an infinite term that the tests use; every column alone with four
// coefficients, every pair of neighbours with every pair of signs, and random rows.
inline model_t bounds_model()
{
  model_maker_t m(4);
  m.add_columns(16);
  static const double limits[] = {50., 1e20, 1e300};
  for (double limit : limits) {
    double near[3] = {std::nextafter(limit, 0.), limit, std::nextafter(limit, inf)};
    for (double b : near) {
      m.add_column(-b, b, 0);
      m.add_column(0., b, 1);
      m.add_column(-b, -0.0, 0);
    }
  }
  int32_t ncols                  = m.ncols();
  static const double alone[]    = {1., -1., 2., -0.5};
  static const double signs[][2] = {{1., 1.}, {1., -1.}, {-1., 1.}, {-1., -1.}};
  for (int32_t j = 0; j < ncols; ++j) {
    for (double a : alone) {
      m.add_row({j}, {a});
    }
  }
  for (int32_t j = 0; j + 1 < ncols; ++j) {
    for (const double* s : signs) {
      m.add_row({j, j + 1}, {s[0], s[1]});
    }
  }
  for (int32_t k = 0; k < 400; ++k) {
    m.add_random_row(3 + m.rng.below(ncols - 2));
  }
  return m.take();
}

// Sums that cancel, so that lo carries the value, on fixed columns (both sides are the same
// sum): h values, the same values negated and three small ones, on columns fixed at 1 and on
// columns fixed at 1/3, where no product is exact. Then coefficients of extreme magnitude and
// denormal ones on columns whose bounds keep the products finite.
inline model_t cancel_model()
{
  const int32_t block = 2100;
  model_maker_t m(5);
  for (int32_t j = 0; j < block; ++j) {
    m.add_column(1., 1., (uint8_t)(j & 1));
  }
  for (int32_t j = 0; j < block; ++j) {
    m.add_column(1. / 3., 1. / 3., 0);
  }
  static const int32_t halves[] = {1, 2, 3, 4, 8, 16, 31, 32, 33, 127, 128, 500, 1000};
  for (int32_t half : halves) {
    for (int32_t rep = 0; rep < 6; ++rep) {
      int32_t first = rep % 2 == 0 ? 0 : block;
      int32_t n     = 2 * half + 3;
      std::vector<int32_t> cols(n);
      std::vector<double> values(n);
      for (int32_t k = 0; k < n; ++k) {
        cols[k] = first + k;
      }
      for (int32_t k = 0; k < half; ++k) {
        values[k]        = rep < 2 ? std::ldexp(m.plain_value(), 30) : m.plain_value();
        values[half + k] = -values[k];
      }
      for (int32_t k = 2 * half; k < n; ++k) {
        values[k] = std::ldexp(m.plain_value(), -40);
      }
      if (rep >= 4) {
        // The negated values in another order: the pairs meet in different lanes.
        std::reverse(values.begin() + half, values.begin() + 2 * half);
      }
      m.add_row(cols, values);
    }
  }
  m.add_row({0, 1, 2}, {1e16, 1., -1e16});
  m.add_row({0, 1, 2}, {0.1, 0.2, -0.3});
  m.add_row({block, block + 1, block + 2}, {3., 3., -6.});

  const double denormal = 4.9406564584124654e-324;
  const double smallest = 2.2250738585072014e-308;
  const double largest  = std::numeric_limits<double>::max();
  int32_t special       = m.ncols();
  m.add_column(-1e-300, 1e-300, 0);
  m.add_column(1., 1., 1);
  m.add_column(0.5, 0.5, 0);
  m.add_column(1. / 3., 1. / 3., 0);
  m.add_column(denormal, denormal, 0);
  m.add_column(-smallest, smallest, 0);
  static const double extreme[] = {largest / 4.,
                                   -largest / 4.,
                                   denormal,
                                   -denormal,
                                   smallest,
                                   -smallest,
                                   3. * denormal,
                                   1e-290,
                                   -1e-290,
                                   smallest * 1.5,
                                   1e300,
                                   -1e-308};
  int32_t n_extreme             = (int32_t)(sizeof(extreme) / sizeof(extreme[0]));
  for (int32_t shift = 0; shift < n_extreme; ++shift) {
    for (int32_t width = 1; width <= 6; ++width) {
      std::vector<int32_t> cols(width);
      std::vector<double> values(width);
      for (int32_t k = 0; k < width; ++k) {
        cols[k]   = special + k;
        values[k] = extreme[(shift + 5 * k) % n_extreme];
      }
      m.add_row(cols, values);
    }
  }
  return m.take();
}

// Rows with no, one and many singleton columns, a fixed singleton column, a row of singleton
// columns only, an empty row, heavy rows with many singleton columns, and columns without an
// entry. expected is row_singletons.
inline model_t singleton_model(std::vector<int32_t>& expected)
{
  model_maker_t m(6);
  m.add_columns(3000);
  m.model.col_lower[1500] = 2.;
  m.model.col_upper[1500] = 2.;
  auto add                = [&](std::initializer_list<std::pair<int32_t, int32_t>> ranges) {
    std::vector<int32_t> cols;
    std::vector<double> values;
    for (std::pair<int32_t, int32_t> range : ranges) {
      for (int32_t j = range.first; j < range.second; ++j) {
        cols.push_back(j);
        values.push_back(m.value());
      }
    }
    m.add_row(cols, values);
  };
  add({{0, 10}});
  add({{0, 5}, {1000, 1001}});
  add({{0, 10}, {1001, 1011}});
  add({{0, 700}, {1100, 1400}});
  add({{5, 10}, {1500, 1501}});
  add({{1600, 1664}});
  add({});
  add({{0, 700}, {2000, 2100}});
  add({{2200, 2201}});
  expected = {0, 1, 10, 300, 1, 64, 0, 100, 1};
  return m.take();
}

// Rows above max_light_row entries only, with infinite terms on both sides in every row.
inline model_t heavy_model(uint64_t seed, int32_t nrows, int32_t ncols)
{
  model_maker_t m(seed);
  m.add_columns(ncols);
  for (int32_t i = 0; i < nrows; ++i) {
    int32_t span = i % 10 == 0 ? ncols - 65 : std::min(ncols - 65, 1000);
    m.add_random_row(65 + m.rng.below(span + 1));
  }
  return m.take();
}

// Rows of every length class in random order, most of them short.
inline model_t mixed_model(int32_t nrows, int32_t ncols, uint64_t seed)
{
  model_maker_t m(seed);
  m.add_columns(ncols);
  for (int32_t i = 0; i < nrows; ++i) {
    int32_t r = m.rng.below(64);
    int32_t n;
    if (r < 30) {
      n = m.rng.below(3);
    } else if (r < 44) {
      n = 3 + m.rng.below(2);
    } else if (r < 52) {
      n = 5 + m.rng.below(4);
    } else if (r < 57) {
      n = 9 + m.rng.below(8);
    } else if (r < 60) {
      n = 17 + m.rng.below(16);
    } else if (r < 63) {
      n = 33 + m.rng.below(32);
    } else {
      n = 65 + m.rng.below(200);
    }
    m.add_random_row(std::min(n, ncols));
  }
  return m.take();
}

// Models outside the contract of model_t, which a release build still takes: the kernels call
// the functions of numerics.hpp unchanged, so host and device stay equal on them.
inline void reverse_rows(model_t& model)
{
  for (int32_t i = 0; i < model.nrows; ++i) {
    std::reverse(model.col_index.begin() + model.row_start[i],
                 model.col_index.begin() + model.row_start[i + 1]);
    std::reverse(model.value.begin() + model.row_start[i],
                 model.value.begin() + model.row_start[i + 1]);
  }
}

inline void duplicate_entries(model_t& model)
{
  for (int32_t i = 0; i < model.nrows; ++i) {
    for (int64_t e = model.row_start[i] + 1; e < model.row_start[i + 1]; e += 3) {
      model.col_index[e] = model.col_index[e - 1];
    }
  }
}

inline void explicit_zeros(model_t& model)
{
  for (int64_t e = 0; e < model.nnz(); e += 7) {
    model.value[e] = e % 2 == 0 ? 0. : -0.0;
  }
}

// ---- The launches ----

struct tally_t {
  int64_t launches  = 0;
  int64_t arrays    = 0;  // arrays compared with the host
  int64_t different = 0;  // of them not equal
  int failures      = 0;  // checks that failed

  // Counts the comparisons of one launch and prints the arrays that differ.
  bool add(const std::string& what, const results_t& results)
  {
    int bad = print_differences(what.c_str(), results);
    arrays += (int64_t)results.size();
    different += bad;
    failures += bad != 0;
    return bad == 0;
  }

  void expect(bool ok, const std::string& what)
  {
    if (!ok) { printf("FAIL %s\n", what.c_str()); }
    failures += !ok;
  }
};

// The guard of an array that has no host array to compare with.
template <typename T>
array_result_t guard_result(const std::string& name, const device_array_t<T>& array)
{
  array_result_t result;
  result.name  = name;
  result.guard = array.guard_intact();
  return result;
}

// An array that a launch must not have written.
template <typename T>
array_result_t untouched_result(const std::string& name, const device_array_t<T>& array)
{
  array_result_t result = guard_result(name, array);
  result.different      = array.poisoned() ? 0 : 1;
  return result;
}

// The first want.size() elements of a longer device array.
template <typename T, typename host_array_t>
array_result_t compare_prefix(const std::string& name,
                              const device_array_t<T>& got,
                              const host_array_t& want)
{
  static_assert(sizeof(*want.data()) == sizeof(T), "the element types differ in size");
  array_result_t result = guard_result(name, got);
  if (got.size() < (size_t)want.size()) {
    result.different = -1;
    return result;
  }
  std::vector<T> host = got.download();
  for (size_t k = 0; k < (size_t)want.size(); ++k) {
    if (memcmp(&host[k], want.data() + k, sizeof(T)) != 0) {
      if (result.first < 0) { result.first = (int64_t)k; }
      ++result.different;
    }
  }
  return result;
}

inline std::string variant_name(const build_variants_t& variants)
{
  std::string name = variants.light_rows == light_rows_t::lane_groups ? "groups" : "threads";
  name += variants.fold_counts == fold_counts_t::atomic_when_nonzero ? "/atomic" : "/tree";
  name += variants.singletons == singletons_t::in_fold ? "/in_fold" : "";
  if (variants.fault == fault_t::fold_merge_order) { name += "/fold_merge_order"; }
  return name;
}

// The eight combinations of the variants that launch_fold() reads.
inline std::vector<build_variants_t> fold_variants()
{
  std::vector<build_variants_t> all;
  for (singletons_t singletons : {singletons_t::column_map, singletons_t::in_fold}) {
    for (light_rows_t light : {light_rows_t::lane_groups, light_rows_t::one_thread}) {
      for (fold_counts_t counts : {fold_counts_t::atomic_when_nonzero, fold_counts_t::tree}) {
        build_variants_t variants;
        variants.singletons  = singletons;
        variants.light_rows  = light;
        variants.fold_counts = counts;
        all.push_back(variants);
      }
    }
  }
  return all;
}

// The device outputs of launch_fold() for one model, kept over the launches of a test.
struct fold_run_t {
  device_activity_t min_act;
  device_activity_t max_act;
  device_array_t<int32_t> singletons;
  device_array_t<unsigned char> scratch;

  explicit fold_run_t(int32_t nrows) : min_act(nrows), max_act(nrows), singletons(nrows) {}

  // One launch on poisoned outputs and a poisoned scratch. Returns its seconds with the wait for
  // the stream.
  double launch(const stream_t& stream,
                const device_model_t& in,
                const device_column_store_t& columns,
                const tolerances_t& tol,
                const build_variants_t& variants)
  {
    return launch(stream,
                  in.nrows,
                  in.nnz,
                  in.row_start.data(),
                  in.col.data(),
                  in.value.data(),
                  in.col_lower.data(),
                  in.col_upper.data(),
                  columns.csc_size_d.data(),
                  tol,
                  variants);
  }

  // The same on device pointers that the test filled itself.
  double launch(const stream_t& stream,
                int32_t nrows,
                int64_t nnz,
                const int64_t* row_start,
                const int32_t* col,
                const double* value,
                const double* col_lower,
                const double* col_upper,
                const int32_t* csc_size_d,
                const tolerances_t& tol,
                const build_variants_t& variants)
  {
    size_t bytes = fold_scratch_bytes(nrows, variants);
    if (scratch.size() != bytes) {
      scratch = device_array_t<unsigned char>(bytes);
    } else {
      scratch.poison();
    }
    min_act.poison();
    max_act.poison();
    singletons.poison();
    bool in_fold = variants.singletons == singletons_t::in_fold;
    GPRS_TEST_CUDA(cudaDeviceSynchronize());
    double begin = seconds_now();
    launch_fold(stream.get(),
                nrows,
                nnz,
                row_start,
                col,
                value,
                col_lower,
                col_upper,
                tol,
                csc_size_d,
                min_act.out(),
                max_act.out(),
                in_fold ? singletons.data() : nullptr,
                scratch.data(),
                scratch.bytes(),
                variants);
    stream.wait();
    return seconds_now() - begin;
  }

  // The twelve activity arrays against the host state; row_singletons against it when the fold
  // counted them, and untouched when it did not; the guard of the scratch.
  results_t compare(const state_t& st, const build_variants_t& variants) const
  {
    results_t results;
    min_act.compare("min_act", st.min_act, results);
    max_act.compare("max_act", st.max_act, results);
    if (variants.singletons == singletons_t::in_fold) {
      results.push_back(compare_array("row_singletons", singletons, st.row_singletons));
    } else {
      results.push_back(untouched_result("row_singletons, not asked", singletons));
    }
    results.push_back(guard_result("fold scratch", scratch));
    return results;
  }
};

// launch_singletons() on a poisoned array: row_singletons against the host state.
inline double launch_singletons_checked(const stream_t& stream,
                                        const device_model_t& in,
                                        const device_column_store_t& columns,
                                        device_array_t<int32_t>& singletons)
{
  singletons.poison();
  GPRS_TEST_CUDA(cudaDeviceSynchronize());
  double begin = seconds_now();
  launch_singletons(stream.get(),
                    in.nrows,
                    in.ncols,
                    columns.csc_size_d.data(),
                    columns.csc_start_d.data(),
                    columns.csc_index.data(),
                    singletons.data());
  stream.wait();
  return seconds_now() - begin;
}

// launch_fills() on poisoned arrays.
inline double launch_fills_checked(const stream_t& stream,
                                   const device_model_t& in,
                                   const device_column_store_t& columns,
                                   device_derived_t& derived)
{
  derived.csr_size.poison();
  derived.csr_used.poison();
  derived.csr_capacity.poison();
  derived.csc_used.poison();
  derived.csc_capacity.poison();
  derived.row_alive.poison();
  derived.row_free_size.poison();
  derived.row_version.poison();
  derived.col_status.poison();
  derived.implied_lower.poison();
  derived.implied_upper.poison();
  derived.implied_lower_row.poison();
  derived.implied_upper_row.poison();
  derived.implied_lower_version.poison();
  derived.implied_upper_version.poison();
  GPRS_TEST_CUDA(cudaDeviceSynchronize());
  double begin = seconds_now();
  launch_fills(stream.get(),
               in.nrows,
               in.ncols,
               in.row_start.data(),
               columns.csc_size_d.data(),
               derived.out());
  stream.wait();
  return seconds_now() - begin;
}

// The nine copies of the input that a state holds, as the build takes them from its input blocks:
// the device copies of the model against the arrays of the host state. After the launches of a
// test it also shows that no kernel wrote an input.
inline results_t compare_input_copies(const device_model_t& in, const state_t& st)
{
  results_t results;
  results.push_back(compare_prefix("csr.start", in.row_start, st.csr.start));
  results.push_back(compare_array("csr.index", in.col, st.csr.index));
  results.push_back(compare_array("csr.value", in.value, st.csr.value));
  results.push_back(compare_array("row_lower", in.row_lower, st.row_lower));
  results.push_back(compare_array("row_upper", in.row_upper, st.row_upper));
  results.push_back(compare_array("col_lower", in.col_lower, st.col_lower));
  results.push_back(compare_array("col_upper", in.col_upper, st.col_upper));
  results.push_back(compare_array("cost", in.cost, st.cost));
  results.push_back(compare_array("col_type", in.col_type, st.col_type));
  return results;
}

inline tolerances_t tolerances_with(double infinite_term)
{
  tolerances_t tol;
  tol.infinite_term = infinite_term;
  return tol;
}

// The three limits of an infinite term that every model is folded with.
inline std::vector<double> test_limits() { return {1e20, 50., 1e300}; }

// ---- An instance dump ----

struct dump_totals_t {
  int64_t instances = 0;
  int64_t rows      = 0;
  int64_t columns   = 0;
  int64_t nonzeros  = 0;
  int64_t heavy     = 0;  // rows above max_light_row entries
  int64_t infinite  = 0;  // rows with an infinite term on a side
  int64_t wide      = 0;  // of them with a slot sum of a side above 2^32
  tally_t tally;
};

// Reads a dump, builds the host state, and compares with it, `repeats` times: row_singletons of
// launch_singletons(), the activities of launch_fold() in its eight variants (with row_singletons
// in four of them), the fifteen arrays of launch_fills(); once, at the end, the nine copies of
// the input. Prints one line with the counts and, per variant, the smallest seconds of a launch.
// Returns false when the dump cannot be read.
inline bool check_dump(const std::string& path,
                       const tolerances_t& tol,
                       int repeats,
                       dump_totals_t& totals)
{
  model_t model;
  std::string error;
  double begin = seconds_now();
  if (!read_csr_dump(path, model, error)) {
    printf("FAIL %s: %s\n", path.c_str(), error.c_str());
    ++totals.tally.failures;
    return false;
  }
  double read_seconds = seconds_now() - begin;
  begin               = seconds_now();
  state_t st(model, tol);
  double host_seconds = seconds_now() - begin;

  std::string name = path.substr(path.find_last_of('/') + 1);
  size_t dot       = name.rfind(".csr");
  if (dot != std::string::npos) { name.resize(dot); }

  int64_t heavy    = 0;
  int64_t infinite = 0;
  int64_t wide     = 0;
  for (int32_t i = 0; i < model.nrows; ++i) {
    heavy += model.row_start[i + 1] - model.row_start[i] > max_light_row;
    infinite += st.min_act.inf_count[i] > 0 || st.max_act.inf_count[i] > 0;
    wide += st.min_act.inf_slot[i] > UINT32_MAX || st.max_act.inf_slot[i] > UINT32_MAX;
  }

  tally_t tally;
  stream_t stream;
  device_model_t in(model);
  device_column_store_t columns(st);
  std::vector<build_variants_t> variants = fold_variants();
  std::vector<double> fold_seconds(variants.size(), inf);
  double singletons_seconds = inf;
  double fills_seconds      = inf;
  {
    fold_run_t run(model.nrows);
    device_array_t<int32_t> singletons(model.nrows);
    device_derived_t derived(model.nrows, model.ncols);
    for (int repeat = 0; repeat < repeats; ++repeat) {
      std::string what = name + ", run " + std::to_string(repeat + 1);
      singletons_seconds =
        std::min(singletons_seconds, launch_singletons_checked(stream, in, columns, singletons));
      ++tally.launches;
      tally.add(what + ", singletons column_map",
                {compare_array("row_singletons", singletons, st.row_singletons)});
      for (size_t v = 0; v < variants.size(); ++v) {
        fold_seconds[v] =
          std::min(fold_seconds[v], run.launch(stream, in, columns, st.tol, variants[v]));
        ++tally.launches;
        tally.add(what + ", fold " + variant_name(variants[v]), run.compare(st, variants[v]));
      }
      fills_seconds = std::min(fills_seconds, launch_fills_checked(stream, in, columns, derived));
      ++tally.launches;
      results_t results;
      derived.compare(st, results);
      tally.add(what + ", fills", results);
    }
  }
  tally.add(name + ", copies of the input", compare_input_copies(in, st));

  printf(
    "%s %s: %d rows (%lld above %d entries), %d columns, %lld nonzeros; %lld rows with infinite "
    "terms, %lld of them with a slot sum above 2^32; %lld launches, "
    "%lld arrays compared, %lld differ; read %.2f s, host state %.3f s; ms of a launch: "
    "singletons %.3f, fills %.3f, fold",
    tally.failures == 0 ? "ok  " : "FAIL",
    name.c_str(),
    model.nrows,
    (long long)heavy,
    max_light_row,
    model.ncols,
    (long long)model.nnz(),
    (long long)infinite,
    (long long)wide,
    (long long)tally.launches,
    (long long)tally.arrays,
    (long long)tally.different,
    read_seconds,
    host_seconds,
    1e3 * singletons_seconds,
    1e3 * fills_seconds);
  for (size_t v = 0; v < variants.size(); ++v) {
    printf(" %s %.3f", variant_name(variants[v]).c_str(), 1e3 * fold_seconds[v]);
  }
  printf("\n");
  fflush(stdout);

  ++totals.instances;
  totals.rows += model.nrows;
  totals.columns += model.ncols;
  totals.nonzeros += model.nnz();
  totals.heavy += heavy;
  totals.infinite += infinite;
  totals.wide += wide;
  totals.tally.launches += tally.launches;
  totals.tally.arrays += tally.arrays;
  totals.tally.different += tally.different;
  totals.tally.failures += tally.failures;
  return true;
}

// `<test> --dumps [--repeat <n>] [--infinite-term <limit>] <dump> ...`: every dump through
// check_dump(), with the default tolerances or with another limit of an infinite term, and one
// line of totals. Returns the exit code.
inline int check_dumps(int argc, char** argv)
{
  int repeats = 3;
  tolerances_t tol;
  dump_totals_t totals;
  for (int k = 2; k < argc; ++k) {
    std::string argument = argv[k];
    if (argument == "--repeat" && k + 1 < argc) {
      repeats = std::atoi(argv[++k]);
      continue;
    }
    if (argument == "--infinite-term" && k + 1 < argc) {
      tol.infinite_term = std::atof(argv[++k]);
      continue;
    }
    check_dump(argument, tol, repeats, totals);
  }
  printf(
    "dumps: %lld instances, %lld rows (%lld above %d entries), %lld columns, %lld nonzeros, "
    "infinite_term %g, %lld rows with infinite terms, %lld of them with a slot sum above 2^32, "
    "%d runs each; %lld launches, %lld arrays compared, %lld differ, "
    "%d failures\n",
    (long long)totals.instances,
    (long long)totals.rows,
    (long long)totals.heavy,
    max_light_row,
    (long long)totals.columns,
    (long long)totals.nonzeros,
    tol.infinite_term,
    (long long)totals.infinite,
    (long long)totals.wide,
    repeats,
    (long long)totals.tally.launches,
    (long long)totals.tally.arrays,
    (long long)totals.tally.different,
    totals.tally.failures);
  return totals.tally.failures != 0 || totals.instances == 0 ? 3 : 0;
}

}  // namespace test
}  // namespace device
}  // namespace gprs
