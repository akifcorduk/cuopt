/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Step files of a model that holds the special cases of the plan (Stage 1 GPU plan, milestone
// M0), for step_bench: one model of independent blocks, presolved by the batch prototype with
// every step of the row rules and of propagation dumped.
//
//   step_special <out dir> [GPRS_BATCH bits, default 31] [name, default special]
//
// Blocks (the first is special_model of tests/test_batch_proto.cpp):
//   1. rows of 0, 1, 64, 65, 8,192, 8,193 and 65,600 entries; bounds and sides that are signed
//      zeros, subnormal, infinite and 2^52; a subnormal coefficient; a row whose large terms
//      cancel; rows with 0, 1, 2 and more than 65,535 infinite terms on a side; a forcing row;
//   2. the four models of AM-1 (singleton rows whose candidates cross within the tolerance in
//      the units of their rows) and the integer row of AM-2 (1e4 x >= 20000.004);
//   3. rows that give one column the lower candidates -0 and +0, as singleton rows and as
//      propagation candidates, in both orders;
//   4. one column in 70,000 rows of two entries, with 23,334 equal best candidates;
//   5. one integer column in 9,000 singleton rows whose candidates round to different integers.

#include <gprs/batch_proto.hpp>
#include <gprs/presolve.hpp>
#include <gprs/step_dump.hpp>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace gprs;

struct builder_t {
  model_t m;
  builder_t() { m.row_start.push_back(0); }
  int32_t col(double lower, double upper, bool integer = false)
  {
    m.col_lower.push_back(lower);
    m.col_upper.push_back(upper);
    m.cost.push_back(0.);
    m.col_type.push_back(integer);
    return m.ncols++;
  }
  // The columns of a row in increasing order.
  void row(std::vector<int32_t> cols, std::vector<double> values, double lower, double upper)
  {
    for (size_t k = 0; k < cols.size(); ++k) {
      m.col_index.push_back(cols[k]);
      m.value.push_back(values[k]);
    }
    m.row_start.push_back(m.col_index.size());
    m.row_lower.push_back(lower);
    m.row_upper.push_back(upper);
    ++m.nrows;
  }
};

void block_special(builder_t& b)
{
  const int32_t ncols = 66000;
  const double tiny   = std::numeric_limits<double>::denorm_min();
  int32_t base        = b.m.ncols;
  for (int32_t j = 0; j < ncols; ++j) {
    b.col(0., inf, j % 3 == 0);
  }
  auto bounds = [&](int32_t j, double lower, double upper, bool integer) {
    b.m.col_lower[base + j] = lower;
    b.m.col_upper[base + j] = upper;
    b.m.col_type[base + j]  = integer;
  };
  bounds(0, -0., 1., false);
  bounds(1, -1., -0., false);
  bounds(2, 0., 0x1p52, true);
  bounds(3, -inf, inf, false);
  bounds(4, tiny, 1., false);
  bounds(5, -0x1p52, 0x1p52, false);
  bounds(6, 1., 1.5, false);
  bounds(7, 0.5, 1., false);
  bounds(8, 0., 1., false);
  bounds(9, -inf, 5., false);
  bounds(10, 0., 1., true);
  bounds(11, 0., 1., true);
  bounds(12, 0., 1., false);
  bounds(13, 0., 1., false);
  bounds(14, -5., 5., false);
  auto range = [&](int32_t first, int32_t count, double side) {
    std::vector<int32_t> cols;
    std::vector<double> values;
    for (int32_t k = 0; k < count; ++k) {
      cols.push_back(base + first + k);
      values.push_back(1. + k % 7);
    }
    b.row(cols, values, -inf, side);
  };
  auto c = [&](int32_t j) { return base + j; };
  b.row({}, {}, -1., 1.);
  b.row({c(14)}, {2.}, -0., 1.);
  range(100, 64, 3.);
  range(200, 65, 3.);
  range(1000, 8192, 3.);
  range(10000, 8193, 3.);
  range(100, 65600, 60000.);
  b.row({c(6), c(7), c(8)}, {1e16, -1e16, 1.}, 0.25, inf);
  b.row({c(3), c(12)}, {1., 1.}, -inf, 5.);
  b.row({c(3), c(9)}, {1., 1.}, -inf, 4.);
  b.row({c(2), c(12), c(13)}, {0x1p52, 1., 1.}, -inf, 0x1p52);
  b.row({c(4), c(13)}, {tiny, 1.}, -inf, 1.);
  b.row({c(10), c(11)}, {1., 1.}, -inf, 0.);
  b.row({c(0), c(1), c(5)}, {1., 1., 1.}, -0x1p52, inf);
}

void block_crossings(builder_t& b)
{
  int32_t x = b.col(-10., 10.);
  b.row({x}, {1e-3}, -inf, 5e-3);
  b.row({x}, {1e-3}, 5.0005e-3, inf);
  x = b.col(-10., 10.);
  b.row({x}, {1e-3}, 5.0005e-3, inf);
  b.row({x}, {1e-3}, -inf, 5e-3);
  x = b.col(-10., 10.);
  b.row({x}, {1e-6}, -inf, 5.4e-6);
  b.row({x}, {1e-6}, 5.6e-6, inf);
  int32_t y0 = b.col(0., 1., true), y1 = b.col(0., 1., true), y2 = b.col(0., 1., true);
  b.row({y0, y1}, {1., 1.}, -inf, 0.);
  b.row({y0, y2}, {-1e-7, 1.}, -inf, -1e-7);
  int32_t z = b.col(0., 10., true);
  b.row({z}, {1e4}, 20000.004, inf);
}

void block_zeros(builder_t& b)
{
  for (bool minus_first : {true, false}) {
    // Singleton rows.
    int32_t x = b.col(-1., 1.);
    if (minus_first) {
      b.row({x}, {-1.}, -inf, 0.);
      b.row({x}, {1.}, 0., inf);
    } else {
      b.row({x}, {1.}, 0., inf);
      b.row({x}, {-1.}, -inf, 0.);
    }
    // Propagation: x + z >= 0 gives x >= +0 and -x - z <= 0 gives x >= -0, z in [-1, 0].
    int32_t c = b.col(-1., 1.);
    for (int k = 0; k < 6; ++k) {
      int32_t z = b.col(-1., 0.);
      if ((k % 2 == 0) == minus_first) {
        b.row({c, z}, {-1., -1.}, -inf, 0.);
      } else {
        b.row({c, z}, {1., 1.}, 0., inf);
      }
    }
  }
}

void block_dense_column(builder_t& b)
{
  int32_t d = b.col(0., 100.);
  for (int32_t k = 0; k < 70000; ++k) {
    int32_t w = b.col(0., 1., k % 2 == 0);
    b.row({d, w}, {1., 1. + k % 4}, -inf, 50. + k % 3);
  }
}

void block_integer_singletons(builder_t& b)
{
  int32_t q = b.col(0., 100., true);
  for (int32_t k = 0; k < 9000; ++k) {
    if (k % 5 == 4) {
      b.row({q}, {3.}, 6.0000012 + 0.1 * (k % 11), inf);
    } else {
      b.row({q}, {1. + k % 3}, -inf, (1. + k % 3) * (40. + 0.3 * (k % 7)));
    }
  }
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 2) {
    std::fprintf(stderr, "usage: step_special <out dir> [GPRS_BATCH bits] [name]\n");
    return 2;
  }
  std::string dir  = argv[1];
  int bits         = argc > 2 ? std::atoi(argv[2]) : 31;
  std::string name = argc > 3 ? argv[3] : "special";
  builder_t b;
  block_special(b);
  block_crossings(b);
  block_zeros(b);
  block_dense_column(b);
  block_integer_singletons(b);
  if (!well_formed(b.m)) {
    std::fprintf(stderr, "the model is not well formed\n");
    return 2;
  }
  proto::set_mode(bits);
  step_dump::configure(dir, "all", name);
  options_t opt;
  result_t r = presolve(b.m, opt);
  step_dump::configure("", "none", name);
  std::printf(
    "%s: %d rows, %d columns, %lld nonzeros; status %d; row-rule rounds %lld (kept %lld, "
    "crossings cut %lld), propagation rounds %lld\n",
    name.c_str(),
    b.m.nrows,
    b.m.ncols,
    (long long)b.m.nnz(),
    (int)r.status,
    (long long)proto::counters().rounds[0],
    (long long)proto::counters().kept_givers,
    (long long)proto::counters().crossings_cut,
    (long long)proto::counters().rounds[1]);
  return 0;
}
