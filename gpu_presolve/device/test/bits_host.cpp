/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The host side of the bit test, compiled with the options of the host engine.

#include "../../src/arithmetic_self_test.hpp"
#include "bits_cases.hpp"
#include "bits_sides.hpp"

#include <gprs/state.hpp>

#include <numeric>
#include <vector>

#ifndef GPRS_BITS_HOST
#define GPRS_BITS_HOST "host"
#endif

namespace gprs {
namespace bits {

const char* host_variant() { return GPRS_BITS_HOST; }

void host_eval(int fn, const tolerances_t& tol, const double* in, int64_t n, uint64_t* out)
{
  int n_in = info(fn).n_in, n_out = info(fn).n_out;
  for (int64_t i = 0; i < n; ++i) {
    double x[max_in];
    uint64_t y[max_out];
    for (int k = 0; k < max_in; ++k) {
      x[k] = k < n_in ? in[i * n_in + k] : 0.;
    }
    for (int k = 0; k < max_out; ++k) {
      y[k] = 0;
    }
    eval(fn, tol, x, y);
    for (int k = 0; k < n_out; ++k) {
      out[i * n_out + k] = y[k];
    }
  }
}

namespace {

fold_out_t engine_out(const side_sum_t& side, int64_t begin)
{
  fold_side_t s;
  s.sum       = side.sum;
  s.max_term  = side.max_term;
  s.inf_count = side.inf_count;
  // The engine adds the slots of the infinite entries; a row of a new state starts at `begin`
  // and has no dead entry.
  s.inf_rank = side.inf_slot - (int64_t)side.inf_count * begin;
  s.terms    = side.terms;
  return fold_out(s);
}

side_sum_t stored_side(const activity_t& act, int32_t row)
{
  side_sum_t side;
  side.sum       = dd_t{act.hi[row], act.lo[row]};
  side.inf_count = act.inf_count[row];
  side.inf_slot  = act.inf_slot[row];
  side.max_term  = act.max_term[row];
  side.terms     = act.updates[row];
  return side;
}

bool same(const fold_out_t& a, const fold_out_t& b)
{
  return a.hi == b.hi && a.lo == b.lo && a.max_term == b.max_term && a.inf_rank == b.inf_rank &&
         a.inf_count == b.inf_count && a.terms == b.terms;
}

}  // namespace

bool host_fold_engine(const fold_rows_t& rows,
                      const tolerances_t& tol,
                      fold_out_t* min_out,
                      fold_out_t* max_out)
{
  int64_t nnz = rows.nnz();
  model_t model;
  model.nrows = rows.nrows;
  model.ncols = (int32_t)nnz;
  model.row_start.assign(rows.row_start, rows.row_start + rows.nrows + 1);
  model.col_index.resize(nnz);
  std::iota(model.col_index.begin(), model.col_index.end(), 0);
  model.value.assign(rows.value, rows.value + nnz);
  model.row_lower.assign(rows.nrows, -inf);
  model.row_upper.assign(rows.nrows, inf);
  model.col_lower.assign(rows.col_lower, rows.col_lower + nnz);
  model.col_upper.assign(rows.col_upper, rows.col_upper + nnz);
  model.cost.assign(nnz, 0.);
  model.col_type.assign(nnz, 0);
  if (!well_formed(model)) { return false; }

  state_t st(model, tol);
  bool agree = true;
  for (int32_t row = 0; row < rows.nrows; ++row) {
    int64_t begin = st.csr.begin(row);
    min_out[row]  = engine_out(stored_side(st.min_act, row), begin);
    max_out[row]  = engine_out(stored_side(st.max_act, row), begin);
    side_sum_t min_side, max_side;
    st.fold_row_activity(row, min_side, max_side);
    agree = agree && same(min_out[row], engine_out(min_side, begin)) &&
            same(max_out[row], engine_out(max_side, begin));
  }
  return agree;
}

void host_fold_function(const fold_rows_t& rows,
                        const tolerances_t& tol,
                        fold_out_t* min_out,
                        fold_out_t* max_out)
{
  std::vector<int32_t> index(rows.nnz());
  std::iota(index.begin(), index.end(), 0);
  std::vector<dd_t> lanes(2 * max_activity_lanes);
  for (int32_t row = 0; row < rows.nrows; ++row) {
    int64_t begin = rows.row_start[row];
    int32_t n     = (int32_t)(rows.row_start[row + 1] - begin);
    fold_side_t min_side, max_side;
    fold_row_one_thread(index.data() + begin,
                        rows.value + begin,
                        n,
                        rows.col_lower,
                        rows.col_upper,
                        tol,
                        lanes.data(),
                        min_side,
                        max_side);
    min_out[row] = fold_out(min_side);
    max_out[row] = fold_out(max_side);
  }
}

uint32_t host_self_test(uint64_t* results)
{
  double in[self_test_inputs];
  self_test_fill_inputs(in);
  volatile double opaque[self_test_inputs];
  for (int32_t i = 0; i < self_test_inputs; ++i) {
    opaque[i] = in[i];
  }
  for (int32_t i = 0; i < self_test_inputs; ++i) {
    in[i] = opaque[i];
  }
  self_test_compute(in, results);
  return arithmetic_self_test(in);
}

}  // namespace bits
}  // namespace gprs
