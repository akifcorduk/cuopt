/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// count_bounds <dump.csr>...
// Finite column bounds of huge size in CSR dumps, and the terms |a * bound| that they give in
// the rows: what the outward move of a propagated bound (class (a) of the triage), the lost
// optimum of seed 1000213883241 and the candidate repair in the engine depend on. One line per
// dump that has any, and the totals. Own tool of the attack on the triage (part 4 e).

#include <gprs/io.hpp>
#include <gprs/numerics.hpp>
#include <gprs/state.hpp>

#include <cmath>
#include <cstdio>
#include <string>

int main(int argc, char** argv)
{
  const double steps[] = {1e9, 1e12, 1e15, 1e18};
  long long dumps = 0, with_any[4] = {}, bounds[4] = {}, integer_bounds[4] = {};
  long long terms[4] = {}, total_cols = 0, total_nnz = 0;
  for (int k = 1; k < argc; ++k) {
    gprs::model_t m;
    std::string error;
    if (!gprs::read_csr_dump(argv[k], m, error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    ++dumps;
    total_cols += m.ncols;
    total_nnz += m.nnz();
    long long mine[4] = {}, mine_int[4] = {}, mine_terms[4] = {};
    for (int32_t j = 0; j < m.ncols; ++j) {
      for (double bound : {m.col_lower[j], m.col_upper[j]}) {
        if (!std::isfinite(bound)) { continue; }
        for (int s = 0; s < 4; ++s) {
          if (std::fabs(bound) >= steps[s]) {
            ++mine[s];
            mine_int[s] += m.col_type[j] != 0;
          }
        }
      }
    }
    // Finite terms: an entry times a finite bound of its column, below the limit of an infinite
    // term (tolerances_t::infinite_term).
    gprs::tolerances_t tol;
    for (int32_t i = 0; i < m.nrows; ++i) {
      for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
        int32_t j = m.col_index[e];
        for (double bound : {m.col_lower[j], m.col_upper[j]}) {
          if (!std::isfinite(bound) || gprs::is_infinite_term(m.value[e], bound, tol)) { continue; }
          for (int s = 0; s < 4; ++s) {
            mine_terms[s] += std::fabs(m.value[e] * bound) >= steps[s];
          }
        }
      }
    }
    for (int s = 0; s < 4; ++s) {
      with_any[s] += mine[s] > 0;
      bounds[s] += mine[s];
      integer_bounds[s] += mine_int[s];
      terms[s] += mine_terms[s];
    }
    if (mine[0] > 0) {
      std::printf(
        "%s: finite bounds of size >= 1e9 %lld (integer %lld), >= 1e12 %lld, >= 1e15 %lld, "
        ">= 1e18 %lld | finite terms >= 1e9 %lld, >= 1e15 %lld\n",
        argv[k],
        mine[0],
        mine_int[0],
        mine[1],
        mine[2],
        mine[3],
        mine_terms[0],
        mine_terms[2]);
    }
  }
  std::printf("dumps %lld columns %lld nonzeros %lld\n", dumps, total_cols, total_nnz);
  for (int s = 0; s < 4; ++s) {
    std::printf(
      "finite bounds of size >= %g: %lld (integer columns %lld) in %lld dumps; finite "
      "terms |a * bound| >= %g: %lld\n",
      steps[s],
      bounds[s],
      integer_bounds[s],
      with_any[s],
      steps[s],
      terms[s]);
  }
  return 0;
}
