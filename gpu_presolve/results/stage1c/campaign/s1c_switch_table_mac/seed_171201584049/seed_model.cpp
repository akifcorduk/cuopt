/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// seed_model [--default] [--rounds <n>] [--passes <n>] [--off <family>]...
// The model of campaign seed 171201584049 (profile parallel_scale, --columns), presolved with
// the options of its variant (9: one round, one cascade pass) and no drawn value: the verdict
// of the oracle, the records, and the reduced model at 17 digits. --default takes the default
// options, --rounds and --passes set max_rounds and max_cascade_passes, --off switches a rule
// family off.

#include "../../../../../tests/oracle.hpp"

#include <gprs/presolve.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace gprs;

int main(int argc, char** argv)
{
  model_t base;
  base.nrows     = 5;
  base.ncols     = 8;
  base.row_start = {0, 4, 7, 10, 14, 18};
  base.col_index = {0, 2, 4, 6, 0, 2, 4, 0, 2, 4, 1, 2, 3, 5, 0, 2, 4, 7};
  base.value = {-3., 1., -1., -1., -3., 1., -1., 3., -1., 1., -3., 1., 2., 3., -3., 1., -1., -2.};
  base.row_lower        = {12., 12., -12., -1., -inf};
  base.row_upper        = {inf, inf, -12., -1., inf};
  base.col_lower        = {-8., 1., -0.5, 0., 7., 0., 0., -2.};
  base.col_upper        = {inf, 1., 2., 2., 7., 1., 1., -1.};
  base.cost             = {-3., -2., -2., 0., 0., -1., -2., 0.};
  base.col_type         = {0, 1, 1, 1, 1, 1, 1, 1};
  base.objective_offset = -1.;
  oracle::case_t c =
    oracle::make_case(base, {999999., 8192., 1., 1., 8192.}, {1., 1., 1., 1., 1., 1., 1., 1.});
  options_t o;
  // variant(171201584049) of tools/gprs_fuzz.cpp: v = 9, w = 17120158404.
  o.max_rounds            = 1;
  o.max_cascade_passes    = 1;
  o.parallel_bucket_limit = 1;
  o.pivot_growth_limit    = 1.;
  o.saved_row_factor      = 0.;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--default")) { o = options_t(); }
    if (!std::strcmp(argv[i], "--rounds") && i + 1 < argc) { o.max_rounds = std::atoi(argv[++i]); }
    if (!std::strcmp(argv[i], "--passes") && i + 1 < argc) {
      o.max_cascade_passes = std::atoi(argv[++i]);
    }
    if (!std::strcmp(argv[i], "--off") && i + 1 < argc) {
      ++i;
      for (int32_t r = 0; r < rule::count; ++r) {
        if (!std::strcmp(argv[i], rule_name(r))) { o.enabled[r] = false; }
      }
    }
  }
  result_t r          = presolve(c.model, o);
  oracle::verdict_t v = oracle::check_result(c, o, r);
  std::printf("status %s rounds %d fixed_point %d oracle %s %s\n",
              status_name(r.status),
              r.rounds,
              (int)r.fixed_point,
              v.ok ? "ok" : "FAIL:",
              v.message.c_str());
  for (int32_t f = 0; f < rule::count; ++f) {
    std::printf(" %s %lld", rule_name(f), (long long)r.stats[f].findings);
  }
  std::printf("\nrecords: fixed %zu aliases %zu parallel rows %zu row additions %zu\n",
              r.postsolve.fixed_cols.size(),
              r.postsolve.aliases.size(),
              r.postsolve.parallel_rows.size(),
              r.postsolve.row_additions.size());
  for (const alias_record_t& a : r.postsolve.aliases) {
    std::printf(
      "  alias x%d = %.17g * x%d + %.17g (row %d)\n", a.col, a.scale, a.rep, a.offset, a.row);
  }
  for (const fixed_col_record_t& f : r.postsolve.fixed_cols) {
    std::printf("  fixed x%d = %.17g\n", f.col, f.value);
  }
  auto print =
    [](const model_t& m, const std::vector<int32_t>* rows, const std::vector<int32_t>* cols) {
      for (int32_t j = 0; j < m.ncols; ++j) {
        std::printf("  column %d (x%d) %s [%.17g, %.17g] cost %.17g\n",
                    j,
                    cols ? (*cols)[j] : j,
                    m.col_type[j] ? "integer" : "continuous",
                    m.col_lower[j],
                    m.col_upper[j],
                    m.cost[j]);
      }
      for (int32_t i = 0; i < m.nrows; ++i) {
        std::printf(
          "  row %d (row %d of the model): %.17g <=", i, rows ? (*rows)[i] : i, m.row_lower[i]);
        for (int64_t e = m.row_start[i]; e < m.row_start[i + 1]; ++e) {
          std::printf(" %+.17g x%d", m.value[e], cols ? (*cols)[m.col_index[e]] : m.col_index[e]);
        }
        std::printf(" <= %.17g\n", m.row_upper[i]);
      }
    };
  std::printf("model: %d rows, %d columns\n", c.model.nrows, c.model.ncols);
  print(c.model, nullptr, nullptr);
  std::printf("reduced model: %d rows, %d columns\n", r.reduced.nrows, r.reduced.ncols);
  print(r.reduced, &r.postsolve.row_origin, &r.postsolve.col_origin);
  return 0;
}
