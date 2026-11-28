/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// seed_case: the model that gprs_fuzz of the merged tree prints for profile parallel_scale,
// seed 163040003575, --probing --singletons, with the options of variant 5 of that seed (a
// random subset of the families and of the reductions of the column rules, a random mode and
// merge_integers; the three lines of variant() for simple probing change nothing on an engine
// without it and are left out), through one engine and the oracle of that engine's tree.
// With an argument "all": the same model with every family on and the defaults.
#include "oracle.hpp"

#include <gprs/presolve.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace gprs;

int main(int argc, char** argv)
{
  const double inf_ = INFINITY;
  model_t base;
  base.nrows            = 3;
  base.ncols            = 8;
  base.row_start        = {0, 5, 10, 14};
  base.col_index        = {0, 1, 3, 5, 6, 0, 1, 3, 5, 7, 0, 1, 3, 5};
  base.value            = {-3., 1., 3., 2., -2., -3., 1., 3., 2., -1., -3., 1., 3., 2.};
  base.row_lower        = {-6., -6., -6.};
  base.row_upper        = {-6., -6., -6.};
  base.col_lower        = {0., 0., 0., -inf_, -2., 10., -1., 0.};
  base.col_upper        = {0.5, 2., 2., -8., -2., 10., 1., 1.};
  base.cost             = {0., -2., -3., 0., 3., 2., 3., 0.};
  base.col_type         = {1, 1, 1, 0, 0, 1, 1, 1};
  base.objective_offset = 0.;
  oracle::case_t c = oracle::make_case(base, {1., 1000003., 1.}, {1., 1., 1., 1., 1., 1., 1., 1.});
  uint64_t seed    = 163040003575ull;
  options_t o;
  if (argc < 2 || std::strcmp(argv[1], "all")) {
    oracle::rng_t rng(seed / 10);
    for (int32_t r = 0; r < rule::count; ++r) {
      o.enabled[r] = rng.chance(0.75);
    }
    for (int32_t s = 0; s < sub_rule::count; ++s) {
      o.sub_enabled[s] = rng.chance(0.75);
    }
    o.primal_only    = rng.chance(0.5);
    o.merge_integers = (merge_integers_t)rng.uniform(0, 2);
  }
  if (argc > 2 && !std::strcmp(argv[2], "nodoubleton")) { o.enabled[rule::doubleton] = false; }
  result_t r          = presolve(c.model, o);
  oracle::verdict_t v = oracle::check_result(c, o, r);
  std::printf("families on:");
  for (int32_t k = 0; k < rule::count; ++k) {
    if (o.enabled[k]) { std::printf(" %s", rule_name(k)); }
  }
  std::printf(" | primal_only %d | status %s rounds %d | findings:",
              (int)o.primal_only,
              status_name(r.status),
              r.rounds);
  for (int32_t k = 0; k < rule::count; ++k) {
    if (r.stats[k].findings) {
      std::printf(" %s %lld", rule_name(k), (long long)r.stats[k].findings);
    }
  }
  std::printf(" | reduced %d rows %d cols | oracle: %s\n",
              r.reduced.nrows,
              r.reduced.ncols,
              v.ok ? "ok" : v.message.c_str());
  for (int32_t i = 0; i < r.reduced.nrows; ++i) {
    std::printf("   row [%.17g, %.17g]:", r.reduced.row_lower[i], r.reduced.row_upper[i]);
    for (int64_t e = r.reduced.row_start[i]; e < r.reduced.row_start[i + 1]; ++e) {
      std::printf(" %.17g*x%d", r.reduced.value[e], r.postsolve.col_origin[r.reduced.col_index[e]]);
    }
    std::printf("\n");
  }
  for (int32_t j = 0; j < r.reduced.ncols; ++j) {
    std::printf("   col x%d [%.17g, %.17g] type %d\n",
                r.postsolve.col_origin[j],
                r.reduced.col_lower[j],
                r.reduced.col_upper[j],
                (int)r.reduced.col_type[j]);
  }
  for (const alias_record_t& a : r.postsolve.aliases) {
    std::printf("   alias x%d = %.17g * x%d + %.17g\n", a.col, a.scale, a.rep, a.offset);
  }
  return 0;
}
