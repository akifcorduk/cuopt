#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""make_xdriver.py <sp_driver.cpp of the validity review> <out x_driver.cpp>

The exact driver of the simple-probing review with another table of option sets: the options
of the three works next to each other. The protocol (M, C, R, Q, P, E; RES, SC, RM, RC, RR, AL,
PS, CR, END) is unchanged, so the judges of that review read its output. The structure check is
called with the options (the overload of the switches).
"""

import sys

src = open(sys.argv[1]).read()
a = src.index("std::vector<option_set_t> option_sets()")
b = src.index("bool carries(status_t s)")
table = r"""std::vector<option_set_t> option_sets()
{
  std::vector<option_set_t> sets;
  auto add = [&](const char* name, void (*change)(options_t&)) {
    options_t o;
    change(o);
    sets.push_back({name, o});
  };
  add("default", [](options_t&) {});
  add("primal", [](options_t& o) { o.primal_only = true; });
  // The merged engine as each later work alone.
  add("nopar", [](options_t& o) { o.enabled[rule::parallel_rows] = false; });
  add("nosp", [](options_t& o) { o.enabled[rule::simple_probing] = false; });
  add("neither", [](options_t& o) {
    o.enabled[rule::parallel_rows]  = false;
    o.enabled[rule::simple_probing] = false;
  });
  // The two rules alone, and with the row rules and the doubleton equations.
  add("spar", [](options_t& o) {
    o.enabled.fill(false);
    o.enabled[rule::simple_probing] = true;
    o.enabled[rule::parallel_rows]  = true;
  });
  add("spar_p", [](options_t& o) {
    o.enabled.fill(false);
    o.enabled[rule::simple_probing] = true;
    o.enabled[rule::parallel_rows]  = true;
    o.primal_only                   = true;
  });
  add("spardbl", [](options_t& o) {
    o.enabled.fill(false);
    o.enabled[rule::simple_probing] = true;
    o.enabled[rule::parallel_rows]  = true;
    o.enabled[rule::doubleton]      = true;
    o.enabled[rule::row_rules]      = true;
  });
  // Simple probing next to the choices of the switches.
  add("early", [](options_t& o) { o.singleton_cols_early = true; });
  add("early_p", [](options_t& o) {
    o.singleton_cols_early = true;
    o.primal_only          = true;
  });
  add("pproj", [](options_t& o) {
    o.primal_only        = true;
    o.primal_projections = true;
  });
  add("pproj_zc", [](options_t& o) {
    o.primal_only         = true;
    o.primal_projections  = true;
    o.zero_cost_one_sided = true;
    o.zero_cost_whole_row = true;
  });
  add("nodip", [](options_t& o) { o.dual_integer_pivots = false; });
  add("zc", [](options_t& o) {
    o.zero_cost_one_sided = true;
    o.zero_cost_whole_row = true;
  });
  add("zcfirst", [](options_t& o) {
    o.singleton_order     = singleton_order_t::zero_cost_first;
    o.zero_cost_one_sided = true;
    o.interval_start      = interval_start_t::upper;
    o.interval_order      = interval_order_t::descending;
  });
  add("ends_lo", [](options_t& o) {
    o.forcing_rounding_units = 0.;
    o.side_guard_scale       = 0.001;
    o.growth_ratio           = growth_ratio_t::continuous_columns;
  });
  add("ends_hi", [](options_t& o) {
    o.forcing_rounding_units = 8.;
    o.side_guard_scale       = 11.;
    o.growth_ratio           = growth_ratio_t::integer_pivot_exempt;
    o.singleton_order        = singleton_order_t::largest_pivot;
  });
  // The limits of the parallel rows and the settings of simple probing at their ends.
  add("tight", [](options_t& o) {
    o.parallel_drift_share     = 0.;
    o.parallel_tolerance_share = 0.;
    o.parallel_side_share      = 0.;
    o.probing_slack            = 0.;
    o.probing_balance          = 0.;
  });
  add("tight_zc", [](options_t& o) {
    o.parallel_drift_share     = 0.;
    o.parallel_tolerance_share = 0.;
    o.parallel_side_share      = 0.;
    o.probing_slack            = 0.;
    o.zero_cost_one_sided      = true;
    o.zero_cost_whole_row      = true;
    o.singleton_cols_early     = true;
  });
  add("share1", [](options_t& o) { o.parallel_tolerance_share = 1.; });
  add("bal2", [](options_t& o) { o.probing_balance = 2.; });
  add("scale_inf", [](options_t& o) { o.alias_scale_limit = inf; });
  add("exactpar", [](options_t& o) { o.near_parallel_rows = false; });
  // Measurement modes.
  add("uneq", [](options_t& o) { o.parallel_unequal_sides = true; });
  add("uneq_zc", [](options_t& o) {
    o.parallel_unequal_sides = true;
    o.zero_cost_one_sided    = true;
    o.zero_cost_whole_row    = true;
  });
  add("ksi", [](options_t& o) { o.parallel_keep_larger = false; });
  add("prbase", [](options_t& o) {
    o.parallel_keep_larger     = false;
    o.parallel_drift_share     = inf;
    o.parallel_tolerance_share = inf;
    o.parallel_side_share      = inf;
    o.parallel_unequal_sides   = true;
  });
  add("loose", [](options_t& o) {
    o.parallel_drift_share     = inf;
    o.parallel_tolerance_share = inf;
    o.parallel_side_share      = inf;
    o.probing_slack            = inf;
    o.probing_balance          = 2.;
    o.alias_scale_limit        = inf;
  });
  for (const option_set_t& s : sets) {
    if (!choices_in_range(s.options)) {
      std::fprintf(stderr, "option set %s is out of range\n", s.name);
      std::exit(3);
    }
  }
  return sets;
}

"""
src = src[:a] + table + src[b:]
old = "gprs_check::structure_check(m, r, set.options.primal_only);"
assert src.count(old) == 1
src = src.replace(old, "gprs_check::structure_check(m, r, set.options);")
# The fixed-point second presolve, printed in the RES line behind the fields the parser reads.
old = """        std::printf("RES %lld %s %s fp %d dual %lld sp %lld pa %lld pn %lld da %lld\\n","""
assert src.count(old) == 1
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
