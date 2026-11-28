#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""make_xfuzz.py <merged tools/gprs_fuzz.cpp> <out xfuzz.cpp>

The campaign tool of the merged tree with one more flag, --later: on top of the options of the
seed (variant) and of --switches, a seed draws the options that simple probing and the
parallel-row repair added, each at its ends, from a random stream of its own:
  kind 0..3  one later value alone
  kind 4..6  one later value and one value of switch_values (a pair across two works)
  kind 7..8  every later value with probability 0.25 and every switch value with 0.2
  kind 9     nothing
The drawn names are printed in the failure lines behind the switches. A line "later" counts,
per value, the models that ran with it and the oracle or structure failures among them, and
splits the failures into those whose drawn later values are all restrictions (a limit made
tighter, a rule made to do less) and those with a measurement value among them (a limit
switched off, the kept row of the base, the sides of unequal rows taken).
Every replacement must apply exactly once.
"""

import sys

src = open(sys.argv[1]).read()


def once(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old)
    src = src.replace(old, new)


once(
    """constexpr int32_t switch_count = sizeof(switch_values) / sizeof(switch_values[0]);
""",
    """constexpr int32_t switch_count = sizeof(switch_values) / sizeof(switch_values[0]);

// --later: the options of simple probing and of the parallel-row repair at their ends.
// loose: the value switches a limit off or is a measurement mode of the option's contract.
struct later_value_t {
  const char* name;
  bool loose;
  void (*set)(options_t&);
};

const later_value_t later_values[] = {
  {"alias_scale_limit_0", false, [](options_t& o) { o.alias_scale_limit = 0.; }},
  {"alias_scale_limit_1", false, [](options_t& o) { o.alias_scale_limit = 1.; }},
  {"alias_scale_limit_inf", true, [](options_t& o) { o.alias_scale_limit = inf; }},
  {"probing_balance_0", false, [](options_t& o) { o.probing_balance = 0.; }},
  {"probing_balance_2", true, [](options_t& o) { o.probing_balance = 2.; }},
  {"probing_slack_0", false, [](options_t& o) { o.probing_slack = 0.; }},
  {"probing_slack_inf", true, [](options_t& o) { o.probing_slack = inf; }},
  {"parallel_keep_smaller_index", true, [](options_t& o) { o.parallel_keep_larger = false; }},
  {"parallel_drift_share_0", false, [](options_t& o) { o.parallel_drift_share = 0.; }},
  {"parallel_drift_share_inf", true, [](options_t& o) { o.parallel_drift_share = inf; }},
  {"parallel_tolerance_share_0", false, [](options_t& o) { o.parallel_tolerance_share = 0.; }},
  {"parallel_tolerance_share_1", true, [](options_t& o) { o.parallel_tolerance_share = 1.; }},
  {"parallel_tolerance_share_inf", true, [](options_t& o) { o.parallel_tolerance_share = inf; }},
  {"parallel_side_share_0", false, [](options_t& o) { o.parallel_side_share = 0.; }},
  {"parallel_side_share_inf", true, [](options_t& o) { o.parallel_side_share = inf; }},
  {"parallel_unequal_sides", true, [](options_t& o) { o.parallel_unequal_sides = true; }},
  {"exact_parallel_rows", false, [](options_t& o) { o.near_parallel_rows = false; }},
  {"forcing_rounding_units_8_guard_11",
   false,
   [](options_t& o) {
     o.forcing_rounding_units = 8.;
     o.side_guard_scale       = 11.;
   }},
  {"forcing_rounding_units_0_guard_0.001",
   false,
   [](options_t& o) {
     o.forcing_rounding_units = 0.;
     o.side_guard_scale       = 0.001;
   }},
  // From here on: values that no contract names (negative, not a number), drawn by --bad only.
  {"alias_scale_limit_negative", true, [](options_t& o) { o.alias_scale_limit = -1.; }},
  {"alias_scale_limit_nan", true, [](options_t& o) { o.alias_scale_limit = std::nan(""); }},
  {"probing_balance_negative", true, [](options_t& o) { o.probing_balance = -1.; }},
  {"probing_balance_nan", true, [](options_t& o) { o.probing_balance = std::nan(""); }},
  {"probing_slack_negative", true, [](options_t& o) { o.probing_slack = -1.; }},
  {"probing_slack_nan", true, [](options_t& o) { o.probing_slack = std::nan(""); }},
  {"parallel_drift_share_negative", true, [](options_t& o) { o.parallel_drift_share = -1.; }},
  {"parallel_drift_share_nan", true, [](options_t& o) { o.parallel_drift_share = std::nan(""); }},
  {"parallel_tolerance_share_negative",
   true,
   [](options_t& o) { o.parallel_tolerance_share = -1.; }},
  {"parallel_tolerance_share_nan",
   true,
   [](options_t& o) { o.parallel_tolerance_share = std::nan(""); }},
  {"parallel_side_share_negative", true, [](options_t& o) { o.parallel_side_share = -1.; }},
  {"parallel_side_share_nan", true, [](options_t& o) { o.parallel_side_share = std::nan(""); }},
};
constexpr int32_t later_count = sizeof(later_values) / sizeof(later_values[0]);
constexpr int32_t bad_count   = 12;
bool later_bad                = false;

void draw_later(uint64_t seed, options_t& o, std::vector<uint8_t>& later, std::vector<uint8_t>& sw)
{
  oracle::rng_t rng(seed * 0x9fb21c651e98df25ull + 0x632be59bd9b4e019ull);
  later.assign(later_count, 0);
  sw.assign(switch_count, 0);
  int32_t kind = rng.uniform(0, 9);
  int32_t from = later_bad ? later_count - bad_count : 0;
  int32_t to   = later_bad ? later_count : later_count - bad_count;
  if (kind < 7) {
    later[rng.uniform(from, to - 1)] = 1;
    if (kind >= 4) { sw[rng.uniform(0, switch_count - 1)] = 1; }
  } else if (kind < 9) {
    for (int32_t k = from; k < to; ++k) {
      later[k] = rng.chance(0.25);
    }
    for (int32_t k = 0; k < switch_count; ++k) {
      sw[k] = rng.chance(0.2);
    }
  }
  for (int32_t k = 0; k < switch_count; ++k) {
    if (sw[k]) { switch_values[k].set(o); }
  }
  for (int32_t k = 0; k < later_count; ++k) {
    if (later[k]) { later_values[k].set(o); }
  }
}
""",
)

once(
    """  bool switches    = false;
""",
    """  bool switches    = false;
  bool later_flag  = false;
""",
)
once(
    """    if (!std::strcmp(argv[i], "--switches")) { switches = true; }
""",
    """    if (!std::strcmp(argv[i], "--switches")) { switches = true; }
    if (!std::strcmp(argv[i], "--later")) { later_flag = true; }
    if (!std::strcmp(argv[i], "--bad")) { later_flag = later_bad = true; }
""",
)
once(
    """  std::vector<uint8_t> drawn;
""",
    """  std::vector<uint8_t> drawn;
  std::vector<uint8_t> later_drawn, later_sw;
  int64_t later_models[later_count] = {}, later_failed[later_count] = {};
  int64_t later_any = 0, later_fail_tight = 0, later_fail_loose = 0, later_fail_none = 0;
""",
)
once(
    """      result_t result = presolve(c.model, options);
      // The drawn values, for the lines that report a failure.
      std::string with;
""",
    """      bool has_later = false, has_loose = false;
      std::string later_names;
      if (later_flag) {
        draw_later(seed, options, later_drawn, later_sw);
        if (!choices_in_range(options)) {
          std::fprintf(stderr, "seed %llu: drawn options out of range\\n", (unsigned long long)seed);
          return 3;
        }
        for (int32_t k = 0; k < switch_count; ++k) {
          if (later_sw[k]) { later_names += std::string(",") + switch_values[k].name; }
        }
        for (int32_t k = 0; k < later_count; ++k) {
          if (later_drawn[k]) {
            has_later = true;
            has_loose = has_loose || later_values[k].loose;
            later_names += std::string(",") + later_values[k].name;
            ++later_models[k];
          }
        }
        later_any += has_later;
      }
      result_t result = presolve(c.model, options);
      // The drawn values, for the lines that report a failure.
      std::string with;
      if (!later_names.empty()) { with = " later " + later_names.substr(1); }
""",
)
# Count failures by later value: an oracle failure (not outside the class) or a structure failure.
once(
    """      reduced += result.status == status_t::reduced || result.status == status_t::reduced_to_empty;
""",
    """      if (later_flag) {
        bool o_failed = !v.ok && v.message.find("outside the oracle class") == std::string::npos;
        if (o_failed || s_bad) {
          for (int32_t k = 0; k < later_count; ++k) {
            later_failed[k] += later_drawn[k];
          }
          ++(has_loose ? later_fail_loose : has_later ? later_fail_tight : later_fail_none);
        }
      }
      reduced += result.status == status_t::reduced || result.status == status_t::reduced_to_empty;
""",
)
once(
    """  // The verdict sides: the results of the profiles scale_pair and scale_chain with a reduced
""",
    """  if (later_flag) {
    std::printf("later models %lld failures: restrictions only %lld, with a measurement value "
                "%lld, no later value %lld |",
                (long long)later_any,
                (long long)later_fail_tight,
                (long long)later_fail_loose,
                (long long)later_fail_none);
    for (int32_t k = 0; k < later_count; ++k) {
      std::printf(" %s %lld %lld",
                  later_values[k].name,
                  (long long)later_models[k],
                  (long long)later_failed[k]);
    }
    std::printf("\\n");
  }
  // The verdict sides: the results of the profiles scale_pair and scale_chain with a reduced
""",
)
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])

# The verdict sides of the profile scale_pair, split by the drawn later values.
src = open(sys.argv[2]).read()
once(
    """      if (pairs) { judge(result, options, with.c_str(), false); }
""",
    """      if (pairs) {
        int64_t before = side_failed;
        judge(result, options, with.c_str(), false);
        if (later_flag && side_failed > before) {
          ++(has_loose ? later_sides_loose : has_later ? later_sides_tight : later_sides_none);
        }
      }
""",
)
once(
    """  int64_t later_any = 0, later_fail_tight = 0, later_fail_loose = 0, later_fail_none = 0;
""",
    """  int64_t later_any = 0, later_fail_tight = 0, later_fail_loose = 0, later_fail_none = 0;
  int64_t later_sides_tight = 0, later_sides_loose = 0, later_sides_none = 0;
""",
)
once(
    """    std::printf("\\n");
  }
  // The verdict sides: the results of the profiles scale_pair and scale_chain with a reduced
""",
    """    std::printf("\\n");
    std::printf("later_sides results of scale_pair with a failed side point: restrictions only "
                "%lld, with a measurement value %lld, no later value %lld\\n",
                (long long)later_sides_tight,
                (long long)later_sides_loose,
                (long long)later_sides_none);
  }
  // The verdict sides: the results of the profiles scale_pair and scale_chain with a reduced
""",
)
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], "with the split of the verdict sides")
