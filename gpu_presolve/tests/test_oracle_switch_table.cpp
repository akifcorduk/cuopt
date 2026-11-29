/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The table of option values that the campaign draws (tools/switch_values.hpp) and its rule:
// the table is append-only, a seed draws of the first 17 values what it drew when the table had
// only them, and every value sets an option to another value that the engine is right with.

#include "../check/structure_check.hpp"
#include "../tools/option_flags.hpp"
#include "../tools/switch_values.hpp"
#include "harness.hpp"
#include "oracle.hpp"

#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace gprs;
using gprs_tools::pinned_only_count;
using gprs_tools::switch_count;
using gprs_tools::switch_value;
using gprs_tools::switch_values;

namespace {

// The table as it was until commit 20f600536, in its order.
const char* const first_names[] = {"no_dual_integer_pivots",
                                   "primal_projections",
                                   "growth_ratio_continuous",
                                   "growth_ratio_integer_exempt",
                                   "zero_cost_one_sided",
                                   "zero_cost_whole_row",
                                   "order_largest_pivot",
                                   "order_zero_cost_first",
                                   "order_single_pass",
                                   "interval_start_upper",
                                   "interval_start_nearest_zero",
                                   "interval_start_middle",
                                   "interval_order_descending",
                                   "forcing_rounding_units_0",
                                   "side_guard_scale_0.01",
                                   "side_guard_scale_8",
                                   "singleton_cols_early"};
constexpr int32_t first_count   = 17;

// The draw of tools/gprs_fuzz.cpp of commit 20f600536, whose table had those 17 values.
std::vector<uint8_t> first_draw(uint64_t seed)
{
  oracle::rng_t rng(seed * 0xd6e8feb86659fd93ull + 0x2545f4914f6cdd1dull);
  std::vector<uint8_t> drawn(first_count, 0);
  int32_t kind = rng.uniform(0, 9);
  if (kind < 6) {
    drawn[rng.uniform(0, first_count - 1)] = 1;
  } else if (kind < 9) {
    for (int32_t k = 0; k < first_count; ++k) {
      drawn[k] = rng.chance(0.3);
    }
  }
  return drawn;
}

// The names that the seed draws from the first `length` values, separated by commas.
std::string drawn_names(uint64_t seed, int32_t length)
{
  options_t o;
  std::vector<uint8_t> drawn;
  gprs_tools::draw_switches(seed, length, o, drawn);
  std::string names;
  for (int32_t k = 0; k < switch_count; ++k) {
    if (drawn[k]) { names += std::string(names.empty() ? "" : ",") + switch_values[k].name; }
  }
  return names;
}

// The options that decide a result, as the tools write them.
std::string written(const options_t& o)
{
  std::FILE* file = std::tmpfile();
  if (!file) { return ""; }
  gprs_tools::write_options(file, o);
  long size = std::ftell(file);
  std::rewind(file);
  std::string text(size, ' ');
  size_t read = std::fread(&text[0], 1, size, file);
  std::fclose(file);
  return read == (size_t)size ? text : "";
}

}  // namespace

// No entry of the table is removed, moved or renamed: the first 17 are those of commit
// 20f600536, and every length that the table has had is still a prefix of it.
GPRS_TEST(switch_table_is_append_only)
{
  GPRS_REQUIRE(switch_count >= first_count);
  for (int32_t k = 0; k < first_count; ++k) {
    GPRS_CHECK_EQ(std::string(switch_values[k].name), std::string(first_names[k]));
  }
  int32_t before = 0;
  for (int32_t length : gprs_tools::switch_table_lengths) {
    GPRS_CHECK(length > before);
    GPRS_CHECK(gprs_tools::is_table_length(length));
    before = length;
  }
  GPRS_CHECK_EQ(gprs_tools::switch_table_lengths[0], first_count);
  GPRS_CHECK_EQ(before, switch_count);
  GPRS_CHECK(!gprs_tools::is_table_length(0));
  GPRS_CHECK(!gprs_tools::is_table_length(first_count + 1) || switch_count == first_count + 1);
}

// A seed draws of the first 17 values what the tool of commit 20f600536 drew, from the first 17
// alone (--table 17) and from the whole table; from the first 17 alone it draws nothing else.
GPRS_TEST(switch_table_keeps_the_draw_of_the_first_values)
{
  options_t o;
  std::vector<uint8_t> drawn;
  int64_t with_first = 0;
  for (uint64_t base : {0ull, 1000000000ull, 2000000000000ull, 0xfffffffffff00000ull}) {
    for (uint64_t seed = base; seed < base + 50000; ++seed) {
      std::vector<uint8_t> before = first_draw(seed);
      for (int32_t length : gprs_tools::switch_table_lengths) {
        gprs_tools::draw_switches(seed, length, o, drawn);
        GPRS_REQUIRE(drawn.size() == (size_t)(switch_count + pinned_only_count));
        bool same = true;
        for (int32_t k = 0; k < first_count; ++k) {
          same = same && drawn[k] == before[k];
        }
        for (int32_t k = length; k < switch_count + pinned_only_count; ++k) {
          same = same && drawn[k] == 0;
        }
        GPRS_REQUIRE(same);
      }
      for (int32_t k = 0; k < first_count; ++k) {
        with_first += before[k];
      }
    }
  }
  // 0.6 / 17 + 0.3 * 0.3 of 200,000 seeds per value.
  GPRS_CHECK(with_first > 17 * 24000 && with_first < 17 * 26000);
}

// The seeds of the stored node campaign results/stage1c/campaign/s1c_m1sw_sw1, whose failure
// lines name what the tool drew when the table had 17 values (engine commit 5611b07df).
GPRS_TEST(switch_table_keeps_the_draws_of_a_stored_campaign)
{
  struct stored_t {
    uint64_t seed;
    const char* names;
  };
  const stored_t stored[] = {
    {2000441508493ull, "interval_order_descending"},
    {2000288957215ull,
     "no_dual_integer_pivots,primal_projections,growth_ratio_continuous,zero_cost_whole_row,"
     "order_zero_cost_first,interval_start_upper,interval_order_descending,"
     "forcing_rounding_units_0,side_guard_scale_0.01"},
    {2000221017098ull, ""},
    {2000282741238ull, "order_zero_cost_first"},
    {2000219054768ull, ""},
    {2000290657558ull,
     "growth_ratio_continuous,growth_ratio_integer_exempt,interval_start_upper,"
     "interval_order_descending,singleton_cols_early"},
    {2000046240541ull, "interval_order_descending"},
    {2000054779158ull, "primal_projections"},
    {2000078578158ull,
     "no_dual_integer_pivots,growth_ratio_continuous,interval_order_descending,"
     "forcing_rounding_units_0,side_guard_scale_8"},
    {2000143400775ull, "growth_ratio_continuous"},
  };
  for (const stored_t& s : stored) {
    GPRS_CHECK_EQ(drawn_names(s.seed, first_count), std::string(s.names));
    // The whole table adds values behind the first 17 and changes none of them.
    std::string whole = drawn_names(s.seed, switch_count);
    std::string names = s.names;
    GPRS_CHECK(whole.compare(0, names.size(), names) == 0);
    GPRS_CHECK(whole.size() == names.size() || names.empty() || whole[names.size()] == ',');
  }
}

// How the seeds divide: six in ten one of the first values alone, three in ten each value of
// the table with probability 0.3, and of the last one in ten six in ten one later value alone,
// three in ten each later value with probability 0.3, one in ten no value. Every value is drawn
// alone.
GPRS_TEST(switch_table_shares_of_the_draw)
{
  if (switch_count == first_count) { return; }
  constexpr int64_t seeds = 400000;
  options_t o;
  std::vector<uint8_t> drawn;
  std::vector<int64_t> alone(switch_count, 0), among(switch_count, 0);
  int64_t one_first = 0, with_both = 0, later_only = 0, none = 0;
  for (uint64_t seed = 7000000000ull; seed < 7000000000ull + seeds; ++seed) {
    gprs_tools::draw_switches(seed, switch_count, o, drawn);
    int32_t firsts = 0, laters = 0, last = -1;
    for (int32_t k = 0; k < switch_count; ++k) {
      if (!drawn[k]) { continue; }
      ++(k < first_count ? firsts : laters);
      last = k;
    }
    if (firsts + laters == 1) {
      ++alone[last];
    } else {
      for (int32_t k = 0; k < switch_count; ++k) {
        among[k] += drawn[k];
      }
    }
    one_first += firsts == 1 && laters == 0;
    with_both += firsts > 0 && laters > 0;
    later_only += firsts == 0 && laters > 0;
    none += firsts + laters == 0;
  }
  auto near = [](int64_t count, double share) {
    return std::fabs((double)count / (double)seeds - share) < 0.004;
  };
  // 0.6, and the seeds of the three in ten that draw one first value and no other.
  GPRS_CHECK(near(one_first, 0.6 + 0.3 * 17 * 0.3 * std::pow(0.7, switch_count - 1)));
  double no_later = std::pow(0.7, switch_count - first_count);
  GPRS_CHECK(near(with_both, 0.3 * (1. - std::pow(0.7, first_count)) * (1. - no_later)));
  GPRS_CHECK(near(later_only, 0.06 + (0.03 + 0.3 * std::pow(0.7, first_count)) * (1. - no_later)));
  GPRS_CHECK(near(none, 0.01 + 0.03 * no_later + 0.3 * std::pow(0.7, switch_count)));
  for (int32_t k = 0; k < switch_count; ++k) {
    int32_t group = k < first_count ? first_count : switch_count - first_count;
    double share  = (k < first_count ? 0.6 : 0.06) / group;
    GPRS_CHECK(alone[k] > 0.8 * share * seeds && alone[k] < 1.3 * share * seeds);
    GPRS_CHECK(among[k] > 0.25 * 0.3 * seeds && among[k] < 0.35 * 0.3 * seeds);
  }
}

// A name is one word, since the line "switches" of the tool is read word by word, and names
// one value: of the table, or of the values for measurements that only --pin takes.
GPRS_TEST(switch_table_names)
{
  std::set<std::string> names;
  for (int32_t k = 0; k < switch_count + pinned_only_count; ++k) {
    std::string name = switch_value(k).name;
    GPRS_CHECK(!name.empty() && name.find_first_of(" \t,|") == std::string::npos);
    GPRS_CHECK(names.insert(name).second);
    GPRS_CHECK_EQ(gprs_tools::switch_index(name.c_str()), k);
  }
  GPRS_CHECK_EQ(gprs_tools::switch_index("no_such_value"), -1);
}

// Every value changes an option that decides a result and keeps the options inside the ranges
// of the contract (choices_in_range); set a second time it changes nothing.
GPRS_TEST(switch_table_values_set_another_value)
{
  std::string defaults = written(options_t());
  GPRS_REQUIRE(!defaults.empty());
  std::set<std::string> seen;
  for (int32_t k = 0; k < switch_count + pinned_only_count; ++k) {
    options_t o;
    switch_value(k).set(o);
    std::string text = written(o);
    GPRS_CHECK(text != defaults);
    GPRS_CHECK(choices_in_range(o));
    // No two values are one setting.
    GPRS_CHECK(seen.insert(text).second);
    switch_value(k).set(o);
    GPRS_CHECK(written(o) == text);
  }
}

// The values that --switches draws leave the engine right: each of them, alone, on generated
// models with the structure that its option acts on, judged by the oracle and the structure
// check. (The campaign runs the same on millions of models; this holds a value that fails at
// once out of the table.)
GPRS_TEST(switch_table_values_on_generated_models)
{
  oracle::generator_options_t probing;
  probing.p_probing_row    = 0.7;
  probing.max_probing_rows = 3;
  oracle::generator_options_t parallel;
  parallel.p_parallel_row   = 0.5;
  parallel.p_parallel_scale = 0.8;
  parallel.p_scaled         = 0.;
  parallel.p_equation       = 0.3;
  parallel.p_ranged_row     = 0.3;
  parallel.max_rows         = 7;
  int64_t changed           = 0;
  for (int32_t k = first_count; k < switch_count; ++k) {
    bool of_probing = std::string(switch_values[k].name).find("parallel") == std::string::npos;
    for (uint64_t seed = 1; seed <= 400; ++seed) {
      oracle::case_t c = oracle::generate(seed * 7919 + k, of_probing ? probing : parallel);
      options_t o;
      switch_values[k].set(o);
      result_t result = presolve(c.model, o);
      changed += result.hash != presolve(c.model, options_t()).hash;
      oracle::verdict_t v = oracle::check_result(c, o, result);
      bool outside        = v.message.find("outside the oracle class") != std::string::npos;
      GPRS_CHECK(v.ok || outside);
      if (!gprs_check::carries_model(result.status)) { continue; }
      gprs_check::structure_report_t s = gprs_check::structure_check(c.model, result, o);
      GPRS_CHECK(s.stack_error.empty() && s.row_failures == 0 && s.kept_failures == 0 &&
                 s.bound_failures == 0 && s.postsolve_failures == 0);
    }
  }
  // The values are not all without an effect on these models.
  GPRS_CHECK(changed > 0);
}
