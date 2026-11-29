/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The table of option values that the campaign draws (tools/switch_values.hpp) and its rule:
// the table is append-only, a seed draws of the first 17 values what it drew when the table had
// only them, and every value sets an option to another value that the engine is right with.
// The last three tests hold the models of three values that are not in the table.

#include "../check/structure_check.hpp"
#include "../tools/option_flags.hpp"
#include "../tools/switch_values.hpp"
#include "harness.hpp"
#include "oracle.hpp"

#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <utility>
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

namespace {

struct column_t {
  double lower, upper;
  bool integer;
  double cost;
};

struct row_t {
  double lower, upper;
  std::vector<std::pair<int32_t, double>> entries;
};

model_t model_of(const std::vector<column_t>& cols, const std::vector<row_t>& rows)
{
  model_t m;
  m.ncols = cols.size();
  m.nrows = rows.size();
  for (const column_t& c : cols) {
    m.col_lower.push_back(c.lower);
    m.col_upper.push_back(c.upper);
    m.col_type.push_back(c.integer ? 1 : 0);
    m.cost.push_back(c.cost);
  }
  m.row_start.push_back(0);
  for (const row_t& r : rows) {
    m.row_lower.push_back(r.lower);
    m.row_upper.push_back(r.upper);
    for (const std::pair<int32_t, double>& e : r.entries) {
      m.col_index.push_back(e.first);
      m.value.push_back(e.second);
    }
    m.row_start.push_back(m.value.size());
  }
  return m;
}

// The one point of a reduced model without columns, postsolved, against the model.
point_check_t only_point(const model_t& m, const result_t& result)
{
  std::vector<double> none, back;
  result.postsolve.postsolve(none, back);
  return check_point(m, back);
}

const gprs_tools::switch_value_t& value_named(const char* name)
{
  return switch_value(gprs_tools::switch_index(name));
}

// The value is one that only --pin takes.
bool is_pinned_only(const char* name) { return gprs_tools::switch_index(name) >= switch_count; }

}  // namespace

// The three values that are not in the table although a campaign of them is clean
// (tools/switch_values.hpp): each with a model that the engine gets right at the defaults and
// wrong with the value. A test of them fails when the engine no longer has the defect that the
// value opens, and the value can then be appended.

// alias_scale_limit inf. 2^26 p + a x + 2^-26 y1 + 2^-29 y2 = 2^25 with x in
// [-(R - u), R - 4 u], u the rounding step below R and a = 2^25 / R: the two gaps of the row
// are zero, every term fits the size test of an offset (R a = 2^25), and the range of x,
// 2 R - 5 u, is no double and rounds up by u. The alias x = upper - range * p then puts x at
// -R for p = 1, u below its lower bound: 3.8e-6 with R = 2^35, 1.2e-4 with R = 2^40. At the
// default the row is left for the scale.
GPRS_TEST(switch_table_alias_scale_without_a_limit)
{
  GPRS_REQUIRE(is_pinned_only("alias_scale_limit_inf"));
  tolerances_t tol;
  for (double size : {0x1p35, 0x1p40}) {
    double step  = size - std::nextafter(size, 0.);
    double lower = -(size - step), upper = size - 4. * step;
    GPRS_REQUIRE(upper - lower == 2. * size - 4. * step);
    model_t m = model_of(
      {{0., 1., true, -1.}, {lower, upper, false, 0.}, {0., 1., true, 0.}, {-2., 0., true, 0.}},
      {{0x1p25, 0x1p25, {{0, 0x1p26}, {1, 0x1p25 / size}, {2, 0x1p-26}, {3, 0x1p-29}}}});
    GPRS_REQUIRE(well_formed(m));
    result_t right = presolve(m, options_t());
    GPRS_REQUIRE(right.status == status_t::reduced_to_empty);
    GPRS_CHECK_EQ(right.columns.probing_rows, 0);
    GPRS_CHECK_EQ(right.columns.probing_scale_refused, 1);
    GPRS_CHECK(point_feasible(only_point(m, right), tol));
    options_t o;
    value_named("alias_scale_limit_inf").set(o);
    result_t wrong = presolve(m, o);
    GPRS_REQUIRE(wrong.status == status_t::reduced_to_empty);
    GPRS_CHECK_EQ(wrong.columns.probing_rows, 1);
    point_check_t at = only_point(m, wrong);
    GPRS_CHECK_EQ(at.bound_violation, step);
    GPRS_CHECK(step > 3. * tol.feasibility);
    GPRS_CHECK(!point_feasible(at, tol));
  }
}

// parallel_tolerance_share 0.95. 2 p + x1 + x2 = 2 next to 2 p + x1 + x2 >= 2 + 9.2e-7, with
// x1 in [0, 1 - 9.5e-7]: the model stack_c of the catalogue of numerical defects (B6) with its
// crossing between 0.9 and 0.95 of the tolerance. The default leaves the pair, and the one
// point of the result is 9.2e-7 off the second row. With 0.95 the pair is closed onto the
// equation, simple probing takes the equation with its gap of 9.5e-7, and the point is
// 1.87e-6 off.
GPRS_TEST(switch_table_tolerance_share_above_the_default)
{
  GPRS_REQUIRE(is_pinned_only("parallel_tolerance_share_0.95"));
  tolerances_t tol;
  const double crossing = 9.2e-7;
  model_t m             = model_of(
    {{0., 1., true, 1.}, {0., 1. - 9.5e-7, false, 0.25}, {0., 1., true, 0.125}},
    {{2., 2., {{0, 2.}, {1, 1.}, {2, 1.}}}, {2. + crossing, inf, {{0, 2.}, {1, 1.}, {2, 1.}}}});
  GPRS_REQUIRE(well_formed(m));
  result_t right = presolve(m, options_t());
  GPRS_REQUIRE(right.status == status_t::reduced_to_empty);
  point_check_t at = only_point(m, right);
  GPRS_CHECK(point_feasible(at, tol));
  GPRS_CHECK(at.row_violation > 0.99 * crossing && at.row_violation < 1.01 * crossing);
  options_t o;
  value_named("parallel_tolerance_share_0.95").set(o);
  result_t wrong = presolve(m, o);
  GPRS_REQUIRE(wrong.status == status_t::reduced_to_empty);
  GPRS_CHECK(wrong.columns.probing_rows > 0);
  at = only_point(m, wrong);
  GPRS_CHECK(!point_feasible(at, tol));
  GPRS_CHECK(at.row_violation > 1.86e-6 && at.row_violation < 1.88e-6);
}

// parallel_drift_share 0. The model reg1 of results/stage1c/attack_extreme_seeds/part5 (A4 of
// the catalogue): 3 x0 - 2 x1 = -1 next to -3 x0 + 2 (1 + 2^-38) x1 + 2^-8 x2 = 1, x1 binary
// and x2 an integer in [-1, 0]. At the default the equation is subtracted from the row that is
// parallel to it up to x2. With 0 the cores are no multiples as stored, the pair is left, the
// doubleton equations take it, and the optimum -1 becomes 4.
GPRS_TEST(switch_table_drift_share_of_zero)
{
  GPRS_REQUIRE(is_pinned_only("parallel_drift_share_0"));
  model_t m = model_of(
    {{-10., 10., false, 3.}, {0., 1., true, 3.}, {-1., 0., true, 0.}},
    {{-1., -1., {{0, 3.}, {1, -2.}}}, {1., 1., {{0, -3.}, {1, 2. * (1. + 0x1p-38)}, {2, 0x1p-8}}}});
  GPRS_REQUIRE(well_formed(m));
  oracle::case_t c = oracle::make_case(m, {}, {});
  options_t o;
  result_t right = presolve(m, o);
  GPRS_CHECK(oracle::check_result(c, o, right).ok);
  GPRS_CHECK_EQ(right.postsolve.row_additions.size(), 1u);
  value_named("parallel_drift_share_0").set(o);
  result_t wrong      = presolve(m, o);
  oracle::verdict_t v = oracle::check_result(c, o, wrong);
  GPRS_CHECK(!v.ok);
  GPRS_CHECK_EQ(v.message, std::string("the reduced optimum is 4., the base optimum -1."));
  GPRS_CHECK_EQ(wrong.postsolve.row_additions.size(), 0u);
}

// The positions of the switches of the numerical repair that are not the default. For the low
// part of the offset (S0) and the three switches of M1 that is the engine before the switch.
// For the band of M3 it is the position of the repair, rounding: the default of the band is
// held at the engine before it until milestone M2 is merged (options_t::implied_band). Each is
// a value that only --pin takes, since the engine with it is wrong on a model that the default
// gets right, and it sets its own option to that position and no other option. The four of S0
// and M1 together are the engine before the repair, for which the band needs no value.
GPRS_TEST(switch_table_other_positions_of_the_repair_are_pinned_only)
{
  const char* const before[] = {"offset_low_dropped",
                                "singleton_rounding_column",
                                "column_crossing_column_tolerance",
                                "rest_error_with_own_term"};
  for (const char* name : before) {
    GPRS_REQUIRE(gprs_tools::switch_index(name) >= 0);
    GPRS_CHECK(is_pinned_only(name));
  }
  GPRS_REQUIRE(gprs_tools::switch_index("implied_band_rounding") >= 0);
  GPRS_CHECK(is_pinned_only("implied_band_rounding"));
  // The value of the band stands where implied_band_tolerance_share stood while rounding was
  // the default (until commit 15ae1c320), between the values of M1 and of S0: no index of
  // another value moved. The old name is no value, since the tolerance share is the default.
  GPRS_CHECK_EQ(gprs_tools::switch_index("implied_band_rounding"),
                gprs_tools::switch_index("rest_error_with_own_term") + 1);
  GPRS_CHECK_EQ(gprs_tools::switch_index("offset_low_dropped"),
                gprs_tools::switch_index("implied_band_rounding") + 1);
  GPRS_CHECK_EQ(gprs_tools::switch_index("implied_band_tolerance_share"), -1);
  GPRS_CHECK(options_t().implied_band == implied_band_t::tolerance_share);

  options_t o;
  value_named("offset_low_dropped").set(o);
  GPRS_CHECK(o.offset_low == offset_low_t::dropped);
  o.offset_low = offset_low_t::returned;
  value_named("singleton_rounding_column").set(o);
  GPRS_CHECK(o.singleton_rounding == singleton_rounding_t::column);
  o.singleton_rounding = singleton_rounding_t::row;
  value_named("column_crossing_column_tolerance").set(o);
  GPRS_CHECK(o.column_crossing == column_crossing_t::column_tolerance);
  o.column_crossing = column_crossing_t::row_judges;
  value_named("rest_error_with_own_term").set(o);
  GPRS_CHECK(o.rest_error == rest_error_t::with_own_term);
  o.rest_error = rest_error_t::rest_only;
  GPRS_CHECK(written(o) == written(options_t()));
  // The pinned value of the band sets the position of the repair and nothing else.
  value_named("implied_band_rounding").set(o);
  GPRS_CHECK(o.implied_band == implied_band_t::rounding);
  GPRS_CHECK(written(o) != written(options_t()));
  options_t rounding;
  rounding.implied_band = implied_band_t::rounding;
  GPRS_CHECK(written(o) == written(rounding));
  o.implied_band = implied_band_t::tolerance_share;
  GPRS_CHECK(written(o) == written(options_t()));

  // The four values of S0 and M1 together: every switch of the repair is in the position of
  // the engine before it.
  options_t all;
  for (const char* name : before) {
    value_named(name).set(all);
  }
  GPRS_CHECK(all.offset_low == offset_low_t::dropped &&
             all.singleton_rounding == singleton_rounding_t::column &&
             all.column_crossing == column_crossing_t::column_tolerance &&
             all.rest_error == rest_error_t::with_own_term &&
             all.implied_band == implied_band_t::tolerance_share);

  // The draw of --switches reaches none of the five, whatever the seed is: it leaves every
  // switch of the repair at its default.
  for (uint64_t seed = 1; seed <= 2000; ++seed) {
    options_t drawn_options;
    std::vector<uint8_t> drawn;
    gprs_tools::draw_switches(seed, switch_count, drawn_options, drawn);
    GPRS_CHECK(drawn_options.offset_low == offset_low_t::returned &&
               drawn_options.singleton_rounding == singleton_rounding_t::row &&
               drawn_options.column_crossing == column_crossing_t::row_judges &&
               drawn_options.rest_error == rest_error_t::rest_only &&
               drawn_options.implied_band == implied_band_t::tolerance_share);
  }
}

// The flags of tools/option_flags.hpp for the five switches of the numerical repair: each name
// of a flag sets its option to the position of that name, from either position, and changes no
// other option; a word that is no name of the flag and a flag without a value are refused and
// leave the options as they were. For the band the flag is the way of gprs_presolve,
// gprs_quality, gprs_numeric and the check tool to the position of the repair while its default
// is held (options_t::implied_band): a parser that takes --implied-band rounding and sets
// nothing runs the default under the name of the repair, and no other test reads the parser
// (the wrong trees v_flag_ignored and v_flag_rounding_ignored of the check of the hold,
// results/numeric/m1m3_hold_review).
GPRS_TEST(switch_flags_of_the_repair_set_the_position_they_name)
{
  struct flag_t {
    const char* flag;
    const char* names[2];
    int (*get)(const options_t&);
    void (*put)(options_t&, int);
  };
  const flag_t flags[] = {
    {"--offset-low",
     {"returned", "dropped"},
     [](const options_t& o) { return (int)o.offset_low; },
     [](options_t& o, int v) { o.offset_low = (offset_low_t)v; }},
    {"--singleton-rounding",
     {"row", "column"},
     [](const options_t& o) { return (int)o.singleton_rounding; },
     [](options_t& o, int v) { o.singleton_rounding = (singleton_rounding_t)v; }},
    {"--column-crossing",
     {"row-judges", "column-tolerance"},
     [](const options_t& o) { return (int)o.column_crossing; },
     [](options_t& o, int v) { o.column_crossing = (column_crossing_t)v; }},
    {"--rest-error",
     {"rest-only", "with-own-term"},
     [](const options_t& o) { return (int)o.rest_error; },
     [](options_t& o, int v) { o.rest_error = (rest_error_t)v; }},
    {"--implied-band",
     {"rounding", "tolerance-share"},
     [](const options_t& o) { return (int)o.implied_band; },
     [](options_t& o, int v) { o.implied_band = (implied_band_t)v; }},
  };
  // What take_switch returns for the flag with that value (none: the flag is the last word),
  // and the index it leaves.
  auto take = [](const char* flag, const char* value, options_t& o) {
    std::string words[2] = {flag, value ? value : ""};
    char* argv[2]        = {&words[0][0], &words[1][0]};
    int i                = 0;
    int taken            = gprs_tools::take_switch(value ? 2 : 1, argv, i, o);
    return std::make_pair(taken, i);
  };
  for (const flag_t& f : flags) {
    for (int value = 0; value < 2; ++value) {
      for (int start = 0; start < 2; ++start) {
        options_t o;
        f.put(o, start);
        std::pair<int, int> taken = take(f.flag, f.names[value], o);
        GPRS_CHECK_EQ(taken.first, 1);
        GPRS_CHECK_EQ(taken.second, 1);
        GPRS_CHECK_EQ(f.get(o), value);
        options_t expected;
        f.put(expected, value);
        GPRS_CHECK(written(o) == written(expected));
      }
    }
    for (int start = 0; start < 2; ++start) {
      options_t o;
      f.put(o, start);
      std::string before = written(o);
      GPRS_CHECK_EQ(take(f.flag, "no-such-name", o).first, -1);
      GPRS_CHECK_EQ(take(f.flag, nullptr, o).first, -1);
      GPRS_CHECK(written(o) == before);
    }
  }
  // The two names of the band, as the enum and as the tools write the options of a run.
  options_t band;
  GPRS_CHECK_EQ(take("--implied-band", "rounding", band).first, 1);
  GPRS_CHECK(band.implied_band == implied_band_t::rounding);
  GPRS_CHECK(written(band).find("\"implied_band\": \"rounding\"") != std::string::npos);
  GPRS_CHECK_EQ(take("--implied-band", "tolerance-share", band).first, 1);
  GPRS_CHECK(band.implied_band == implied_band_t::tolerance_share);
  GPRS_CHECK(written(band).find("\"implied_band\": \"tolerance-share\"") != std::string::npos);
}
