/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The other values of the options that tools/gprs_fuzz.cpp draws with --switches and sets with
// --pin, and the draw. In a header of its own so that tests/test_oracle_switch_table.cpp holds the
// table to its rule.
//
// The rule of the table: it is append-only, in groups. A stored seed keeps what it drew of the
// values that existed when it ran, and the tool with --table <n> draws from the first n values
// alone, as the tool did when the table had n values (n is a length of switch_table_lengths).
// No entry is removed, moved or renamed; an append adds its values at the end and the new
// length to switch_table_lengths.
//
// The draw (draw_switches), from a random stream of the seed that nothing else reads. For the
// first group, the 17 choices of the singleton-column rules: six seeds in ten give one value of
// the group, three give each value of the table from the group on with probability 0.3, one
// leaves the group at the defaults. That seed in ten goes to the next group with the same
// split: six in ten of them (0.06 of all seeds) give one value of that group and nothing else,
// three in ten each value from that group on with probability 0.3, one in ten goes on to the
// group after it, or keeps the defaults when there is none. The draw of a group reads the
// length of that group and of none behind it, and a later group reads the stream where the
// groups before it read nothing: that is why an append leaves every earlier draw as it is.
// With the two groups of today: of 100 seeds, 60 have one of the 17 first values alone, 30 have
// each value of the table with probability 0.3, 6 have one of the later values alone, 3 have
// each later value with probability 0.3 and none of the first 17, and 1 keeps the defaults.
//
// What may be appended: a value with which the engine is right on every model that the
// generator draws, with and without the skew options of the campaign tool, and for which no
// model is known that the engine gets right at the defaults and wrong with the value. A value
// in doubt stays out: it can be appended later, and an entry cannot be removed.
// A limit below its default is no such value by that alone. It leaves reductions of its own
// rule undone, and the rows that the rule leaves go to the other rules, which are right only as
// far as the catalogue of numerical defects says (parallel_drift_share 0, below). A value above
// a default opens what the default closes and needs a model-free reason, which neither of the
// two that were tried has (alias_scale_limit inf, parallel_tolerance_share 0.95).
// The values of the nine options of simple probing and of the parallel rows that are not in
// the table, and why (the runs are in results/stage1c/campaign/s1c_switch_table_mac and, for
// the review of the table, s1c_switch_table_attack, whose directory models holds the model
// files that are named here without a test):
//   alias_scale_limit 2 and 1e8, probing_balance 2: valid, and drawn by variant() of
//     tools/gprs_fuzz.cpp from the seed itself on three seeds in eight, with and without
//     --switches. They stay there: in the table they would be new options of an old seed.
//   alias_scale_limit inf: not valid. The scale of an alias is the range of its column, one
//     rounded difference of two bounds, and no other test bounds it: the size test of the
//     offset (offset_fits in rules_simple_probing.cpp) holds a bound times the largest
//     coefficient of the column to 1e8, so a column with small coefficients passes it with a
//     range whose rounding is above the tolerance. 2^26 p + 2^-10 x + 2^-26 y1 + 2^-29 y2 =
//     2^25 with x in [-(2^35 - 2^-18), 2^35 - 2^-16]: the range rounds up by 2^-18, and with
//     p = 1 the alias puts x 3.8e-6 below its lower bound, 1.2e-4 with bounds of 2^40 (test
//     switch_table_alias_scale_without_a_limit; models scale_range_2p36 and scale_range_2p41).
//     No generated model reaches that rounding: a probing row counts a huge bound as an open
//     end, and the widest range that --probing-wide draws is 2e7, which the 1e8 of variant()
//     passes as well. With --probing-wide the value adds 8 wrong results in 13.5 million
//     models to the 133 of the defaults, through the row rules on a row that an alias gave a
//     coefficient of 1e7 (seed 330000026116, profile bounded_continuous: the optimum
//     9,999,983 becomes -26).
//   probing_balance above 2: no reduction that 2 does not make. The balance is the difference
//     of the two gaps (rules_simple_probing.cpp, collect and gaps), and each forcing test holds
//     its gap, with its error bound, to one tolerance. The results are those of 2 only where
//     no budget ends a call: a row that passes the balance test is scanned for its binaries on
//     the budget of the family, so with the tiny budgets of option variant 8 a call stops
//     earlier (62 of 1,300,000 generated models with probing rows differ with inf, 2 with 1e4,
//     none with 10; every one on variant 8, none fails the oracle).
//   probing_slack inf: not valid, it is the rule without its slack test. 2 p + x1 + x2 +
//     1e19 f1 - 1e19 f2 = 2 + 5e-13 with f1 = f2 = 1 fixed and two rows that hold x1 with 5e7:
//     the error bound of the activity lets the gap pass, and the optimum -1 becomes 0 (the
//     model of test columns_probing_review_error_bound_next_to_huge_fixed_terms, which runs it
//     at the default; model slack_errterm with the value). The other model of that review,
//     (4e7 + 100) p + 100 x1 + 100 x2 = 4e7 + 100, is left by the forcing test since its
//     repair, whatever this option is. A finite value above 1 (1e6: a row moves by 1e-9) is
//     not settled: no generated model has a probing row with such a slack, so a campaign
//     cannot judge it.
//   parallel_keep_larger off (parallel_keep_smaller_index): not valid. A removed row that is
//     2^18 times the kept one is off by 1.6e-3 once the zero-cost singleton column leaves the
//     kept row with a side rounded at 9e7 (test
//     parallel_larger_row_is_kept_before_a_singleton_column_leaves). Pinned, the verdict sides
//     fails on one model in twenty of the profile scale_pair (seed 8213200040: 1.6e-3), and the
//     parallel rows alone report one model in four of scale_chain infeasible that has a point.
//   parallel_unequal_sides on: not valid. x0 + x1 = 10000.1 next to two rows of
//     1000003 (x0 + x1) is reported infeasible with the small row first and reduced with it
//     last (test parallel_no_side_that_is_rounded_in_the_units_of_the_kept_row). Pinned, the
//     parallel rows alone report one model in fifteen of scale_chain infeasible that has a
//     point.
//   parallel_tolerance_share inf: not valid. Rows of one size: x0 + x1 >= 2 + d closes
//     x0 + x1 <= 2 to an equation, which goes into x0 + x1 + x2 <= 2 - d once x2 is fixed at 0:
//     the first row is off by 2 d = 1.6e-6 (test parallel_chain_of_rows_of_one_size).
//   parallel_tolerance_share 1: not valid. A point of the reduced model with violation 0
//     postsolves to a violation of 1e-6 plus 1e-18, where the sides take up fixed terms after
//     the crossing was closed (test parallel_closing_leaves_the_rounding_of_the_sides_a_share).
//     No generated model reaches either of the two: the pinned campaigns pass.
//   parallel_tolerance_share 0.95 (any value between the default and 1): not valid with the
//     other rules on. It closes a crossing between 0.9 and 0.95 of the tolerance, which the
//     default leaves, and a rule that then takes its own tolerance on the kept row puts the
//     removed row beyond the tolerance (class B6 of the catalogue of numerical defects, which
//     the default has for the crossings that it closes). 2 p + x1 + x2 = 2 next to
//     2 p + x1 + x2 >= 2 + 9.2e-7 with x1 in [0, 1 - 9.5e-7]: at the default the one point is
//     9.2e-7 off; with 0.95 the pair is closed, simple probing takes the kept row, and the
//     point is 1.87e-6 off (test switch_table_tolerance_share_above_the_default; models
//     share_stack_91 to share_stack_94). With the parallel rows alone the value passes: no
//     failure on the profile scale_chain, which draws such crossings, in the pinned campaigns.
//   parallel_drift_share 0: not valid with the other rules on. Two rows that are parallel
//     within tol.zero and no multiples as stored are left by the parallel rows and go to the
//     doubleton equations, which read what a substitution leaves as exact (class A of the
//     catalogue; rules_parallel_rows.cpp, subtract, names the same of a subtraction that
//     refuses a skewed core). 3 x0 - 2 x1 = -1 next to -3 x0 + 2 (1 + 2^-38) x1 + 2^-8 x2 = 1
//     with x1 binary and x2 in [-1, 0]: optimum -1, with the value 4 (model reg1 of
//     results/stage1c/attack_extreme_seeds/part5; test switch_table_drift_share_of_zero).
//     Without the skew options of the campaign tool no generated model fails with it; with
//     them it adds 19 wrong results in 13.5 million models to the 68 of the defaults, by an
//     exact judgement of the model that the presolve got (17 reported infeasible with a point,
//     2 lost optima; campaign seed 321000005365, profile bounded_continuous,
//     --skew-singletons, is one), and the seeds fail the same way at the defaults with the
//     parallel rows switched off.
//   parallel_drift_share inf and 0.5, parallel_side_share inf and 0.5: not settled. With the
//     other limits at their defaults no model shows them wrong: what a row is off by stays
//     within parallel_tolerance_share (test parallel_rows_that_are_not_exact_multiples), and
//     the side share acts between rows of one size only. No generated model has a pair that
//     differs by more than 0.1 of the tolerance over its bounds, so they change no result of a
//     campaign, which then cannot judge them. With all three shares at inf the engine is the
//     one before the repair: x0 + x1 <= 0 and x0 + (1 + 9e-10) x1 <= 0 over bounds of 1e7
//     leave a row off by 9e-3.
//   parallel_skew_units inf: not valid. The model of campaign seed 1000213883241 (profile
//     huge_parallel, --columns) with its first row times 3 / 2: a pair skewed by 25,000 units
//     becomes an equation and the optimum -10 becomes -8 (test
//     parallel_skewed_rows_keep_the_optimum). The seed itself passes today, since its two rows
//     are of unequal size. A finite value above 64 (4096) is not valid either: the models
//     a_side64, a_side68 and a_side3000 of results/stage1c/attack_extreme_seeds/part2, pairs
//     skewed by 64, 68 and 3,000 units, are right at the default and lose an optimum with it
//     (-402,653,183 for -402,653,184; -12,582,911 for -12,582,912). Generated models have no
//     pair between 64 and 4,000 units, so a campaign shows nothing of it.
//   singleton_rounding column, column_crossing column_tolerance, rest_error with_own_term
//     (the numerical repair, milestone M1): not valid, each is the engine before its
//     switch, with the defect that the switch repairs. 1e4 x >= 20000.004 with x integer
//     gives x >= 2 and a row that is 0.004 off (numeric_B2_int_singleton_1e4);
//     0.001 x + y <= -5e-7 with x integer and both columns at 0 or above is reported
//     infeasible for a point that is 5e-7 off (numeric_X3_propagation_crossing); a column
//     with a bound of 1e19 or more and a cost gets its bound from a row 1e-12 further
//     out and the optimum is 1e-9 off (the seeds of class C1, numeric_C1_*_seed).
//   implied_band rounding (the numerical repair, milestone M3): the position of the repair,
//     and not the default until milestone M2 is merged (options_t::implied_band). With it a
//     free singleton column whose bound its row implies only within a share of the tolerance
//     stays in the model, and a rule that then reads the row reads a residue of the alias
//     batch as exact: the model of seed 7701400149608 of gprs_fuzz --skew --columns comes
//     back with the optimum -4 for -16/3 and is right at the default
//     (numeric_A4_skew_columns_7701400149608, pending for M2). The default, tolerance_share,
//     is not valid either (class B4 of the catalogue of numerical defects); it is the engine
//     before the switch and needs no value.
// pinned_only_values holds these values for --pin, which runs one value on every model:
// --switches never draws them.

#include "../tests/oracle.hpp"

#include <gprs/presolve.hpp>

#include <cstdint>
#include <cstring>
#include <vector>

namespace gprs_tools {

struct switch_value_t {
  const char* name;
  void (*set)(gprs::options_t&);
};

const switch_value_t switch_values[] = {
  // The first group: the choices of the singleton-column rules (options_t, from
  // dual_integer_pivots on).
  {"no_dual_integer_pivots", [](gprs::options_t& o) { o.dual_integer_pivots = false; }},
  {"primal_projections", [](gprs::options_t& o) { o.primal_projections = true; }},
  {"growth_ratio_continuous",
   [](gprs::options_t& o) { o.growth_ratio = gprs::growth_ratio_t::continuous_columns; }},
  {"growth_ratio_integer_exempt",
   [](gprs::options_t& o) { o.growth_ratio = gprs::growth_ratio_t::integer_pivot_exempt; }},
  {"zero_cost_one_sided", [](gprs::options_t& o) { o.zero_cost_one_sided = true; }},
  {"zero_cost_whole_row", [](gprs::options_t& o) { o.zero_cost_whole_row = true; }},
  {"order_largest_pivot",
   [](gprs::options_t& o) { o.singleton_order = gprs::singleton_order_t::largest_pivot; }},
  {"order_zero_cost_first",
   [](gprs::options_t& o) { o.singleton_order = gprs::singleton_order_t::zero_cost_first; }},
  {"order_single_pass",
   [](gprs::options_t& o) { o.singleton_order = gprs::singleton_order_t::single_pass; }},
  {"interval_start_upper",
   [](gprs::options_t& o) { o.interval_start = gprs::interval_start_t::upper; }},
  {"interval_start_nearest_zero",
   [](gprs::options_t& o) { o.interval_start = gprs::interval_start_t::nearest_zero; }},
  {"interval_start_middle",
   [](gprs::options_t& o) { o.interval_start = gprs::interval_start_t::middle; }},
  {"interval_order_descending",
   [](gprs::options_t& o) { o.interval_order = gprs::interval_order_t::descending; }},
  {"forcing_rounding_units_0", [](gprs::options_t& o) { o.forcing_rounding_units = 0.; }},
  // The generator has no side beyond 1e8: a small guard is one that its sides can reach, next
  // to the term of a column that was fixed at a huge bound.
  {"side_guard_scale_0.01", [](gprs::options_t& o) { o.side_guard_scale = 0.01; }},
  {"side_guard_scale_8", [](gprs::options_t& o) { o.side_guard_scale = 8.; }},
  {"singleton_cols_early", [](gprs::options_t& o) { o.singleton_cols_early = true; }},
  // The second group: the settings of simple probing and the limits of the parallel rows. Six
  // values, each below its default, and no model is known that one of them makes wrong: the
  // pinned campaigns add no wrong result to those of the defaults (without the skew options
  // no failure; with them only oracle failures that are the right answer for the model that
  // the presolve got, by an exact judgement), and no model file of the catalogue of numerical
  // defects is worse with one of them (results/stage1c/campaign/s1c_switch_table_attack). The
  // top of this file has the three values that were in this group in commit 5f4d7f7a5 and
  // are not valid.
  // Ranges up to 1 only: a probing row with any wider column is left for the scale.
  {"alias_scale_limit_1", [](gprs::options_t& o) { o.alias_scale_limit = 1.; }},
  // Only a row whose two activities lie equally far from its side up to their error bounds.
  {"probing_balance_0", [](gprs::options_t& o) { o.probing_balance = 0.; }},
  // The rounding of the term of a continuous column alone.
  {"probing_slack_0", [](gprs::options_t& o) { o.probing_slack = 0.; }},
  // Half of the tolerance for the merges and subtractions on one row: a chain is cut earlier,
  // and crossing sides are infeasible from 1.5 tolerances on.
  {"parallel_tolerance_share_0.5", [](gprs::options_t& o) { o.parallel_tolerance_share = 0.5; }},
  // A kept row takes a side only where it is the side it stands for.
  {"parallel_side_share_0", [](gprs::options_t& o) { o.parallel_side_share = 0.; }},
  // Only rows that are multiples of each other as stored change a kept row.
  {"parallel_skew_units_0", [](gprs::options_t& o) { o.parallel_skew_units = 0.; }},
};
constexpr int32_t switch_count = sizeof(switch_values) / sizeof(switch_values[0]);

// The lengths that the table has had, one per group, in increasing order: 17 until commit
// 20f600536, and the length of today.
constexpr int32_t switch_table_lengths[] = {17, switch_count};

// Values for measurements, which --pin takes and --switches never draws (see the top of this
// file): the engine with one of them is wrong on a model, or nothing settles it. The first
// three were in the table in commit 5f4d7f7a5, whose campaign
// (results/stage1c/campaign/s1c_switch_table_mac) drew them.
const switch_value_t pinned_only_values[] = {
  {"alias_scale_limit_inf", [](gprs::options_t& o) { o.alias_scale_limit = gprs::inf; }},
  {"parallel_drift_share_0", [](gprs::options_t& o) { o.parallel_drift_share = 0.; }},
  {"parallel_tolerance_share_0.95", [](gprs::options_t& o) { o.parallel_tolerance_share = 0.95; }},
  {"probing_slack_inf", [](gprs::options_t& o) { o.probing_slack = gprs::inf; }},
  {"probing_slack_1e6", [](gprs::options_t& o) { o.probing_slack = 1e6; }},
  {"parallel_keep_smaller_index", [](gprs::options_t& o) { o.parallel_keep_larger = false; }},
  {"parallel_unequal_sides", [](gprs::options_t& o) { o.parallel_unequal_sides = true; }},
  {"parallel_drift_share_inf", [](gprs::options_t& o) { o.parallel_drift_share = gprs::inf; }},
  {"parallel_drift_share_0.5", [](gprs::options_t& o) { o.parallel_drift_share = 0.5; }},
  {"parallel_tolerance_share_1", [](gprs::options_t& o) { o.parallel_tolerance_share = 1.; }},
  {"parallel_tolerance_share_inf",
   [](gprs::options_t& o) { o.parallel_tolerance_share = gprs::inf; }},
  {"parallel_side_share_inf", [](gprs::options_t& o) { o.parallel_side_share = gprs::inf; }},
  {"parallel_side_share_0.5", [](gprs::options_t& o) { o.parallel_side_share = 0.5; }},
  {"parallel_skew_units_inf", [](gprs::options_t& o) { o.parallel_skew_units = gprs::inf; }},
  {"parallel_skew_units_4096", [](gprs::options_t& o) { o.parallel_skew_units = 4096.; }},
  // The numerical repair, milestone M1: the engine before each of its three switches.
  {"singleton_rounding_column",
   [](gprs::options_t& o) { o.singleton_rounding = gprs::singleton_rounding_t::column; }},
  {"column_crossing_column_tolerance",
   [](gprs::options_t& o) { o.column_crossing = gprs::column_crossing_t::column_tolerance; }},
  {"rest_error_with_own_term",
   [](gprs::options_t& o) { o.rest_error = gprs::rest_error_t::with_own_term; }},
  // Milestone M3: the position of the repair of the band, the rounding of the bound. The
  // default is held at the tolerance share, the engine before the switch, until milestone M2
  // is merged (options_t::implied_band): with this value the engine loses optima that it has
  // at the default (the pending tests numeric_A4_skew_columns_7701400149608 and
  // numeric_A5_skew_huge_parallel_9200500011310), and the default is not valid either (class
  // B4 of the catalogue of numerical defects). Until commit 15ae1c320 the entry at this place
  // was implied_band_tolerance_share, the other position, which was not the default then.
  {"implied_band_rounding",
   [](gprs::options_t& o) { o.implied_band = gprs::implied_band_t::rounding; }},
  // Milestone S0: the engine before the result carried the low part of the objective offset.
  // The reduced model, the record stack and the hashes are those of the default; the result
  // is wrong where one double cannot hold the offset (class C2 of the catalogue, the 17 seeds
  // of tests/test_numeric_seeds.cpp).
  {"offset_low_dropped", [](gprs::options_t& o) { o.offset_low = gprs::offset_low_t::dropped; }},
};
constexpr int32_t pinned_only_count = sizeof(pinned_only_values) / sizeof(pinned_only_values[0]);

// The value with index k of the table followed by pinned_only_values.
inline const switch_value_t& switch_value(int32_t k)
{
  return k < switch_count ? switch_values[k] : pinned_only_values[k - switch_count];
}

// The index of the value with that name in the table followed by pinned_only_values, or -1.
inline int32_t switch_index(const char* name)
{
  for (int32_t k = 0; k < switch_count + pinned_only_count; ++k) {
    if (!std::strcmp(name, switch_value(k).name)) { return k; }
  }
  return -1;
}

// n is a length that the table has had.
inline bool is_table_length(int32_t n)
{
  for (int32_t length : switch_table_lengths) {
    if (n == length) { return true; }
  }
  return false;
}

// The values of the first `length` entries of switch_values that the seed draws, applied to o
// and marked in `drawn`, which gets switch_count + pinned_only_count entries. `length` is a
// length that the table has had (is_table_length). Two values of one option can both be drawn:
// the later one of the table stands.
inline void draw_switches(uint64_t seed,
                          int32_t length,
                          gprs::options_t& o,
                          std::vector<uint8_t>& drawn)
{
  gprs::oracle::rng_t rng(seed * 0xd6e8feb86659fd93ull + 0x2545f4914f6cdd1dull);
  drawn.assign(switch_count + pinned_only_count, 0);
  int32_t begin = 0;
  for (int32_t end : switch_table_lengths) {
    if (end > length) { break; }
    int32_t kind = rng.uniform(0, 9);
    if (kind < 6) {
      drawn[rng.uniform(begin, end - 1)] = 1;
      break;
    }
    if (kind < 9) {
      for (int32_t k = begin; k < length; ++k) {
        drawn[k] = rng.chance(0.3);
      }
      break;
    }
    begin = end;
  }
  for (int32_t k = 0; k < length; ++k) {
    if (drawn[k]) { switch_values[k].set(o); }
  }
}

}  // namespace gprs_tools
