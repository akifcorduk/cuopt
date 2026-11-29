/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The command line flags of the choices of the singleton-column rules (options_t, from
// dual_integer_pivots on), of the settings of simple probing, of the limits of the parallel
// rows and of the switches of the numerical repair, shared by the tools that run the engine:
// gprs_presolve, gprs_quality and check/gprs_check.
//   --no-dual-integer-pivots            dual_integer_pivots off
//   --primal-projections                primal_projections on
//   --growth-ratio <all|continuous|integer-exempt>
//   --zero-cost-one-sided               zero_cost_one_sided on
//   --zero-cost-whole-row               zero_cost_whole_row on
//   --singleton-order <index|largest-pivot|zero-cost-first|single-pass>
//   --interval-start <lower|upper|nearest-zero|middle>
//   --interval-order <ascending|descending>
//   --forcing-rounding-units <x>
//   --side-guard-scale <x>
//   --singleton-cols-early              singleton_cols_early on
//   --alias-scale-limit <x>             alias_scale_limit
//   --probing-balance <x>               probing_balance
//   --probing-slack <x>                 probing_slack
//   --parallel-keep-smaller-index       parallel_keep_larger off
//   --parallel-drift-share <x>          parallel_drift_share
//   --parallel-tolerance-share <x>      parallel_tolerance_share
//   --parallel-side-share <x>           parallel_side_share
//   --parallel-unequal-sides            parallel_unequal_sides on
//   --parallel-skew-units <x>           parallel_skew_units
//   --offset-low <returned|dropped>     offset_low
//   --singleton-rounding <row|column>   singleton_rounding
//   --column-crossing <row-judges|column-tolerance>   column_crossing
//   --rest-error <rest-only|with-own-term>            rest_error
//   --implied-band <rounding|tolerance-share>   implied_band
// A value <x> is read by std::atof: inf switches a limit off.
// The first name of a choice is its default, except for --implied-band: its default is
// tolerance-share, where it is held until milestone M2 of the numerical repair is merged
// (options_t::implied_band), and rounding is the position of the repair.

#include <gprs/presolve.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gprs_tools {

constexpr const char* switch_usage =
  "[--no-dual-integer-pivots] [--primal-projections] "
  "[--growth-ratio <all|continuous|integer-exempt>] [--zero-cost-one-sided] "
  "[--zero-cost-whole-row] [--singleton-order <index|largest-pivot|zero-cost-first|single-pass>] "
  "[--interval-start <lower|upper|nearest-zero|middle>] [--interval-order <ascending|descending>] "
  "[--forcing-rounding-units <x>] [--side-guard-scale <x>] "
  "[--singleton-cols-early] [--alias-scale-limit <x>] [--probing-balance <x>] "
  "[--probing-slack <x>] [--parallel-keep-smaller-index] [--parallel-drift-share <x>] "
  "[--parallel-tolerance-share <x>] [--parallel-side-share <x>] [--parallel-unequal-sides] "
  "[--parallel-skew-units <x>] [--offset-low <returned|dropped>] "
  "[--singleton-rounding <row|column>] [--column-crossing <row-judges|column-tolerance>] "
  "[--rest-error <rest-only|with-own-term>] "
  "[--implied-band <rounding|tolerance-share>]";

constexpr const char* growth_ratio_names[]    = {"all", "continuous", "integer-exempt"};
constexpr const char* singleton_order_names[] = {
  "index", "largest-pivot", "zero-cost-first", "single-pass"};
constexpr const char* interval_start_names[]     = {"lower", "upper", "nearest-zero", "middle"};
constexpr const char* interval_order_names[]     = {"ascending", "descending"};
constexpr const char* offset_low_names[]         = {"returned", "dropped"};
constexpr const char* singleton_rounding_names[] = {"row", "column"};
constexpr const char* column_crossing_names[]    = {"row-judges", "column-tolerance"};
constexpr const char* rest_error_names[]         = {"rest-only", "with-own-term"};
constexpr const char* implied_band_names[]       = {"rounding", "tolerance-share"};

// The index of `text` among `count` names, or -1.
inline int name_index(const char* const* names, int count, const char* text)
{
  for (int k = 0; k < count; ++k) {
    if (!std::strcmp(names[k], text)) { return k; }
  }
  return -1;
}

// Reads the flag at argv[i] when it is one of the list above, with its value. Returns 1 when
// it took the flag (i is then at its last argument), 0 when argv[i] is none of them, and -1
// for a value that is missing, not a name of the flag or outside the range of the option
// (gprs::choices_in_range).
inline int take_switch(int argc, char** argv, int& i, gprs::options_t& o)
{
  const char* arg = argv[i];
  auto flag       = [arg](const char* name) { return !std::strcmp(arg, name); };
  if (flag("--no-dual-integer-pivots")) {
    o.dual_integer_pivots = false;
    return 1;
  }
  if (flag("--primal-projections")) {
    o.primal_projections = true;
    return 1;
  }
  if (flag("--zero-cost-one-sided")) {
    o.zero_cost_one_sided = true;
    return 1;
  }
  if (flag("--zero-cost-whole-row")) {
    o.zero_cost_whole_row = true;
    return 1;
  }
  if (flag("--singleton-cols-early")) {
    o.singleton_cols_early = true;
    return 1;
  }
  if (flag("--parallel-keep-smaller-index")) {
    o.parallel_keep_larger = false;
    return 1;
  }
  if (flag("--parallel-unequal-sides")) {
    o.parallel_unequal_sides = true;
    return 1;
  }
  bool named = flag("--growth-ratio") || flag("--singleton-order") || flag("--interval-start") ||
               flag("--interval-order") || flag("--offset-low") || flag("--singleton-rounding") ||
               flag("--column-crossing") || flag("--rest-error") || flag("--implied-band");
  bool number = flag("--forcing-rounding-units") || flag("--side-guard-scale") ||
                flag("--alias-scale-limit") || flag("--probing-balance") ||
                flag("--probing-slack") || flag("--parallel-drift-share") ||
                flag("--parallel-tolerance-share") || flag("--parallel-side-share") ||
                flag("--parallel-skew-units");
  if (!named && !number) { return 0; }
  if (i + 1 >= argc) { return -1; }
  const char* value = argv[++i];
  if (flag("--growth-ratio")) {
    int k = name_index(growth_ratio_names, 3, value);
    if (k < 0) { return -1; }
    o.growth_ratio = (gprs::growth_ratio_t)k;
  } else if (flag("--singleton-order")) {
    int k = name_index(singleton_order_names, 4, value);
    if (k < 0) { return -1; }
    o.singleton_order = (gprs::singleton_order_t)k;
  } else if (flag("--interval-start")) {
    int k = name_index(interval_start_names, 4, value);
    if (k < 0) { return -1; }
    o.interval_start = (gprs::interval_start_t)k;
  } else if (flag("--interval-order")) {
    int k = name_index(interval_order_names, 2, value);
    if (k < 0) { return -1; }
    o.interval_order = (gprs::interval_order_t)k;
  } else if (flag("--offset-low")) {
    int k = name_index(offset_low_names, 2, value);
    if (k < 0) { return -1; }
    o.offset_low = (gprs::offset_low_t)k;
  } else if (flag("--singleton-rounding")) {
    int k = name_index(singleton_rounding_names, 2, value);
    if (k < 0) { return -1; }
    o.singleton_rounding = (gprs::singleton_rounding_t)k;
  } else if (flag("--column-crossing")) {
    int k = name_index(column_crossing_names, 2, value);
    if (k < 0) { return -1; }
    o.column_crossing = (gprs::column_crossing_t)k;
  } else if (flag("--rest-error")) {
    int k = name_index(rest_error_names, 2, value);
    if (k < 0) { return -1; }
    o.rest_error = (gprs::rest_error_t)k;
  } else if (flag("--implied-band")) {
    int k = name_index(implied_band_names, 2, value);
    if (k < 0) { return -1; }
    o.implied_band = (gprs::implied_band_t)k;
  } else if (flag("--forcing-rounding-units")) {
    o.forcing_rounding_units = std::atof(value);
  } else if (flag("--side-guard-scale")) {
    o.side_guard_scale = std::atof(value);
  } else if (flag("--alias-scale-limit")) {
    o.alias_scale_limit = std::atof(value);
  } else if (flag("--probing-balance")) {
    o.probing_balance = std::atof(value);
  } else if (flag("--probing-slack")) {
    o.probing_slack = std::atof(value);
  } else if (flag("--parallel-drift-share")) {
    o.parallel_drift_share = std::atof(value);
  } else if (flag("--parallel-tolerance-share")) {
    o.parallel_tolerance_share = std::atof(value);
  } else if (flag("--parallel-side-share")) {
    o.parallel_side_share = std::atof(value);
  } else {
    o.parallel_skew_units = std::atof(value);
  }
  return gprs::choices_in_range(o) ? 1 : -1;
}

// The options that decide a result, as one JSON object: the mode, the families and reductions
// that are switched off, the limits that have a flag, the choices of the singleton-column
// rules and, behind them, the settings of simple probing, the limits of the parallel rows and
// the switches of the numerical repair.
inline void write_options(FILE* out, const gprs::options_t& o)
{
  std::fprintf(out, "{\"primal_only\": %s, \"off\": [", o.primal_only ? "true" : "false");
  const char* separator = "";
  for (int32_t r = 0; r < gprs::rule::count; ++r) {
    if (!o.enabled[r]) {
      std::fprintf(out, "%s\"%s\"", separator, gprs::rule_name(r));
      separator = ", ";
    }
  }
  for (int32_t s = 0; s < gprs::sub_rule::count; ++s) {
    if (!o.sub_enabled[s]) {
      std::fprintf(out, "%s\"%s\"", separator, gprs::sub_rule_name(s));
      separator = ", ";
    }
  }
  // A limit that is switched off is infinite, which JSON has no number for.
  auto number = [out](const char* name, double v) {
    if (std::isfinite(v)) {
      std::fprintf(out, ", \"%s\": %.17g", name, v);
    } else {
      std::fprintf(out, ", \"%s\": \"%s\"", name, v > 0 ? "inf" : v < 0 ? "-inf" : "nan");
    }
  };
  auto flag = [out](const char* name, bool v) {
    std::fprintf(out, ", \"%s\": %s", name, v ? "true" : "false");
  };
  auto name = [out](const char* key, const char* v) {
    std::fprintf(out, ", \"%s\": \"%s\"", key, v);
  };
  std::fprintf(out, "]");
  flag("near_parallel_rows", o.near_parallel_rows);
  number("pivot_growth_limit", o.pivot_growth_limit);
  number("saved_row_factor", o.saved_row_factor);
  number("integral_drift_share", o.tol.integral_drift_share);
  flag("dual_integer_pivots", o.dual_integer_pivots);
  flag("primal_projections", o.primal_projections);
  name("growth_ratio", growth_ratio_names[(int)o.growth_ratio]);
  flag("zero_cost_one_sided", o.zero_cost_one_sided);
  flag("zero_cost_whole_row", o.zero_cost_whole_row);
  name("singleton_order", singleton_order_names[(int)o.singleton_order]);
  name("interval_start", interval_start_names[(int)o.interval_start]);
  name("interval_order", interval_order_names[(int)o.interval_order]);
  number("forcing_rounding_units", o.forcing_rounding_units);
  number("side_guard_scale", o.side_guard_scale);
  flag("singleton_cols_early", o.singleton_cols_early);
  number("alias_scale_limit", o.alias_scale_limit);
  number("probing_balance", o.probing_balance);
  number("probing_slack", o.probing_slack);
  flag("parallel_keep_larger", o.parallel_keep_larger);
  number("parallel_drift_share", o.parallel_drift_share);
  number("parallel_tolerance_share", o.parallel_tolerance_share);
  number("parallel_side_share", o.parallel_side_share);
  flag("parallel_unequal_sides", o.parallel_unequal_sides);
  number("parallel_skew_units", o.parallel_skew_units);
  name("offset_low", offset_low_names[(int)o.offset_low]);
  name("singleton_rounding", singleton_rounding_names[(int)o.singleton_rounding]);
  name("column_crossing", column_crossing_names[(int)o.column_crossing]);
  name("rest_error", rest_error_names[(int)o.rest_error]);
  name("implied_band", implied_band_names[(int)o.implied_band]);
  std::fprintf(out, "}");
}

// The counters of the numerical repair (gprs::numeric_stats_t) with their names, in the order
// of the struct: what the tools print of them.
constexpr int numeric_count                        = 6;
constexpr const char* numeric_names[numeric_count] = {"row_unit_bounds",
                                                      "rows_kept",
                                                      "crossings_row",
                                                      "crossings_propagation",
                                                      "crossings_explicit",
                                                      "rest_sums"};

inline void numeric_values(const gprs::numeric_stats_t& n, long long* values)
{
  values[0] = n.row_unit_bounds;
  values[1] = n.rows_kept;
  values[2] = n.crossings_row;
  values[3] = n.crossings_propagation;
  values[4] = n.crossings_explicit;
  values[5] = n.rest_sums;
}

// As one JSON object.
inline void write_numeric(FILE* out, const gprs::numeric_stats_t& n)
{
  long long values[numeric_count];
  numeric_values(n, values);
  std::fprintf(out, "{");
  for (int k = 0; k < numeric_count; ++k) {
    std::fprintf(out, "%s\"%s\": %lld", k ? ", " : "", numeric_names[k], values[k]);
  }
  std::fprintf(out, "}");
}

}  // namespace gprs_tools
