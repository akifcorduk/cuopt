/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// gprs_fuzz <first seed> <seeds per profile> [--singletons] [--columns] [--probing]
//           [--probing-wide] [--profile <name>] [--switches] [--table <n>] [--pin <value>]
//           [--skew] [--skew-singletons] [--skew-kept] [--parallel-skew-units <x>]
//           [--subtraction-shift <exact|factor>] [--free-singletons]
// Long random runs of the engine, for every rule change (tools/run_campaign.sh splits one run
// over processes). For each seed and each generator profile: one generated model, the presolve
// with options chosen by the seed, and three verdicts.
//   oracle     tests/oracle.hpp, exact by enumeration: status, optimal value, postsolved points,
//              and crushed points of the base model, which must be feasible for the reduced
//              model and cost the same there, or no more when the result has a dual finding.
//              The line "crush" counts the results where that test ran and those among them
//              with a dual finding.
//   second     On one seed in four: when the result is a fixed point (result_t::fixed_point),
//              the presolve of its reduced model returns unchanged.
//   structure  check/structure_check.hpp on a result that carries a reduced model. It is the
//              check that runs on real instances without a solver, and it sees relaxations
//              and, with its objective part, a cost or an offset that a reduction lost.
//              Its summary line ends with the results that have a row addition record
//              (subtracted), the rows that are made of equations as well (added), those tested
//              against the reduced row of such an equation and those not tested, and the
//              largest multiplier of an equation in those tests.
//   The line "columns" counts what the singleton-column rules reached: the results with a
//   finding of each of their reductions and the findings, the results with a col_from_rows
//   record of each kind (defined, defined with the dual flag, interval, forcing), the box ends
//   and snapshots that the structure check tested, and the results that the family left as
//   limited.
//   The line "probing" counts what simple probing reached: the results with an alias of origin
//   probing, those aliases, and those of them that name no row; the rows that entered a batch,
//   those that a batch deleted and those that stayed with a cut edge; the visits of a row that
//   was left because two of its columns were connected, for a column with bounds one apart
//   that are not 0 and 1, for the limit on the scale, for a continuous column whose range is
//   rounding, or for the size of an offset; the calls with an alias depth above 1, and the
//   largest depth; last, the visits of a row that was left for the slack of a continuous
//   column.
// With the engine as it is, all three must be silent. A structure failure that the oracle does
// not share is a false alarm of the structure check (or a relaxation without effect on the
// optimum); an oracle failure that the structure check does not share is, on a result with a
// reduced model, a restriction, which the structure check cannot see by design, or a
// relaxation or an objective error that it missed. The two are told apart on the feasible
// points of the reduced model, all that the solver of the oracle lists and not the sample that
// the oracle takes: a result is relaxed when one of them postsolves to a point that the model
// rejects.
// --singletons adds columns with one entry to the generated model (rows parallel up to singleton
// columns). --columns makes the generator draw what the singleton-column rules act on: up to
// two singleton columns per row, most of them line columns and half of them without a cost,
// and forcing columns (oracle.hpp). --probing makes it draw up to three probing rows per model,
// equations in which a binary carries half of the activity range, and their near misses.
// --probing-wide does the same with generator_options_t::probing_wide: coefficients and sides
// of 1e7 among the small integers, a set of cases that is not part of a campaign (oracle.hpp).
// GPRS_FUZZ_SHOW=<n> prints the first n models of each kind
// of disagreement. GPRS_FUZZ_OFF=<rule family> switches that family off for every seed, on top
// of the options of the seed: with a family off the run can be compared, line by line, with
// that of an engine that does not have it.
// --switches draws other values of options as well, from the table of tools/switch_values.hpp
// and from a random stream of the seed that nothing else reads: a seed has the model and the
// other options that it has without --switches. The table has two groups. The first 17 values
// are the choices of the singleton-column rules (options_t, from dual_integer_pivots on): six
// seeds in ten give one of these choices another value, three give each value of the whole
// table with probability 0.3, and one draws nothing of the group. The values behind them are
// those of the settings of simple probing and of the limits of the parallel rows, each one
// valid (the header names the values of these options that are not, with their models; three
// of them pass every campaign without the skew options, and one, parallel_drift_share 0, adds
// wrong results to those of the defaults in a run with them): that
// one seed in ten draws them by the same split, so that of 100 seeds 6 have one of them and
// nothing else, 3 have each of them with probability 0.3 and 1 keeps the defaults. A drawn
// value of alias_scale_limit or probing_balance stands in the place of what variant() set.
// What a seed draws of the first 17 values is what it drew when the table had only them, and
// an append to the table leaves every draw of today as it is (switch_values.hpp).
// Every result is then compared with that of the presolve without the drawn values: the
// reduced model, the record stack and the postsolved images of two points of the reduced
// model. The line "switches" lists, per other value, the models that ran with it alone and
// those among them whose result it changed, and the models that ran with it next to other
// drawn values.
// --table <n>, with --switches, draws from the first n values of the table alone, n being a
// length that the table has had (17): every seed then has the options, and the run the output,
// of the tool whose table had n values, for a seed of a stored campaign.
// --pin <value> gives every seed that one other value (a name of the line "switches", or one
// of the values for measurements of switch_values.hpp, which are not valid or not settled and
// which --switches never draws) and draws nothing: the run of one value on every model,
// compared with the defaults as above.
// The profiles are those of tests/test_e2e_presolve.cpp and seven more. Three of them are for
// parallel rows of very different scale. parallel_scale: generated models whose multiples of a
// row carry one more row factor up to 2^20 (oracle.hpp, p_parallel_scale); the three verdicts
// judge them. scale_pair: the models of scale_pair_case, where a column leaves a row that took
// the sides of such a multiple; they lie outside the class of the oracle, the profile options
// do not change them, and they have a verdict of their own:
//   sides      A point that satisfies the reduced model with violation 0, with one of its rows
//              at a side, postsolves to a point that the model accepts (side_points). The line
//              "sides" counts the results tested, the points, the results with a point that
//              failed and the largest violation.
// scale_chain: the models of scale_chain_case, parallel rows whose sides cross by parts of the
// feasibility tolerance; outside the class of the oracle as well. They are judged on presolves
// with the parallel rows alone, since every other rule that takes a side of such a row as
// exact (a doubleton substitution, a bound) may report them infeasible, which most of them are
// in exact arithmetic: one with default options and the values that --switches drew or --pin
// set (the limits of the parallel rows among them are judged here, on the models that are made
// for them) and, for the kinds that the limits of that mode are made for, one with
// options_t::parallel_unequal_sides and without the limit options_t::parallel_skew_units, which
// takes no drawn value. The verdicts are sides,
// second (on every such result that is a fixed point) and, where the generator knows a point
// that the model accepts, with the larger rows exact,
//   accepted   A model with a point that satisfies every row within the feasibility tolerance
//              is not reported infeasible by the parallel rows, and a point that satisfies
//              every row exactly is, crushed, a point of the reduced model within the
//              tolerance. The line "accepted" counts the presolves of models with such a
//              point, those that reported infeasible, those of models with an exact point
//              and those whose reduced model rejects it.
// scale_pair_case and scale_chain_case are in tools/scale_cases.hpp, which tools/gprs_ident.cpp
// shares.
// --skew gives the presolve rows that are parallel within tol.zero and no multiples of each
// other, which the generator never draws: in every row whose core is a multiple of the core of
// an earlier row (skew_rows), one core coefficient of a column with small bounds is multiplied
// by 1 + k 2^-38, k from 1 to 4, in the model that the presolve gets and not in the base model
// that the oracle solves. That is 3.6e-12 to 1.5e-11 of the coefficient: far beyond
// options_t::parallel_skew_units, above what the cancellation test of a substitution hides
// (tol.cancellation), and at most oracle::solve_tolerance over the bounds of the column, in the
// units of the row and of every row that it is a multiple of: a thousandth of the feasibility
// tolerance. Only a case without row and column factors is skewed: next to a row with a factor
// of 2^20 a value that is 1e-11 off is a violation of 2e-5 in the units of that row, and with
// an integer column there the model that the presolve gets is infeasible beyond the tolerance
// where the base model has a point. The line "skew" counts what was drawn.
// What a failure of such a run means: the oracle asks of the presolve what the base model
// allows, and the model that the presolve got agrees with the base model within 1e-9 in every
// row over the bounds, not exactly. Two equations that are skewed against each other meet in
// one point where the base model has a line, and next to an integer column a row that is
// 1e-11 off excludes a value. A presolve that reads its model exactly then fails where it is
// right for that model, and one that merges skewed rows as if they were multiples passes. These
// runs therefore do not judge the limit by their failure count: they list models
// (GPRS_FUZZ_LIST) for a check of the model that the presolve got in exact arithmetic
// (results/stage1c/attack_extreme_seeds/tools/classify.py), which tells a wrong result of the
// engine from a model that the skew changed. A value of --pin is judged the same way, against
// the run at the defaults on the same seeds: what it adds is what the exact check finds wrong
// with it and right without it (results/stage1c/campaign/s1c_switch_table_attack/tools,
// compare_pins.py and triage_added.sh).
// --skew-singletons is --skew with one more column in each such row: an
// integer column that no other row holds, with a coefficient of 2^-7 to 2^-14 in size (below
// 0.01, and 60 feasibility tolerances or more), in the base model as well. It is a line
// column with bounds 0 and up to 300 more than the width of an enumerated column where the
// row has no line column, half of the time, else a column with bounds one apart. The two rows
// are then parallel up to a singleton column, which is where an
// equation is subtracted (rules.hpp (e)), and the column reads what the subtraction leaves of
// the side divided by its coefficient.
// --skew-kept is --skew on the other row of a pair: the skewed coefficient goes into every row
// that a later row is a multiple of. Of two rows of one size the parallel rows keep the one
// with the smaller index: with --skew that is the row without the skew, unless the skewed
// coefficient is the one of the smallest core column, which makes the skewed row the larger
// one by the skew. With --skew-kept the kept row is the skewed one in the other cases as well:
// closed onto a side for the later row it gives an alias whose scale is off by the skew, as
// in the model of campaign seed 1000213883241.
// Without these options no model of any seed changes: they draw from a generator of their
// own, after the model is made.
// --parallel-skew-units <x> sets options_t::parallel_skew_units for the presolve with the
// options of the seed, with and without the values that --switches draws, and for its second
// presolve (inf: no limit). The presolves of the profile scale_chain with the parallel rows
// alone keep the default, and the one that takes unequal sides has no limit.
// --free-singletons adds to the generated model a pair of rows with a common core in a ratio
// that is no double (2 : 3, 14 : 41, row factors such as 524288 and 999999) and sides up to
// 1e8: an equation and a row that is parallel to it up to singleton columns whose coefficients
// are not scaled with the row (integers, values with three decimals, values k / 512; integer
// columns and, one time in eight, a continuous one; with and without costs). It is what
// --singletons cannot draw, whose singleton columns carry the factor of their row
// (add_free_singletons). It draws from a generator of its own after the model and the columns
// of --singletons are made and before the skew: without it no model of any seed changes. The
// line "free_singletons" counts what was drawn.
// --subtraction-shift <exact|factor> sets options_t::subtraction_shift for every presolve of the
// run. With factor, the engine before the option, the run has the output of the tool before
// the option, line by line; otherwise the line "subtractions" follows the line "accepted":
// the subtractions of the parallel rows that moved a side of their target, those of them that
// left a side another double than the rounded factor would have, those of these with a side
// of exactly zero, the results with such a subtraction, and the largest difference of a side
// (subtraction_stats_t, rules.hpp). --pin subtraction_shift_factor runs that engine as a value
// of the table does, compared with the defaults on every model.
// GPRS_FUZZ_LIST=1 prints one line "LIST <profile> <seed> <variant>[ switches <values>]:
// <message>" for every oracle failure, for a triage of all of them (the lines FAIL show the
// first six).
// Exit code 1 when the oracle, the second presolve, the structure check, the side points or
// the accepted points failed on any model.

#include "scale_cases.hpp"
#include "switch_values.hpp"

#include "../check/structure_check.hpp"
#include "../tests/oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace gprs;
using gprs_tools::scale_chain_case;
using gprs_tools::scale_chain_profile;
using gprs_tools::scale_pair_case;
using gprs_tools::scale_pair_profile;
using gprs_tools::switch_count;
using gprs_tools::switch_value;
using gprs_tools::taken_t;
using oracle::case_t;
using oracle::generator_options_t;
using oracle::verdict_t;

namespace {

struct profile_t {
  const char* name;
  generator_options_t options;
};

std::vector<profile_t> profiles()
{
  std::vector<profile_t> list;
  generator_options_t o;
  list.push_back({"default", o});

  o               = generator_options_t();
  o.max_line_cols = 0;
  o.max_enum_cols = 6;
  o.max_rows      = 6;
  list.push_back({"integer", o});

  o                      = generator_options_t();
  o.p_doubleton_equation = 0.45;
  o.p_equation           = 0.4;
  o.p_singleton_row      = 0.05;
  o.p_empty_row          = 0.02;
  o.p_zero_cost          = 0.5;
  list.push_back({"equations", o});

  o                = generator_options_t();
  o.p_parallel_row = 0.5;
  o.max_rows       = 7;
  list.push_back({"parallel", o});

  o          = generator_options_t();
  o.p_scaled = 1.;
  list.push_back({"scaled", o});

  o                  = generator_options_t();
  o.max_line_cols    = 3;
  o.p_infinite_bound = 0.7;
  o.p_huge_bound     = 0.6;
  o.p_zero_cost      = 0.5;
  list.push_back({"open_ends", o});

  o                 = generator_options_t();
  o.density         = 0.9;
  o.max_rows        = 8;
  o.max_enum_cols   = 4;
  o.max_width       = 2;
  o.p_singleton_row = 0.05;
  o.p_empty_row     = 0.02;
  o.p_forcing_side  = 0.3;
  list.push_back({"dense", o});

  o                 = generator_options_t();
  o.max_width       = 1;
  o.max_side        = 6;
  o.max_coefficient = 4;
  o.max_line_cols   = 1;
  o.p_common_factor = 0.4;
  o.p_fixed_col     = 0.05;
  list.push_back({"binary", o});

  // Not in the test file: parallel rows among equations, and continuous columns with finite
  // bounds in rows of binaries (implied bounds, coefficient strengthening on them).
  o                 = generator_options_t();
  o.p_parallel_row  = 0.6;
  o.p_equation      = 0.5;
  o.max_rows        = 6;
  o.max_enum_cols   = 4;
  o.max_line_cols   = 1;
  o.max_width       = 1;
  o.p_singleton_row = 0.03;
  o.p_empty_row     = 0.01;
  list.push_back({"parallel_equations", o});

  o                  = generator_options_t();
  o.max_width        = 1;
  o.max_line_cols    = 3;
  o.p_continuous     = 1.;
  o.p_infinite_bound = 0.25;
  o.p_huge_bound     = 0.1;
  o.max_rows         = 7;
  o.p_singleton_row  = 0.05;
  o.p_empty_row      = 0.01;
  o.p_forcing_side   = 0.25;
  list.push_back({"bounded_continuous", o});

  // Huge finite bounds on most line columns, with parallel rows and equations: columns fixed at
  // a huge bound stay in their rows as huge constants.
  o                  = generator_options_t();
  o.max_line_cols    = 3;
  o.max_enum_cols    = 4;
  o.p_infinite_bound = 0.2;
  o.p_huge_bound     = 0.9;
  o.p_parallel_row   = 0.45;
  o.p_zero_cost      = 0.6;
  o.max_rows         = 6;
  list.push_back({"huge_parallel", o});

  o                      = generator_options_t();
  o.max_line_cols        = 3;
  o.max_enum_cols        = 4;
  o.p_infinite_bound     = 0.2;
  o.p_huge_bound         = 0.9;
  o.p_equation           = 0.45;
  o.p_doubleton_equation = 0.3;
  o.p_parallel_row       = 0.2;
  o.p_zero_cost          = 0.6;
  o.max_rows             = 6;
  list.push_back({"huge_equations", o});

  // Parallel rows of very different scale: a multiple of an earlier row, or that row, with one
  // more row factor up to 2^20, equations and ranged rows among them.
  o                  = generator_options_t();
  o.p_parallel_row   = 0.5;
  o.p_parallel_scale = 0.8;
  o.p_scaled         = 0.;
  o.p_equation       = 0.3;
  o.p_ranged_row     = 0.3;
  o.max_rows         = 7;
  list.push_back({"parallel_scale", o});

  // The models of scale_pair_case, which no options of the generator make.
  list.push_back({scale_pair_profile, generator_options_t()});
  // The models of scale_chain_case.
  list.push_back({scale_chain_profile, generator_options_t()});
  return list;
}

// What the verdict sides found on one result.
struct sides_t {
  int64_t points = 0;
  int64_t failed = 0;
  double worst   = 0.;
};

// The verdict of the profile scale_pair on a result with a reduced model: a point that
// satisfies the reduced model with violation 0 postsolves to a point that the model accepts
// (check_point, tol). Tested at the points with one row of the reduced model at one of its
// sides: for every row, finite side and continuous column of the row, with the other columns
// at their lower bounds and then at their upper bounds (0 for an infinite one), the column
// takes what the side leaves it, moved by single doubles until the reduced point violates
// nothing. `worst` is the largest violation of a row or a bound among the points that failed.
sides_t side_points(const model_t& model, const result_t& result, const tolerances_t& tol)
{
  const model_t& q = result.reduced;
  sides_t report;
  std::vector<double> x(q.ncols), back;
  auto clean = [&]() {
    point_check_t c = check_point(q, x);
    return c.row_violation == 0. && c.bound_violation == 0. && c.integrality_violation == 0.;
  };
  for (bool at_upper : {false, true}) {
    for (int32_t i = 0; i < q.nrows; ++i) {
      for (double side : {q.row_lower[i], q.row_upper[i]}) {
        if (!std::isfinite(side)) { continue; }
        for (int64_t e = q.row_start[i]; e < q.row_start[i + 1]; ++e) {
          int32_t col = q.col_index[e];
          if (q.col_type[col] != 0) { continue; }
          for (int32_t j = 0; j < q.ncols; ++j) {
            double bound = at_upper ? q.col_upper[j] : q.col_lower[j];
            x[j]         = std::isfinite(bound) ? bound : 0.;
          }
          dd_t rest;
          for (int64_t k = q.row_start[i]; k < q.row_start[i + 1]; ++k) {
            if (k != e) { dd_add_product(rest, q.value[k], x[q.col_index[k]]); }
          }
          double value = dd_residual(side, rest) / q.value[e];
          bool found   = false;
          for (double towards : {inf, -inf}) {
            x[col] = value;
            for (int32_t step = 0; step < 4 && !(found = clean()); ++step) {
              x[col] = std::nextafter(x[col], towards);
            }
            if (found) { break; }
          }
          if (!found) { continue; }
          ++report.points;
          result.postsolve.postsolve(x, back);
          point_check_t c = check_point(model, back);
          if (point_feasible(c, tol)) { continue; }
          ++report.failed;
          report.worst = std::fmax(report.worst, std::fmax(c.row_violation, c.bound_violation));
        }
      }
    }
  }
  return report;
}

// Up to three new columns with one entry each, at the end of rows that have entries. A row that
// has a line column gets a narrow integer column; any other row a narrow integer column or a
// line column.
case_t add_singletons(const case_t& c, uint64_t seed, const generator_options_t& g)
{
  oracle::rng_t rng(seed * 0x9e3779b97f4a7c15ull + 12345);
  const model_t& b = c.base;
  std::vector<uint8_t> line;
  if (!oracle::classify(b, g.max_width, line)) { return c; }
  model_t m;
  m.nrows            = b.nrows;
  m.ncols            = b.ncols;
  m.row_lower        = b.row_lower;
  m.row_upper        = b.row_upper;
  m.col_lower        = b.col_lower;
  m.col_upper        = b.col_upper;
  m.cost             = b.cost;
  m.col_type         = b.col_type;
  m.objective_offset = b.objective_offset;
  m.row_start.push_back(0);
  std::vector<double> col_scale = c.col_scale;
  int32_t added                 = 0;
  for (int32_t i = 0; i < b.nrows; ++i) {
    bool has_line = false;
    for (int64_t e = b.row_start[i]; e < b.row_start[i + 1]; ++e) {
      m.col_index.push_back(b.col_index[e]);
      m.value.push_back(b.value[e]);
      has_line = has_line || line[b.col_index[e]];
    }
    if (b.row_start[i + 1] > b.row_start[i] && added < 3 && rng.chance(0.6)) {
      ++added;
      int32_t a = rng.uniform(1, g.max_coefficient);
      if (rng.chance(0.5)) { a = -a; }
      m.col_index.push_back(m.ncols++);
      m.value.push_back(a);
      double cost = rng.chance(0.4) ? 0. : rng.uniform(-3, 3);
      m.cost.push_back(cost);
      if (!has_line && rng.chance(0.4)) {
        bool integer = rng.chance(0.3);
        double lower = rng.chance(0.3) ? -INFINITY : rng.uniform(-3, 3);
        double upper = rng.chance(0.4)
                         ? INFINITY
                         : (std::isinf(lower) ? 0. : lower) + g.max_width + 1 + rng.uniform(0, 6);
        m.col_type.push_back(integer ? 1 : 0);
        m.col_lower.push_back(lower);
        m.col_upper.push_back(upper);
      } else {
        double lower = rng.uniform(-2, 2);
        m.col_type.push_back(1);
        m.col_lower.push_back(lower);
        m.col_upper.push_back(lower + rng.uniform(1, g.max_width < 2 ? 1 : 2));
      }
      col_scale.push_back(1.);
    }
    m.row_start.push_back(m.col_index.size());
  }
  if (added == 0 || !well_formed(m)) { return c; }
  return oracle::make_case(m, c.row_scale, col_scale);
}

// What --skew drew.
struct skew_counts_t {
  int64_t models = 0;  // models with a skewed row
  int64_t rows   = 0;  // rows with a skewed coefficient
  int64_t cols   = 0;  // singleton columns added (--skew-singletons)
};

// The case with skewed rows (see the top of this file). A row counts as a multiple of an
// earlier row when the two have two or more entries in columns that another row holds as well,
// in the same columns, and those entries are proportional in the base model; the rest of a row
// are its singleton columns, as in rules.hpp (e). The skewed coefficient is drawn among those
// entries whose column has both bounds within max_side + 1 of zero in the base model and
// whose term in the model, at the larger of the two bounds, times the largest skew is at most
// oracle::solve_tolerance, in the units of the row and in those of every row of the model
// whose core is a multiple of its core; a row without such an entry stays as it is. The base
// model is that of `c`, with the new singleton columns when with_singleton is set: one in
// each skewed row. A case with a row factor or a column factor stays as it is. With `earlier`
// the rows that get a skewed coefficient are those that a later row is a multiple of.
case_t skew_rows(const case_t& c,
                 uint64_t seed,
                 const generator_options_t& g,
                 bool with_singleton,
                 bool earlier,
                 skew_counts_t& counts)
{
  constexpr int32_t max_steps = 4;
  constexpr double step       = 0x1p-38;
  for (double factor : c.row_scale) {
    if (factor != 1.) { return c; }
  }
  for (double factor : c.col_scale) {
    if (factor != 1.) { return c; }
  }
  oracle::rng_t rng(seed * 0x9e3779b97f4a7c15ull + 424242);
  const model_t& b = c.base;
  std::vector<int32_t> length(b.ncols, 0);
  for (int32_t j : b.col_index) {
    ++length[j];
  }
  auto core = [&](int32_t i) {
    std::vector<int64_t> entries;
    for (int64_t e = b.row_start[i]; e < b.row_start[i + 1]; ++e) {
      if (length[b.col_index[e]] > 1) { entries.push_back(e); }
    }
    return entries;
  };
  struct pick_t {
    int32_t row;
    int32_t col;
    double factor;
  };
  std::vector<pick_t> picks;
  for (int32_t i = 0; i < b.nrows; ++i) {
    std::vector<int64_t> mine = core(i);
    if (mine.size() < 2) { continue; }
    // An earlier row with a core that this one is a multiple of (a later one with `earlier`),
    // and how many times larger than this row the largest row with such a core is, in the
    // model.
    bool multiple = false;
    double larger = 1.;
    for (int32_t k = 0; k < b.nrows; ++k) {
      std::vector<int64_t> other = core(k);
      if (k == i || other.size() != mine.size()) { continue; }
      bool same = true;
      for (size_t n = 0; n < mine.size(); ++n) {
        // Small integers: the two products are exact.
        if (b.col_index[mine[n]] != b.col_index[other[n]] ||
            b.value[mine[n]] * b.value[other[0]] != b.value[other[n]] * b.value[mine[0]]) {
          same = false;
        }
      }
      if (!same) { continue; }
      multiple = multiple || (earlier ? k > i : k < i);
      larger   = std::fmax(larger, std::fabs(c.model.value[other[0]] / c.model.value[mine[0]]));
    }
    if (!multiple) { continue; }
    std::vector<int64_t> small;
    for (int64_t e : mine) {
      int32_t j    = b.col_index[e];
      double bound = std::fmax(std::fabs(c.model.col_lower[j]), std::fabs(c.model.col_upper[j]));
      if (std::fabs(b.col_lower[j]) <= g.max_side + 1 &&
          std::fabs(b.col_upper[j]) <= g.max_side + 1 &&
          std::fabs(c.model.value[e]) * bound * larger * max_steps * step <=
            oracle::solve_tolerance) {
        small.push_back(e);
      }
    }
    if (small.empty()) { continue; }
    int64_t e = small[rng.uniform(0, (int32_t)small.size() - 1)];
    int32_t k = rng.uniform(1, max_steps);
    picks.push_back({i, b.col_index[e], 1. + k * step});
  }
  if (picks.empty()) { return c; }
  model_t m                     = b;
  std::vector<double> col_scale = c.col_scale;
  if (with_singleton) {
    std::vector<uint8_t> line;
    bool in_class = oracle::classify(b, g.max_width, line);
    std::vector<uint8_t> skewed(b.nrows, 0);
    for (const pick_t& pick : picks) {
      skewed[pick.row] = 1;
    }
    m.row_start.assign(1, 0);
    m.col_index.clear();
    m.value.clear();
    for (int32_t i = 0; i < b.nrows; ++i) {
      bool has_line = !in_class;
      for (int64_t e = b.row_start[i]; e < b.row_start[i + 1]; ++e) {
        m.col_index.push_back(b.col_index[e]);
        m.value.push_back(b.value[e]);
        has_line = has_line || line[b.col_index[e]];
      }
      if (skewed[i]) {
        double a = std::ldexp(1., -rng.uniform(7, 14));
        if (rng.chance(0.5)) { a = -a; }
        double cost  = rng.chance(0.4) ? 0. : rng.uniform(-3, 3);
        double lower = 0., upper = 0.;
        if (!has_line && rng.chance(0.5)) {
          upper = g.max_width + 1 + rng.uniform(0, 300);
        } else {
          lower = rng.uniform(-2, 2);
          upper = lower + 1.;
        }
        m.col_index.push_back(m.ncols++);
        m.value.push_back(a);
        m.cost.push_back(cost);
        m.col_type.push_back(1);
        m.col_lower.push_back(lower);
        m.col_upper.push_back(upper);
        col_scale.push_back(1.);
        ++counts.cols;
      }
      m.row_start.push_back(m.col_index.size());
    }
  }
  case_t d = oracle::make_case(m, c.row_scale, col_scale);
  for (const pick_t& pick : picks) {
    for (int64_t e = d.model.row_start[pick.row]; e < d.model.row_start[pick.row + 1]; ++e) {
      if (d.model.col_index[e] == pick.col) { d.model.value[e] *= pick.factor; }
    }
  }
  ++counts.models;
  counts.rows += picks.size();
  return d;
}

// What --free-singletons drew.
struct free_counts_t {
  int64_t models     = 0;  // models with a pair of rows
  int64_t targets    = 0;  // rows with singleton columns in those pairs
  int64_t cols       = 0;  // singleton columns added to them
  int64_t continuous = 0;  // of them, continuous ones: their row holds two line columns
};

// The width upper - lower of a new integer column, at most `wanted` and at least 1, that
// leaves `room`, the factor that new columns may add to the assignments of the enumerated
// columns, two values for each of `others` further columns; the room loses the width + 1
// values of the column. Without room for two values the width is 1 and the model leaves the
// class of the oracle.
int32_t width_within(int32_t wanted, double& room, int32_t others)
{
  int32_t width = std::max(1, wanted);
  while (width > 1 && (width + 1) * std::ldexp(1., others) > room) {
    --width;
  }
  room /= width + 1;
  return width;
}

// One singleton column of a target row of add_free_singletons, with its value at the point
// that the pair is built around.
struct free_single_t {
  double value;
  double lower, upper, cost;
  int8_t integer;
  double at;
};

// The singleton columns of one target row and the offset of its side from the multiple of the
// right-hand side of the equation: integer coefficients; or one size with three decimals; or
// one size k / 512, k / 1024, k / 256 or k / 64, all near 1, 2 or 1/2, which row tightening
// has to scale by up to 1000 to make integral. In a row whose coefficients are no integers the
// columns share the size, so that the values of the row lie that size apart and the tolerance
// of the oracle on such a row (1e-9 of a side of up to 1e8) does not join two of them; with
// three decimals the columns sit at 0 at the point, so that the side is an integer and the
// model holds at the point as its doubles say. `continuous` makes the last column a
// continuous one. `room` is the number of assignments that the integer columns may add
// as a factor (width_within): it loses what they take.
std::vector<free_single_t> free_singles(oracle::rng_t& rng,
                                        bool continuous,
                                        double& room,
                                        double& offset)
{
  static const int32_t decimals[] = {999, 1001, 501, 1499, 1501, 1999, 2001, 2999, 751, 1251};
  static const int32_t dens[]     = {512, 512, 512, 1024, 256, 64};
  static const double costs[]     = {0., 0., 1., -1., 2., -3., 3.};
  int32_t kind                    = rng.uniform(0, 19);
  bool integers = kind < 7, dyadic = kind >= 13;
  int32_t count = integers ? rng.uniform(1, 3) : rng.uniform(2, 3);
  // Every column needs two values at least.
  while (count > 1 && std::ldexp(1., count) > room) {
    --count;
  }
  double size = 0.;
  if (dyadic) {
    int32_t den = dens[rng.uniform(0, 5)];
    int32_t num = 0;
    switch (rng.uniform(0, 5)) {
      case 0: num = den - 1; break;
      case 1: num = den + 1; break;
      case 2: num = den - 3; break;
      case 3: num = den + 5; break;
      case 4: num = 2 * den - 1; break;
      default: num = den / 2 + 1; break;
    }
    size = (double)num / den;
  } else if (!integers) {
    size = decimals[rng.uniform(0, 9)] / 1000.;
  }
  std::vector<free_single_t> singles;
  offset = 0.;
  for (int32_t k = 0; k < count; ++k) {
    free_single_t s;
    s.value = integers ? rng.uniform(1, 3) : size;
    if (rng.chance(0.5)) { s.value = -s.value; }
    bool wide = rng.chance(integers ? 0.3 : 0.8);
    if (wide) {
      s.lower = rng.uniform(-3, 0);
      s.upper = s.lower + rng.uniform(2, 3);
    } else {
      s.lower = rng.uniform(-2, 2);
      s.upper = s.lower + rng.uniform(1, 2);
    }
    // Three decimals: the column has 0 inside its bounds and sits there.
    if (!integers && !dyadic) {
      s.lower = -rng.uniform(0, 2);
      s.upper = rng.uniform(s.lower == 0. ? 1 : 0, 2);
    }
    // No wider than the room allows, with the other columns of the row at two values each.
    int32_t width = width_within((int32_t)(s.upper - s.lower), room, count - 1 - k);
    while (s.upper - s.lower > width) {
      if (s.lower < 0.) {
        ++s.lower;
      } else {
        --s.upper;
      }
    }
    s.at = rng.uniform((int32_t)s.lower, (int32_t)s.upper);
    if ((s.lower <= 0. && s.upper >= 0. && rng.chance(0.7)) || (!integers && !dyadic)) {
      s.at = 0.;
    }
    s.cost    = costs[rng.uniform(0, 6)];
    s.integer = 1;
    if (continuous && k == count - 1) {
      s.integer    = 0;
      int32_t ends = rng.uniform(0, 9);
      if (ends < 3) {
        s.lower = -INFINITY;
        s.upper = INFINITY;
      } else if (ends < 5) {
        s.upper = INFINITY;
      } else if (ends < 7) {
        s.lower = -INFINITY;
      }
    }
    offset += s.value * s.at;
    singles.push_back(s);
  }
  return singles;
}

// --free-singletons: on top of the case, with a probability of 0.85, an equation
// E = e * (a . x) = e * b and one row (one time in four, two rows)
// T = t * m * (a . x) + c . s {=, >=, <=, range}, which is parallel to E up to its singleton
// columns s. Their coefficients c are not scaled with the row (free_singles): the subtraction
// of E leaves c . s next to a side that is exactly 0, or a small integer or a multiple of the
// size of c, where the rows are multiples as their doubles say, and next to the rounding of
// t * m / e times e * b where the engine forms that factor first (options_t::subtraction_shift
// factor): a column then reads that rounding divided by a coefficient of size 1, and row
// tightening reads it times up to 1000 (class B13 of the numerical defects). --singletons
// cannot draw it: its columns are part of the base row and carry the factor of the row.
// The pair, in a ratio t * m : e that is mostly no double:
// - four times in ten small factors (2 : 3, 14 : 41, 28 : 82, 3 : 7, ...) and a right-hand
//   side b of 1e5 to 1e7 and more, so that the sides lie between 1e5 and 1e8;
// - four times in ten row factors of 1e5 to 4e6 as p_parallel_scale draws them (524288,
//   999999, 1000003, ...) against another one, a small one or a random one below it, and a
//   small b;
// - else a random e up to 5e6 and a random t below it.
//   Three times in ten the side of E lies within 50 * e of the limit of the step, 1e8.
// The core a . x has two columns, one time in four three: a continuous column x0 of its own,
// free or with one bound next to its value (an equation of integer columns alone is scaled
// by row tightening before the parallel rows see it), and integer columns with the
// coefficients +-1, 2, 3, 5: an enumerated column of the base model where it has one, half of
// the time, else a new one with bounds one or two apart. E fixes x0 for every value of the
// others, so the pair asks nothing of the base model through them while x0 is free.
// The sides of T are those of the point that the pair is built around, an inequality one or
// two units of an integer row off it one time in two. One target in eight gets a continuous
// singleton column: its row then holds two line columns and the oracle cannot decide the
// model (base-outside-class). Nothing here is scaled: the base rows are the rows of the
// model.
case_t add_free_singletons(const case_t& c,
                           uint64_t seed,
                           const generator_options_t& g,
                           free_counts_t& counts)
{
  static const int32_t ratios[][2]   = {{2, 3},
                                        {14, 41},
                                        {28, 82},
                                        {3, 7},
                                        {5, 11},
                                        {1, 3},
                                        {2, 7},
                                        {3, 5},
                                        {5, 6},
                                        {7, 9},
                                        {10, 13},
                                        {6, 7},
                                        {9, 10},
                                        {11, 13},
                                        {5, 7},
                                        {4, 6}};
  static const int32_t large[]       = {99991,
                                        262144,
                                        524288,
                                        786433,
                                        999983,
                                        999999,
                                        1000003,
                                        1048576,
                                        1234567,
                                        2097151,
                                        3000017,
                                        4166666};
  static const int32_t medium[]      = {3, 7, 11, 100, 1000, 12345, 65537};
  static const int32_t big_side[]    = {100000, 1000000, 3000000, 10000000, 8388608, 7654321};
  static const int32_t low_side[]    = {1, 2, 8, 24, 24, 24, 50, 96};
  static const int32_t any_side[]    = {1, 24, 1000, 100000};
  static const int32_t core_values[] = {-5, -3, -2, -1, 1, 2, 3, 5};
  static const int32_t multiples[]   = {1, 1, 1, 1, 1, 1, -1, -1, 2, -2};
  // The size limit of a subtraction (tol.feasibility / tol.side_error), less room for the
  // singleton columns of a target.
  constexpr int32_t limit = 100000000 - 100;
  const model_t& b        = c.base;
  // The sizes of the base model go into the seed: the profiles of one seed get other pairs.
  oracle::rng_t rng((seed + 1000003ull * (uint64_t)(b.nrows + 31 * b.ncols + 961 * b.nnz())) *
                      0x9e3779b97f4a7c15ull +
                    0x6672656573696e67ull);
  if (!rng.chance(0.85)) { return c; }
  std::vector<uint8_t> line, enumerated_wide;
  if (!oracle::classify(b, g.max_width, line)) { return c; }
  // The oracle enumerates up to check_max_assignments assignments, and the new integer
  // columns are up to max_new_width wide: the factor that they may add to the assignments of
  // the columns of the base model that are enumerated at that width. Without room for a
  // target with one column of two values next to a core column of two values, no pair.
  constexpr int32_t max_new_width = 3;
  if (!oracle::classify(b, std::max(g.max_width, max_new_width), enumerated_wide)) { return c; }
  double room =
    oracle::check_max_assignments / std::fmax(1., oracle::assignments(b, enumerated_wide));
  if (room < 4.) { return c; }

  int32_t t = 1, e = 1, size = 1;
  int32_t kind = rng.uniform(0, 9);
  if (kind < 4) {
    int32_t pick = rng.uniform(0, 15);
    t            = ratios[pick][0];
    e            = ratios[pick][1];
    size         = big_side[rng.uniform(0, 5)];
  } else if (kind < 8) {
    e            = large[rng.uniform(0, 11)];
    int32_t from = rng.uniform(0, 2);
    t            = from == 0   ? large[rng.uniform(0, 11)]
                   : from == 1 ? medium[rng.uniform(0, 6)]
                               : rng.uniform(1, e);
    size         = low_side[rng.uniform(0, 7)];
  } else {
    e    = rng.uniform(2, 5000000);
    t    = rng.uniform(1, e);
    size = any_side[rng.uniform(0, 3)];
  }
  if (t > e) { std::swap(t, e); }
  // |b| is at most `most`, and at most four more with the rounding of x0 below.
  int32_t most      = limit / e - 5;
  int32_t magnitude = (int32_t)std::min<int64_t>((int64_t)size * rng.uniform(1, 4), most);
  if (rng.chance(0.3)) { magnitude = std::max(1, most - rng.uniform(0, 50)); }
  if (rng.chance(0.5)) { magnitude = -magnitude; }

  // The core: column, coefficient and value at the point; x0 is the first new column.
  model_t m                     = b;
  std::vector<double> col_scale = c.col_scale;
  auto new_col                  = [&](double lower, double upper, double cost, int8_t integer) {
    m.col_lower.push_back(lower);
    m.col_upper.push_back(upper);
    m.cost.push_back(cost);
    m.col_type.push_back(integer);
    col_scale.push_back(1.);
    return m.ncols++;
  };
  std::vector<int32_t> enumerated;
  for (int32_t j = 0; j < b.ncols; ++j) {
    if (!line[j] && std::ceil(b.col_lower[j]) <= std::floor(b.col_upper[j])) {
      enumerated.push_back(j);
    }
  }
  int32_t ncore = rng.chance(0.25) ? 3 : 2;
  std::vector<int32_t> core_col(ncore), core_a(ncore);
  int64_t rest = 0;
  for (int32_t k = 0; k < ncore; ++k) {
    core_a[k] = core_values[rng.uniform(0, 7)];
  }
  int32_t x0  = new_col(0., 0., 0., 0);
  core_col[0] = x0;
  for (int32_t k = 1; k < ncore; ++k) {
    int32_t at = 0;
    if (!enumerated.empty() && rng.chance(0.5)) {
      int32_t pick = rng.uniform(0, (int32_t)enumerated.size() - 1);
      core_col[k]  = enumerated[pick];
      enumerated.erase(enumerated.begin() + pick);
      at = rng.uniform((int32_t)std::ceil(b.col_lower[core_col[k]]),
                       (int32_t)std::floor(b.col_upper[core_col[k]]));
    } else {
      int32_t lower = rng.uniform(-3, 3);
      int32_t wide  = rng.uniform(1, 2);
      // Room is left for one target with one column.
      int32_t upper = lower + width_within(wide, room, ncore - 1 - k + 1);
      int32_t cost  = rng.uniform(-3, 3);
      core_col[k]   = new_col(lower, upper, cost, 1);
      at            = rng.uniform(lower, upper);
    }
    rest += (int64_t)core_a[k] * at;
  }
  int64_t x0_at = (magnitude - rest) / core_a[0];
  int64_t rhs   = core_a[0] * x0_at + rest;
  int32_t ends  = rng.uniform(0, 3);
  if (ends < 2) {
    m.col_lower[x0] = -INFINITY;
    m.col_upper[x0] = INFINITY;
  } else if (ends == 2) {
    m.col_lower[x0] = (double)(x0_at - rng.uniform(0, 3));
    m.col_upper[x0] = INFINITY;
    m.cost[x0]      = std::max(0, rng.uniform(-1, 2));
  } else {
    m.col_lower[x0] = -INFINITY;
    m.col_upper[x0] = (double)(x0_at + rng.uniform(0, 3));
    m.cost[x0]      = -std::max(0, rng.uniform(-1, 2));
  }

  // The rows, each as its entries by column and its sides; E is the first.
  struct row_t {
    std::map<int32_t, double> entries;
    double lower, upper;
  };
  std::vector<row_t> rows(1);
  for (int32_t k = 0; k < ncore; ++k) {
    rows[0].entries[core_col[k]] = (double)e * core_a[k];
  }
  rows[0].lower = rows[0].upper = (double)e * (double)rhs;
  int32_t targets               = rng.chance(0.25) && room >= 8. ? 2 : 1;
  int64_t singles = 0, continuous = 0;
  for (int32_t q = 0; q < targets; ++q) {
    // The first target leaves the second one room for a column.
    double mine = q + 1 < targets ? room / 2. : room;
    room /= mine;
    if (q > 0) {
      int32_t from = rng.uniform(0, 2);
      t            = from == 0   ? large[rng.uniform(0, 11)]
                     : from == 1 ? ratios[rng.uniform(0, 15)][0]
                                 : rng.uniform(1, e);
      if (t > e) { t = rng.uniform(1, e); }
    }
    int32_t multiple = multiples[rng.uniform(0, 9)];
    if (std::abs(multiple) > 1 && std::fabs((double)t * multiple * (double)rhs) > limit) {
      multiple = multiple > 0 ? 1 : -1;
    }
    row_t row;
    for (int32_t k = 0; k < ncore; ++k) {
      row.entries[core_col[k]] = (double)t * multiple * core_a[k];
    }
    bool with_continuous             = rng.chance(0.125);
    double offset                    = 0.;
    std::vector<free_single_t> drawn = free_singles(rng, with_continuous, mine, offset);
    room *= mine;
    bool integral = true;
    for (const free_single_t& s : drawn) {
      row.entries[new_col(s.lower, s.upper, s.cost, s.integer)] = s.value;
      integral = integral && s.value == std::floor(s.value);
      continuous += s.integer == 0;
    }
    singles += drawn.size();
    // The row at the point: exact, an integer or a multiple of a size k / 2^n below 1e8.
    double at    = (double)t * multiple * (double)rhs + offset;
    double unit  = integral ? 1. : std::fabs(drawn[0].value);
    int32_t form = rng.uniform(0, 9);
    // Three decimals: the sides of an inequality are those of the point, an integer.
    bool exact_unit = integral || unit * 1024. == std::floor(unit * 1024.);
    double delta    = exact_unit && rng.chance(0.5) ? unit * rng.uniform(1, 2) : 0.;
    if (form < 5) {
      row.lower = row.upper = at;
    } else if (form < 7) {
      row.lower = at - delta;
      row.upper = INFINITY;
    } else if (form < 9) {
      row.lower = -INFINITY;
      row.upper = at + delta;
    } else {
      row.lower = at - delta;
      row.upper = at + (exact_unit ? unit * rng.uniform(0, 2) : 0.);
    }
    rows.push_back(row);
  }
  // In a random order behind the rows of the case.
  for (size_t k = rows.size(); k > 1; --k) {
    std::swap(rows[k - 1], rows[rng.uniform(0, (int32_t)k - 1)]);
  }
  std::vector<double> row_scale = c.row_scale;
  for (const row_t& row : rows) {
    for (const auto& entry : row.entries) {
      m.col_index.push_back(entry.first);
      m.value.push_back(entry.second);
    }
    m.row_start.push_back(m.col_index.size());
    m.row_lower.push_back(row.lower);
    m.row_upper.push_back(row.upper);
    row_scale.push_back(1.);
    ++m.nrows;
  }
  if (!well_formed(m)) { return c; }
  ++counts.models;
  counts.targets += targets;
  counts.cols += singles;
  counts.continuous += continuous;
  return oracle::make_case(m, row_scale, col_scale);
}

// --columns: the knobs of the generator that draw singleton columns and forcing columns.
generator_options_t with_columns(generator_options_t o)
{
  o.p_singleton_col       = std::fmax(o.p_singleton_col, 0.5);
  o.p_singleton_line      = 0.7;
  o.p_singleton_zero_cost = 0.5;
  o.max_singleton_cols    = 4;
  o.max_row_singletons    = 2;
  o.p_forcing_col         = 0.5;
  return o;
}

// --probing: the knob of the generator that draws probing rows.
generator_options_t with_probing(generator_options_t o, bool wide)
{
  o.p_probing_row    = 0.7;
  o.max_probing_rows = 3;
  o.probing_wide     = wide;
  return o;
}

// The options of a seed: three seeds in ten keep the defaults; one each has primal-only mode;
// one family or one reduction of the column rules switched off; a random subset of the families
// and of those reductions (each on with probability 3/4), a random mode and a random setting of
// merge_integers; a rebuild after every phase; no rebuild; tiny budgets; few rounds and passes,
// half of them with the two limits of the singleton-column rules at their tightest.
// Whatever the variant is, three seeds in eight change a setting of simple probing: the limit
// on the scale of an alias at 2, so that rows are left for it; the same at 1e8, so that a column
// with the smallest huge bound passes it and the size of its offset decides; the balance test
// with two tolerances. These three stay here, drawn from the seed itself: --switches draws other
// values of the same settings from its table (switch_values.hpp), which then stand.
options_t variant(uint64_t seed)
{
  options_t o;
  uint64_t v = seed % 10, w = seed / 10;
  switch (v) {
    case 3: o.primal_only = true; break;
    case 4: {
      uint64_t pick = w % (rule::count + sub_rule::count);
      if (pick < rule::count) {
        o.enabled[pick] = false;
      } else {
        o.sub_enabled[pick - rule::count] = false;
      }
      break;
    }
    case 5: {
      oracle::rng_t rng(w);
      for (int32_t r = 0; r < rule::count; ++r) {
        o.enabled[r] = rng.chance(0.75);
      }
      for (int32_t s = 0; s < sub_rule::count; ++s) {
        o.sub_enabled[s] = rng.chance(0.75);
      }
      o.primal_only    = rng.chance(0.5);
      o.merge_integers = (merge_integers_t)rng.uniform(0, 2);
      break;
    }
    case 6:
      o.rebuild_dead_fraction  = 0.;
      o.rebuild_fixed_fraction = 0.;
      break;
    case 7:
      o.rebuild_dead_fraction  = 2.;
      o.rebuild_fixed_fraction = 2.;
      break;
    case 8:
      for (budget_t& b : o.budget) {
        b = (w & 1) ? budget_t{0.25, 0.125, 0} : budget_t{0., 0., 20};
      }
      break;
    case 9:
      o.max_rounds            = 1 + (w & 1);
      o.max_cascade_passes    = 1 + ((w >> 1) & 1);
      o.parallel_bucket_limit = 1;
      if ((w >> 2) & 1) {
        o.pivot_growth_limit = 1.;
        o.saved_row_factor   = 0.;
      }
      break;
    default: break;
  }
  uint64_t probing = (seed * 0xd6e8feb86659fd93ull) >> 61;
  if (probing == 0) { o.alias_scale_limit = 2.; }
  if (probing == 1) { o.alias_scale_limit = 1e8; }
  if (probing == 2) { o.probing_balance = 2.; }
  return o;
}

// The values that --pin takes: the table and the values for measurements behind it.
constexpr int32_t value_count = switch_count + gprs_tools::pinned_only_count;

// The two results are one: the reduced model, the record stack, and the images of two points
// of the reduced model (every column at its lower bound, or its upper bound, or 0; and the
// same from the upper bound), which is where the choices of the undo show.
bool same_result(const result_t& a, const result_t& b)
{
  if (a.status != b.status || a.hash != b.hash ||
      postsolve_hash(a.postsolve) != postsolve_hash(b.postsolve)) {
    return false;
  }
  if (!gprs_check::carries_model(a.status)) { return true; }
  const model_t& m = a.reduced;
  std::vector<double> point(m.ncols), x, y;
  for (int32_t from_upper = 0; from_upper < 2; ++from_upper) {
    for (int32_t j = 0; j < m.ncols; ++j) {
      double first = from_upper ? m.col_upper[j] : m.col_lower[j];
      double other = from_upper ? m.col_lower[j] : m.col_upper[j];
      point[j]     = std::isfinite(first) ? first : std::isfinite(other) ? other : 0.;
    }
    a.postsolve.postsolve(point, x);
    b.postsolve.postsolve(point, y);
    if (x != y) { return false; }
  }
  return true;
}

// One seed in four, whatever its variant is: the reduced model of its result is presolved again.
bool sampled(uint64_t seed) { return ((seed * 0x9e3779b97f4a7c15ull) >> 62) == 0; }

// A feasible point of the reduced model, or its far point, postsolves to a point that the model
// rejects. The stack keeps its contract. False for a reduced model outside the oracle class.
bool relaxed(const case_t& c, const options_t& options, const result_t& result)
{
  std::vector<uint8_t> line;
  model_t in_class;
  if (!well_formed(result.reduced) ||
      !oracle::into_class(result.reduced, oracle::check_max_assignments, in_class, line)) {
    return false;
  }
  oracle::solution_t red = oracle::solve(in_class, line, (int32_t)oracle::check_max_assignments);
  std::vector<double> x;
  auto rejected = [&](const std::vector<double>& point) {
    result.postsolve.postsolve(point, x);
    return !point_feasible(check_point(c.model, x), options.tol);
  };
  if (red.outcome == oracle::outcome_t::optimal && rejected(red.x)) { return true; }
  for (size_t k = 0; k < red.feasible.size(); ++k) {
    if (rejected(red.feasible[k]) || rejected(red.far[k])) { return true; }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: gprs_fuzz <first seed> <seeds per profile> [--singletons] [--columns] "
                 "[--probing] [--probing-wide] [--profile <name>] [--switches] [--table <n>] "
                 "[--pin <value>] [--skew] [--skew-singletons] [--skew-kept] "
                 "[--parallel-skew-units <x>] [--subtraction-shift <exact|factor>] "
                 "[--free-singletons]\n"
                 "--switches draws from these values, --table <n> from the first n of them (");
    for (int32_t length : gprs_tools::switch_table_lengths) {
      if (length != switch_count) { std::fprintf(stderr, "%d, ", length); }
    }
    std::fprintf(stderr, "%d), and --pin sets one of them:\n", switch_count);
    for (int32_t k = 0; k < switch_count; ++k) {
      std::fprintf(stderr, " %s", switch_value(k).name);
    }
    std::fprintf(stderr,
                 "\n--pin also sets one of these values for measurements, which are not valid "
                 "or not settled and are never drawn:\n");
    for (int32_t k = switch_count; k < value_count; ++k) {
      std::fprintf(stderr, " %s", switch_value(k).name);
    }
    std::fprintf(stderr, "\n");
    return 2;
  }
  uint64_t first   = std::strtoull(argv[1], nullptr, 10);
  uint64_t count   = std::strtoull(argv[2], nullptr, 10);
  bool singletons  = false;
  bool columns     = false;
  bool probing     = false;
  bool wide        = false;
  bool switches    = false;
  int32_t pin      = -1;
  int32_t table    = switch_count;
  const char* only = nullptr;
  bool skew = false, skew_singletons = false, skew_kept = false, has_skew_units = false;
  double skew_units = 0.;
  // --subtraction-shift: 0 for exact, 1 for factor, -1 without the flag.
  int32_t shift        = -1;
  bool free_singletons = false;
  free_counts_t free_counts;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--free-singletons")) { free_singletons = true; }
    if (!std::strcmp(argv[i], "--subtraction-shift") && i + 1 < argc) {
      ++i;
      shift = !std::strcmp(argv[i], "exact") ? 0 : !std::strcmp(argv[i], "factor") ? 1 : -1;
      if (shift < 0) {
        std::fprintf(stderr, "gprs_fuzz: %s is no value of --subtraction-shift\n", argv[i]);
        return 2;
      }
      continue;
    }
    if (!std::strcmp(argv[i], "--singletons")) { singletons = true; }
    if (!std::strcmp(argv[i], "--columns")) { columns = true; }
    if (!std::strcmp(argv[i], "--probing")) { probing = true; }
    if (!std::strcmp(argv[i], "--probing-wide")) { probing = wide = true; }
    if (!std::strcmp(argv[i], "--switches")) { switches = true; }
    if (!std::strcmp(argv[i], "--profile") && i + 1 < argc) { only = argv[++i]; }
    if (!std::strcmp(argv[i], "--skew")) { skew = true; }
    if (!std::strcmp(argv[i], "--skew-singletons")) { skew = skew_singletons = true; }
    if (!std::strcmp(argv[i], "--skew-kept")) { skew = skew_kept = true; }
    if (!std::strcmp(argv[i], "--parallel-skew-units") && i + 1 < argc) {
      skew_units     = std::atof(argv[++i]);
      has_skew_units = true;
    }
    if (!std::strcmp(argv[i], "--table") && i + 1 < argc) {
      table = std::atoi(argv[++i]);
      if (!gprs_tools::is_table_length(table)) {
        std::fprintf(stderr, "gprs_fuzz: the table never had %s values\n", argv[i]);
        return 2;
      }
    }
    if (!std::strcmp(argv[i], "--pin") && i + 1 < argc) {
      pin = gprs_tools::switch_index(argv[++i]);
      if (pin < 0) {
        std::fprintf(stderr, "gprs_fuzz: %s is no value of --pin\n", argv[i]);
        return 2;
      }
      switches = true;
    }
  }
  // The side shifts of the subtractions, summed, and the results with one that differs.
  subtraction_stats_t shifts;
  int64_t shift_results = 0;
  skew_counts_t skew_counts;
  std::map<std::string, int64_t> tally;
  int64_t models = 0, outside = 0, base_outside = 0, failures = 0, reduced = 0, mutated = 0;
  int64_t findings[rule::count] = {};
  int64_t dual_findings         = 0;
  int64_t crush_results = 0, crush_dual = 0, crush_points = 0, crush_skipped = 0;
  int64_t second_runs = 0, second_changed = 0;
  int64_t o_only_carried = 0, carried = 0, s_fail = 0, s_only = 0, s_outside = 0, both = 0,
          o_only = 0, missed_relaxed = 0;
  int64_t rows_tested = 0, kept_tested = 0, kept_parallel = 0, kept_untested = 0;
  int64_t subtracted = 0, added_rows = 0, added_tested = 0, added_untested = 0;
  double worst = 0., multiplier = 0.;
  // By reduction of the singleton-column rules: results with a finding, and findings.
  const int32_t reductions[4] = {sub_rule::free_singleton,
                                 sub_rule::free_singleton_dual,
                                 sub_rule::zero_cost_singleton,
                                 sub_rule::forcing_column};
  int64_t sub_results[4] = {}, sub_found[4] = {};
  // Results with a record of the kind: defined, defined with the dual flag, interval, forcing.
  int64_t kind_results[4] = {};
  int64_t box_tested = 0, snapshot_tested = 0, snapshot_untested = 0, limited_results = 0;
  int64_t probing_results = 0, probing_aliases = 0, probing_no_row = 0, probing_depth = 0;
  column_stats_t probing_sum;
  // By value of switch_values: models with it alone, those of them whose result it changed,
  // and models with it next to other drawn values.
  int64_t switch_alone[value_count] = {}, switch_changed[value_count] = {},
          switch_combined[value_count] = {};
  int64_t switch_models = 0, switch_differ = 0;
  std::vector<uint8_t> drawn;
  int64_t side_results = 0, side_tested = 0, side_failed = 0;
  double side_worst       = 0.;
  int64_t accepted_models = 0, accepted_infeasible = 0, accepted_exact = 0, accepted_rejected = 0;
  std::vector<double> accepted, crushed;
  taken_t taken = taken_t::no;
  std::map<std::string, int64_t> parts;
  int64_t show_missed =
    std::getenv("GPRS_FUZZ_SHOW") ? std::atoll(std::getenv("GPRS_FUZZ_SHOW")) : 0;
  bool list_failures = std::getenv("GPRS_FUZZ_LIST") != nullptr;
  int32_t off        = -1;
  if (const char* name = std::getenv("GPRS_FUZZ_OFF")) {
    for (int32_t r = 0; r < rule::count; ++r) {
      if (!std::strcmp(name, rule_name(r))) { off = r; }
    }
    if (off < 0) {
      std::fprintf(stderr, "GPRS_FUZZ_OFF: %s is no rule family\n", name);
      return 2;
    }
  }
  for (const profile_t& profile : profiles()) {
    if (only && std::strcmp(only, profile.name)) { continue; }
    generator_options_t generator = columns ? with_columns(profile.options) : profile.options;
    bool pairs                    = !std::strcmp(profile.name, scale_pair_profile);
    bool chains                   = !std::strcmp(profile.name, scale_chain_profile);
    if (probing) { generator = with_probing(generator, wide); }
    for (uint64_t seed = first; seed < first + count; ++seed) {
      case_t c = pairs    ? scale_pair_case(seed)
                 : chains ? scale_chain_case(seed, accepted, taken)
                          : oracle::generate(seed, generator);
      if (singletons && !pairs && !chains) {
        case_t d = add_singletons(c, seed, profile.options);
        mutated += d.model.ncols != c.model.ncols;
        c = d;
      }
      if (free_singletons && !pairs && !chains) {
        c = add_free_singletons(c, seed, profile.options, free_counts);
      }
      if (skew && !pairs && !chains) {
        c = skew_rows(c, seed, profile.options, skew_singletons, skew_kept, skew_counts);
      }
      options_t options = variant(seed);
      if (off >= 0) { options.enabled[off] = false; }
      if (has_skew_units) { options.parallel_skew_units = skew_units; }
      if (shift >= 0) { options.subtraction_shift = (subtraction_shift_t)shift; }
      options_t without = options;
      if (pin >= 0) {
        drawn.assign(value_count, 0);
        drawn[pin] = 1;
        switch_value(pin).set(options);
      } else if (switches) {
        gprs_tools::draw_switches(seed, table, options, drawn);
      }
      result_t result = presolve(c.model, options);
      // The drawn values, for the lines that report a failure.
      std::string with;
      if (switches) {
        int32_t count = 0, last = -1;
        for (int32_t k = 0; k < value_count; ++k) {
          if (drawn[k]) {
            ++count;
            last = k;
            with += std::string(with.empty() ? " switches " : ",") + switch_value(k).name;
          }
        }
        bool differs = count > 0 && !same_result(result, presolve(c.model, without));
        ++switch_models;
        switch_differ += differs;
        if (count == 1) {
          ++switch_alone[last];
          switch_changed[last] += differs;
        } else {
          for (int32_t k = 0; k < value_count; ++k) {
            switch_combined[k] += drawn[k];
          }
        }
      }
      verdict_t v = oracle::check_result(c, options, result);
      ++models;
      dual_findings += result.dual_findings;
      for (int32_t k = 0; k < 4; ++k) {
        sub_results[k] += result.sub_findings[reductions[k]] > 0;
        sub_found[k] += result.sub_findings[reductions[k]];
      }
      bool has_kind[4] = {};
      for (const col_from_rows_record_t& r : result.postsolve.col_from_rows) {
        has_kind[r.kind == col_from_rows_kind_t::defined    ? (r.dual ? 1 : 0)
                 : r.kind == col_from_rows_kind_t::interval ? 2
                                                            : 3] = true;
      }
      for (int32_t k = 0; k < 4; ++k) {
        kind_results[k] += has_kind[k];
      }
      limited_results += result.columns.growth_refused + result.columns.saved_row_refused > 0;
      int64_t aliases = 0;
      for (const alias_record_t& r : result.postsolve.aliases) {
        if (r.origin != alias_origin_t::probing) { continue; }
        ++aliases;
        probing_no_row += r.row == -1;
      }
      probing_results += aliases > 0;
      probing_aliases += aliases;
      probing_sum.probing_rows += result.columns.probing_rows;
      probing_sum.probing_rows_deleted += result.columns.probing_rows_deleted;
      probing_sum.probing_rows_cut += result.columns.probing_rows_cut;
      probing_sum.probing_connected += result.columns.probing_connected;
      probing_sum.probing_unit_refused += result.columns.probing_unit_refused;
      probing_sum.probing_scale_refused += result.columns.probing_scale_refused;
      probing_sum.probing_narrow_refused += result.columns.probing_narrow_refused;
      probing_sum.probing_size_refused += result.columns.probing_size_refused;
      probing_sum.probing_slack_refused += result.columns.probing_slack_refused;
      probing_sum.probing_deep_batches += result.columns.probing_deep_batches;
      if (result.columns.alias_depth > probing_depth) {
        probing_depth = result.columns.alias_depth;
      }
      shifts.add(result.subtractions);
      shift_results += result.subtractions.differ > 0;
      // The verdicts sides, second and accepted on one result of a presolve with the options
      // `ran`; `how` names that presolve in a failure line.
      auto judge =
        [&](const result_t& judged, const options_t& ran, const char* how, bool with_accepted) {
          if (with_accepted && !accepted.empty() &&
              point_feasible(check_point(c.model, accepted), options.tol)) {
            ++accepted_models;
            if (judged.status == status_t::infeasible && ++accepted_infeasible <= show_missed + 3) {
              std::printf(
                "ACCEPTED profile %s seed %llu variant %llu%s: reported infeasible, and the model "
                "accepts the point y = %.17g, z = %.17g\n%s\n",
                profile.name,
                (unsigned long long)seed,
                (unsigned long long)(seed % 10),
                how,
                accepted[0],
                accepted[1],
                accepted_infeasible <= show_missed + 1 ? oracle::to_code(c).c_str() : "");
            }
            point_check_t at = check_point(c.model, accepted);
            if (gprs_check::carries_model(judged.status) && at.row_violation == 0. &&
                at.bound_violation == 0.) {
              ++accepted_exact;
              judged.postsolve.crush(accepted, crushed);
              if (!point_feasible(check_point(judged.reduced, crushed), options.tol) &&
                  ++accepted_rejected <= show_missed + 3) {
                std::printf(
                  "ACCEPTED profile %s seed %llu variant %llu%s: the reduced model rejects the "
                  "point y = %.17g, z = %.17g, which satisfies the model exactly\n%s\n",
                  profile.name,
                  (unsigned long long)seed,
                  (unsigned long long)(seed % 10),
                  how,
                  accepted[0],
                  accepted[1],
                  accepted_rejected <= show_missed + 1 ? oracle::to_code(c).c_str() : "");
              }
            }
          }
          if (!gprs_check::carries_model(judged.status)) { return; }
          sides_t s = side_points(c.model, judged, options.tol);
          ++side_results;
          side_tested += s.points;
          if (s.failed > 0) {
            if (s.worst > side_worst) { side_worst = s.worst; }
            if (++side_failed <= show_missed + 3) {
              std::printf(
                "SIDES profile %s seed %llu variant %llu%s: %lld of %lld points of the reduced "
                "model with a row at a side postsolve to a point that the model rejects, by up "
                "to %g\n%s\n",
                profile.name,
                (unsigned long long)seed,
                (unsigned long long)(seed % 10),
                how,
                (long long)s.failed,
                (long long)s.points,
                s.worst,
                side_failed <= show_missed + 1 ? oracle::to_code(c).c_str() : "");
            }
          }
          if (!chains || !judged.fixed_point) { return; }
          ++second_runs;
          if (presolve(judged.reduced, ran).status != status_t::unchanged) {
            if (++second_changed <= show_missed + 3) {
              std::printf(
                "SECOND profile %s seed %llu variant %llu%s: the presolve of the reduced "
                "model of a fixed point changes it\n%s\n",
                profile.name,
                (unsigned long long)seed,
                (unsigned long long)(seed % 10),
                how,
                second_changed <= show_missed ? oracle::to_code(c).c_str() : "");
            }
          }
        };
      if (pairs) { judge(result, options, with.c_str(), false); }
      if (chains) {
        options_t alone;
        alone.enabled.fill(false);
        alone.enabled[rule::parallel_rows] = true;
        if (shift >= 0) { alone.subtraction_shift = (subtraction_shift_t)shift; }
        // The drawn values: those of the parallel rows act here, the others on no rule that is
        // switched on.
        options_t valued = alone;
        if (switches) {
          for (int32_t k = 0; k < value_count; ++k) {
            if (drawn[k]) { switch_value(k).set(valued); }
          }
        }
        judge(presolve(c.model, valued), valued, (", parallel rows alone" + with).c_str(), true);
        if (taken != taken_t::no) {
          alone.parallel_unequal_sides = true;
          alone.parallel_skew_units    = inf;
          judge(presolve(c.model, alone),
                alone,
                ", parallel rows alone with unequal sides",
                taken == taken_t::all);
        }
      }
      if (v.ok && v.crushed_points > 0) {
        ++crush_results;
        crush_dual += result.dual_findings > 0;
        crush_points += v.crushed_points;
      }
      crush_skipped += v.skipped_points;
      if (result.fixed_point && gprs_check::carries_model(result.status) && sampled(seed)) {
        ++second_runs;
        if (presolve(result.reduced, options).status != status_t::unchanged) {
          if (++second_changed <= show_missed + 3) {
            std::printf(
              "SECOND profile %s seed %llu variant %llu%s: the presolve of the reduced "
              "model of a fixed point changes it\n%s\n",
              profile.name,
              (unsigned long long)seed,
              (unsigned long long)(seed % 10),
              with.c_str(),
              second_changed <= show_missed ? oracle::to_code(c).c_str() : "");
          }
        }
      }
      bool s_bad = false;
      std::string part;
      if (gprs_check::carries_model(result.status)) {
        ++carried;
        gprs_check::structure_report_t s = gprs_check::structure_check(c.model, result, options);
        rows_tested += s.rows_tested;
        kept_tested += s.kept_tested;
        kept_parallel += s.kept_parallel;
        kept_untested += s.kept_untested;
        subtracted += !result.postsolve.row_additions.empty();
        added_rows += s.added_rows;
        added_tested += s.added_tested;
        added_untested += s.added_untested;
        if (s.added_multiplier > multiplier) { multiplier = s.added_multiplier; }
        box_tested += s.box_tested;
        snapshot_tested += s.snapshot_tested;
        snapshot_untested += s.snapshot_untested;
        if (!s.stack_error.empty()) { part += " stack"; }
        if (s.lost_integers) { part += " types"; }
        if (s.bound_failures) { part += " bounds"; }
        if (s.row_failures) { part += " rows"; }
        if (s.kept_failures) { part += " kept_rows"; }
        if (s.added_failures) { part += " added_rows"; }
        if (s.box_failures || s.integral_failures || s.snapshot_failures) { part += " columns"; }
        if (s.objective_failures) { part += " objective"; }
        if (s.postsolve_failures) { part += " postsolve"; }
        s_bad = !part.empty();
        double w =
          std::fmax(std::fmax(s.bound_worst, s.row_worst), std::fmax(s.kept_worst, s.added_worst));
        w = std::fmax(w, std::fmax(s.box_worst, s.snapshot_worst));
        if (!s_bad && w > worst) { worst = w; }
        if (s_bad) {
          ++s_fail;
          ++parts[part];
          bool o_bad = !v.ok && v.message.find("outside the oracle class") == std::string::npos;
          bool o_out = !v.ok && !o_bad;
          both += o_bad;
          s_outside += o_out;
          if (v.ok) {
            if (++s_only <= show_missed) {
              std::printf(
                "STRUCTURE-ONLY profile %s seed %llu variant %llu%s:%s | %s | bound %g col %d "
                "row %g row %d kept %g row %d added %g row %d box %g col %d integral %lld col %d "
                "snapshot %g row %d objective %g col %d constant %g "
                "post %g col %d\n%s\n",
                profile.name,
                (unsigned long long)seed,
                (unsigned long long)(seed % 10),
                with.c_str(),
                part.c_str(),
                s.stack_error.c_str(),
                s.bound_worst,
                s.bound_worst_col,
                s.row_worst,
                s.row_worst_row,
                s.kept_worst,
                s.kept_worst_row,
                s.added_worst,
                s.added_worst_row,
                s.box_worst,
                s.box_worst_col,
                (long long)s.integral_failures,
                s.first_integral_col,
                s.snapshot_worst,
                s.snapshot_worst_row,
                s.objective_worst,
                s.objective_worst_col,
                s.objective_constant,
                s.postsolve_worst,
                s.postsolve_worst_col,
                oracle::to_code(c).c_str());
            }
          }
        }
      }
      if (!s_bad && !v.ok && v.message.find("outside the oracle class") == std::string::npos) {
        ++o_only;
        if (gprs_check::carries_model(result.status)) {
          ++o_only_carried;
          bool is_relaxed = relaxed(c, options, result);
          missed_relaxed += is_relaxed;
          if (is_relaxed ? missed_relaxed <= show_missed : o_only_carried <= show_missed) {
            std::printf("%s profile %s seed %llu variant %llu%s status %s: %s\n%s\n",
                        is_relaxed ? "MISSED-RELAXED" : "MISSED",
                        profile.name,
                        (unsigned long long)seed,
                        (unsigned long long)(seed % 10),
                        with.c_str(),
                        status_name(result.status),
                        v.message.c_str(),
                        oracle::to_code(c).c_str());
          }
        }
      }
      reduced += result.status == status_t::reduced || result.status == status_t::reduced_to_empty;
      for (int32_t r = 0; r < rule::count; ++r) {
        findings[r] += result.stats[r].findings;
      }
      if (v.ok) { continue; }
      if (v.message == "the reduced model is outside the oracle class") {
        ++outside;
        continue;
      }
      if (v.message == "the base model is outside the oracle class") {
        ++base_outside;
        continue;
      }
      ++failures;
      ++tally[v.message.substr(0, 48)];
      if (list_failures) {
        std::printf("LIST %s %llu %llu%s: %s\n",
                    profile.name,
                    (unsigned long long)seed,
                    (unsigned long long)(seed % 10),
                    with.c_str(),
                    v.message.substr(0, 120).c_str());
      }
      if (failures <= 6) {
        std::printf("FAIL profile %s seed %llu variant %llu%s: %s\n%s\n",
                    profile.name,
                    (unsigned long long)seed,
                    (unsigned long long)(seed % 10),
                    with.c_str(),
                    v.message.c_str(),
                    failures <= 2 ? oracle::to_code(c).c_str() : "");
      }
    }
  }
  std::printf(
    "models %lld mutated %lld reduced %lld failures %lld reduced-outside-class %lld "
    "base-outside-class %lld | findings",
    (long long)models,
    (long long)mutated,
    (long long)reduced,
    (long long)failures,
    (long long)outside,
    (long long)base_outside);
  for (int32_t r = 0; r < rule::count; ++r) {
    std::printf(" %s %lld", rule_name(r), (long long)findings[r]);
  }
  std::printf("\n");
  // carried: results with a reduced model; alone: failed while the oracle passed; missed: the
  // oracle failed and the structure check passed, with and without a reduced model; worst: the
  // largest violation that passed; undecided: failed on a model the oracle cannot decide;
  // missed_relaxed: of the missed with a reduced model, the relaxed ones.
  std::printf(
    "structure carried %lld failed %lld alone %lld missed %lld missed_no_model %lld "
    "worst %g both %lld undecided %lld rows %lld kept %lld parallel %lld untested %lld "
    "subtracted %lld added %lld added_tested %lld added_untested %lld multiplier %g "
    "missed_relaxed %lld\n",
    (long long)carried,
    (long long)s_fail,
    (long long)s_only,
    (long long)o_only_carried,
    (long long)(o_only - o_only_carried),
    worst,
    (long long)both,
    (long long)s_outside,
    (long long)rows_tested,
    (long long)kept_tested,
    (long long)kept_parallel,
    (long long)kept_untested,
    (long long)subtracted,
    (long long)added_rows,
    (long long)added_tested,
    (long long)added_untested,
    multiplier,
    (long long)missed_relaxed);
  // results: those whose crush test ran and passed; with_dual: of them, the results with a dual
  // finding, where a crushed point need only cost no more; points: base points crushed;
  // skipped: base points that the scaled model rejects. second: presolves of the reduced model
  // of a sampled fixed point; changed: those that did not return unchanged.
  std::printf(
    "crush results %lld with_dual %lld points %lld skipped %lld dual_findings %lld "
    "second %lld changed %lld\n",
    (long long)crush_results,
    (long long)crush_dual,
    (long long)crush_points,
    (long long)crush_skipped,
    (long long)dual_findings,
    (long long)second_runs,
    (long long)second_changed);
  // Per reduction of the singleton-column rules the results with a finding and the findings;
  // the results with a record of each kind; what the structure check tested of them; the
  // results in which a limit of the family refused a reduction.
  std::printf(
    "columns free_singleton %lld %lld free_singleton_dual %lld %lld zero_cost_singleton %lld "
    "%lld forcing_column %lld %lld | records defined %lld defined_dual %lld interval %lld "
    "forcing %lld | box_tested %lld snapshot_tested %lld snapshot_untested %lld limited %lld\n",
    (long long)sub_results[0],
    (long long)sub_found[0],
    (long long)sub_results[1],
    (long long)sub_found[1],
    (long long)sub_results[2],
    (long long)sub_found[2],
    (long long)sub_results[3],
    (long long)sub_found[3],
    (long long)kind_results[0],
    (long long)kind_results[1],
    (long long)kind_results[2],
    (long long)kind_results[3],
    (long long)box_tested,
    (long long)snapshot_tested,
    (long long)snapshot_untested,
    (long long)limited_results);
  std::printf(
    "probing results %lld aliases %lld without_row %lld | rows %lld deleted %lld cut %lld | "
    "connected %lld unit_refused %lld scale_refused %lld narrow_refused %lld "
    "size_refused %lld | deep_batches %lld depth %lld | slack_refused %lld\n",
    (long long)probing_results,
    (long long)probing_aliases,
    (long long)probing_no_row,
    (long long)probing_sum.probing_rows,
    (long long)probing_sum.probing_rows_deleted,
    (long long)probing_sum.probing_rows_cut,
    (long long)probing_sum.probing_connected,
    (long long)probing_sum.probing_unit_refused,
    (long long)probing_sum.probing_scale_refused,
    (long long)probing_sum.probing_narrow_refused,
    (long long)probing_sum.probing_size_refused,
    (long long)probing_sum.probing_deep_batches,
    (long long)probing_depth,
    (long long)probing_sum.probing_slack_refused);
  if (switches) {
    // Per other value: models with it alone, of them those whose result differs from the
    // result without it, and models with it among several drawn values.
    std::printf(
      "switches models %lld differ %lld |", (long long)switch_models, (long long)switch_differ);
    // The values that the run could draw, and a pinned value for measurements.
    for (int32_t k = 0; k < value_count; ++k) {
      if (k >= table && k != pin) { continue; }
      std::printf(" %s %lld %lld %lld",
                  switch_value(k).name,
                  (long long)switch_alone[k],
                  (long long)switch_changed[k],
                  (long long)switch_combined[k]);
    }
    std::printf("\n");
  }
  // The verdict sides: the results of the profiles scale_pair and scale_chain with a reduced
  // model, the points tested, the results with a point that failed, and the largest violation
  // of such a point.
  std::printf("sides results %lld points %lld failed %lld worst %g\n",
              (long long)side_results,
              (long long)side_tested,
              (long long)side_failed,
              side_worst);
  // The verdict accepted: the presolves of models of the profile scale_chain with a point that
  // they accept, and those of them that reported infeasible.
  std::printf("accepted models %lld infeasible %lld exact %lld rejected %lld\n",
              (long long)accepted_models,
              (long long)accepted_infeasible,
              (long long)accepted_exact,
              (long long)accepted_rejected);
  // The side shifts of the subtractions of the parallel rows; no line with
  // --subtraction-shift factor, which is the tool before the option.
  if (shift != 1) {
    std::printf("subtractions shifted %lld differ %lld at_zero %lld results %lld largest %g\n",
                (long long)shifts.shifted,
                (long long)shifts.differ,
                (long long)shifts.differ_at_zero,
                (long long)shift_results,
                shifts.max_difference);
  }
  // --free-singletons: the models with a pair, the rows with singleton columns in the pairs,
  // those columns, and the continuous ones among them.
  if (free_singletons) {
    std::printf("free_singletons models %lld targets %lld singleton_cols %lld continuous %lld\n",
                (long long)free_counts.models,
                (long long)free_counts.targets,
                (long long)free_counts.cols,
                (long long)free_counts.continuous);
  }
  // --skew: the models with a skewed row, those rows, and the singleton columns added to them.
  if (skew) {
    std::printf("skew models %lld rows %lld singleton_cols %lld\n",
                (long long)skew_counts.models,
                (long long)skew_counts.rows,
                (long long)skew_counts.cols);
  }
  for (const auto& t : parts) {
    std::printf("  part %lld x%s\n", (long long)t.second, t.first.c_str());
  }
  for (const auto& t : tally) {
    std::printf("  %lld x %s\n", (long long)t.second, t.first.c_str());
  }
  return failures != 0 || s_fail != 0 || second_changed != 0 || side_failed != 0 ||
         accepted_infeasible != 0 || accepted_rejected != 0;
}
