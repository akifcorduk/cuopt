/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <gprs/postsolve.hpp>
#include <gprs/state.hpp>

#include <array>
#include <cstdint>
#include <memory>

namespace gprs {

struct options_t;

// Work is counted in the units of the Stage 0 cost model: one unit per matrix entry read or
// written, line_visit_work units per row or column visited. It never depends on time.
constexpr int64_t line_visit_work = 8;

// Budget of one call of a rule family. The call stops when stop() holds, which it tests at
// least once per row or column it visits.
struct work_budget_t {
  int64_t limit           = 0;  // work the call may spend
  int64_t stall_limit     = 0;  // work that may pass without a finding
  int64_t used            = 0;
  int64_t used_at_finding = 0;

  void spend(int64_t units) { used += units; }
  void found() { used_at_finding = used; }
  bool stop() const { return used >= limit || used - used_at_finding >= stall_limit; }
};

enum class rule_outcome_t : uint8_t { ok, infeasible, unbounded_or_infeasible };

// The switches of the numerical repair (options_t; the design is "rows take, columns do not":
// a tolerance is taken on a row, in the units of that row, and never in the units of a
// column). The first value of each is the rule, the second the engine before the repair.

// The slack with which the bound that a singleton row gives an integer column is rounded
// (rules (a)), for the coefficient a of the column and the bound b before it is rounded.
// row: max(4 rounding units of b, min(feasibility, feasibility / |a|)). Rounded with it, the
// bound leaves the row violated by at most the feasibility tolerance in the units of the row,
// or by the rounding of its own term. The row is deleted when 4 rounding units of its term
// |a * b| are at most a tenth of the feasibility tolerance; a row with a larger term stays
// next to the bound, and leaves as a redundant row when the bound that was written meets it
// within the tolerance (x <= 1e9 does; x <= -3e19, written three doubles further out, does
// not).
// column: 4 rounding units of b plus the feasibility tolerance, in the units of the column,
// and the row is deleted: 1e4 x >= 20000.004 gives x >= 2 and is then off by 0.004.
enum class singleton_rounding_t : uint8_t { row, column };

// What becomes of a bound that crosses the opposite bound of its column, for the three sources
// that keep their row or can: the singleton row, bound propagation and the bounds that become
// explicit (the bound functions at the end of this file).
// row_judges: the column goes to the opposite bound, no tolerance is taken in its units, and
// the row that gave the bound stays and is judged in its own units: with the column at that
// bound it is off by the crossing times the coefficient. The singleton row is judged in the
// same visit, as the row without a free entry that it then is: deleted within the feasibility
// tolerance, infeasible beyond it, on its terms summed in double-double (not on their sum as
// one double, which rounds what the row misses away with a large term). So is a singleton
// row whose two bounds leave an integer column no value: the column gets the integer next to
// them that leaves the row less violated. Propagation and the explicit bounds do not delete
// their row: it is listed for the row rules by the fixing of its column, and they judge it.
// The two give the verdict themselves only where the tolerance of the column and that of the
// row call the crossing infeasible both (above the tolerance in the units of the column, and
// the row off by more than the tolerance and its error bound with a continuous column as far
// beyond its bound as the tolerance lets a point be): that is the model without a point
// within the tolerances, for which no row has to be kept. With the row rules switched off a
// row whose crossing only one of the two calls infeasible stays in the reduced model.
// column_tolerance: a crossing within the feasibility tolerance in the units of the column is
// closed, a larger one is infeasible, and a singleton row is deleted before its bounds are
// written. 0.001 x + y <= -5e-7 with x integer and both columns at 0 or above is then
// infeasible, for a point that is 5e-7 off.
// The transfer of the bounds of an aliased column to its root (rules (d), (g)) is no such
// source: its row is deleted before the bounds are transferred. It keeps column_tolerance
// until the alias batch is repaired.
enum class column_crossing_t : uint8_t { row_judges, column_tolerance };

// The error bound of an activity of a row less the term of one column (src/implied.hpp), which
// moves a bound of that column outward and guards its candidate.
// rest_only: when the term of the column is the largest that the activity has held and the
// error bound is above the rounding of the candidate, the other terms are summed by
// themselves, in the order of a fresh sum, and the error bound is that of their sum.
// with_own_term: the stored activity less the term, with the error bound of the stored
// activity, which counts the term that was taken out: a column with a bound of 3e19 in a row
// of small terms gets its bound from that row 1e-12 further out, and a cost carries it into
// the objective.
enum class rest_error_t : uint8_t { rest_only, with_own_term };

// The reductions of the column rules, (g) to (j) below, which hold more than one: each has its
// switch (options_t::sub_enabled, sub_rule_active) and its finding counter
// (result_t::sub_findings). Simple probing is a family with one reduction and has neither.
namespace sub_rule {
// (h) A singleton column implied free by its row: an equation as pivot row.
constexpr int32_t free_singleton = 0;
// (h) The zero-cost continuous singleton columns of a row with two finite sides.
constexpr int32_t zero_cost_singleton = 1;
// (h) A zero-cost column without a lock in a direction in which its bound is infinite.
constexpr int32_t forcing_column = 2;
// (h) free_singleton with an inequality as pivot row, tight by the cost of the column.
constexpr int32_t free_singleton_dual = 3;
// (j) Of two parallel columns the one that the other dominates is fixed.
constexpr int32_t parallel_dominance = 4;
// (i) A bound of a column from the rows that lock it against its cost.
constexpr int32_t dual_bound = 5;
// (i) A column with a single lock against its cost, aliased to a binary of its lock row.
constexpr int32_t lock_alias = 6;
// (j) Two parallel columns with equal cost become one.
constexpr int32_t parallel_merge = 7;
constexpr int32_t count          = 8;
}  // namespace sub_rule

const char* sub_rule_name(int32_t sub);

// What the singleton-column rules (h) count of their work (column_stats_t::counts): visits,
// every refusal by its cause, and what the choices of options_t decide. A singleton column
// that is tested as a free singleton column and stays counts once per visit of its row, at the
// first test of (h) that it fails, in the order of the tests. Counting reads the state and
// spends no work; rows_visited and pivots_tried are sums of other counters, taken at the end
// of a call. With the presolve of a reduced model stopped after one round, the refusals
// are the singleton columns that are left, by the test that keeps them
// (tools/gprs_presolve.cpp, --left).
namespace column_count {
// Calls that stopped on their budget, calls that reported limited, passes over the lists.
constexpr int32_t calls_stopped = 0;
constexpr int32_t calls_limited = 1;
constexpr int32_t passes        = 2;
// Rows visited; of them, those without a singleton column, which cost no scan.
constexpr int32_t rows_visited           = 3;
constexpr int32_t rows_without_singleton = 4;
// Rows scanned and their used slots; of them, the scans of a row that the same call scanned
// before with no reduction of the call in between.
constexpr int32_t rows_scanned    = 5;
constexpr int32_t scanned_slots   = 6;
constexpr int32_t rows_rescanned  = 7;
constexpr int32_t rescanned_slots = 8;
// Scanned rows with one free entry, where no free singleton column is tried.
constexpr int32_t single_entry_rows = 9;
// Singleton columns tested as a free singleton column.
constexpr int32_t pivots_tried = 10;
// Refused on an inequality: the cost is zero; an integer column with
// opt.dual_integer_pivots off; the side that would stop the column is infinite.
constexpr int32_t refused_zero_cost     = 11;
constexpr int32_t refused_integer       = 12;
constexpr int32_t refused_side_infinite = 13;
// Refused: the pivot side is not readable; the side less the fixed terms is not; the cost
// cannot be moved (cost / a not finite, or zero for a cost that is not, or its product with
// the side not finite).
constexpr int32_t refused_side      = 14;
constexpr int32_t refused_free_side = 15;
constexpr int32_t refused_cost      = 16;
// Refused by "the row implies the bounds": an end of the range has an infinite term; the
// error guard drops it; it passes its bound. On an inequality each of these counts once more:
// refused_ahead when the bound towards which the column moves is not implied, refused_behind
// when only the bound behind the move is not (an end that would need a fresh sum to be decided
// counts as not implied).
constexpr int32_t refused_infinite_rest = 17;
constexpr int32_t refused_guard         = 18;
constexpr int32_t refused_bound         = 19;
constexpr int32_t refused_ahead         = 20;
constexpr int32_t refused_behind        = 21;
// Refused: the row is not integral for an integer column; its drift is too large.
constexpr int32_t refused_integral = 22;
constexpr int32_t refused_drift    = 23;
// Refused by opt.pivot_growth_limit, per visit (column_stats_t::growth_refused_row and
// growth_refused count each column once): by the ratio of the row, by the factor of earlier
// substitutions.
constexpr int32_t refused_growth_row     = 24;
constexpr int32_t refused_growth_history = 25;
// Refused: a new cost of another column would not be finite.
constexpr int32_t refused_new_cost = 26;
// Substituted integer columns, on an equation and on an inequality; substitutions in a row
// with two or more singleton columns, where the order of the visit chose the column.
constexpr int32_t integer_pivots       = 27;
constexpr int32_t integer_pivots_dual  = 28;
constexpr int32_t pivots_among_several = 29;
// Moved costs that tol.cancellation set to zero although the sum was not, and moved costs
// within 1e-9, relative, of zero that stayed.
constexpr int32_t costs_cancelled      = 30;
constexpr int32_t costs_near_cancelled = 31;
// The zero-cost singleton columns, per visit of a row that the rule reads. Singleton columns
// with a cost of zero that it passes over because they are integer; of them, those whose
// coefficient is the smallest of the row in absolute value and divides every other one, all
// other free columns being integer (the row is integral for them, by its ratios). Continuous
// singleton columns that it passes over for a cost of at most 1e-7 that is not zero, and for
// a term at a bound that is not readable.
constexpr int32_t zero_cost_integer          = 32;
constexpr int32_t zero_cost_integer_integral = 33;
constexpr int32_t zero_cost_small_cost       = 34;
constexpr int32_t zero_cost_term             = 35;
// Continuous zero-cost singleton columns of scanned rows that the rule does not read because
// the row has fewer than two finite sides (fewer than one with opt.zero_cost_one_sided).
constexpr int32_t zero_cost_one_sided = 36;
// Visits that leave the columns because no other free entry would stay, and their columns
// (none with opt.zero_cost_whole_row); because a side is not readable; because the new sides
// cross.
constexpr int32_t zero_cost_whole_row         = 37;
constexpr int32_t zero_cost_whole_row_columns = 38;
constexpr int32_t zero_cost_side              = 39;
constexpr int32_t zero_cost_crossing          = 40;
// Interval records, and those of them in a row where the growth limit refused a free singleton
// column in the same visit.
constexpr int32_t zero_cost_records     = 41;
constexpr int32_t growth_then_zero_cost = 42;
// Columns with the cost and the locks of a forcing column; columns with its locks and a cost
// of at most 1e-7 that is not zero; columns left for the budget of the call; columns left for
// a side that is not readable.
constexpr int32_t forcing_tested     = 43;
constexpr int32_t forcing_small_cost = 44;
constexpr int32_t forcing_budget     = 45;
constexpr int32_t forcing_side       = 46;
// Of refused_bound: refusals that the band of the implied-bound test makes at the rounding of
// the bound (options_t::implied_band rounding) and would not make with the tolerance share:
// each end of the range passes with that band (an end that is not the one that failed, read
// without a fresh sum). 0 with implied_band tolerance_share.
constexpr int32_t band_refused = 47;
constexpr int32_t count        = 48;
}  // namespace column_count

const char* column_count_name(int32_t counter);

// What the column rules count besides their findings, for one call (rule_result_t) and summed
// or, for the two largest values, taken over the calls of a presolve (result_t).
struct column_stats_t {
  // Columns whose cost became nonzero when a free singleton column took its pivot row out of
  // the matrix and into the objective.
  int64_t cost_fill = 0;
  // Entries of the rows that records saved.
  int64_t saved_entries = 0;
  // Largest growth factor of a substituted free singleton column: what a restored value can
  // multiply a deviation of the reduced point by.
  double max_growth = 0.;
  // Free singleton columns that passed every other test and were left for
  // opt.pivot_growth_limit, each counted once in a presolve: by the factor that earlier
  // substitutions gave the column (the call reports limited when the visit leaves the column
  // in the model), and by the coefficients of the pivot row alone.
  int64_t growth_refused     = 0;
  int64_t growth_refused_row = 0;
  // Visits that left the zero-cost singleton columns of a row for opt.saved_row_factor (the
  // call then reports limited).
  int64_t saved_row_refused = 0;
  // Largest depth of a tree in the alias forest of one call of simple probing: the aliases
  // composed between a substituted column and its root.
  int32_t alias_depth = 0;
  // Simple probing (g). Rows whose aliases entered a batch; of them, those that the batch
  // deleted, and those that stayed in the model with a cut edge.
  int64_t probing_rows         = 0;
  int64_t probing_rows_deleted = 0;
  int64_t probing_rows_cut     = 0;
  // Visits of a row that passed every test and was left for the next call, because edges of
  // the batch connected two of its columns already.
  int64_t probing_connected = 0;
  // Visits of a row whose other entries are forcing at both values of a binary and that was
  // left: for an integer column with bounds one apart that are not 0 and 1; else for
  // opt.alias_scale_limit; else for a continuous column whose range is rounding; else for the
  // size of an offset; else for what a continuous column may sit off its bound by, times its
  // largest coefficient (the call reports limited for the last two).
  int64_t probing_unit_refused   = 0;
  int64_t probing_scale_refused  = 0;
  int64_t probing_narrow_refused = 0;
  int64_t probing_size_refused   = 0;
  int64_t probing_slack_refused  = 0;
  // Calls whose alias depth is above 1.
  int64_t probing_deep_batches = 0;
  // Changes of entries (state_t::coefficient_changes) by the substitutions: one for an entry
  // that moves to the root, two where the root has an entry in the row already.
  int64_t probing_entry_changes = 0;
  // Largest |scale| of an alias that was applied.
  double probing_max_scale = 0.;
  // Refusals of a singleton column by the test "the pivot row implies its bounds" after the
  // switch to explicit bounds (bound_propagation_t::make_explicit), one per visit of its row in
  // which the test fails: what reading explicit bounds only still costs the free singleton
  // column once every implied bound has become explicit.
  int64_t free_singleton_rejected_explicit = 0;
  // The counters of the singleton-column rules (column_count::).
  std::array<int64_t, column_count::count> counts = {};
};

// What the rules of the numerical repair count: how often each switch of it, in its first
// position, did something that the engine before does not do. For one call (rule_result_t)
// and summed over the calls of a presolve (result_t). All 0 with the switches in their second
// position. They are read from the result and enter no hash.
struct numeric_stats_t {
  // singleton_rounding_t::row. Integer bounds of singleton rows that the slack in the units
  // of the row rounds to another integer than the slack in the units of the column would;
  // visits of a singleton row that stays next to its bounds for the rounding of its term.
  int64_t row_unit_bounds = 0;
  int64_t rows_kept       = 0;
  // column_crossing_t::row_judges. Singleton rows that were judged on their fixed terms after
  // a bound of theirs crossed the opposite bound of the column by more than rounding, or
  // after their bounds left an integer column no value; bounds of bound propagation, and
  // bounds that became explicit, that crossed by more than rounding and left the column at
  // the opposite bound.
  int64_t crossings_row         = 0;
  int64_t crossings_propagation = 0;
  int64_t crossings_explicit    = 0;
  // rest_error_t::rest_only. Rests of an activity that were summed by themselves, because the
  // term of the column was the largest of the activity and its error bound mattered.
  int64_t rest_sums = 0;

  void add(const numeric_stats_t& o)
  {
    row_unit_bounds += o.row_unit_bounds;
    rows_kept += o.rows_kept;
    crossings_row += o.crossings_row;
    crossings_propagation += o.crossings_propagation;
    crossings_explicit += o.crossings_explicit;
    rest_sums += o.rest_sums;
  }
};

struct rule_result_t {
  rule_outcome_t outcome = rule_outcome_t::ok;
  // Changes of the model: rows deleted, columns fixed or substituted, bounds, sides or
  // coefficients changed. Removed rows, columns and nonzeros are read from the counters of the
  // state.
  int64_t findings = 0;
  // Of the findings, those that keep an optimal point and not every feasible one: a reduction by
  // a lock or cost argument. None in primal-only mode.
  int64_t dual_findings = 0;
  // Of the findings of a column rule, those of each of its reductions (sub_rule::).
  std::array<int64_t, sub_rule::count> sub_findings = {};
  column_stats_t columns;
  numeric_stats_t numeric;
  // Implied bounds recorded (state_t::record_implied_lower / record_implied_upper). A record
  // changes no row, column or explicit bound and is not a finding.
  int64_t records = 0;
  // The call stopped on its budget and returned the unprocessed part of its list to the state.
  bool stopped = false;
  // The call left undone a reduction that no list holds, or cannot tell: bound propagation,
  // when a bound of a continuous column has had its steps (see (b)); the parallel rows, when
  // they leave a pair alone only because the presolve has changed one of its rows, end the
  // comparisons of a row on opt.parallel_bucket_limit with rows of its bucket left, or leave a
  // merge or a subtraction to the bounds of the columns, a merge to a fixed term of the kept
  // row, or a merge or a subtraction to what earlier ones took of the tolerance of a row (see
  // (e));
  // the singleton columns, when only the growth factor of earlier substitutions keeps a free
  // singleton column in the model or opt.saved_row_factor the zero-cost singleton columns of a
  // row (see (h)); simple probing, when only the size of an offset or the slack of a continuous
  // column keeps a row (see (g)).
  // The state is then no fixed point of the rules, although every list can be empty.
  bool limited = false;
};

// Contract of every family below:
// - run() takes its list from the state (state_t::row_frontier / col_frontier), skips rows and
//   columns that are no longer live, and changes the state only through state_t's operations and
//   the bound functions at the end of this file.
// - The free entries of a row are its live entries in live columns, in no particular order
//   (line_store_t); the terms of its fixed columns are constants of the row that both
//   activities contain. A column of the state is live with lower < upper, or fixed, or removed.
// - Its work is proportional to the entries of the rows and columns it visits; it spends that
//   work on the budget and calls budget.found() at every finding and at every record. It tests
//   budget.stop() between two rows or columns of its list, never inside the reduction of one
//   (doubleton_t: between two edges of the batch it collects), and pushes the unvisited part of
//   its list back when it stops.
// - A test on an activity allows for the error bound of that activity
//   (state_t::min_activity_error / max_activity_error): a reduction is applied only if its
//   condition holds for every value within the bound. The state does not keep the bound below a
//   fixed share of the tolerance (state_t::recompute_row_activity); a family that tests an
//   activity brings the bound down first where it can decide the test (refresh_activity), so
//   that the test does not depend on what the sum held earlier.
// - With outcome ok the state is consistent and every reduction has its postsolve record. With
//   another outcome the state is not used again.
// - The result depends on the state, the options and the budget only: never on the iteration
//   order of a hash container, on an address or on a clock.
// - work_t is the family's data that outlives a call (hashes, marks, the alias forest); it is
//   defined in the family's source file. It holds rows and columns by index and no slot: lines
//   are compacted and the state is rebuilt between calls.
// - A family reads opt.tol and the fields of options_t its description names. Any other
//   constant it needs is a named constant in its own source file.

// (a) Rows of row_list::row_rules, the tests in this order. Empty row (no free entry): deleted,
// or infeasible. Infeasible row: minimum activity above the upper side or maximum activity
// below the lower side by more than the feasibility tolerance. Redundant row: within the
// feasibility tolerance the maximum activity is not above the upper side and the minimum
// activity not below the lower side (an infinite side needs nothing); deleted. Singleton row
// (one free entry): its sides, less the terms of the fixed columns and divided by the
// coefficient, become explicit bounds of the column (tighten_lower / tighten_upper) and the row
// is deleted. The bound of an integer column is rounded with the slack of
// options_t::singleton_rounding, in the units of the row, and the row then stays next to its
// bounds when the rounding of its term is above a tenth of the tolerance: it is redundant at
// its next visit when the bound that was written meets it. A bound that crosses the opposite
// bound of the column (options_t::column_crossing) leaves the column at that bound and the
// row without a free entry: it is judged on its terms in the same visit, and so is a row
// whose bounds leave no integer between them, with the column at the integer that leaves the
// row less violated.
// Forcing row: an activity meets its side within feasibility / dynamism of the row;
// every free column is fixed at the bound that gives that activity and the row is deleted.
// With a free continuous column the row is forcing only when the activity can move towards the
// side by no more than rounding (its error bound plus a few rounding units of the smallest
// term of a free continuous column, src/forcing.hpp):
// the points of the row lie up to that distance, divided by the coefficient, off the bound of
// such a column, fixing it moves them onto the bound, and another row that holds the column
// with a larger coefficient would be violated by more. An activity beyond the side, within
// the tolerance, has no such point and is forcing as before.
// Every test reads the activities over the explicit bounds. A recorded implied bound enters no
// test: it becomes an explicit bound first (bound_propagation_t::make_explicit).
struct row_rules_t {
  struct work_t;
  row_rules_t();
  ~row_rules_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  // The empty-row test of run() on every live row without a free entry, whatever the list holds
  // and without a budget: the row is deleted, or the result is infeasible. For a presolve that a
  // limit stopped before the list was served; a reduced model then still has no row without
  // entries. O(rows + entries of the rows without a free entry).
  rule_result_t remove_empty_rows(state_t& st, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// (b) Rows of row_list::propagation. A finite upper side with the minimum activity, a finite
// lower side with the maximum activity: no infinite term, every free column gets a candidate;
// exactly one, only the column at inf_slot, if it is live, in O(1); two or more, none. The
// candidate is dd_residual(side, activity without the column's own term) / a. No candidate when
// the error bound of the activity exceeds tol.activity_error_share * tol.feasibility * |a|
// (with the activity summed from scratch first if it was not fresh), or when
// |side| * tol.side_error > tol.feasibility. Integer column: the explicit bound is tightened
// (tighten_lower / tighten_upper, which round). The rest of an activity and its error bound
// are those of options_t::rest_error (src/implied.hpp). A bound that crosses the opposite
// bound of its column, here and in make_explicit, is treated by options_t::column_crossing:
// with row_judges the call is infeasible when the crossing is beyond the tolerance in the
// units of the column and of the row both (column_crossing_t); otherwise the column goes to
// that bound, the call reports no outcome for it, and the row is listed for the row rules
// (a).
// Continuous column: a candidate whose residual and division are exact for the stored sum stays
// as it is. Any other is moved outward by what the true quotient can lie beyond it by: the
// rounding of the residual and of the division and the error bound of the activity over |a|.
// The rounding of one bound is then never a restriction that other rows carry on and multiply
// by their coefficients. With step = tol.implied_bound_step *
// max(tol.feasibility, tol.side_error * |candidate|), the second term being what a bound of that
// size loses when it is stored, and at least what two candidates of one bound differ by (twice
// their rounding plus twice tol.activity_error_share * tol.feasibility):
// - The candidate is recorded as implied bound (a record, not a finding) when it improves the
//   valid record by more than the step, whatever the explicit bound is.
// - A candidate that improves the explicit bound by more than the step is pending. Before
//   make_explicit the explicit bound is not touched and the column is marked. After it the
//   explicit bound is tightened to the candidate (tighten_lower / tighten_upper; a finding), as
//   for an integer column, but at most max_explicit_steps times per bound (a constant in the
//   source file): a candidate for a bound that has had them is dropped and the call reports
//   limited.
// An explicit bound is the candidate of a row that is live when the bound is written, over
// explicit bounds that are at least as tight as those the candidate was computed on: in run()
// the candidate of the row it visits, in make_explicit a record whose source row is alive and
// unchanged since (state_t::implied_lower_valid / implied_upper_valid; explicit bounds only
// tighten). It therefore holds for every point that satisfies that row and the explicit bounds,
// and from then on it is a bound of the model like any other, whatever happens to the row. A
// record whose source row was deleted or changed is never used; if another row still implies
// the bound, that row gives the candidate.
struct bound_propagation_t {
  struct work_t;
  bound_propagation_t();
  ~bound_propagation_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  // From this call on run() tightens the explicit bounds of continuous columns. For every column
  // with a pending bound: a valid record that improves the explicit bound by more than the step
  // becomes that bound (a finding; when the bounds cross, options_t::column_crossing decides:
  // the column at the opposite bound, or infeasible beyond the tolerance in the units of the
  // column). The live rows of the column go on row_list::propagation, so
  // that the next run() derives what is pending from the state as it is, unless the record was
  // taken and no visit of the column ever found its record void: every candidate that was not
  // recorded is then within the step of the record, no row has more to give for the column, and
  // the rows that the new bound reaches are listed by state_t::set_col_lower / set_col_upper.
  // The marks are cleared. Called once, when the phases that need the implied bounds apart from
  // the explicit ones have nothing left to do: in Stage 1 after the rounds, before probing from
  // Stage 2 on. O(columns + entries of the marked columns).
  rule_result_t make_explicit(state_t& st, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// (c) Rows of row_list::tightening whose free columns are all integer, one composed edit per row,
// each step on the result of the previous: scaling to integral coefficients and division by the
// gcd (scale_row with integral set), rounding of the sides less the terms of the fixed columns
// (Chvatal-Gomory rounding included), then coefficient strengthening. Infeasible when an
// equation gets a fractional right-hand side or the rounded sides cross.
// Coefficient strengthening applies to any row with exactly one finite side b and finite
// maximum activity M (for <=; mirrored for >=): an integer column with |a| > M - b + feasibility,
// where M - b > feasibility, gets its coefficient and the side reduced (set_coefficient, then
// one set_row_upper or set_row_lower for the row). Redundancy is left to row_rules, which sees
// the row again through its list.
struct row_tightening_t {
  struct work_t;
  row_tightening_t();
  ~row_tightening_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// (d) Rows of row_list::doubleton that are equations with two free entries. The call collects
// them as the edges of one batch (alias_batch_t, src/alias_apply.hpp, the code that simple
// probing (g) shares) and tests the budget between two
// edges, spending for an edge the live entries of its two columns; rows it does not collect go
// back on the list. A collected batch is applied in full, since a deleted edge row without its
// substitution is a wrong model: freeze() picks the tree edges and returns the maps grouped by
// root, and the rows of the maps (alias_map_t::row) are deleted. Then, per map and in the order
// of the maps: the bounds of the substituted column are transferred to the root as explicit
// bounds (tighten_lower / tighten_upper; infeasible when they cross); if the root is fixed
// afterwards, the column is fixed at its image, moved into its bounds when rounding puts it
// outside; otherwise the column is replaced by the root in its rows, the sides of those rows
// (shift_row_sides), the cost and the offset follow, the column is removed (remove_col) and the
// alias is recorded. In a row that has the root, the root's coefficient is changed
// (set_coefficient) or, when the combined coefficient is zero within tol.cancellation, deleted
// (delete_entry), and the column's entry is deleted; in a row without it the column's entry
// becomes the root's (move_entry). Whether a row has the root is read from a mark per row that
// is set once per root and kept up to date, not from find_entry, so the work is at most the
// entries of the batch rows, of the substituted columns and of their roots.
struct doubleton_t {
  struct work_t;
  doubleton_t();
  ~doubleton_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// (e) Rows whose cores are proportional. A singleton column is a live column with one live
// entry; the core of a row is its free entries outside singleton columns. Two rows are parallel
// when their cores have the same columns and one ratio r with |b - r * a| <= tol.zero * |b| for
// every pair of core coefficients. With opt.near_parallel_rows off the core of a row is all its
// free entries, and what is said of singleton columns below does not occur.
// work_t keeps, for every live row with at least two core entries, a hash of its core that does
// not depend on the storage order (coefficients divided by the one of the smallest column index
// and rounded, so that parallel rows get one hash except at a rounding boundary). The rows of
// row_list::parallel_rows are those with a change of their free entries or of a side
// (row_event::side: the sides decide what is done with a pair, below). Those whose row_version
// or number of free entries changed get a new hash, and so do the rows of
// row_list::singletons, whose core changed with their free entries as they were. A bucket is the
// set of those rows with equal hash and equal core length, in index order. Each listed row, in
// index order, is compared exactly with its neighbours in its bucket, listed or not: at most
// opt.parallel_bucket_limit above it, then as many below it. The work is thus bounded by the
// entries of the listed rows times twice that limit, and a row that changed is still found
// parallel to a row that did not.
// A row whose comparisons end on that limit while its bucket has a further live row in that
// direction has not been compared with it, and no list will bring the two together when the
// rows between them leave the bucket (deleted, merged, subtracted from, or with other
// entries): only a presolve of the reduced model compares them. The call reports limited
// (rule_result_t::limited). While no call has, every two rows of a bucket have been compared
// since the last change of either.
// Two parallel rows without a singleton column: the row with the larger coefficients is kept,
// read from the coefficients of the smallest core column, and of two rows with coefficients of
// one size the one with the smaller index (opt.parallel_keep_larger; off, the smaller index
// whatever the sizes). The other row is then the kept one times a ratio r with |r| <= 1, so
// that what a later rule or the postsolve rounds in the kept row, within the limits that the
// rules set on the sizes in that row, reaches the other row no larger. With the smaller row
// kept it arrives times 1 / |r|: a side that is rounded by 6e-9 next to a term of 9e7 leaves a
// row that is 2^18 times as large off by 1.6e-3.
// The other row's sides, less its fixed terms, times the quotient of the two coefficients,
// plus the fixed terms of the kept row, are intersected with the kept row's sides
// (set_row_lower / set_row_upper), and the other row is deleted and recorded with r. The
// image of a side is exact wherever it is a double, and the side itself for two rows with
// coefficients of one size.
// Sides that cross leave the removed row off by the crossing times |r|, in its own units, when
// the kept row holds at its side. Within opt.parallel_tolerance_share of the feasibility
// tolerance the new side is set to the opposite side of the kept row; the rest of the
// tolerance is left to the rounding that the sides hold from before or get later, which the
// rule does not see (a fixed term that left a row takes half a rounding unit of its size from
// the side). The rows are infeasible when the crossing times |r| is above the tolerance plus
// that rest, whatever the two sides are off the sides they stand for (below).
// A kept row stands for the rows that went into it, and work_t keeps for it what they can be
// off by, in their own units, when it holds: the crossings that were closed for them, the
// rounding of their images and their differences from an exact multiple. When the kept row is
// removed in turn, into a larger row or one of its size with a smaller index, those rows are
// off by that much plus what the new merge leaves the removed row off by, since none of them
// is larger than it; the sum goes to the new kept row.
// Two rows of unequal size, |r| < 1 - tol.zero, are merged only where the kept row stays as it is:
// the images of the removed row's sides lie at or outside its sides, or the kept row is an equation
// that the removed row meets within its own tolerance. A side that the kept row took from the
// removed row, or its own side onto which it was closed for that row, would be held to the
// tolerance of the kept row from then on, which is |r| times that of the removed row: a third row
// of the kept row's size that crosses such a side within the tolerance of the removed row would be
// reported infeasible in one order of the rows and merged in another. With
// opt.parallel_unequal_sides the kept row takes such sides and is closed (for measurements).
// Two rows that are skewed are merged only where the kept row stays as it is, too: rows that
// are parallel within tol.zero while a coefficient of the removed one differs from its multiple
// of the kept one by more than opt.parallel_skew_units rounding units of its size (the
// difference read without rounding). Rows that say the same differ by the rounding of their
// coefficients, a few such units. Skewed rows describe a wedge: where the image of a side
// crosses a side of the kept row by less than what the rows differ by over the bounds, they
// have common points, and the kept row with that image as its side, or closed onto its own
// side, loses those that lie off it, by no more than a share of the tolerance. That is a
// restriction all the same, and the rules that read the kept row take it as it is: as an
// equation it gives an alias whose scale is off by the skew, the substitution leaves the
// difference as a coefficient where the true one cancels (tol.cancellation is far below
// tol.zero), and a forcing row fixes an integer column on a coefficient of 5e-12. With the kept
// row as it is, the removed row leaves a model that has every point it had. The pair is left
// alone, and counts as not parallel towards the limit,
// - when the kept row has fixed terms f with |f| * tol.side_error > tol.feasibility: a side of
//   that row is stored with f in it, as one double, and would lose more than the tolerance (a
//   column fixed at a huge bound);
// - when the image of a finite side is not finite, or the side less the fixed terms is below
//   2^-960 and not zero;
// - when the image of a side s, less the fixed terms, is rounded and
//   |s| * tol.side_error > tol.feasibility: the kept row would hold that side with an error
//   that the removed row does not tolerate;
// - when the two rows are parallel within tol.zero and not exactly, and the removed row
//   differs from r times the kept row by more than opt.parallel_drift_share of the
//   feasibility tolerance over the explicit bounds of the core columns: the sum of
//   |b - a * r| * max(|lower|, |upper|) over the core coefficients a of the kept and b of the
//   removed row, with the differences read without rounding (infinite when one belongs to a
//   column without a finite bound; zero for rows that are multiples of each other as stored);
// - when two sides cross and the crossing times |r|, with that difference and the rounding of
//   the image added and taken off, lies neither within the share of the tolerance nor beyond
//   the tolerance and the rest;
// - when the two rows are of unequal size and the kept row would not stay as it is
//   (opt.parallel_unequal_sides off);
// - when the two rows are skewed and the kept row would not stay as it is;
// - when the rows that went into the removed row are off by something already and, with what
//   the merge leaves the removed row off by on top, would be off by more than
//   opt.parallel_tolerance_share of the feasibility tolerance: a row that was closed onto a
//   kept row by 0.8 of the tolerance is off by 1.6 of it when that row is closed onto a third
//   by as much;
// - when a side that the kept row takes would be off the side it stands for by more than
//   opt.parallel_side_share of the feasibility tolerance in the units of the kept row: the
//   rounding of the image, the difference from an exact multiple, and what the side was off
//   by in the removed row.
// The fourth and the fifth read the bounds of the columns, and the third reads the fixed terms
// of the kept row when theirs is the only rounding; both can change without an event of the two
// rows (a fixed term can leave its row plainly, state_t::absorb_fixed_terms). The sixth reads
// the fixed terms of both rows unless the kept row lacks the side it would take. The last two
// read what earlier merges did, which a presolve of the reduced model does not know, or the
// bounds and the fixed terms. The call then reports limited (rule_result_t::limited), and the
// presolve does not end at a fixed point.
// Two parallel rows with a singleton column in one of them at least: an equation of the pair is
// subtracted from the other row, the target. The equation qualifies when it has no singleton
// column, or one while the target has at most one; of two equations that qualify, the one with
// fewer singleton columns is subtracted, then the one with the smaller index. With f = core of
// the target / core of the equation (the coefficients of the smallest core column), in this
// order: the first core entry of the target, in storage order, becomes the entry of the
// equation's singleton column with -f times its coefficient there (move_entry), if it has one;
// the other core entries of the target are deleted in storage order (delete_entry); the finite
// sides of the target are shifted by f times the right-hand side of the equation less its fixed
// terms (shift_row_sides), unless that is zero; the step is recorded (push_row_addition). No row
// is deleted: the target is left with its own singleton columns and that of the equation, with
// one or two entries or with a part of the entries it had, to the row rules and the doubleton
// equations. The two rows have the same solutions before and after, integer columns or not.
// Such a step takes at least one entry from the model, since a core has two entries or more and
// the equation brings at most one, and no family adds an entry: their number is finite.
// After the step the target row of the model is the new target plus f times the equation, so
// what a later step does to the equation within its tolerance reaches that row times |f|; and
// once the singleton column of the equation is taken out through the target, the equation is
// the old target divided by f, so what is done to the target reaches it divided by |f|. The
// step is made only where neither grows: with |f| <= 1, and with |f| = 1 when the equation has
// a singleton column.
// The step also carries the errors with which the constants of the two rows are stored into
// the singleton columns. That of the equation reaches a singleton column of the target with
// the coefficient c times |f| / |c|: it grows by g_E = max(1, |f| / min |c|). That of the
// target reaches the singleton column of the equation, with the coefficient a there, divided
// by |a|: it grows by g_T = max(1, 1 / |a|), and by 1 without such a column.
// The pair is left alone, and counts as not parallel towards the limit, when neither row
// qualifies; when f or the new coefficient is zero or not finite; when |f| is not as above; when
// g_E or g_T is above 1000; when
// |v| * tol.side_error > tol.feasibility for v the shift, g_E times the right-hand side of the
// equation, g_E times its fixed terms, g_T times a finite side of the target or, with g_T > 1,
// g_T times the fixed terms of the target (with g_T = 1 these stay in its entries and are not
// read); when g_E > 1 and the presolve has changed the equation, or g_T > 1 and it has changed
// the target (row_version != 0): such a row holds the rounding of those changes, which keeps
// the tolerance in that row only (a side that was scaled next to a fixed term of 1e7 is off by
// 1e-9), and no limit on a size bounds it; when the two cores are parallel within tol.zero and
// not exactly and the target differs from f times the equation by more than
// opt.parallel_drift_share of the feasibility tolerance over the explicit bounds of the core
// columns, measured as for a merge (above), which the call reports as limited, since a bound
// can move without an event of the two rows; when that difference, which the target as it was
// and the rows that went into it are then off by, comes on top of what they are off by already
// and the sum is above opt.parallel_tolerance_share of the feasibility tolerance (limited as
// well: after the step those rows are held by the new target and the equation together, so
// the equation takes over what they are off by, and the new target, which keeps no core, is
// given no further share of the tolerance); or when max |a| / min |a| over the free entries
// of the target would end above 1e6 and above its value before. That last test and the step
// read the target once more and spend its used slots.
// Every test but the one on row_version reads the two rows as they are, so the pair is tested
// again when it can end otherwise: a change of an entry, of a side or of the core lists the
// row, and with g_E and g_T at most 1000 the terms of fixed columns that leave a row without
// listing it (state_t::absorb_fixed_terms: sides and terms up to 1e5) are below every limit
// on a size, in the row and in the side. The test on row_version reads what the presolve has
// done: a pair that fails it alone would be subtracted by a presolve of the reduced model,
// which finds the row as a model gave it. The call then reports limited
// (rule_result_t::limited), and the presolve does not end at a fixed point.
// A reduction can change the core of a row that stays: of the kept row or the equation, where a
// column that only the two rows held becomes a singleton column, and of the equation, whose
// singleton column gets a second entry. Such a row and the target have no key until the next
// call, which lists them, and when the listed row is one of them its turn ends.
// Integer columns: the subtraction is a row operation, so it changes no solution. It changes
// what a single row tells. A target whose columns were all integer can get a continuous
// singleton column of the equation and is then no row of (c); a bound that the target gave a
// core column is now read from the equation and the bounds of its singleton column, which are
// explicit only for an integer column or after the target has become a singleton row.
struct parallel_rows_t {
  struct work_t;
  parallel_rows_t();
  ~parallel_rows_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// (f) Columns of col_list::dual_fixing. A column with cost >= 0 and no down lock can move to its
// lower bound, one with cost <= 0 and no up lock to its upper bound; an empty column is the case
// without locks. A finite target bound: the column is fixed there (zero cost and no lock at all:
// the lower bound if finite, else the upper bound, else 0). An infinite target bound: cost != 0
// gives unbounded_or_infeasible; cost == 0 with a lock in the other direction leaves the column
// (the forcing column of (h) removes it with its rows). Not called in primal-only mode. Every
// finding is a dual finding (rule_result_t::dual_findings).
struct dual_fixing_t {
  struct work_t;
  dual_fixing_t();
  ~dual_fixing_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// The column rules, (g) to (j). Each is called once per round, in this order, after the
// doubleton equations, on the state that the row rules of the round leave; dual fixing stays in
// the cascade and so runs before them on every state. They are called in primal-only mode as
// well, where each of their reductions decides for itself (sub_rule_active).
// What every test of them reads, and nothing else: explicit bounds, sides, entries, lock counts,
// costs, types and the stored activities of the state as it is. A bound counts as implied by a
// row when the candidate of that row, recomputed at the test (src/implied.hpp), is within the
// band of opt.implied_band of it (implied_band: the rounding of the bound with a share of the
// tolerance, which is the engine before the option and the default while it is held; the
// position of the numerical repair is the rounding of the bound alone); a row has no
// candidate from a side that is infinite or beyond the
// size that tol.side_error allows, as in bound propagation. A recorded implied bound is never
// read, since records depend on the order of the visits. Each premise has an event that lists
// what reads it: cost, locks and entries of a column its column lists (col_event::locks,
// col_event::entries); sides, entries and both activities of a row, and with the activities the
// bounds of every column of the row, its row lists (row_event::column_rules). A family that
// reads columns through a row list expands the listed rows to their live columns.
// A family takes its lists when it is called and, when it stops on its budget, returns the part
// it has not served. A reduction that it leaves undone for a reason that is no function of the
// state reports limited.
// A family whose reductions are not built takes its lists and reports nothing: (i) and (j).
// Simple probing (g) and the singleton columns (h) are built; the singleton columns do the same
// when none of their reductions is active (sub_rule_active).

// (g) Rows of row_list::simple_probing, which holds every row at construction and gets every
// event of a row but sparse and singleton. Simple probing on an equation: a binary whose term
// is half of the range of the row decides every other column of it.
// The call takes the list and visits its live rows in list order, testing the budget between
// two of them; rows it does not visit go back on the list. A visit ends at the first of these
// that fails:
// - The row is an equation with three or more free entries (two are a doubleton equation, (d))
//   and a readable right-hand side b (src/implied.hpp), and neither activity has an infinite
//   term, so that every free column has two finite bounds. The activities are summed from
//   scratch where their error bound could decide (refresh_activity).
// - Balance, in O(1): with m and M the minimum and the maximum activity,
//   |(M - b) - (b - m)| less the two error bounds is at most opt.probing_balance *
//   tol.feasibility.
// - One scan of the row lists its binaries: free integer columns with upper - lower == 1 whose
//   term takes two values, |a| apart, with (b - m) - |a| and (M - b) - |a| within the
//   feasibility tolerance (forcing_possible, src/forcing.hpp). They are tried in increasing
//   column index, each with one scan of the row: with the term of the binary at its larger
//   value the other free entries must be at their minimum activity, and with it at its smaller
//   value at their maximum activity, each of the two being forcing as a row of (a) is
//   (forcing(), the function of the forcing row, on the entries other than the binary: the gap
//   within tol.feasibility * min|a| / max(1, max|a|), and with a continuous column among them
//   positive only by rounding). The gaps are differences of the compensated sums.
// - Every other free column j then has one value for each value of the binary p. The first
//   binary that passes these limits is taken:
//   The binary, and every other integer column of the row with bounds one apart, has the bounds
//   0 and 1. Then x[j] = start + scale * x[p], where scale is upper - lower of j and start its
//   lower bound when the two coefficients have opposite signs, and scale is lower - upper and
//   start its upper bound when they have the same sign: no arithmetic but one difference of
//   bounds. Only integer columns with bounds one apart can be the root of a tree of the batch
//   or lie between a column and its root; with the bounds 0 and 1 for all of them, the alias of
//   any column to its root has one of the two bounds of the column as its offset, 0 or 1 for
//   such a column, and the range of the column or 1 as the size of its scale, whichever root
//   the batch picks. (With bounds 7 and 8 on a root the offsets are multiples of 7, rounded
//   differences that the scale of a column multiplies.)
//   upper - lower <= opt.alias_scale_limit for every other column: the scale multiplies every
//   coefficient of the column into the rows of its root.
//   The range of every other continuous column is far above rounding. The forcing test lets
//   such a column sit off its bound by the rounding of the row (the positive part of a gap),
//   and its bounds are themselves rounded, by up to bound_rounding (src/implied.hpp) each.
//   Fixed at the bound, as by a forcing row, the column is right to that rounding; as an alias
//   the difference of the two bounds becomes a scale, and a range of rounding size becomes
//   coefficients of rounding size in the other rows of the column, which then decide the binary
//   by a quotient of two roundings (x in [2/3, 2/3 + 7e-16] next to a row that gives x = 2/3).
//   So: bound_rounding(lower) + bound_rounding(upper) <= tol.zero * (upper - lower), and the
//   larger positive part of the two gaps, with its error bound, is at most tol.zero times the
//   smallest |a| * (upper - lower) among those columns.
//   The size of the offset fits the rows of the column, for the binary and every other column:
//   max(|lower|, |upper|) * r * tol.side_error <= tol.feasibility, r being the largest
//   coefficient of the column, and every finite side of a row of the column is readable. The
//   offset enters the side of each of those rows, times the coefficient there, and a side
//   beyond that size loses more than the tolerance of what it held. This test reads rows that
//   change without an event of the visited row: a row that is left for it makes the call report
//   limited. A column is scanned for it once per call.
//   No other row of a continuous column j moves by more than rounding when the alias puts the
//   column on its bound. The forcing test lets the column sit off the bound by slack / |a_j|,
//   slack being the positive part of a gap with the error bound of its activity; it allows a
//   slack of rounding size in units of the smallest term of a continuous column, and of the
//   error bound, which a term of 1e19 of a fixed column raises to 1e-12. A row that holds j
//   with the coefficient c moves by |c| * slack / |a_j| when the alias is applied: 2.5e-5 for a
//   slack of 5e-13, a_j = 1 and c = 5e7, which cuts off every point that the model has at that
//   value of the binary. So, for each of
//   the two gaps and with r the largest coefficient of j and v its bound at that activity:
//   slack * r <= |a_j| * (forcing_rounding_units * rounding_unit * |v| * r + opt.probing_slack
//   * tol.zero * tol.feasibility), the rounding of the term of j in the other row plus an
//   absolute part. It reads r as the size of an offset does, with the same consequence: a row
//   that is left for it makes the call report limited.
// The aliases of a row that passes are edges x[j] - scale * x[p] = offset of the batch of the
// call (alias_batch_t, src/alias_apply.hpp, the code of the doubleton equations), unless edges
// of the batch connect two of its free columns already: such a row goes back on the list for
// the next call. Every test of a visit reads the state as the call found it, since the batch is
// applied after the last visit; an alias holds at every point that satisfies its row and the
// bounds, so the aliases of a batch hold together, composed and oriented either way.
// The batch is applied in full (apply_aliases): freeze() picks the roots and cuts an edge that
// is not admissible with the child it would have (an integer column under a continuous one, or
// under an integer one with a ratio that is no integer: only the binary as the child of
// another column of its row); a row is deleted when every one of its edges has become a map;
// every mapped column is substituted once, into its root, with its bounds transferred there,
// and recorded as an alias of origin probing that names its row when the batch deleted it and
// no row otherwise. A row with a cut edge stays, with the columns that were substituted, as an
// equation in its binary and the column of the cut edge or their roots, and is on the lists
// again by the change of its entries. Every map is a finding. The deleted equation leaves no
// record: with its aliases it is 0 = 0 up to the tolerance of the forcing test.
// Work: line_visit_work per visited row; the used slots of a row per scan (one for its
// binaries, one per binary tried, one where the activities are summed again); the used slots
// of a column whose rows are read for the size of an offset, once per call; and the live
// entries of a column when it enters the batch, once per call however many rows of the batch
// hold it, which is what the substitutions cost: a column is substituted, or read as a root,
// once. No limit of the family depends on the history of a row. It reports limited for a row that
// the size of an offset or the slack of a continuous column alone keeps (above). On in
// primal-only mode: every feasible point satisfies the aliases.
struct simple_probing_t {
  struct work_t;
  simple_probing_t();
  ~simple_probing_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// (h) Columns of col_list::singleton_cols and rows of row_list::singleton_cols. A singleton
// column is a live column with one live entry. The call takes both lists, serves the columns
// and then the rows in list order, and takes the lists again until both stay empty or the
// budget stops it between two of them: its own reductions list the rows and columns they touch,
// so a column that a deleted row leaves as a singleton column is served in the same call.
// A listed singleton column leads to a visit of its row and a listed row is visited; a row is
// visited at most once per pass over the lists, and a listed row without a singleton column
// (state_t::row_singletons) costs the visit and no scan. Every listed live column is then tested
// as a forcing column in O(1).
// A visit scans the row once (its singleton columns in increasing index, the terms of its fixed
// columns, its two largest coefficients) and applies the first of these that fits:
// - free_singleton, the row an equation with two or more free entries, or free_singleton_dual,
//   the row no equation: the singleton column with the smallest index that passes leaves the
//   model with the row. The pivot side S is the right-hand side of the equation; for an
//   inequality the side at which the column is stopped when it moves to lower cost (the upper
//   side when the activity rises with that move), with a cost other than zero and S finite.
//   The column passes when:
//   S is readable (src/implied.hpp) and so is S less the terms of the fixed columns, S';
//   the row implies its bounds: each end of the range of (S - rest) / a over the explicit bounds
//   of the other columns, from the stored activities less the term of the column and moved
//   outward by its rounding (candidate_slack), is within the band of opt.implied_band
//   (implied_band, src/implied.hpp: eight rounding units of the bound, and at the default a
//   share of the tolerance on top of them) of the bound of the
//   column on that side, an infinite bound needing nothing and an end with an infinite term or
//   one that the error guard of (b) drops, after one fresh summation, failing;
//   with a finite bound, the largest coefficient of the other free entries is at most
//   opt.pivot_growth_limit times |a|, and so is that ratio times the growth factor that earlier
//   substitutions gave the column (a column that this factor alone refuses and that the visit
//   leaves in the model reports limited);
//   an integer column has only integer columns next to it, with ratios and a side that are
//   integral for it, a drift below tol.integral_drift_share in the units of the row, and the
//   deviation of the side and the drift together within tol.feasibility (integral_for and
//   drift_within, src/integral.hpp);
//   cost / a, its product with S' and every new cost are finite, and cost / a is zero only for
//   a cost of zero (a quotient that underflows would leave the cost behind).
//   Then the row is saved without the column and deleted, every other free column of it gets
//   cost - (cost of the column / a) * its coefficient (zero when that cancels within
//   tol.cancellation), the offset gets (cost of the column / a) * S', and the column is removed
//   and recorded (postsolve_t::push_defined_col, with `dual` for an inequality). Each saved
//   column gets the growth factor max(its own, g * |its coefficient| / |a|), g being the factor
//   of the removed column, at least 1 when that column has a finite bound.
//   An equation gives the column its value at every feasible point. With an inequality a
//   feasible point moves the column to lower cost until the row is tight, which passes no bound
//   by the end tests: an optimal point is kept, and the finding is a dual finding.
//   The inequality needs the end at the bound behind that move as much as the one ahead, and
//   there is no option without it. The move does not pass that bound, but the row leaves the
//   model, and with it what the bound asks of the other columns through the row. min -x - 3 y
//   with x + y <= 5 and x, y in [0, 10] has the optimum -15 at (0, 5); the row implies x <= 10
//   and not x >= 0, and without the row the reduced model min -5 - 2 y takes y = 10, which
//   gives x = -5.
// - zero_cost_singleton, the row with two finite sides: all its continuous singleton columns
//   with a cost of exactly zero leave it together, unless no other free entry would be left. A
//   column whose term at a finite bound is beyond the size of a readable side is not taken. The
//   lower side loses the largest sum of their terms over their bounds and the upper side the
//   smallest (a side becomes infinite where a bound it needs is; compensated sums), which are
//   the sides that the other entries must meet for values of the removed columns to exist. The
//   visit does nothing when a new finite side or a side less the fixed terms is not readable.
//   The row is saved without the columns, their entries are deleted, the sides are set (or the
//   row is deleted when both are infinite), the columns are removed and recorded
//   (push_interval_cols). A row that stays is saved again at every such visit: beyond
//   opt.saved_row_factor times the nonzeros of the input model in such entries the visit does
//   nothing and reports limited.
//   An exact projection: every feasible point keeps its objective value when the columns are
//   dropped, so the finding is no dual finding.
// forcing_column, for a listed live column of any type and length: cost exactly zero, and no
// down lock, a lower bound of -inf and an up lock, or the mirror. Whatever its other columns
// are, a value of the column meets all its rows and its bound, so the rows restrict nothing:
// each is saved without the column and deleted (a row without a finite side is deleted and not
// saved), and the column is removed and recorded (push_forcing_col). The column is left when
// the finite side of one of its rows, or that side less the fixed terms, is not readable. That
// is the one test of the family which a change without an event of the column can turn (a
// side, the terms of the fixed columns): such a row is marked, and when it is listed its live
// columns go on the column list, at the cost of one scan of the row. When the rows do not fit
// the rest of the budget the call stops and the column waits for the next one; the first
// reduction of a call is never left for that. No dual finding either.
// Tests of one visit read the state as it is; what depends on history (the growth factor, the
// saved entries) reports limited when it alone refuses a reduction.
// The above is the rule with the defaults. Where it has a choice, an option of options_t names
// the other forms and why each is right (presolve.hpp): opt.dual_integer_pivots (off:
// free_singleton_dual leaves integer columns), opt.primal_projections (zero_cost_singleton and
// forcing_column in primal-only mode), opt.growth_ratio (the coefficients that the growth
// ratio reads), opt.zero_cost_one_sided (zero_cost_singleton reads a row with one finite side:
// the infinite side stays, and no side less the fixed terms is read where the side is
// infinite), opt.zero_cost_whole_row (it takes the columns although no other free entry
// stays), opt.singleton_order (the order of a visit, and one pass per call),
// opt.interval_start (record_col_t::prefer of the columns of an interval record),
// opt.interval_order and opt.forcing_rounding_units (which the engine writes to the stack for
// the undo), opt.side_guard_scale (a factor on the size of a readable side in every test of
// the family), opt.implied_band (the band of the test "the row implies its bounds": the
// rounding of the bound, or with a share of the tolerance in it, which is the engine before
// the option and not right, and the default until milestone M2 of the numerical repair is
// merged; presolve.hpp says why).
// Every one of them is a function of the options, so none reports limited.
// What the family counts of its visits and refusals: column_count::.
struct singleton_cols_t {
  struct work_t;
  singleton_cols_t();
  ~singleton_cols_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  // The engine has made the bounds of continuous columns explicit
  // (bound_propagation_t::make_explicit): from here on a refusal of the implied-bound test
  // counts in column_stats_t::free_singleton_rejected_explicit.
  void bounds_became_explicit();
  std::unique_ptr<work_t> work;
};

// (i) Columns of col_list::dual_cols and rows of row_list::dual_cols. The reductions
// sub_rule::dual_bound and lock_alias belong here.
struct dual_cols_t {
  struct work_t;
  dual_cols_t();
  ~dual_cols_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// (j) Columns of col_list::parallel_cols and rows of row_list::parallel_cols. The reductions
// sub_rule::parallel_dominance and parallel_merge belong here.
struct parallel_cols_t {
  struct work_t;
  parallel_cols_t();
  ~parallel_cols_t();
  rule_result_t run(state_t& st, work_budget_t& budget, postsolve_t& ps, const options_t& opt);
  std::unique_ptr<work_t> work;
};

// Explicit bound changes, one policy for every family.
struct bound_change_t {
  rule_outcome_t outcome = rule_outcome_t::ok;
  bool changed           = false;
  // column_crossing_t::row_judges only: the bound crossed the opposite bound of the column by
  // more than rounding. The column is fixed at that bound and the row that gave the bound has
  // to stay in the model: what the row asks beyond the bound is judged on the row.
  bool crossed = false;
};

// What a bound that crosses the opposite bound of its column by is rounding of the two:
// crossing_rounding_units rounding units of the larger. A bound of a column is never off by
// more than that for the bound function, and that much times a coefficient is rounding of the
// term of the column in any row.
constexpr double crossing_rounding_units = 4.;

// Tightens an explicit bound of a live column; the bound is not NaN. An integer column gets the
// rounded bound (round_lower_integer / round_upper_integer). A bound that is not tighter than
// the current one changes nothing. When lower == upper afterwards the column is fixed and
// recorded (fix_column), so col_status tells the caller. A lower bound of +inf and an upper
// bound of -inf give infeasible. A bound that crosses the opposite bound, by `crossing`:
// - row_judges: the column is fixed at the opposite bound, which is a weaker bound than the
//   one that was asked for, and the result says `crossed` unless the bound as the caller gave
//   it crosses by rounding only (crossing_rounding_units). No tolerance is taken in the units
//   of the column and nothing is said of the model: the caller judges the crossing with the
//   row that gave the bound, before the call (propagation and the explicit bounds) or after
//   it on the row without a free entry (the singleton row, rules (a)).
// - column_tolerance: beyond the feasibility tolerance, in the units of the column, the result
//   is infeasible; within it the column is fixed at the opposite bound and the caller goes on
//   as with any bound.
// O(csc.used[col]) when the state changes, O(1) otherwise.
bound_change_t tighten_lower(
  state_t& st, postsolve_t& ps, int32_t col, double lower, column_crossing_t crossing);
bound_change_t tighten_upper(
  state_t& st, postsolve_t& ps, int32_t col, double upper, column_crossing_t crossing);

// Fixes a live column at a finite value inside its bounds, integral for an integer column, and
// records it (state_t::fix_col, postsolve_t::push_fixed_col). O(csc.used[col]).
void fix_column(state_t& st, postsolve_t& ps, int32_t col, double value);

// An activity of the row is fresh when it has had no update since it was summed from scratch:
// its error bound is then the smallest it can have, and the one that a presolve of the same
// rows starts with. The error bound of an activity that is not fresh still counts every term
// the sum ever held, a huge one that has left it included.
bool activity_fresh(const state_t& st, const activity_t& act, int32_t row);

// Sums the activities of a live row from scratch (state_t::recompute_row_activity) when one of
// them is not fresh and its error bound is above tol.zero * tol.feasibility, below which it
// decides no test against the feasibility tolerance. Returns whether it did. The row rules and
// row tightening call it before they test the activities of a row; bound propagation, whose
// guard scales with the coefficient, sums again when the guard drops a candidate and the
// activity is not fresh. O(1) unless it sums.
bool refresh_activity(state_t& st, int32_t row);

}  // namespace gprs
