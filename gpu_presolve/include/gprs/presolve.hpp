/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Ownership of the Stage 1 host engine. A part edits its own files only. Every src/*.cpp and
// tests/*.cpp is picked up by CMakeLists.txt and build_host_local.sh without an edit, so a part
// adds source and test files under its own names. A threshold that a rule needs and options_t
// does not have is a named constant in the rule's source file; part E moves it into options_t
// when it has to become a setting.
//
// Shared, interfaces fixed: include/gprs/assert.hpp, numerics.hpp, rules.hpp; src/assert.cpp;
//    tests/harness.hpp, main.cpp, test_numerics.cpp; CMakeLists.txt; build_host_local.sh.
// A  State and matrix operations: include/gprs/state.hpp; src/state_build.cpp, state_ops.cpp,
//    state_storage.cpp; tests/test_state_*.cpp.
// B  Postsolve and alias forest: include/gprs/postsolve.hpp; src/postsolve.cpp,
//    alias_forest.cpp; tests/test_postsolve_*.cpp, test_alias_*.cpp.
// C  Row rules, bound propagation, tightening: src/rules_bounds.cpp, rules_rows.cpp,
//    rules_propagation.cpp, rules_tightening.cpp; tests/test_bounds_*.cpp, test_rows_*.cpp,
//    test_propagation_*.cpp, test_tightening_*.cpp.
// D  Doubleton equations and parallel rows: src/rules_doubleton.cpp, rules_parallel_rows.cpp;
//    tests/test_doubleton_*.cpp, test_parallel_*.cpp.
// E  Dual fixing, engine driver, hash, IO, tool: include/gprs/presolve.hpp, io.hpp;
//    src/rules_dual_fixing.cpp, presolve.cpp, hash.cpp, io.cpp; tools/gprs_presolve.cpp;
//    tests/test_dual_*.cpp, test_engine_*.cpp, test_hash_*.cpp, test_io.cpp.
// F  Oracle, generators, end-to-end tests: tests/oracle.hpp, oracle.cpp, test_oracle_*.cpp,
//    test_e2e_*.cpp.
// G  Column rules (Stage 1c): src/rules_simple_probing.cpp, rules_singleton_cols.cpp,
//    rules_dual_cols.cpp, rules_parallel_cols.cpp and the internal headers they share with C
//    and D, src/implied.hpp, saved_row.hpp, forcing.hpp and alias_apply.hpp;
//    tests/test_columns_*.cpp.
// H  The state build of the GPU plan (its milestone M2): include/gprs/memory.hpp, array.hpp,
//    state_compare.hpp, state_source.hpp; src/memory.cpp, state_compare.cpp;
//    tools/state_flags.hpp; tests/test_memory.cpp, test_array.cpp, test_state_compare.cpp,
//    test_state_source.cpp.

#include <gprs/numerics.hpp>
#include <gprs/postsolve.hpp>
#include <gprs/rules.hpp>
#include <gprs/state.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace gprs {

// Rule families, in the order of the statistics.
namespace rule {
constexpr int32_t row_rules      = 0;
constexpr int32_t propagation    = 1;
constexpr int32_t tightening     = 2;
constexpr int32_t doubleton      = 3;
constexpr int32_t parallel_rows  = 4;
constexpr int32_t dual_fixing    = 5;
constexpr int32_t simple_probing = 6;
constexpr int32_t singleton_cols = 7;
constexpr int32_t dual_cols      = 8;
constexpr int32_t parallel_cols  = 9;
constexpr int32_t count          = 10;
}  // namespace rule

const char* rule_name(int32_t rule);

// What parallel_merge does with two integer columns. Two continuous columns, and an integer
// column merged into a continuous one, are merged with every setting.
// never: no integer pair is merged.
// range_kept: only when the merged column gets the range of the kept column back in the same
// step, so that two binaries stay one binary.
// always: every pair whose merged values leave no hole, as a general integer column.
enum class merge_integers_t : uint8_t { never, range_kept, always };

// The choices of the singleton-column rules (rules.hpp (h)) that have more than one right form.
// The first value of each is what (h) describes; next to every other value stands why a result
// with it is right.

// What the growth ratio of a free singleton column reads (options_t::pivot_growth_limit).
// all_columns: the largest coefficient among the other free entries of the pivot row.
// continuous_columns: the largest among those in continuous columns. The limit bounds what a
// restored value can multiply a deviation of the reduced point by, and an integer column
// brings none, because every record gives an integer column an integer inside its bounds: the
// postsolve rounds the integer columns of the reduced point, which then lie inside their
// integral bounds when the point is within the tolerance; a fixed column has an integral
// value; an alias between two integer columns has an integral scale and offset (the drift of
// its row stays in the row); a defined and a forcing record round. An integer pivot column
// has integer columns only next to it, so its ratio is 0.
// integer_pivot_exempt: all_columns for a continuous pivot column, no limit for an integer
// one, for the same reason: its row holds integer columns only and its own value is rounded.
// The factor that a substitution gives the columns of its saved row is that of (h) in every
// form, and column_stats_t::max_growth is taken over the ratios that the form read.
// Neither form changes what the limit leaves open in every form: the band of the
// implied-bound test is no deviation of the reduced point, and a column that passes its bound
// by the band takes a column restored after it past its bound by the band times their ratio.
enum class growth_ratio_t : uint8_t { all_columns, continuous_columns, integer_pivot_exempt };

// The order in which the singleton-column rules take what several of their reductions could
// take. Every reduction is tested on the state as it is when it is applied, so each order
// gives a right result; the reduced models differ.
// smallest_index: (h). In a visit the free singleton column with the smallest index that
// passes, else the zero-cost singleton columns; a call serves its lists until they stay empty.
// largest_pivot: the singleton columns of the row are tried by decreasing absolute coefficient,
// which is the smallest growth ratio first, equal ones by increasing index.
// zero_cost_first: the zero-cost singleton columns of the row leave first. When they did, the
// visit ends (the row is listed again by its own change and visited in the next pass);
// otherwise it goes on with the free singleton column.
// single_pass: smallest_index, but a call ends after the first pass over its lists that makes a
// reduction. What the reductions of that pass list waits for the call of the next round: a
// chain advances by one link per round, and a presolve that max_rounds ends with a list left
// is no fixed point.
enum class singleton_order_t : uint8_t {
  smallest_index,
  largest_pivot,
  zero_cost_first,
  single_pass
};

// The value at which the undo of an interval record starts a column (record_col_t::prefer).
// Every value inside the bounds is right: the undo moves the columns from there until the row
// holds, and reaches every value that their bounds allow.
// lower: the lower bound if finite, else the upper bound, else 0. upper: the upper bound if
// finite, else the lower bound, else 0. nearest_zero: the point of the bounds nearest to 0.
// middle: the midpoint of two finite bounds, else the finite bound, else 0.
enum class interval_start_t : uint8_t { lower, upper, nearest_zero, middle };

// The order in which the undo of an interval record moves its columns: by increasing index
// (the order of the record) or by decreasing index. Either fills what the row misses.
enum class interval_order_t : uint8_t { ascending, descending };

// What the result says of the objective offset beyond the one double of the reduced model
// (result_t::objective_offset_low). The state holds the offset as a compensated pair, and the
// offset of the reduced model is the nearest double of it either way.
// returned: the rest of the pair is in the result, and the objective of the reduced model is
// cost * x + objective_offset + objective_offset_low.
// dropped: the rest is 0. Next to an offset of 1e19 to 1e22 the reduced objective is then off
// by up to half a unit in the last place of the offset (a column fixed at -3e19 with the cost
// 3 leaves -9e19 - 10 as -9e19: a crushed point costs 10 more than its point of the model).
enum class offset_low_t : uint8_t { returned, dropped };

template <size_t n>
inline std::array<bool, n> all_on()
{
  std::array<bool, n> flags;
  flags.fill(true);
  return flags;
}

// Budget of one call of a family, in work units, from the work of one visit of every row and
// column at the call, pass = free nonzeros + line_visit_work * (live rows + live columns):
// limit = floor + passes * pass, stall limit = floor + stall_passes * pass. With the nonzeros
// alone as the measure, a first scan of a model with short rows (8 units per row against 2.4
// entries) would stall before it has seen every row once.
struct budget_t {
  double passes;
  double stall_passes;
  int64_t floor;
};

// The budget of a call on the state as it is.
inline work_budget_t make_budget(const budget_t& b, const state_t& st)
{
  double pass = st.free_nnz() + line_visit_work * ((int64_t)st.live_rows + st.live_cols);
  work_budget_t budget;
  budget.limit       = b.floor + b.passes * pass;
  budget.stall_limit = b.floor + b.stall_passes * pass;
  return budget;
}

// Who builds the state at the start of a call.
//   automatic: the state source of the call (the device) when there is one and the model has at
//              least state_build_min_nnz input nonzeros, otherwise the host;
//   host:      the host, for every model; a build without CUDA behaves so in every position;
//   device:    the state source, for every model. A call without one is refused by the tools.
enum class state_build_t : uint8_t { automatic = 0, host = 1, device = 2 };
// The memory of the device image and of the host arrays of the state.
enum class memory_path_t : uint8_t { automatic = 0, pinned = 1, managed = 2 };
// How the host arrays that take the device's results are made on the pinned path.
//   zero_filled: sized with resize(), which writes every byte: the form before the switch;
//   prefault:    sized without a fill, then create_pages(): one write per page by the host;
//   untouched:   sized without a fill; the copy from the device creates the pages;
//   locked:      page-locked memory (cudaHostAlloc), sized without a fill.
enum class host_arrays_t : uint8_t { zero_filled = 0, prefault = 1, untouched = 2, locked = 3 };
// How arrays cross between host and device memory (the transfer layer of the device library,
// gprs/device/transfer.hpp).
//   automatic: shared where it is built and the device shares the memory of the host,
//              locked otherwise;
//   staged:    pageable host arrays, and the driver copies through its own buffer;
//   locked:    uploads through page-locked staging blocks that helper threads fill, downloads
//              into host arrays whose pages helper threads created and that are page-locked
//              while they are filled;
//   shared:    host and device read the same memory and nothing is copied. Not built.
enum class transfer_mode_t : uint8_t { automatic = 0, staged = 1, locked = 2, shared = 3 };
// The parts of the locked mode, one bit each, so that each can be measured by itself; a part
// that is off crosses as in staged.
namespace transfer_part {
constexpr uint32_t ring   = 1;   // uploads through the page-locked staging ring
constexpr uint32_t expect = 2;   // the targets of downloads get their pages and are locked
constexpr uint32_t early  = 4;   // large result arrays are sized by helper threads
constexpr uint32_t stream = 8;   // downloads run on a stream of their own, beside later kernels
constexpr uint32_t block  = 16;  // the pages of the whole block of the state are made by helpers
constexpr uint32_t all    = 31;
}  // namespace transfer_part
// What a call does when the state source cannot build the state: go on with a state built by
// the host, or return status_t::failed.
enum class device_failure_t : uint8_t { host = 0, error = 1 };
// Who computes the start filters (options_t::start_filters).
//   host:   the host, on the state as built (src/filters.cpp);
//   device: the state source of the call inside its state build, when it built the state and
//           can give them; the host otherwise (no source, a state built by the host, a source
//           that gives none). Both give the same masks and keys: time only.
enum class filter_source_t : uint8_t { host = 0, device = 1 };

// The options of the state build. Time only: every value gives the same result bits. Nothing
// here is read from the machine except by memory_path = automatic, which reads one device
// attribute.
// state_build_min_nnz is not the device_min_nnz of the hybrid rule: it decides only who builds
// the state while every rule runs on the host.
// memory_path, host_arrays and byte_budget are read by the state source. huge_pages also works
// without one: the host then builds the state on huge_page_host_memory().
struct state_options_t {
  state_build_t state_build          = state_build_t::automatic;
  int64_t state_build_min_nnz        = 1300000;
  memory_path_t memory_path          = memory_path_t::automatic;
  host_arrays_t host_arrays          = host_arrays_t::zero_filled;
  bool huge_pages                    = false;
  device_failure_t on_device_failure = device_failure_t::host;
  int64_t byte_budget                = 0;  // device bytes a state build may take; 0: no budget
  transfer_mode_t transfer           = transfer_mode_t::automatic;
  // Helper threads of the transfer layer (locked): they create pages and copy into staging
  // blocks, and no result depends on them. Never more than the machine reports.
  int32_t transfer_threads = 8;
  uint32_t transfer_parts  = transfer_part::all;
  // A test aid: a helper waits this many microseconds before every huge page of a block whose
  // pages it makes (transfer_part::block), so that this work lasts for the whole call. With
  // it a test sees whether anything returns the block of the state while helpers are in it.
  int32_t transfer_page_delay = 0;
};

// Every enumeration of the state options holds one of its values, and no number is negative.
inline bool state_options_in_range(const state_options_t& o)
{
  return (uint8_t)o.state_build <= 2 && (uint8_t)o.memory_path <= 2 &&
         (uint8_t)o.host_arrays <= 3 && (uint8_t)o.on_device_failure <= 1 &&
         o.state_build_min_nnz >= 0 && o.byte_budget >= 0 && (uint8_t)o.transfer <= 3 &&
         o.transfer_threads >= 1 && o.transfer_parts <= transfer_part::all &&
         o.transfer_page_delay >= 0;
}

// Every threshold and budget of the engine. The defaults are the same on every machine; nothing
// is read from the machine.
struct options_t {
  tolerances_t tol;

  // Who builds the state of the call and on which memory (state_options_t). Time only.
  state_options_t state;

  // Lock and cost arguments off: every feasible point of the original model crushes to a
  // feasible point of the reduced model with the same objective value, and
  // result_t::dual_findings is 0.
  bool primal_only = false;

  std::array<bool, rule::count> enabled = all_on<rule::count>();

  std::array<budget_t, rule::count> budget = {{{16., 2., 100000},
                                               {16., 2., 100000},
                                               {16., 2., 100000},
                                               {16., 4., 100000},
                                               {8., 8., 100000},
                                               {4., 2., 100000},
                                               {4., 2., 100000},
                                               {8., 4., 100000},
                                               {8., 4., 100000},
                                               {8., 8., 100000}}};

  // The reductions of the column rules, one switch each (sub_rule_active).
  std::array<bool, sub_rule::count> sub_enabled = all_on<sub_rule::count>();

  merge_integers_t merge_integers = merge_integers_t::range_kept;

  // Entries that the records of the singleton-column rules may save of rows that stay in the
  // model (the zero-cost singleton columns, rules.hpp (h)), in nonzeros of the input model.
  // Beyond it such a row is left, and the family reports limited.
  double saved_row_factor = 4.;

  // Largest growth factor of a substituted free singleton column with a finite bound: the
  // largest coefficient of the other entries of its pivot row over its own, times the factor
  // that earlier substitutions gave the column (at least 1). A column without a finite bound has
  // no bound to pass and no limit, unless an earlier substitution gave it a factor.
  double pivot_growth_limit = 1000.;

  // Free entries of a lock row above which the lock alias leaves the row; 0 for no limit.
  int32_t lock_alias_row_limit = 0;

  // Largest range upper - lower of a column that simple probing or the lock alias replaces by a
  // binary: it is the scale of the alias, which multiplies every coefficient of the column into
  // the rows of the binary.
  double alias_scale_limit = 1e6;

  // Simple probing visits an equation whose two activities lie equally far from its side within
  // this many feasibility tolerances (rules.hpp (g)). With 1 the two gaps of a binary together
  // stay within one tolerance; 2 is what the two forcing tests allow by themselves.
  double probing_balance = 1.;

  // What an alias of simple probing may move a row of a continuous column by, beyond the
  // rounding of the term of the column in that row, in units of tol.zero * tol.feasibility
  // (rules.hpp (g)): the forcing test lets the column sit that far off the bound that the alias
  // puts it on. 0 allows the rounding of the term alone; inf is no test.
  double probing_slack = 1.;

  // The row rules drop the side of a row with two finite sides that the bounds of its columns
  // imply while the other side is not implied (rules.hpp (a)): the side says nothing, and its
  // locks keep dual fixing and the dual column rules off the columns of the row. Such rows
  // come from merges of parallel rows. Off: the side stays.
  bool implied_sides = true;

  // Rounds of cascade, parallel rows, doubleton equations and column rules, counted over the
  // whole presolve.
  int32_t max_rounds = 20;
  // Passes over the four cascade families within one round.
  int32_t max_cascade_passes = 100;

  // Seconds. Only an abort that returns status limit with a valid partial result; it never
  // changes which reductions are tried.
  double time_limit = inf;

  // The engine rebuilds the state between phases when the dead share of the slots, or the share
  // of the live entries that belong to fixed columns, exceeds these.
  double rebuild_dead_fraction  = 0.25;
  double rebuild_fixed_fraction = 0.25;

  // Kept rows a row is compared with inside one hash bucket of the parallel-row search.
  int32_t parallel_bucket_limit = 4;

  // Parallel rows compare the rows without their singleton columns and subtract an equation
  // from a row that is parallel to it up to such columns (rules.hpp (e)). Off: only rows whose
  // free entries are proportional are merged. The same in every call on one state.
  bool near_parallel_rows = true;

  // Of two parallel rows that are merged, the one with the larger coefficients is kept
  // (rules.hpp (e)). Off: the one with the smaller index whatever the sizes; what a later rule
  // or the postsolve rounds in the kept row then reaches the removed row times the ratio of the
  // two, which passes the feasibility tolerance from a ratio of some thousands on. For
  // measurements.
  bool parallel_keep_larger = true;

  // Share of the feasibility tolerance by which a row that is merged into a parallel one, or
  // has an equation with a parallel core subtracted, may differ from its multiple of the other
  // row over the bounds of their columns, where the two cores are parallel within tol.zero and
  // not exactly (rules.hpp (e)). inf for no limit.
  double parallel_drift_share = 0.1;

  // Share of the feasibility tolerance that the merges and subtractions of parallel rows may
  // take from one row of the model, in one step or in several: a row that was closed onto a
  // kept row is off by more when that row is in turn closed onto a third. The rest of the
  // tolerance is left to the rounding of the sides that the rule does not see (a side that
  // has taken up a fixed term, or is shifted later), and sides that cross are infeasible only
  // beyond the tolerance and that rest (rules.hpp (e)). 1 for the whole tolerance in one step
  // or several; inf for no limit: each step then takes up to the tolerance by itself.
  double parallel_tolerance_share = 0.9;

  // Share of the feasibility tolerance by which a side that a kept row takes from a removed
  // one may be off the side it stands for, in the units of the kept row: the rounding of the
  // image and the difference of two rows that are no exact multiples, divided by the ratio of
  // the two rows. Beyond it the pair is left: the kept row is compared in its own units from
  // then on, and a model with a point could be taken for one without (rules.hpp (e)). inf for
  // no limit.
  double parallel_side_share = 0.1;

  // A kept row takes a side from a removed row of another size, or is closed onto its own side
  // for it (rules.hpp (e)). Off: two parallel rows of unequal size, sizes that differ by more
  // than tol.zero, are merged only where the kept row stays as it is, the removed row being
  // implied by it. On, such a side is held to
  // the tolerance of the kept row from then on, the tolerance of the removed row times the
  // ratio of the two: a third row that crosses it within the tolerance of the removed row is
  // reported infeasible, in one order of the rows and not in another. For measurements.
  bool parallel_unequal_sides = false;

  // Rounding units (rounding_unit, 2^-53) of a coefficient of the removed row by which that
  // coefficient may differ from its multiple of the kept row, for the two rows to count as
  // multiples of each other in a merge (rules.hpp (e)): as far as decimal data and the rounding
  // of the presolve's own products put two rows that say the same apart (about four units for
  // rows as a model gives them). Two rows that are parallel within tol.zero and differ by more
  // are skewed: they are merged only where the kept row stays as it is.
  // What the limit covers: the merge of a pair beyond it. The kept row then takes no side from
  // the removed row and is not closed onto its own side for it, so the step leaves a model with
  // every point it had (campaign seed 1000213883241, where a pair skewed by 25,000 units became
  // an equation and an optimum of -10 became -8).
  // What it does not cover: a pair below the limit (60 units lose an optimum where an integer
  // column with a bound of 4e8 reads the side that the kept row took), and the subtraction of
  // an equation, which does not read it.
  // The cause behind it is open: what a doubleton substitution leaves of a coefficient that
  // should cancel. A rest above tol.cancellation is read as exact by bound propagation, a
  // forcing row or a singleton row; a rest below it is dropped, and that is not safe either
  // (7.5e-15 on a column with a range of 1e7 is 3.8e-5 in the units of an integer singleton
  // column with the coefficient 0.002). The models are in
  // results/stage1c/attack_extreme_seeds (a_side60, a_sub60, a_sub68, reg1, two_stage_b).
  // inf: the kept row takes sides from a skewed row and is closed onto its side for it, within
  // the shares above (for measurements; a model then loses an optimum).
  double parallel_skew_units = 64.;

  // Record a hash of state and postsolve stack after every phase in result_t::phase_hash.
  bool phase_hashes = false;

  // The choices of the singleton-column rules, rules.hpp (h). Each default is the rule as (h)
  // describes it.

  // free_singleton_dual takes integer columns under the integrality conditions of (h). Off: it
  // takes continuous columns only, which leaves reductions undone and is right for that reason
  // alone. It is what HiGHS does with the one sign that this rule reads, that of the cost of
  // the pivot column: HiGHS takes no sign of a row dual from an integer singleton column, and
  // substitutes an integer column only on an equation or with a sign from another column, and
  // then only when the column is implied integral (HPresolve.cpp, singletonCol).
  bool dual_integer_pivots = true;

  // zero_cost_singleton and forcing_column are tried in primal-only mode as well
  // (sub_rule_active). Both are exact projections of the feasible set onto the columns that
  // stay: the rows that the reduced model has in place of theirs are what those columns must
  // meet for values of the removed columns to exist, and the removed columns cost nothing. So
  // primal-only mode keeps what primal_only promises: every feasible point crushes, by
  // dropping the columns, to a feasible point of the reduced model with the same objective
  // value, and result_t::dual_findings is 0. What the two read of a cost and of the locks is
  // no optimality argument: the cost must be exactly zero, so that a dropped column leaves the
  // objective as it is, and the lock counts of a forcing column say only that each of its rows
  // has one finite side and holds the column from the same end. What the mode loses with it:
  // crush is no longer one to one. Several feasible points have one image, the postsolve gives
  // back one of them, and the columns of interval and forcing records (and those restored from
  // them) can differ from the point that was crushed. A reader of a primal-only stack then has
  // to know these two record kinds.
  bool primal_projections = false;

  growth_ratio_t growth_ratio = growth_ratio_t::all_columns;

  // zero_cost_singleton also visits a row with one finite side. The projection is the same
  // with one side: for L <= a * x + g, the values g of the other entries for which a value of
  // x inside its bounds exists are those with L - (largest a * x) <= g, and nothing else is
  // asked of g; the infinite side stays infinite. The interval record then has a saved row
  // with one finite side.
  bool zero_cost_one_sided = false;

  // zero_cost_singleton also takes the columns of a row all of whose free entries are such
  // columns. The row is left without a free entry and with the sides that the terms of its
  // fixed columns must meet for values of the removed columns to exist: the row rules delete
  // it or report infeasible, which is then the truth about the model.
  bool zero_cost_whole_row = false;

  singleton_order_t singleton_order = singleton_order_t::smallest_index;

  interval_start_t interval_start = interval_start_t::lower;
  interval_order_t interval_order = interval_order_t::ascending;

  // The undo of a forcing record takes the value that a row leaves an integer column as an
  // integer when it lies within this many rounding units, of the side and of the terms it was
  // computed from, of one (postsolve_t::forcing_rounding_units). With 0 the value is rounded
  // into the row as it was computed, which is always inside the row and can be one unit short
  // of what the exact value allows. From 0 to 8: the band takes the value past its row by up
  // to that many rounding units of the side and the terms, and a wider one than the 8 of the
  // rule leaves the tolerance. k + y <= 1e8 with y = 49999999.00000105 leaves k the value
  // 50000000.99999895; with 64 units that counts as 50000001, and the row is missed by
  // 1.05e-6.
  double forcing_rounding_units = 8.;

  // The band within which the pivot row of a free singleton column implies a bound of the
  // column (implied_tolerance, src/implied.hpp) has no option. A wider band is not right: the
  // restored value passes its bound by the band, and a column restored after it by the band
  // times their ratio, up to opt.pivot_growth_limit. x + 1000 y + w = 500 and
  // y + 0.5 z + 0.5 v = 1 with y in [9.5e-7, 1], x in [-501, 499.99905], w in [0, 1] and
  // binaries z, v: with five times the band both x and y leave, and z = v = 1 gives y = 0 and
  // x = 500, which is 9.5e-4 above its bound. With the band of the rule y stays (the bound is
  // not within 2e-7 of what the row gives), and the same chain is at most 2e-4. A narrower
  // band would be right for every result and would break the fixed point: the band is what
  // two candidates of one bound can differ by, and a bound that is the candidate of the row
  // itself could fail the test in one presolve and pass it in the next.

  // Factor on the size of a side that the singleton-column rules read: they take a side, a
  // side less the fixed terms, a new side and the term of a zero-cost column at a bound up to
  // side_guard_scale * tol.feasibility / tol.side_error in absolute value. The guard keeps the
  // rounding of the operations on such a side below the tolerance; with the factor, a rounding
  // unit of the largest side read is side_guard_scale * tol.feasibility * rounding_unit /
  // tol.side_error (1.1e-8 at 1 with the defaults), and it must leave room for eight of them:
  // 8 * side_guard_scale * rounding_unit <= tol.side_error (at most 11 with the defaults).
  // Eight is the room for one record on a row. A factor above 1 loosens the guard in
  // proportion: a row that the zero-cost singleton columns leave in several visits collects a
  // rounding unit of its sides per visit, in every setting, and reaches the tolerance after
  // 90 / side_guard_scale visits that all round the same way.
  // Without the guard a side that holds an absorbed term of 1e20 would be read as if it still
  // held its own value. It has a smallest value as well: the terms of fixed columns leave a row
  // without an event when the sides and the terms are at most 1e5
  // (state_t::absorb_fixed_terms), so a side of that size must be readable with and without
  // them, or the reduced model of a fixed point would not be one:
  // side_guard_scale * tol.feasibility >= 1e5 * tol.side_error (at least 1e-3 with the
  // defaults).
  double side_guard_scale = 1.;

  // The singleton columns are the first phase after the cascade, before the parallel rows and
  // the doubleton equations, and not the phase after simple probing. The same reductions on
  // another state; the entries of result_t::phase_hash follow the phases as they run.
  bool singleton_cols_early = false;

  // The lists of the families start from their start filters (filters.hpp) and not from every
  // row and column: each family first visits the rows or columns in which its filter says it
  // can find something, in index order, and the parallel rows start with the keys of their
  // filter. Off: the engine as it was. On, a family makes the reductions it would have made
  // and spends less work on rows and columns without one, so its work counts are smaller and
  // a budget (work_budget_t) stops it later or not at all: where a family stops on its budget
  // without the filters, the same reductions fall into other passes and rounds, or more of
  // them are made. Bound propagation records fewer implied bounds, none of which a rule reads:
  // those of rows whose candidates beat no bound. result_t::seconds_filter is the time of the
  // filters.
  bool start_filters = false;
  // Who computes them (filter_source_t). Time only.
  filter_source_t filter_source = filter_source_t::device;
  // With start filters of the state source: the host computes its filters as well and
  // result_t::filter_differences says where the two differ (a check; it costs the seconds of
  // the host filters, which are no part of seconds_filter).
  bool check_filters = false;

  // result_t::hash, the hash of the reduced model: a verification aid that costs 4 to 5% of a
  // call. Off: the hash is 0 and seconds_hash is 0.
  bool result_hash = true;

  // The low part of the objective offset in the result (offset_low_t). Either value gives the
  // same reduced model, record stack and hashes: only result_t::objective_offset_low differs.
  offset_low_t offset_low = offset_low_t::returned;

  // The device phase (gprs/device_rounds.hpp; device::presolve_rounds of the device library):
  // before any host state exists the device applies, in bulk and in rounds, the reductions of
  // the families that need no column substitution (the start step, row rules, bound
  // propagation of integer columns, row tightening, dual fixing), compacts, and the host engine
  // runs on the reduced model; the result is composed in the indices of the input model. Read
  // by a caller with a device only: presolve() itself never runs it. The reduced model is
  // another one than without the phase (the same reductions in another order).
  // Off with phase_hashes, whose hashes are those of the states of the engine on the input.
  bool device_rounds = false;
  // The largest number of rounds of the phase.
  int32_t device_round_limit = 12;
  // A round that finds less than this share of the rows and columns of its model is the last
  // one.
  double device_round_share = 0.002;
  // The phase is kept only when the findings of its first round stand for at least this share
  // of the nonzeros of the model (and are at least device_round_share of its rows and
  // columns): the entries that they take out of the model or make the engine read again,
  // counted with the mean length r of a row and c of a column as r per deleted or edited row,
  // c per fixed column and c * r per changed bound. What keeping the phase costs grows with
  // the nonzeros (the reduced model goes to the host), what it saves with those entries.
  // Otherwise the phase is dropped: nothing of it is kept and the call goes on as without it,
  // on the arrays that are on the device already.
  double device_keep_share = 0.15;
  // Bound propagation of the phase also tightens the bounds of continuous columns, as the
  // engine does once it has made them explicit (the candidate moved outward by its slack, and
  // taken when it improves the bound by more than improvement_step), as the last sub-step of a
  // round, after the singleton columns. Off: the phase tightens the bounds of integer columns
  // only and leaves those of continuous columns to the engine, which records them first and
  // makes them explicit after its first rounds.
  bool device_continuous_bounds = true;
  // ... of the continuous columns with at least this many entries in live rows; 0 or 1: every
  // continuous column. An explicit bound that another row gave a column keeps the column
  // rules from taking the column later, when it has become a singleton column whose own row
  // does not imply that bound. Since the singleton columns are a sub-step of the phase that
  // runs before these bounds, every column can be tightened (hybrid step 5: the reduced
  // sizes are the same with 8, 3 and 1 on the 284 dumps); without that sub-step (hybrid step
  // 4, where the value was 8) dlr2 keeps 29% more nonzeros with every column tightened.
  int32_t device_continuous_min_entries = 1;
  // The doubleton equations as a sub-step of the phase: per sub-step every column takes part
  // in substitutions as the column that leaves or as the one that stays, never both, so that
  // chains are taken over several rounds; the entries of a leaving column become entries of
  // the kept one, the equation leaves, and the alias records are those of the engine.
  bool device_doubleton = true;
  // The singleton columns as a sub-step of the phase (free singleton columns and the zero-cost
  // singleton columns of a row, one decision per row), with col_from_rows records and saved
  // rows as the engine writes them. Read only with the options of the family at their
  // defaults.
  bool device_singleton_cols = true;
  // The parallel rows as a sub-step of the phase, between the cascade and the doubleton
  // equations (rules.hpp (e)): the rows without a singleton column and without a term of a
  // fixed column whose coefficients are multiples of each other as they are stored are merged
  // in bulk, with the decisions and the records of the engine. Left to the engine: two rows
  // that are parallel within tol.zero and not exactly, a merge that takes from the tolerance
  // (a crossing that is closed, a rounded image of a side), and the subtraction of an equation
  // from a row that is parallel to it up to singleton columns.
  bool device_parallel_rows = true;
};

// The ranges that the contracts of forcing_rounding_units and side_guard_scale name.
// presolve() and the singleton-column rules require them. The defaults are in range with
// every tolerance: a factor of 1 is the rule as it is, whatever tol.side_error and
// tol.feasibility are.
inline bool choices_in_range(const options_t& opt)
{
  return opt.forcing_rounding_units >= 0. && opt.forcing_rounding_units <= 8. &&
         (opt.side_guard_scale == 1. ||
          (opt.side_guard_scale * opt.tol.feasibility >= 1e5 * opt.tol.side_error &&
           8. * opt.side_guard_scale * rounding_unit <= opt.tol.side_error));
}

// A reduction of the column rules is tried when its switch is on and, in primal-only mode, when
// it keeps every feasible point with its objective value: free_singleton and parallel_merge.
// zero_cost_singleton and forcing_column are exact projections of the feasible set that the
// plan counts among the dual rules; they are off in that mode like the four that rest on a lock
// or cost argument, unless opt.primal_projections switches them on there.
inline bool sub_rule_active(const options_t& opt, int32_t sub)
{
  bool primal     = sub == sub_rule::free_singleton || sub == sub_rule::parallel_merge;
  bool projection = sub == sub_rule::zero_cost_singleton || sub == sub_rule::forcing_column;
  return opt.sub_enabled[sub] &&
         (primal || !opt.primal_only || (projection && opt.primal_projections));
}

// reduced, unchanged, reduced_to_empty and limit carry a valid reduced model and postsolve stack.
// failed is an assertion in this project and is returned in one case only: the state source of
// the call could not build the state and options_t::state.on_device_failure is error
// (result_t::state_build says why); nothing of the engine has run then.
enum class status_t : uint8_t {
  reduced,
  unchanged,
  reduced_to_empty,
  infeasible,
  unbounded_or_infeasible,
  limit,
  failed
};

const char* status_name(status_t status);

// Who built the state of a call. host_after_device: the state source was tried, could not build
// it, and the host did.
enum class built_by_t : uint8_t { host = 0, device = 1, host_after_device = 2 };
// Why the state source did not build the state.
enum class fallback_t : uint8_t {
  none          = 0,
  byte_budget   = 1,  // the size plan of the build exceeds state_options_t::byte_budget
  device_memory = 2,  // a device allocation failed
  host_memory   = 3,  // the resource of the host arrays refused a block
  size_plan     = 4   // a library asked for more temporary storage than the plan holds
};

// How the state of a call was built, with the overheads of a build by the state source.
struct state_build_report_t {
  built_by_t built_by = built_by_t::host;
  fallback_t fallback = fallback_t::none;
  // Parts of result_t::seconds_state; all 0 when the host built the state without an attempt.
  double seconds_upload         = 0.;  // the inputs to the device
  double seconds_device_alloc   = 0.;  // calls of the CUDA runtime that allocate device memory
  double seconds_device         = 0.;  // kernels and library calls, without the two beside it
  double seconds_device_free    = 0.;  // calls of the CUDA runtime that free device memory
  double seconds_download       = 0.;  // device arrays to host memory
  double seconds_landing        = 0.;  // making the host arrays and moving them into the state
  double seconds_failed_attempt = 0.;  // an attempt that fell back, from its start
  int64_t bytes_uploaded        = 0;
  int64_t bytes_downloaded      = 0;
  int64_t device_bytes_peak     = 0;
  int64_t device_bytes_planned  = 0;  // the peak of the size plan of the build
  int64_t library_bytes         = 0;  // largest temporary storage a library call asked for
  int64_t host_bytes            = 0;  // bytes of the host arrays the state source created
  // Bytes of mappings for which huge pages were asked while the state was built.
  int64_t huge_bytes_asked = 0;
  // Page faults without I/O of the process during the state build (getrusage); 0 where there is
  // no counter.
  int64_t minor_faults = 0;
  // The resolved path of a build by the state source; automatic when the host built the state.
  memory_path_t memory_path = memory_path_t::automatic;
};

// What the transfer layer of a state source did in one call (gprs/device/transfer.hpp); all
// zero without a device. The seconds of the helper threads are sums over the threads and run
// beside the call; the others are seconds of the calling thread and parts of result_t::seconds.
struct transfer_report_t {
  transfer_mode_t mode = transfer_mode_t::automatic;  // staged or locked when the layer ran
  int32_t threads      = 0;                           // helper threads that were started
  int64_t bytes_up     = 0;                           // host to device, all of them
  int64_t bytes_down   = 0;                           // device to host
  // Of those: through the staging blocks, and into page-locked host arrays.
  int64_t bytes_up_staged   = 0;
  int64_t bytes_down_locked = 0;
  int64_t bytes_prepared    = 0;  // host bytes whose pages the helpers created
  int64_t bytes_locked      = 0;  // host bytes that were page-locked, the staging blocks included
  // Units of make_pages() that the unmapping of their block ended. 0 in a call that keeps the
  // block of its state until the layer has finished; anything else names a caller that did not.
  int64_t units_cut     = 0;
  double seconds_setup  = 0.;  // calling thread: threads and staging blocks
  double seconds_up     = 0.;  // calling thread: issuing uploads and waiting for them
  double seconds_down   = 0.;  // calling thread: issuing downloads and waiting for them
  double seconds_wait   = 0.;  // of seconds_down: waiting for pages and locks
  double seconds_finish = 0.;  // calling thread: the end of the layer in the call
  double seconds_pages  = 0.;  // helpers: creating pages
  double seconds_stage  = 0.;  // helpers: copying into staging blocks and sending them
  double seconds_work   = 0.;  // helpers: work that the caller handed over (array fills)
  double seconds_lock   = 0.;  // the locking thread: cudaHostRegister
  double seconds_unlock = 0.;  // the locking thread: cudaHostUnregister
};

// What is left of result_t::seconds_state after the seven parts of the report: the record
// stack, and whatever of the state the host writes. All of it when the host built the state.
inline double state_host_seconds(double seconds_state, const state_build_report_t& r)
{
  return seconds_state - r.seconds_upload - r.seconds_device_alloc - r.seconds_device -
         r.seconds_device_free - r.seconds_download - r.seconds_landing - r.seconds_failed_attempt;
}

struct rule_stats_t {
  int64_t calls = 0;
  int64_t work  = 0;
  // Of work: that of the first call, which serves the lists as the construction of the state
  // fills them (every column for a column family).
  int64_t first_work = 0;
  int64_t findings   = 0;
  // Implied bounds recorded (rule_result_t::records); only bound propagation has them.
  int64_t records      = 0;
  double seconds       = 0.;
  int64_t rows_removed = 0;
  int64_t cols_removed = 0;
  int64_t nnz_removed  = 0;
};

// What the device phase of a call did (options_t::device_rounds); all zero without it.
// dropped says why nothing of the phase is in the result.
enum class rounds_dropped_t : uint8_t {
  none        = 0,  // the phase is in the result
  off         = 1,  // not asked for, or a mode that it does not serve
  below_share = 2,  // the first round found less than options_t::device_round_share
  infeasible  = 3,  // a row or a column without a value: the engine reports it on the input
  unbounded   = 4,  // a column without a bound in the direction of its cost
  unsure      = 5,  // two forcing rows ask for both bounds of a column, or a value is not finite
  memory      = 6   // the device had not the memory
};

namespace rounds_step {
constexpr int32_t start       = 0;  // the start step of presolve()
constexpr int32_t refresh     = 1;  // free sizes and activities between the sub-steps
constexpr int32_t rows        = 2;  // empty, redundant and singleton rows
constexpr int32_t forcing     = 3;  // forcing rows
constexpr int32_t propagation = 4;
constexpr int32_t tightening  = 5;
constexpr int32_t dual_fixing = 6;
constexpr int32_t doubleton   = 7;  // doubleton equations: the substitutions and their rewrite
constexpr int32_t singletons  = 8;  // singleton columns
// Parallel rows: keys, sort, comparison and merges. Its place in a round is between dual
// fixing and the doubleton equations.
constexpr int32_t parallel_rows = 9;
constexpr int32_t count         = 10;
}  // namespace rounds_step

const char* rounds_step_name(int32_t step);
const char* rounds_dropped_name(rounds_dropped_t dropped);

struct device_rounds_report_t {
  bool ran                 = false;
  rounds_dropped_t dropped = rounds_dropped_t::off;
  int32_t rounds           = 0;
  // Per sub-step (rounds_step::): the seconds of its kernels with their waits, and its
  // findings (rows deleted, bounds and sides changed, columns fixed, rows edited).
  std::array<double, rounds_step::count> step_seconds   = {};
  std::array<int64_t, rounds_step::count> step_findings = {};
  // What the phase took out of the model, and the columns it fixed (its records).
  int64_t rows_removed  = 0;
  int64_t cols_removed  = 0;
  int64_t nnz_removed   = 0;
  int64_t fixed_cols    = 0;
  int64_t bound_changes = 0;
  // Columns that left by an alias record (doubleton equations) and by a col_from_rows record
  // (singleton columns), and those records.
  int64_t aliases           = 0;
  int64_t from_rows_cols    = 0;
  int64_t from_rows_records = 0;
  // Rows with a singleton column that the singleton sub-step read, over its calls, and those
  // of them that it left because they hold a term of a fixed column.
  int64_t singleton_rows       = 0;
  int64_t singleton_rows_fixed = 0;
  // Parallel rows: the rows that left by a parallel_row record; over the calls of the
  // sub-step, the rows that had a row with the same key before them, and those of them whose
  // coefficients are no multiples of that row's as they are stored.
  int64_t parallel_rows       = 0;
  int64_t parallel_candidates = 0;
  int64_t parallel_unlike     = 0;
  // The calls of the sub-step: the first round, and the later rounds in which enough rows
  // had changed since its last call.
  int32_t parallel_calls = 0;
  // The model that the host engine got.
  int32_t rows = 0;
  int32_t cols = 0;
  int64_t nnz  = 0;
  // All parts of result_t::seconds and of none of its other parts. seconds is the phase from
  // its first device call to the reduced model on the host, with the composition of the
  // result: upload (the model to the device), alloc (calls of the CUDA runtime that allocate
  // and free), the kernels by sub-step, compaction, download (the reduced model, the maps and
  // the records to the host), compose (the result in the indices of the input model).
  double seconds            = 0.;
  double seconds_upload     = 0.;
  double seconds_alloc      = 0.;
  double seconds_compaction = 0.;
  double seconds_download   = 0.;
  double seconds_compose    = 0.;
  int64_t bytes_uploaded    = 0;
  int64_t bytes_downloaded  = 0;
};

struct result_t {
  status_t status = status_t::failed;
  model_t reduced;
  // The objective offset of the reduced model is the pair reduced.objective_offset,
  // objective_offset_low: the compensated offset of the state (state_t::objective_offset) as
  // its nearest double and what that double leaves of it (dd_value, dd_low), so that
  // |objective_offset_low| is at most half a unit in the last place of the first. A reduced
  // point z has the objective reduced.cost * z + reduced.objective_offset +
  // objective_offset_low. model_t holds one double, so the low part is here and not in
  // `reduced`: it is no part of model_hash, and a caller that presolves the reduced model again
  // adds the low parts of the two results. 0 with options_t::offset_low dropped, with a status
  // that carries no reduced model, and wherever one double holds the offset of the state.
  double objective_offset_low = 0.;
  // Carries row_origin and col_origin of the reduced model.
  postsolve_t postsolve;
  std::array<rule_stats_t, rule::count> stats;
  // The start step: one call; findings are the sides and bounds it changed plus the columns it
  // fixed, seconds is seconds_start, and the removals are those of the fixed columns.
  rule_stats_t start;
  // The findings that keep an optimal point and not every feasible one
  // (rule_result_t::dual_findings): the fixings by locks and the dual reductions of the column
  // rules. With 0, which primal-only mode guarantees, every feasible point of the model crushes
  // to a feasible point of the reduced model with the same objective value; otherwise to a
  // feasible point whose objective value is not above.
  int64_t dual_findings = 0;
  // Findings of each reduction of the column rules (sub_rule::), and their other counts.
  std::array<int64_t, sub_rule::count> sub_findings = {};
  column_stats_t columns;
  int32_t rounds = 0;
  // Of `rounds`: those after the switch to explicit bounds (bound_propagation_t::make_explicit).
  int32_t explicit_rounds = 0;
  int32_t rebuilds        = 0;
  // The presolve ended because nothing was left to do: the last round changed nothing, no call
  // of it stopped on its budget, no list of the cascade is left, no family reported limited
  // (rule_result_t::limited: a bound of a continuous column that has had its steps, a
  // subtraction of parallel rows left to a row that the presolve has changed, rows of a bucket
  // of parallel rows that were not compared, a merge or a subtraction of parallel rows left to
  // the bounds of their columns, to a fixed term or to what earlier merges took of the tolerance
  // of a row or left a side off by, a free singleton column that only the growth
  // factor of earlier substitutions kept in the model, zero-cost singleton columns left for
  // saved_row_factor, a probing row left for the size of an offset or for the slack of a
  // continuous column), no column family is left with a list, no row
  // holds a term of a fixed column that a family could read, and no limit (max_rounds,
  // max_cascade_passes, time_limit) cut it short.
  // presolve(reduced, options) then returns unchanged; see presolve().
  bool fixed_point = false;
  // From the input model to the finished reduced model.
  double seconds = 0.;
  // model_hash of the reduced model.
  uint64_t hash = 0;
  std::vector<uint64_t> phase_hash;
  // The parts of `seconds` outside the calls of the families (rule_stats_t::seconds):
  // the postsolve stack and the state from the model; the start step; compaction, rebuilds and
  // phase hashes between passes and phases; the reduced model from the state and the status;
  // model_hash of the reduced model, a chain of one word after the other that costs the same
  // per word whatever the engine does.
  double seconds_state   = 0.;
  double seconds_start   = 0.;
  double seconds_storage = 0.;
  double seconds_finish  = 0.;
  double seconds_hash    = 0.;
  // How the state was built; its seconds are parts of seconds_state.
  state_build_report_t state_build;
  // What the transfer layer of the state source did in the call.
  transfer_report_t transfer;
  // Destroying the work arrays of the families and the state, after `seconds` was read: no
  // part of `seconds`, so that `seconds` compares with an engine that does not time it. 0 with
  // status failed, which has no state.
  double seconds_release = 0.;
  // state_hash of the state right after it exists and before the start step, with
  // options_t::phase_hashes; 0 without. No element of phase_hash, and its seconds are in
  // seconds_storage like those of the phase hashes.
  uint64_t build_hash = 0;
  // Not one of the parts above: the seconds from the switch to explicit bounds to the end of the
  // last round, the calls of the families in them included.
  double seconds_explicit = 0.;
  // The start filters (options_t::start_filters; filters.hpp), all zero without them, parts of
  // `seconds` and of none of the parts above. seconds_filter is the time of the filter
  // functions, the part that a device can take: per family in filter_seconds, and
  // seconds_filter_sort is the sort of the keys of the parallel rows inside it.
  // seconds_filter_apply is what the host does with their results: the lists from the masks
  // and the buckets of the parallel rows from the sorted keys.
  // filter_listed: the rows or columns on the start list of a family that has a filter
  // (`filtered`).
  double seconds_filter                          = 0.;
  double seconds_filter_sort                     = 0.;
  double seconds_filter_apply                    = 0.;
  std::array<uint8_t, rule::count> filtered      = {};
  std::array<double, rule::count> filter_seconds = {};
  std::array<int64_t, rule::count> filter_listed = {};
  // The start filters came from the state source (options_t::filter_source). Their seconds are
  // then parts of seconds_state and of no part of state_build: seconds_filter_device (the
  // kernels and sorts) and seconds_filter_download (the masks and keys to the host), with
  // seconds_filter their sum; seconds_filter_sort and filter_seconds are 0.
  bool filters_from_device        = false;
  double seconds_filter_device    = 0.;
  double seconds_filter_download  = 0.;
  int64_t filter_bytes_downloaded = 0;
  // options_t::check_filters with filters of the state source: the check ran, where they
  // differ from the host's (by family: rows or columns whose bit of the family's list differs;
  // rows and columns with another difference of their lists; rows whose key of the parallel
  // rows differs; positions of the sorted keys that differ), and the seconds of the host
  // filters and of the comparison, a part of `seconds` and of no other item.
  bool filters_checked                                = false;
  std::array<int64_t, rule::count> filter_differences = {};
  int64_t filter_differences_other                    = 0;
  int64_t filter_differences_keys                     = 0;
  int64_t filter_differences_sorted                   = 0;
  double seconds_filter_check                         = 0.;
  // The device phase (options_t::device_rounds). With it in the result (dropped none) the
  // statistics above are those of the engine on the model that the phase left, seconds_engine
  // is result_t::seconds of that engine and `seconds` the sum of device_rounds.seconds and
  // seconds_engine (as on every path, without the release of the engine's state).
  device_rounds_report_t device_rounds;
  double seconds_engine = 0.;
};

// Runs the Stage 1 host engine on a well_formed model.
// Start, before any rule and in index order, which sets up what the rules assume of the state
// (lower <= upper on every row and column, integral bounds on integer columns, no live column
// with lower == upper). Rows: sides that cross by more than the feasibility tolerance give
// infeasible; a smaller crossing sets the lower side to the upper one. Columns: the bounds of
// an integer column are rounded first (round_lower_integer / round_upper_integer); bounds that
// then cross by more than the feasibility tolerance give infeasible; a smaller crossing sets
// the lower bound to the upper one; a column with lower == upper is fixed (fix_column).
// Round: (1) cascade: row rules, bound propagation, row tightening, then dual fixing on the
// locks they leave, repeated until their lists are empty, a budget stops them or
// max_cascade_passes is reached; (2) parallel rows on the state the cascade leaves; (3) doubleton
// equations; (4) the column rules, each as a phase of its own: simple probing, singleton
// columns, dual columns, parallel columns (rules.hpp, (g) to (j)). They come after the row
// phases, so that the first round does on the input model what it did without them. With
// opt.singleton_cols_early the singleton columns are the phase between (1) and (2) instead.
// Rounds repeat until one changes nothing or max_rounds is reached. Between phases
// the state compacts sparse lines and rebuilds by the two fractions above; it rebuilds only
// when every row can take the terms of its fixed columns (state_t::fixed_terms_absorbable), so
// that no rule reads a side that the move has rounded by more than the tolerance.
// A family is called with make_budget(options.budget[rule], state).
// The order of the whole presolve:
// 1. Rounds with the implied bounds of continuous columns apart from the explicit ones: bound
//    propagation records them and marks the columns whose explicit bound a row would improve.
//    Later stages put the phases that need the two apart here (dual and structural rules).
// 2. bound_propagation_t::make_explicit, when bound propagation is switched on: the recorded
//    bounds of the marked columns become explicit, and from here on a continuous column gets
//    its explicit bounds as an integer column does. When that changed a bound or listed a row,
//    the rounds go on.
// 3. While the rounds ended with a round that changed nothing and a row still holds a term of
//    a fixed column: state_t::absorb_fixed_terms, and the rounds go on with the rows that it
//    lists. A family can treat a row with such a term otherwise than the same row without it
//    (the side of the free part is a difference of two doubles; a term above the infinite-term
//    limit makes an activity infinite; the limits on the size of a side), so only this state
//    is the one a second presolve would see. A rebuild between the phases lists such rows for
//    the same reason (state_t::rebuild). Skipped when only dual fixing and doubleton equations
//    are switched on, which read no side and no activity (the column rules read both), and when
//    a row cannot take its terms
//    (state_t::fixed_terms_absorbable): the rules would read a side that the move has rounded
//    by more than the tolerance. The terms then stay in the rows until the reduced model is
//    read, as before the switch, and the presolve does not end at a fixed point.
// 4. The reduced model is read from the state.
// Rounds that ended on a budget or on max_cascade_passes are not taken up again in steps 2 and
// 3: only a new reason starts them.
// Why the bounds become explicit before the last rounds and not in one step at the end: a bound
// that becomes explicit makes rows redundant, singleton or forcing, makes coefficients
// strengthen and gives further bounds, of integer columns too. The rounds after the switch
// apply all of that, so the reduced model is a fixed point of the rules. No reduction is made
// on a recorded bound: a row is tested on explicit bounds only, each of which is the candidate
// of a row that was in the model when the bound was written (rules.hpp, (b)), so that the bound
// holds for every feasible point and stays a bound of the model whatever happens to that row.
// Fixed point: with result_t::fixed_point set, presolve(result.reduced, options) returns
// unchanged, and the reduced model has, for the families that are switched on, no empty row,
// no singleton row, no row that is redundant or forcing on its own bounds (forcing as in
// rules.hpp, (a), which leaves a row with a continuous column off its bound), no row with two
// different finite sides one of which its own bounds imply, no coefficient that
// row tightening would change, no bound that propagation would tighten, and no two rows that
// the parallel rows would merge or subtract among those they compared after the last change of
// either. What it rests on: every row was visited by every family after its last change, a
// change of a side included, which the parallel rows read as well (row_event::side); no row
// holds the term of a fixed column, and a row that lost one other than plainly was visited
// again; no family left a reduction to the history of a row, which a second presolve does not
// have, and every two rows of a bucket of parallel rows were compared (the parallel rows
// report limited otherwise: a subtraction left to a row that the presolve has changed,
// comparisons of a row that ended on opt.parallel_bucket_limit with rows of its bucket left,
// which a second presolve reaches once the rows between have gone, a merge or a
// subtraction left to the bounds of the columns or to a fixed term of the kept row, which
// change without an event of the pair, and one left to what earlier merges took of the
// tolerance of a row, which a second presolve does not know; rules.hpp, (e)); an
// activity whose error bound could decide a test was summed from scratch before the test
// (refresh_activity). What it does not cover: a stored activity differs from the sum that the
// second presolve starts with by its rounding, so a test that the last bits of an activity
// decide can go the other way there.
// The column rules add to what it rests on: none of them is left with a list, every premise of
// theirs has an event (rules.hpp, before (g)), and a limit of theirs that is no function of the
// state reports limited.
// Added with the implementation:
// - A family is called when it is switched on and its list is not empty; dual fixing never in
//   primal-only mode. A call that stops on its budget ends the cascade after the pass it is in,
//   and the family goes on with a new budget in the cascade of the next round. A round changes
//   nothing when its calls report no finding; an implied bound that is only recorded is not a
//   finding (rule_result_t::records) and does not start another round.
// - Sparse lines are compacted after every cascade pass and after every phase. The state is
//   rebuilt only after a phase (cascade, parallel rows, doubleton equations, each column family)
//   and at the end: a rebuild costs O(rows + columns) of the input model, whatever is left of it.
// - Statistics: rows, columns and nonzeros removed by a call are the differences of live_rows,
//   live_cols and free_nnz(). The start step has its own entry, result_t::start. make_explicit
//   is booked under rule::propagation with its findings, seconds and removals, not as a call.
// - Empty rows: when the presolve does not end at a fixed point and the row rules are switched
//   on, row_rules_t::remove_empty_rows runs before the reduced model is read (booked under
//   rule::row_rules, not as a call), so that a reduced model has no row without entries
//   whatever stopped the rounds. With the row rules switched off an empty row of the input
//   stays.
// - Status: infeasible and unbounded_or_infeasible as the start step or a family reports them,
//   with an empty result_t::reduced. limit when the time limit, tested before every call, ended
//   the rounds; make_explicit is still called and the reduced model read from the state.
//   Otherwise unchanged when the reduced model equals the input in every array,
//   reduced_to_empty when it has no row and no column, else reduced. Budgets and the limits on
//   rounds and passes never give limit.
// - phase_hash: one entry after the start step, seven per round (after the cascade, parallel
//   rows, doubleton equations and each of the four column families, each after its compaction
//   or rebuild, also when the family was not called) and one after the extraction; steps 2 and
//   3 add none of their own. A
//   presolve that ends inside a round has the entries up to there and, with status limit, the
//   last one.
// - result_t::hash is model_hash(result_t::reduced) for every status.
// - The end: the reduced model is read from the state as the rounds leave it (reduced_model),
//   which is the model of the rebuilt state. The rebuild itself is carried out only where
//   something reads the state afterwards: with phase_hashes, whose last entry is over the
//   rebuilt state, and in a build with assertions, which compares reduced_model with
//   extract_model of the rebuilt state. result_t::rebuilds counts it in every case.
result_t presolve(const model_t& model, const options_t& options);

// Something that can build arrays of a state for presolve(): the device (state_source.hpp).
class state_source_t;

// As presolve(model, options), with the state built by build_call_state() (state_source.hpp):
// by `source` where options.state says so, by the host otherwise. Who builds the state changes
// seconds only. source == nullptr is presolve(model, options).
// Returns status_t::failed, with result_t::state_build filled and nothing else run, when the
// source could not build the state and options.state.on_device_failure is error.
result_t presolve(const model_t& model, const options_t& options, state_source_t* source);

// The model and the two origin maps that st.rebuild() followed by extract_model(st, ...) give,
// bit for bit, read from the state as it is: the state is not changed and need not be rebuilt.
// The terms of the fixed columns leave the finite sides of their rows as in rebuild(); the
// entries of a row are in increasing column order. O(used slots of the live rows + rows +
// columns), plus the sort of the rows that move_entry left out of order.
// With `huge_pages` the arrays of the model and of the two maps ask for huge pages
// (prefer_huge_pages); presolve() passes options_t::state.huge_pages.
model_t reduced_model(const state_t& st,
                      std::vector<int32_t>& row_origin,
                      std::vector<int32_t>& col_origin,
                      bool huge_pages = false);

// Hash over sizes and the bit patterns of every array of the model.
// The three hashes chain 64-bit words (an integer as its value, a double as its bit pattern, an
// array as its length and its elements), so they are the same on every platform and depend on
// no address.
uint64_t model_hash(const model_t& model);

// Hash over the bit patterns of bounds, sides, activities with their counters, live entries in
// storage order, flags, locks, cost and offset of the state.
// Added with the implementation: and over everything else a later step reads, which is the
// layout of both stores (start, used, capacity and size of every line, tombstones by position),
// row versions, the singleton-column counts of the rows, recorded implied bounds, the counters,
// the tolerances and the lists in their order. Not hashed: slot_visits, lane_scratch, value and
// twin of a tombstone.
uint64_t state_hash(const state_t& st);

// Hash over the records of the stack in order.
// Added with the implementation: and over its sizes, column types, row_origin and col_origin.
uint64_t postsolve_hash(const postsolve_t& ps);

}  // namespace gprs
