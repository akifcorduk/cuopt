/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "bulk_tests.hpp"

#include <gprs/assert.hpp>
#include <gprs/filters.hpp>
#include <gprs/presolve.hpp>
#include <gprs/state_source.hpp>

#include <algorithm>
#include <chrono>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace gprs {

const char* rule_name(int32_t rule)
{
  static const char* const names[rule::count] = {"row_rules",
                                                 "propagation",
                                                 "tightening",
                                                 "doubleton",
                                                 "parallel_rows",
                                                 "dual_fixing",
                                                 "simple_probing",
                                                 "singleton_cols",
                                                 "dual_cols",
                                                 "parallel_cols"};
  gprs_assert(rule >= 0 && rule < rule::count);
  return names[rule];
}

const char* sub_rule_name(int32_t sub)
{
  static const char* const names[sub_rule::count] = {"free_singleton",
                                                     "zero_cost_singleton",
                                                     "forcing_column",
                                                     "free_singleton_dual",
                                                     "parallel_dominance",
                                                     "dual_bound",
                                                     "lock_alias",
                                                     "parallel_merge"};
  gprs_assert(sub >= 0 && sub < sub_rule::count);
  return names[sub];
}

const char* column_count_name(int32_t counter)
{
  static const char* const names[column_count::count] = {"calls_stopped",
                                                         "calls_limited",
                                                         "passes",
                                                         "rows_visited",
                                                         "rows_without_singleton",
                                                         "rows_scanned",
                                                         "scanned_slots",
                                                         "rows_rescanned",
                                                         "rescanned_slots",
                                                         "single_entry_rows",
                                                         "pivots_tried",
                                                         "refused_zero_cost",
                                                         "refused_integer",
                                                         "refused_side_infinite",
                                                         "refused_side",
                                                         "refused_free_side",
                                                         "refused_cost",
                                                         "refused_infinite_rest",
                                                         "refused_guard",
                                                         "refused_bound",
                                                         "refused_ahead",
                                                         "refused_behind",
                                                         "refused_integral",
                                                         "refused_drift",
                                                         "refused_growth_row",
                                                         "refused_growth_history",
                                                         "refused_new_cost",
                                                         "integer_pivots",
                                                         "integer_pivots_dual",
                                                         "pivots_among_several",
                                                         "costs_cancelled",
                                                         "costs_near_cancelled",
                                                         "zero_cost_integer",
                                                         "zero_cost_integer_integral",
                                                         "zero_cost_small_cost",
                                                         "zero_cost_term",
                                                         "zero_cost_one_sided",
                                                         "zero_cost_whole_row",
                                                         "zero_cost_whole_row_columns",
                                                         "zero_cost_side",
                                                         "zero_cost_crossing",
                                                         "zero_cost_records",
                                                         "growth_then_zero_cost",
                                                         "forcing_tested",
                                                         "forcing_small_cost",
                                                         "forcing_budget",
                                                         "forcing_side"};
  gprs_assert(counter >= 0 && counter < column_count::count);
  return names[counter];
}

const char* status_name(status_t status)
{
  switch (status) {
    case status_t::reduced: return "reduced";
    case status_t::unchanged: return "unchanged";
    case status_t::reduced_to_empty: return "reduced_to_empty";
    case status_t::infeasible: return "infeasible";
    case status_t::unbounded_or_infeasible: return "unbounded_or_infeasible";
    case status_t::limit: return "limit";
    case status_t::failed: return "failed";
  }
  gprs_assert(false && "status_name: not a status");
  return "";
}

namespace {

// The list of a row family has the family's index.
static_assert(rule::row_rules == row_list::row_rules &&
                rule::propagation == row_list::propagation &&
                rule::tightening == row_list::tightening &&
                rule::doubleton == row_list::doubleton &&
                rule::parallel_rows == row_list::parallel_rows,
              "rule:: and row_list:: number the five row families alike");

#if defined(GPRS_ASSERT) && GPRS_ASSERT
constexpr bool assertions_on = true;
#else
constexpr bool assertions_on = false;
#endif

using engine_clock_t = std::chrono::steady_clock;

inline double seconds_since(engine_clock_t::time_point start)
{
  return std::chrono::duration<double>(engine_clock_t::now() - start).count();
}

// The start step of presolve(). False when a row or a column admits no value.
bool start_step(state_t& st, postsolve_t& ps)
{
  double feasibility = st.tol.feasibility;
  for (int32_t i = 0; i < st.nrows; ++i) {
    double lower = st.row_lower[i];
    double upper = st.row_upper[i];
    if (lower <= upper) { continue; }
    if (lower - upper > feasibility) { return false; }
    st.set_row_lower(i, upper);
  }
  for (int32_t j = 0; j < st.ncols; ++j) {
    double old_lower = st.col_lower[j];
    double old_upper = st.col_upper[j];
    bulk::start_bounds_t bounds =
      bulk::start_bounds(old_lower, old_upper, st.is_integer(j), st.tol);
    if (bounds.infeasible) { return false; }
    double lower = bounds.lower;
    double upper = bounds.upper;
    // The state takes a bound only if lower <= upper holds afterwards, and the new lower bound
    // can lie above the old upper one (old bounds that cross, or [1.2, 1.9999999] of an integer
    // column, which becomes [2, 2]): the lower bound goes below the old upper bound first.
    double first = lower < old_upper ? lower : old_upper;
    if (first != old_lower) { st.set_col_lower(j, first); }
    if (upper != old_upper) { st.set_col_upper(j, upper); }
    if (lower != first) { st.set_col_lower(j, lower); }
    if (lower == upper) { fix_column(st, ps, j, lower); }
  }
  return true;
}

bool same_model(const model_t& a, const model_t& b)
{
  return a.nrows == b.nrows && a.ncols == b.ncols && a.row_start == b.row_start &&
         a.col_index == b.col_index && a.value == b.value && a.row_lower == b.row_lower &&
         a.row_upper == b.row_upper && a.col_lower == b.col_lower && a.col_upper == b.col_upper &&
         a.cost == b.cost && a.col_type == b.col_type && a.objective_offset == b.objective_offset;
}

inline status_t ended_status(rule_outcome_t outcome)
{
  gprs_assert(outcome != rule_outcome_t::ok);
  return outcome == rule_outcome_t::infeasible ? status_t::infeasible
                                               : status_t::unbounded_or_infeasible;
}

struct sizes_t {
  int32_t rows;
  int32_t cols;
  int64_t nnz;
};

struct engine_t {
  const options_t& opt;
  state_t& st;
  result_t& result;
  engine_clock_t::time_point start;

  row_rules_t row_rules;
  bound_propagation_t propagation;
  row_tightening_t tightening;
  doubleton_t doubleton;
  parallel_rows_t parallel_rows;
  dual_fixing_t dual_fixing;
  simple_probing_t simple_probing;
  singleton_cols_t singleton_cols;
  dual_cols_t dual_cols;
  parallel_cols_t parallel_cols;

  rule_outcome_t outcome = rule_outcome_t::ok;
  bool out_of_time       = false;
  int64_t round_findings = 0;
  bool pass_stopped      = false;
  bool round_stopped     = false;
  // The last round changed nothing, none of its calls stopped on its budget and its cascade
  // left no list.
  bool settled         = false;
  bool explicit_bounds = false;
  // A call left a reduction undone that no list holds (rule_result_t::limited).
  bool limited = false;

  engine_t(const options_t& options,
           state_t& state,
           result_t& res,
           engine_clock_t::time_point start_time)
    : opt(options), st(state), result(res), start(start_time)
  {
  }

  sizes_t sizes() const { return sizes_t{st.live_rows, st.live_cols, st.free_nnz()}; }

  bool active(int32_t rule) const
  {
    return opt.enabled[rule] && !(rule == rule::dual_fixing && opt.primal_only);
  }

  // A list of the family holds a row or a column.
  bool pending(int32_t rule) const
  {
    const frontier_set_t& rows = st.row_frontier;
    const frontier_set_t& cols = st.col_frontier;
    switch (rule) {
      case rule::dual_fixing: return !cols.empty(col_list::dual_fixing);
      case rule::simple_probing: return !rows.empty(row_list::simple_probing);
      case rule::singleton_cols:
        return !cols.empty(col_list::singleton_cols) || !rows.empty(row_list::singleton_cols);
      case rule::dual_cols:
        return !cols.empty(col_list::dual_cols) || !rows.empty(row_list::dual_cols);
      case rule::parallel_cols:
        return !cols.empty(col_list::parallel_cols) || !rows.empty(row_list::parallel_cols);
      default: return !rows.empty(rule);
    }
  }

  // Books what a family did since `before`. False when its outcome ends the presolve.
  bool book(int32_t rule,
            const rule_result_t& r,
            const sizes_t& before,
            engine_clock_t::time_point begin)
  {
    rule_stats_t& stats = result.stats[rule];
    stats.findings += r.findings;
    stats.records += r.records;
    stats.seconds += seconds_since(begin);
    gprs_assert(r.dual_findings <= r.findings && (r.dual_findings == 0 || !opt.primal_only));
    result.dual_findings += r.dual_findings;
    for (int32_t sub = 0; sub < sub_rule::count; ++sub) {
      result.sub_findings[sub] += r.sub_findings[sub];
    }
    column_stats_t& columns = result.columns;
    columns.cost_fill += r.columns.cost_fill;
    columns.saved_entries += r.columns.saved_entries;
    if (r.columns.max_growth > columns.max_growth) { columns.max_growth = r.columns.max_growth; }
    if (r.columns.alias_depth > columns.alias_depth) {
      columns.alias_depth = r.columns.alias_depth;
    }
    columns.free_singleton_rejected_explicit += r.columns.free_singleton_rejected_explicit;
    columns.growth_refused += r.columns.growth_refused;
    columns.growth_refused_row += r.columns.growth_refused_row;
    columns.saved_row_refused += r.columns.saved_row_refused;
    for (int32_t k = 0; k < column_count::count; ++k) {
      columns.counts[k] += r.columns.counts[k];
    }
    columns.probing_rows += r.columns.probing_rows;
    columns.probing_rows_deleted += r.columns.probing_rows_deleted;
    columns.probing_rows_cut += r.columns.probing_rows_cut;
    columns.probing_connected += r.columns.probing_connected;
    columns.probing_unit_refused += r.columns.probing_unit_refused;
    columns.probing_scale_refused += r.columns.probing_scale_refused;
    columns.probing_narrow_refused += r.columns.probing_narrow_refused;
    columns.probing_size_refused += r.columns.probing_size_refused;
    columns.probing_slack_refused += r.columns.probing_slack_refused;
    columns.probing_deep_batches += r.columns.probing_deep_batches;
    columns.probing_entry_changes += r.columns.probing_entry_changes;
    if (r.columns.probing_max_scale > columns.probing_max_scale) {
      columns.probing_max_scale = r.columns.probing_max_scale;
    }
    if (r.outcome != rule_outcome_t::ok) {
      outcome = r.outcome;
      return false;
    }
    stats.rows_removed += before.rows - st.live_rows;
    stats.cols_removed += before.cols - st.live_cols;
    stats.nnz_removed += before.nnz - st.free_nnz();
    return true;
  }

  // One call of a family that is switched on and has a list. False when the presolve ends here.
  template <typename family_t>
  bool call(int32_t rule, family_t& family)
  {
    if (!active(rule) || !pending(rule)) { return true; }
    if (seconds_since(start) >= opt.time_limit) {
      out_of_time = true;
      return false;
    }
    work_budget_t budget             = make_budget(opt.budget[rule], st);
    sizes_t before                   = sizes();
    engine_clock_t::time_point begin = engine_clock_t::now();
    if (opt.start_filters && result.stats[rule].calls == 0) { sort_start_list(rule); }
    rule_result_t r = family.run(st, budget, result.postsolve, opt);
    if (result.stats[rule].calls == 0) { result.stats[rule].first_work = budget.used; }
    ++result.stats[rule].calls;
    result.stats[rule].work += budget.used;
    if (!book(rule, r, before, begin)) { return false; }
    round_findings += r.findings;
    pass_stopped  = pass_stopped || r.stopped;
    round_stopped = round_stopped || r.stopped;
    limited       = limited || r.limited;
    return true;
  }

  // With the start filters the list of a family holds, at its first call, the rows or columns
  // of its filter and behind them those that events have listed since. The first call takes
  // them in index order, the order in which it takes every row or column without the filters.
  // A short list is sorted; a long one is read off the marks of the lists in one pass over the
  // rows or columns. The seconds are those of the family.
  void sort_start_list(int32_t rule)
  {
    frontier_set_t* frontier = &st.row_frontier;
    int32_t l                = rule;
    switch (rule) {
      case rule::dual_fixing:
        frontier = &st.col_frontier;
        l        = col_list::dual_fixing;
        break;
      case rule::singleton_cols:
        frontier = &st.col_frontier;
        l        = col_list::singleton_cols;
        break;
      case rule::simple_probing: l = row_list::simple_probing; break;
      case rule::dual_cols:
      case rule::parallel_cols: return;
      default: break;
    }
    std::vector<int32_t>& list = frontier->list[l];
    if (std::is_sorted(list.begin(), list.end())) { return; }
    constexpr size_t sort_share = 16;
    size_t n                    = frontier->pending.size();
    if (sort_share * list.size() < n) {
      std::sort(list.begin(), list.end());
      return;
    }
    list_mask_t bit = list_bit(l);
    size_t at       = 0;
    for (size_t i = 0; i < n; ++i) {
      if (frontier->pending[i] & bit) { list[at++] = i; }
    }
    gprs_assert(at == list.size());
  }

  // The family is switched on and its list holds a row or a column.
  bool waiting(int32_t rule) const { return active(rule) && pending(rule); }

  // A column family, which are the families behind dual fixing, is waiting.
  bool column_rules_waiting() const
  {
    for (int32_t rule = rule::simple_probing; rule < rule::count; ++rule) {
      if (waiting(rule)) { return true; }
    }
    return false;
  }

  // One column family as a phase of the round. False when the presolve ends here.
  template <typename family_t>
  bool column_phase(int32_t rule, family_t& family)
  {
    if (!call(rule, family)) { return false; }
    end_phase();
    return true;
  }

  bool cascade_pending() const
  {
    for (int32_t rule : {rule::row_rules, rule::propagation, rule::tightening, rule::dual_fixing}) {
      if (active(rule) && pending(rule)) { return true; }
    }
    return false;
  }

  // False when the presolve ends inside the cascade. Lines are compacted between passes; the
  // state is rebuilt between phases only, a rebuild being O(rows + columns) of the input.
  bool cascade()
  {
    for (int32_t pass = 0; pass < opt.max_cascade_passes; ++pass) {
      pass_stopped = false;
      if (!call(rule::row_rules, row_rules) || !call(rule::propagation, propagation) ||
          !call(rule::tightening, tightening) || !call(rule::dual_fixing, dual_fixing)) {
        return false;
      }
      engine_clock_t::time_point begin = engine_clock_t::now();
      st.compact_sparse_lines();
      result.seconds_storage += seconds_since(begin);
      if (pass_stopped || !cascade_pending()) { break; }
    }
    return true;
  }

  void record_phase()
  {
    gprs_assert(st.consistency_error().empty());
    if (!opt.phase_hashes) { return; }
    uint64_t a = state_hash(st);
    uint64_t b = postsolve_hash(result.postsolve);
    result.phase_hash.push_back(a ^ (b + 0x9e3779b97f4a7c15 + (a << 6) + (a >> 2)));
  }

  void end_phase()
  {
    engine_clock_t::time_point begin = engine_clock_t::now();
    // A rebuild moves the terms of the fixed columns into the sides, which the rules of the
    // next phase read.
    if ((st.dead_fraction() > opt.rebuild_dead_fraction ||
         st.fixed_nnz > opt.rebuild_fixed_fraction * st.live_nnz) &&
        st.fixed_terms_absorbable()) {
      st.rebuild();
      ++result.rebuilds;
    } else {
      st.compact_sparse_lines();
    }
    record_phase();
    result.seconds_storage += seconds_since(begin);
  }

  // Rounds until one changes nothing or max_rounds, which counts the rounds of the whole
  // presolve, is reached. Returns early, with outcome or out_of_time set, when the presolve ends
  // inside a round.
  void rounds()
  {
    settled = false;
    while (result.rounds < opt.max_rounds) {
      ++result.rounds;
      result.explicit_rounds += explicit_bounds;
      round_findings = 0;
      round_stopped  = false;
      if (!cascade()) { return; }
      bool served = !cascade_pending();
      end_phase();
      bool early = opt.singleton_cols_early;
      if (early && !column_phase(rule::singleton_cols, singleton_cols)) { return; }
      if (!call(rule::parallel_rows, parallel_rows)) { return; }
      end_phase();
      if (!call(rule::doubleton, doubleton)) { return; }
      end_phase();
      if (!column_phase(rule::simple_probing, simple_probing) ||
          (!early && !column_phase(rule::singleton_cols, singleton_cols)) ||
          !column_phase(rule::dual_cols, dual_cols) ||
          !column_phase(rule::parallel_cols, parallel_cols)) {
        return;
      }
      if (round_findings == 0) {
        settled = served && !round_stopped;
        // A row that closed a cycle of doubleton equations is back on its list: the next batch
        // tries it as a tree edge, which this one did not.
        if (!settled || !waiting(rule::doubleton)) { return; }
        settled = false;
      }
    }
  }

  // A row holds the term of a fixed column and a family that reads sides or activities is
  // switched on: such a family can treat the row otherwise than a second presolve, which finds
  // the term in the sides.
  bool fixed_terms_matter() const
  {
    if (st.fixed_nnz == 0) { return false; }
    for (int32_t rule = 0; rule < rule::count; ++rule) {
      if (rule != rule::doubleton && rule != rule::dual_fixing && opt.enabled[rule]) {
        return true;
      }
    }
    return false;
  }

  void absorb_fixed_terms()
  {
    engine_clock_t::time_point begin = engine_clock_t::now();
    st.absorb_fixed_terms();
    result.seconds_storage += seconds_since(begin);
  }

  bool run_start_step()
  {
    engine_clock_t::time_point begin = engine_clock_t::now();
    sizes_t before                   = sizes();
    int64_t changes                  = st.side_changes + st.bound_changes;
    bool feasible                    = start_step(st, result.postsolve);
    if (feasible) { record_phase(); }
    result.seconds_start = seconds_since(begin);
    rule_stats_t& stats  = result.start;
    stats.calls          = 1;
    stats.seconds        = result.seconds_start;
    if (!feasible) { return false; }
    stats.rows_removed = before.rows - st.live_rows;
    stats.cols_removed = before.cols - st.live_cols;
    stats.nnz_removed  = before.nnz - st.free_nnz();
    stats.findings     = st.side_changes + st.bound_changes - changes + stats.cols_removed;
    return true;
  }

  status_t run(const model_t& model)
  {
    if (!run_start_step()) { return status_t::infeasible; }
    rounds();
    if (outcome != rule_outcome_t::ok) { return ended_status(outcome); }

    engine_clock_t::time_point explicit_begin = engine_clock_t::now();
    // The rounds go on only for a new reason: a bound that became explicit, a row that
    // make_explicit listed, the rows that lost the terms of fixed columns. Rounds that ended on
    // a budget or on max_cascade_passes are not taken up again.
    bool renewed = false;
    // Without bound propagation no column is marked and no bound is pending.
    if (opt.enabled[rule::propagation]) {
      sizes_t before  = sizes();
      size_t listed   = st.row_frontier.list[row_list::propagation].size();
      rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);
      singleton_cols.bounds_became_explicit();
      explicit_bounds = true;
      if (!book(rule::propagation, r, before, explicit_begin)) { return ended_status(outcome); }
      renewed = r.findings > 0 || st.row_frontier.list[row_list::propagation].size() > listed;
    }
    while (!out_of_time) {
      if (renewed) {
        rounds();
        if (outcome != rule_outcome_t::ok) { return ended_status(outcome); }
      }
      if (!settled || out_of_time || !fixed_terms_matter() || !st.fixed_terms_absorbable()) {
        break;
      }
      absorb_fixed_terms();
      renewed = cascade_pending() || waiting(rule::parallel_rows) || column_rules_waiting();
    }
    result.seconds_explicit = seconds_since(explicit_begin);
    result.fixed_point      = settled && !limited && !out_of_time && !fixed_terms_matter() &&
                         !cascade_pending() && !waiting(rule::doubleton) && !column_rules_waiting();

    if (opt.enabled[rule::row_rules]) {
      if (result.fixed_point) {
        gprs_assert(no_empty_row());
      } else {
        sizes_t before                   = sizes();
        engine_clock_t::time_point begin = engine_clock_t::now();
        rule_result_t r                  = row_rules.remove_empty_rows(st, result.postsolve, opt);
        if (!book(rule::row_rules, r, before, begin)) { return ended_status(outcome); }
      }
    }

    engine_clock_t::time_point finish_begin = engine_clock_t::now();
    result.reduced                          = reduced_model(
      st, result.postsolve.row_origin, result.postsolve.col_origin, opt.state.huge_pages);
    // reduced_model gives the offset as dd_value of the state's pair; this is the rest of it.
    result.objective_offset_low =
      opt.offset_low == offset_low_t::returned ? dd_low(st.objective_offset) : 0.;
    ++result.rebuilds;
    // The state has no reader from here on but the last phase hash and the assertions.
    if (opt.phase_hashes || assertions_on) {
      st.rebuild();
      gprs_assert(reduced_is_model_of_rebuilt_state());
    }
    record_phase();
    status_t status       = final_status(model);
    result.seconds_finish = seconds_since(finish_begin);
    return status;
  }

  bool no_empty_row() const
  {
    for (int32_t row = 0; row < st.nrows; ++row) {
      if (st.row_alive[row] && st.row_free_size[row] == 0) { return false; }
    }
    return true;
  }

  bool reduced_is_model_of_rebuilt_state() const
  {
    std::vector<int32_t> row_origin, col_origin;
    model_t model = extract_model(st, row_origin, col_origin);
    return model_hash(model) == model_hash(result.reduced) &&
           row_origin == result.postsolve.row_origin && col_origin == result.postsolve.col_origin;
  }

  status_t final_status(const model_t& model) const
  {
    if (out_of_time) { return status_t::limit; }
    if (same_model(result.reduced, model)) { return status_t::unchanged; }
    if (result.reduced.nrows == 0 && result.reduced.ncols == 0) {
      return status_t::reduced_to_empty;
    }
    return status_t::reduced;
  }
};

}  // namespace

namespace {

// Page faults without I/O of the process so far; 0 where there is no counter.
int64_t minor_faults()
{
#if defined(__unix__) || defined(__APPLE__)
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) == 0) { return usage.ru_minflt; }
#endif
  return 0;
}

}  // namespace

bool state_source_t::take_start_filters(start_filters_t&) { return false; }

void state_source_t::settle(result_t&) {}

bool build_call_state(const model_t& model,
                      const options_t& options,
                      state_source_t* source,
                      std::optional<state_t>& state,
                      state_build_report_t& report,
                      bool lists_follow)
{
  gprs_assert(well_formed(model));
  gprs_assert(state_options_in_range(options.state));
  const state_options_t& o = options.state;
  report                   = state_build_report_t();
  state.reset();
  int64_t faults     = minor_faults();
  size_t array_bytes = state_array_bytes(model.nrows, model.ncols, model.nnz());
  bool by_source =
    source != nullptr &&
    (o.state_build == state_build_t::device ||
     (o.state_build == state_build_t::automatic && model.nnz() >= o.state_build_min_nnz));
  if (by_source) {
    engine_clock_t::time_point attempt = engine_clock_t::now();
    memory_resource_t& memory          = source->host_arrays(o);
    size_t asked                       = memory.counters().huge_bytes_asked;
    // The hint for the arrays of this state; it ends when the state exists or the build failed.
    if (memory.reserve(array_bytes)) {
      built_arrays_t built(memory);
      built.lists_follow = lists_follow;
      if (source->build(model, options, built, report)) {
        gprs_assert(report.fallback == fallback_t::none);
        state.emplace(model, options.tol, memory, std::move(built));
        report.built_by = built_by_t::device;
      } else {
        gprs_assert(report.fallback != fallback_t::none);
      }
    } else {
      report.fallback = fallback_t::host_memory;
    }
    memory.reserve(0);
    report.huge_bytes_asked += memory.counters().huge_bytes_asked - asked;
    if (!state.has_value()) {
      // The seconds of the attempt are one figure: no part of it is read as a part of a build.
      report.seconds_upload         = 0.;
      report.seconds_device_alloc   = 0.;
      report.seconds_device         = 0.;
      report.seconds_device_free    = 0.;
      report.seconds_download       = 0.;
      report.seconds_landing        = 0.;
      report.seconds_failed_attempt = seconds_since(attempt);
      if (o.on_device_failure == device_failure_t::error) {
        report.minor_faults = minor_faults() - faults;
        return false;
      }
      report.built_by = built_by_t::host_after_device;
    }
  }
  if (!state.has_value()) {
    memory_resource_t& memory = o.huge_pages ? huge_page_host_memory() : plain_host_memory();
    size_t asked              = memory.counters().huge_bytes_asked;
    // A hint that the resource cannot serve is no failure here: the arrays are then blocks of
    // their own.
    memory.reserve(array_bytes);
    built_arrays_t none(memory);
    none.lists_follow = lists_follow;
    state.emplace(model, options.tol, memory, std::move(none));
    memory.reserve(0);
    report.huge_bytes_asked += memory.counters().huge_bytes_asked - asked;
  }
  report.minor_faults = minor_faults() - faults;
  return true;
}

result_t presolve(const model_t& model, const options_t& options)
{
  return presolve(model, options, nullptr);
}

result_t presolve(const model_t& model, const options_t& options, state_source_t* source)
{
  engine_clock_t::time_point start = engine_clock_t::now();
  result_t result;
  result.postsolve.init(model);
  gprs_assert(choices_in_range(options));
  result.postsolve.interval_descending    = options.interval_order == interval_order_t::descending;
  result.postsolve.forcing_rounding_units = options.forcing_rounding_units;
  // Held here and not as a local of its own, so that it is destroyed inside a timed interval.
  std::optional<state_t> state;
  // The start filters replace the lists of the new state before anything reads them; the hash
  // of the built state reads them.
  bool lists_follow = options.start_filters && !options.phase_hashes;
  bool built = build_call_state(model, options, source, state, result.state_build, lists_follow);
  result.seconds_state = seconds_since(start);
  if (!built) {
    result.status = status_t::failed;
    result.hash   = model_hash(result.reduced);
    if (source != nullptr) { source->settle(result); }
    result.seconds = seconds_since(start);
    return result;
  }
  if (options.phase_hashes) {
    engine_clock_t::time_point hash_begin = engine_clock_t::now();
    result.build_hash                     = state_hash(*state);
    result.seconds_storage += seconds_since(hash_begin);
  }
  engine_clock_t::time_point release_begin;
  {
    engine_t engine(options, *state, result, start);
    if (options.start_filters) {
      start_filters_t filters;
      bool from_device = options.filter_source == filter_source_t::device && source != nullptr &&
                         result.state_build.built_by == built_by_t::device &&
                         source->take_start_filters(filters);
      if (from_device) {
        gprs_assert(filters.from_device && filters.row_lists.size() == (size_t)state->nrows &&
                    filters.col_lists.size() == (size_t)state->ncols);
        result.filters_from_device     = true;
        result.seconds_filter_device   = filters.seconds_device;
        result.seconds_filter_download = filters.seconds_download;
        result.filter_bytes_downloaded = filters.bytes_downloaded;
        result.seconds_filter          = filters.seconds_device + filters.seconds_download;
        // They ran inside the state build and are an item of their own, as the host's are.
        result.seconds_state -= result.seconds_filter;
        if (options.check_filters) {
          engine_clock_t::time_point check_begin = engine_clock_t::now();
          start_filters_t by_host                = start_filters(*state, options);
          filter_differences_t d                 = compare_start_filters(filters, by_host);
          result.filters_checked                 = true;
          result.filter_differences              = d.lists;
          result.filter_differences_other        = d.other_lists;
          result.filter_differences_keys         = d.keys;
          result.filter_differences_sorted       = d.sorted_keys;
          result.seconds_filter_check            = seconds_since(check_begin);
        }
      } else {
        engine_clock_t::time_point filter_begin = engine_clock_t::now();
        filters                                 = start_filters(*state, options);
        result.seconds_filter                   = seconds_since(filter_begin);
        result.seconds_filter_sort              = filters.seconds_sort;
        result.filter_seconds                   = filters.seconds;
      }
      engine_clock_t::time_point apply_begin = engine_clock_t::now();
      apply_start_filters(*state, filters);
      if (from_device) { count_listed(filters, *state); }
      result.filtered      = filters.filtered;
      result.filter_listed = filters.listed;
      if (filters.keys) { engine.parallel_rows.seed(*state, options, filters); }
      result.seconds_filter_apply = seconds_since(apply_begin);
    }
    result.status = engine.run(model);
    if (options.result_hash) {
      engine_clock_t::time_point hash_begin = engine_clock_t::now();
      result.hash                           = model_hash(result.reduced);
      result.seconds_hash                   = seconds_since(hash_begin);
    }
    if (source != nullptr) { source->settle(result); }
    result.seconds = seconds_since(start);
    release_begin  = engine_clock_t::now();
  }
  state.reset();
  result.seconds_release = seconds_since(release_begin);
  return result;
}

}  // namespace gprs
