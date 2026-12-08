/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// gprs_presolve <model.csr> [--json <file>] [--primal-only] [--time-limit <seconds>]
//               [--off <rule>]... [--exact-parallel-rows] [--no-implied-sides]
//               [--pivot-growth-limit <x>]
//               [--saved-row-factor <x>] [--integral-drift-share <x>] [--left]
//               [--start-filters] [--filter-source <host|device>] [--check-filters]
//               [--no-hash] [--no-huge-pages] [--device-rounds] [--device-round-limit <n>]
//               [--device-round-share <x>] [--device-keep-share <x>]
//               [--device-integer-bounds] [--device-continuous-min-entries <n>]
//               [--no-device-doubleton] [--no-device-singleton-cols]
//               [--no-device-parallel-rows] [the flags of option_flags.hpp]
// Reads a GPRSCSR1 dump, runs the presolve, prints sizes before and after, seconds and the
// determinism hash of the reduced model, and writes the same as JSON.
// --off takes the name of a rule family (rule_name) or of a reduction of the column rules
// (sub_rule_name).
// --exact-parallel-rows: only rows whose free entries are proportional are merged
// (options_t::near_parallel_rows off).
// --no-implied-sides: a side of a ranged row that the bounds imply stays
// (options_t::implied_sides off).
// --pivot-growth-limit, --saved-row-factor: the two limits of the singleton-column rules
// (options_t). --integral-drift-share: tolerances_t::integral_drift_share.
// The choices of the singleton-column rules, the three settings of simple probing
// (--alias-scale-limit, --probing-balance, --probing-slack) and the six limits of the parallel
// rows (--parallel-keep-smaller-index, --parallel-drift-share, --parallel-tolerance-share,
// --parallel-side-share, --parallel-unequal-sides, --parallel-skew-units) have the flags of
// option_flags.hpp, and so has --offset-low. The report holds the options of the run
// ("options"), the counters of the singleton-column rules ("column_counts", column_count:: in
// rules.hpp) and the objective offset of the reduced model as its pair ("objective_offset":
// "high" is model_t::objective_offset, "low" result_t::objective_offset_low; null for a status
// without a reduced model).
// --start-filters: options_t::start_filters on: every family starts from the rows and columns
// that its start filter names (gprs/filters.hpp). The report holds, with and without the flag,
// "filters": whether they were on, the seconds of the filter functions ("seconds", with the
// sort of the keys of the parallel rows inside it as "sort_seconds"), the seconds of turning
// their results into lists and buckets ("apply_seconds"), and per family with a filter its
// seconds and the rows or columns on its start list. These seconds are parts of "seconds" and
// of no other item.
// --filter-source: who computes the start filters (options_t::filter_source): the host, or
// the device inside its state build when it builds the state (the default; a tool without a
// device and a state built by the host have the host's). "filters" says who did ("source"),
// and for the device the seconds of its kernels ("device_seconds") and of the copies of the
// masks and keys to the host ("download_seconds"), whose sum is "seconds"; with a device these
// are no part of the state seconds. --check-filters: with filters of the device the host
// computes its own as well and "check" counts where the two differ (by family, "other" lists,
// "keys" and "sorted_keys" of the parallel rows; all zero when they are equal).
// --device-rounds: options_t::device_rounds on, in a tool with a device: the device applies
// reductions in bulk before the host state exists (gprs/device/rounds.hpp);
// --device-round-limit, --device-round-share and --device-keep-share are its settings
// (options_t), --device-integer-bounds switches options_t::device_continuous_bounds off and
// --device-continuous-min-entries sets options_t::device_continuous_min_entries;
// --no-device-doubleton and --no-device-singleton-cols switch off the two sub-steps of the
// phase that rewrite the model (options_t::device_doubleton, device_singleton_cols), and
// --no-device-parallel-rows the sub-step that merges parallel rows
// (options_t::device_parallel_rows). The report holds
// "device_rounds": whether the phase ran and is in the result ("kept", and "dropped" with the
// reason when it is not), its rounds, its seconds with their parts ("upload", "alloc",
// "kernels" by sub-step, "compaction", "download", "compose"), the findings by sub-step, what
// it removed, the columns it fixed and the sizes of the model that the engine got ("model").
// "seconds" is then the whole call and "engine_seconds" the engine on that model.
// --dump-reduced <file.csr>: the reduced model as a GPRSCSR1 dump (after the timed part).
// --no-hash: options_t::result_hash off: the hash of the reduced model is not computed
// ("hash" is 0, and so are its seconds).
// A tool with a device (GPRS_WITH_DEVICE) has the fast memory of the hybrid path as its
// default: --huge-pages and --host-arrays untouched; --no-huge-pages and --host-arrays
// zero_filled give the defaults of the host tool back.
// --malloc-huge-pages: with huge pages for the state (--huge-pages, or the default of a tool
// with a device), every other block of the process asks for huge pages as well: the vectors of
// the families, of the lists, of the records and of the result. On Linux with glibc that is
// the tunable glibc.malloc.hugetlb=1, which is read when a process starts, so the tool starts
// itself once more with it in GLIBC_TUNABLES. It is a setting of the process, which a caller
// of the library does not have: off unless asked (--no-malloc-huge-pages is accepted and
// changes nothing). "malloc_huge_pages" says whether the process has the tunable.
// "call_seconds" is the time from the entry of the library's presolve call to its return, the
// release of the state and of the other memory of the call included; "seconds" is
// result_t::seconds, which ends before that release ("state_release"). Reading the dump and,
// in a tool with a device, the context and the warm-up of the first call are in neither.
// "transfer" holds what the transfer layer of the device did in the call
// (gprs/device/transfer.hpp) and the setting of the system for transparent huge pages.
// --left: what the singleton-column rules leave. The reduced model is presolved once more with
// the same options and one round, in which the family is called once and serves every column:
// "left" holds the counters of that call, so its refusals are the singleton columns of the
// reduced model by the first test that keeps them, and "second" the status and the sizes of
// that presolve. It runs after the report of the first presolve is complete and is not part
// of its seconds.
// The flags of state_flags.hpp say who builds the state and on which memory; they change
// seconds only. The report holds how the state was built ("state_build"), the parts of the state
// seconds and the release of the state as further keys of "seconds_outside_rules" ("state_host"
// is what the host did of "state"; "state_release" is no part of "seconds"), and with
// --phase-hashes the hash of the state as built ("build_hash") and the hashes after every phase
// ("phase_hashes").
// Exit code 0 when the presolve ran, 1 when the dump cannot be read, 2 on a usage error, 3 when
// the state could not be built (status failed: --on-device-failure error in a tool with a
// device).

#include "option_flags.hpp"
#include "state_flags.hpp"

#include <gprs/io.hpp>
#include <gprs/presolve.hpp>
#include <gprs/trace.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace {

void write_stats(FILE* out, const gprs::rule_stats_t& s)
{
  std::fprintf(out,
               "{\"calls\": %lld, \"work\": %lld, \"first_work\": %lld, \"findings\": %lld, "
               "\"records\": %lld, "
               "\"seconds\": %.6f, \"rows_removed\": %lld, \"cols_removed\": %lld, "
               "\"nnz_removed\": %lld}",
               (long long)s.calls,
               (long long)s.work,
               (long long)s.first_work,
               (long long)s.findings,
               (long long)s.records,
               s.seconds,
               (long long)s.rows_removed,
               (long long)s.cols_removed,
               (long long)s.nnz_removed);
}

void write_counts(FILE* out, const gprs::column_stats_t& columns)
{
  std::fprintf(out, "{");
  for (int32_t k = 0; k < gprs::column_count::count; ++k) {
    std::fprintf(out,
                 "%s\"%s\": %lld",
                 k > 0 ? ", " : "",
                 gprs::column_count_name(k),
                 (long long)columns.counts[k]);
  }
  std::fprintf(out, "}");
}

constexpr const char* malloc_tunable = "glibc.malloc.hugetlb";

// The process has the tunable that makes malloc ask for huge pages.
bool malloc_huge_pages()
{
  const char* tunables = std::getenv("GLIBC_TUNABLES");
  return tunables != nullptr && std::strstr(tunables, malloc_tunable) != nullptr;
}

// Starts the tool once more with the tunable; returns when that cannot be done.
void restart_with_malloc_huge_pages(char** argv)
{
#if defined(__linux__) && defined(__GLIBC__)
  if (malloc_huge_pages()) { return; }
  const char* tunables = std::getenv("GLIBC_TUNABLES");
  std::string value    = tunables != nullptr && tunables[0] != 0 ? std::string(tunables) + ":" : "";
  value += std::string(malloc_tunable) + "=1";
  if (setenv("GLIBC_TUNABLES", value.c_str(), 1) != 0) { return; }
  execv("/proc/self/exe", argv);
#else
  (void)argv;
#endif
}

// `again` is the presolve of the reduced model of --left, or null.
void write_report(FILE* out,
                  const std::string& path,
                  const gprs::model_t& model,
                  const gprs::options_t& options,
                  const gprs::result_t& result,
                  const gprs::result_t* again,
                  double call_seconds)
{
  std::string escaped;
  for (char c : path) {
    if (c == '"' || c == '\\') { escaped += '\\'; }
    escaped += c;
  }
  std::fprintf(out, "{\n  \"instance\": \"%s\",\n", escaped.c_str());
  std::fprintf(out, "  \"status\": \"%s\",\n", gprs::status_name(result.status));
  std::fprintf(out, "  \"malloc_huge_pages\": %s,\n", malloc_huge_pages() ? "true" : "false");
  std::fprintf(out,
               "  \"original\": {\"rows\": %d, \"cols\": %d, \"nnz\": %lld},\n",
               model.nrows,
               model.ncols,
               (long long)model.nnz());
  std::fprintf(out,
               "  \"reduced\": {\"rows\": %d, \"cols\": %d, \"nnz\": %lld},\n",
               result.reduced.nrows,
               result.reduced.ncols,
               (long long)result.reduced.nnz());
  std::fprintf(out, "  \"seconds\": %.6f,\n", result.seconds);
  std::fprintf(out, "  \"call_seconds\": %.6f,\n", call_seconds);
  gprs_tools::write_transfer(out, result);
  std::fprintf(out,
               "  \"seconds_outside_rules\": {\"state\": %.6f, \"start\": %.6f, "
               "\"storage\": %.6f, \"finish\": %.6f, \"hash\": %.6f",
               result.seconds_state,
               result.seconds_start,
               result.seconds_storage,
               result.seconds_finish,
               result.seconds_hash);
  gprs_tools::write_state_seconds(out, result);
  std::fprintf(out, "},\n");
  std::fprintf(out, "  \"hash\": \"%016llx\",\n", (unsigned long long)result.hash);
  {
    const gprs::device_rounds_report_t& d = result.device_rounds;
    std::fprintf(out,
                 "  \"device_rounds\": {\"on\": %s, \"ran\": %s, \"kept\": %s, "
                 "\"dropped\": \"%s\", \"rounds\": %d, \"round_limit\": %d, "
                 "\"round_share\": %.17g, \"keep_share\": %.17g, "
                 "\"continuous_bounds\": %s, \"continuous_min_entries\": %d, "
                 "\"doubleton\": %s, \"singleton_cols\": %s, \"parallel_rows\": %s, "
                 "\"seconds\": %.6f, "
                 "\"engine_seconds\": %.6f, "
                 "\"upload\": %.6f, \"alloc\": %.6f, \"compaction\": %.6f, "
                 "\"download\": %.6f, \"compose\": %.6f, \"bytes_uploaded\": %lld, "
                 "\"bytes_downloaded\": %lld, ",
                 options.device_rounds ? "true" : "false",
                 d.ran ? "true" : "false",
                 d.ran && d.dropped == gprs::rounds_dropped_t::none ? "true" : "false",
                 gprs::rounds_dropped_name(d.dropped),
                 d.rounds,
                 options.device_round_limit,
                 options.device_round_share,
                 options.device_keep_share,
                 options.device_continuous_bounds ? "true" : "false",
                 options.device_continuous_min_entries,
                 options.device_doubleton ? "true" : "false",
                 options.device_singleton_cols ? "true" : "false",
                 options.device_parallel_rows ? "true" : "false",
                 d.seconds,
                 result.seconds_engine,
                 d.seconds_upload,
                 d.seconds_alloc,
                 d.seconds_compaction,
                 d.seconds_download,
                 d.seconds_compose,
                 (long long)d.bytes_uploaded,
                 (long long)d.bytes_downloaded);
    std::fprintf(out, "\"kernels\": {");
    for (int32_t s = 0; s < gprs::rounds_step::count; ++s) {
      std::fprintf(
        out, "%s\"%s\": %.6f", s > 0 ? ", " : "", gprs::rounds_step_name(s), d.step_seconds[s]);
    }
    std::fprintf(out, "}, \"findings\": {");
    for (int32_t s = 0; s < gprs::rounds_step::count; ++s) {
      std::fprintf(out,
                   "%s\"%s\": %lld",
                   s > 0 ? ", " : "",
                   gprs::rounds_step_name(s),
                   (long long)d.step_findings[s]);
    }
    std::fprintf(out,
                 "}, \"removed\": {\"rows\": %lld, \"cols\": %lld, \"nnz\": %lld}, "
                 "\"fixed_cols\": %lld, \"bound_changes\": %lld, "
                 "\"aliases\": %lld, \"from_rows_cols\": %lld, \"from_rows_records\": %lld, "
                 "\"singleton_rows\": %lld, \"singleton_rows_fixed\": %lld, "
                 "\"parallel_records\": %lld, \"parallel_candidates\": %lld, "
                 "\"parallel_unlike\": %lld, \"parallel_calls\": %d, "
                 "\"model\": {\"rows\": %d, \"cols\": %d, \"nnz\": %lld}},\n",
                 (long long)d.rows_removed,
                 (long long)d.cols_removed,
                 (long long)d.nnz_removed,
                 (long long)d.fixed_cols,
                 (long long)d.bound_changes,
                 (long long)d.aliases,
                 (long long)d.from_rows_cols,
                 (long long)d.from_rows_records,
                 (long long)d.singleton_rows,
                 (long long)d.singleton_rows_fixed,
                 (long long)d.parallel_rows,
                 (long long)d.parallel_candidates,
                 (long long)d.parallel_unlike,
                 d.parallel_calls,
                 d.rows,
                 d.cols,
                 (long long)d.nnz);
  }
  std::fprintf(out,
               "  \"filters\": {\"on\": %s, \"source\": \"%s\", \"seconds\": %.6f, "
               "\"sort_seconds\": %.6f, \"device_seconds\": %.6f, \"download_seconds\": %.6f, "
               "\"bytes_downloaded\": %lld, \"apply_seconds\": %.6f, ",
               options.start_filters ? "true" : "false",
               !options.start_filters       ? "none"
               : result.filters_from_device ? "device"
                                            : "host",
               result.seconds_filter,
               result.seconds_filter_sort,
               result.seconds_filter_device,
               result.seconds_filter_download,
               (long long)result.filter_bytes_downloaded,
               result.seconds_filter_apply);
  if (result.filters_checked) {
    std::fprintf(out, "\"check\": {\"seconds\": %.6f, ", result.seconds_filter_check);
    int64_t differences = result.filter_differences_other + result.filter_differences_keys +
                          result.filter_differences_sorted;
    for (int32_t r = 0; r < gprs::rule::count; ++r) {
      if (!result.filtered[r]) { continue; }
      differences += result.filter_differences[r];
      std::fprintf(
        out, "\"%s\": %lld, ", gprs::rule_name(r), (long long)result.filter_differences[r]);
    }
    std::fprintf(out,
                 "\"other\": %lld, \"keys\": %lld, \"sorted_keys\": %lld, \"equal\": %s}, ",
                 (long long)result.filter_differences_other,
                 (long long)result.filter_differences_keys,
                 (long long)result.filter_differences_sorted,
                 differences == 0 ? "true" : "false");
  } else {
    std::fprintf(out, "\"check\": null, ");
  }
  std::fprintf(out, "\"families\": {");
  const char* filter_separator = "";
  for (int32_t r = 0; r < gprs::rule::count; ++r) {
    if (!result.filtered[r]) { continue; }
    std::fprintf(out,
                 "%s\"%s\": {\"seconds\": %.6f, \"listed\": %lld}",
                 filter_separator,
                 gprs::rule_name(r),
                 result.filter_seconds[r],
                 (long long)result.filter_listed[r]);
    filter_separator = ", ";
  }
  std::fprintf(out, "}},\n");
#ifdef GPRS_WITH_DEVICE
  gprs_tools::write_state_build(out, options, result, gprs::tool_device_report());
#else
  gprs_tools::write_state_build(out, options, result);
#endif
  if (result.status == gprs::status_t::infeasible ||
      result.status == gprs::status_t::unbounded_or_infeasible) {
    std::fprintf(out, "  \"objective_offset\": null,\n");
  } else {
    std::fprintf(out,
                 "  \"objective_offset\": {\"high\": %.17g, \"low\": %.17g},\n",
                 result.reduced.objective_offset,
                 result.objective_offset_low);
  }
  std::fprintf(out, "  \"rounds\": %d,\n  \"rebuilds\": %d,\n", result.rounds, result.rebuilds);
  std::fprintf(out,
               "  \"fixed_point\": %s,\n  \"explicit\": {\"rounds\": %d, \"seconds\": %.6f},\n",
               result.fixed_point ? "true" : "false",
               result.explicit_rounds,
               result.seconds_explicit);
  std::fprintf(out,
               "  \"parallel_rows\": {\"merges\": %zu, \"subtractions\": %zu},\n",
               result.postsolve.parallel_rows.size(),
               result.postsolve.row_additions.size());
  std::fprintf(out, "  \"dual_findings\": %lld,\n", (long long)result.dual_findings);
  std::fprintf(out, "  \"sub_rules\": {");
  for (int32_t s = 0; s < gprs::sub_rule::count; ++s) {
    std::fprintf(out,
                 "%s\"%s\": %lld",
                 s > 0 ? ", " : "",
                 gprs::sub_rule_name(s),
                 (long long)result.sub_findings[s]);
  }
  std::fprintf(out, "},\n");
  std::fprintf(out,
               "  \"columns\": {\"cost_fill\": %lld, \"saved_entries\": %lld, "
               "\"max_growth\": %.6g, \"growth_refused\": %lld, \"growth_refused_row\": %lld, "
               "\"saved_row_refused\": %lld, \"alias_depth\": %d, "
               "\"free_singleton_rejected_explicit\": %lld},\n",
               (long long)result.columns.cost_fill,
               (long long)result.columns.saved_entries,
               result.columns.max_growth,
               (long long)result.columns.growth_refused,
               (long long)result.columns.growth_refused_row,
               (long long)result.columns.saved_row_refused,
               result.columns.alias_depth,
               (long long)result.columns.free_singleton_rejected_explicit);
  int64_t probing_aliases = 0, probing_aliases_with_row = 0;
  for (const gprs::alias_record_t& r : result.postsolve.aliases) {
    if (r.origin != gprs::alias_origin_t::probing) { continue; }
    ++probing_aliases;
    probing_aliases_with_row += r.row >= 0;
  }
  std::fprintf(out,
               "  \"probing\": {\"rows\": %lld, \"rows_deleted\": %lld, \"rows_cut\": %lld, "
               "\"connected\": %lld, \"unit_refused\": %lld, \"scale_refused\": %lld, "
               "\"narrow_refused\": %lld, \"size_refused\": %lld, \"slack_refused\": %lld, "
               "\"deep_batches\": %lld, \"entry_changes\": %lld, \"max_scale\": %.17g, "
               "\"aliases\": %lld, \"aliases_with_row\": %lld},\n",
               (long long)result.columns.probing_rows,
               (long long)result.columns.probing_rows_deleted,
               (long long)result.columns.probing_rows_cut,
               (long long)result.columns.probing_connected,
               (long long)result.columns.probing_unit_refused,
               (long long)result.columns.probing_scale_refused,
               (long long)result.columns.probing_narrow_refused,
               (long long)result.columns.probing_size_refused,
               (long long)result.columns.probing_slack_refused,
               (long long)result.columns.probing_deep_batches,
               (long long)result.columns.probing_entry_changes,
               result.columns.probing_max_scale,
               (long long)probing_aliases,
               (long long)probing_aliases_with_row);
  std::fprintf(out, "  \"options\": ");
  gprs_tools::write_options(out, options);
  std::fprintf(out, ",\n  \"column_counts\": ");
  write_counts(out, result.columns);
  std::fprintf(out, ",\n");
  if (again) {
    std::fprintf(out, "  \"left\": ");
    write_counts(out, again->columns);
    std::fprintf(out,
                 ",\n  \"second\": {\"status\": \"%s\", \"rows\": %d, \"cols\": %d, "
                 "\"nnz\": %lld, \"calls\": %lld},\n",
                 gprs::status_name(again->status),
                 again->reduced.nrows,
                 again->reduced.ncols,
                 (long long)again->reduced.nnz(),
                 (long long)again->stats[gprs::rule::singleton_cols].calls);
  }
  int64_t kinds[4] = {}, interval_columns = 0, forcing_rows = 0;
  for (const gprs::col_from_rows_record_t& r : result.postsolve.col_from_rows) {
    int32_t kind = r.kind == gprs::col_from_rows_kind_t::defined    ? (r.dual ? 1 : 0)
                   : r.kind == gprs::col_from_rows_kind_t::interval ? 2
                                                                    : 3;
    ++kinds[kind];
    if (kind == 2) { interval_columns += r.cols_end - r.cols_begin; }
    if (kind == 3) { forcing_rows += r.rows_end - r.rows_begin; }
  }
  std::fprintf(
    out,
    "  \"col_from_rows\": {\"defined\": %lld, \"defined_dual\": %lld, \"interval\": %lld, "
    "\"interval_columns\": %lld, \"forcing\": %lld, \"forcing_rows\": %lld},\n",
    (long long)kinds[0],
    (long long)kinds[1],
    (long long)kinds[2],
    (long long)interval_columns,
    (long long)kinds[3],
    (long long)forcing_rows);
  int64_t cost_nnz = 0, reduced_cost_nnz = 0;
  for (double cost : model.cost) {
    cost_nnz += cost != 0.;
  }
  for (double cost : result.reduced.cost) {
    reduced_cost_nnz += cost != 0.;
  }
  std::fprintf(out,
               "  \"objective_nnz\": {\"original\": %lld, \"reduced\": %lld},\n",
               (long long)cost_nnz,
               (long long)reduced_cost_nnz);
  std::fprintf(out, "  \"start\": ");
  write_stats(out, result.start);
  std::fprintf(out, ",\n  \"rules\": {\n");
  for (int32_t r = 0; r < gprs::rule::count; ++r) {
    std::fprintf(out, "    \"%s\": ", gprs::rule_name(r));
    write_stats(out, result.stats[r]);
    std::fprintf(out, "%s\n", r + 1 < gprs::rule::count ? "," : "");
  }
  std::fprintf(out, "  }\n}\n");
}

int usage()
{
  std::fprintf(stderr,
               "usage: gprs_presolve <model.csr> [--json <file>] [--primal-only] "
               "[--time-limit <seconds>] [--off <rule>]... [--exact-parallel-rows] "
               "[--no-implied-sides] "
               "[--pivot-growth-limit <x>] [--saved-row-factor <x>] "
               "[--integral-drift-share <x>] [--left] [--start-filters] "
               "[--filter-source <host|device>] [--check-filters] [--no-hash] "
               "[--no-huge-pages] [--malloc-huge-pages] [--device-rounds] "
               "[--device-round-limit <n>] "
               "[--device-round-share <x>] [--device-keep-share <x>] "
               "[--device-integer-bounds] [--device-continuous-min-entries <n>] "
               "[--no-device-doubleton] [--no-device-singleton-cols] "
               "[--no-device-parallel-rows] %s %s\n",
               gprs_tools::switch_usage,
               gprs_tools::state_usage);
  return 2;
}

}  // namespace

int main(int argc, char** argv)
{
  std::string path, json_path, dump_path;
  gprs::options_t options;
#ifdef GPRS_WITH_DEVICE
  // The fast memory of the hybrid path.
  options.state.huge_pages  = true;
  options.state.host_arrays = gprs::host_arrays_t::untouched;
#endif
  bool left        = false;
  bool malloc_huge = false;
  // GPRS_CRASH_REPORT=<prefix>: a fatal signal writes its backtrace, the events of the memory
  // resources and of the transfer layer, and the mappings of the process to the error output
  // and to <prefix>.<pid> (gprs/trace.hpp).
  const char* crash_report = std::getenv("GPRS_CRASH_REPORT");
  if (crash_report != nullptr) { gprs::trace::report_crashes(crash_report); }
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    int taken       = gprs_tools::take_switch(argc, argv, i, options);
    if (taken == 0) { taken = gprs_tools::take_state_flag(argc, argv, i, options); }
    if (taken != 0) {
      if (taken < 0) { return usage(); }
    } else if (arg == "--left") {
      left = true;
    } else if (arg == "--start-filters") {
      options.start_filters = true;
    } else if (arg == "--filter-source" && i + 1 < argc) {
      std::string source = argv[++i];
      if (source != "host" && source != "device") { return usage(); }
      options.filter_source =
        source == "host" ? gprs::filter_source_t::host : gprs::filter_source_t::device;
    } else if (arg == "--check-filters") {
      options.check_filters = true;
    } else if (arg == "--no-hash") {
      options.result_hash = false;
    } else if (arg == "--device-rounds") {
      options.device_rounds = true;
    } else if (arg == "--device-round-limit" && i + 1 < argc) {
      options.device_round_limit = std::atoi(argv[++i]);
    } else if (arg == "--device-round-share" && i + 1 < argc) {
      options.device_round_share = std::atof(argv[++i]);
    } else if (arg == "--device-keep-share" && i + 1 < argc) {
      options.device_keep_share = std::atof(argv[++i]);
    } else if (arg == "--device-integer-bounds") {
      options.device_continuous_bounds = false;
    } else if (arg == "--device-continuous-min-entries" && i + 1 < argc) {
      options.device_continuous_min_entries = std::atoi(argv[++i]);
    } else if (arg == "--no-device-doubleton") {
      options.device_doubleton = false;
    } else if (arg == "--no-device-singleton-cols") {
      options.device_singleton_cols = false;
    } else if (arg == "--no-device-parallel-rows") {
      options.device_parallel_rows = false;
    } else if (arg == "--no-huge-pages") {
      options.state.huge_pages = false;
    } else if (arg == "--malloc-huge-pages") {
      malloc_huge = true;
    } else if (arg == "--no-malloc-huge-pages") {
      malloc_huge = false;
    } else if (arg == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    } else if (arg == "--dump-reduced" && i + 1 < argc) {
      dump_path = argv[++i];
    } else if (arg == "--primal-only") {
      options.primal_only = true;
    } else if (arg == "--exact-parallel-rows") {
      options.near_parallel_rows = false;
    } else if (arg == "--no-implied-sides") {
      options.implied_sides = false;
    } else if (arg == "--time-limit" && i + 1 < argc) {
      options.time_limit = std::atof(argv[++i]);
    } else if (arg == "--pivot-growth-limit" && i + 1 < argc) {
      options.pivot_growth_limit = std::atof(argv[++i]);
    } else if (arg == "--saved-row-factor" && i + 1 < argc) {
      options.saved_row_factor = std::atof(argv[++i]);
    } else if (arg == "--integral-drift-share" && i + 1 < argc) {
      options.tol.integral_drift_share = std::atof(argv[++i]);
    } else if (arg == "--off" && i + 1 < argc) {
      int32_t rule = 0, sub = 0;
      ++i;
      while (rule < gprs::rule::count && std::strcmp(gprs::rule_name(rule), argv[i]) != 0) {
        ++rule;
      }
      while (sub < gprs::sub_rule::count && std::strcmp(gprs::sub_rule_name(sub), argv[i]) != 0) {
        ++sub;
      }
      if (rule < gprs::rule::count) {
        options.enabled[rule] = false;
      } else if (sub < gprs::sub_rule::count) {
        options.sub_enabled[sub] = false;
      } else {
        return usage();
      }
    } else if (path.empty() && arg[0] != '-') {
      path = arg;
    } else {
      return usage();
    }
  }
  if (path.empty()) { return usage(); }
#ifdef GPRS_WITH_DEVICE
  // Page-locked host arrays are no huge pages: the default gives way to the flag.
  bool huge_pages_asked = false;
  for (int i = 1; i < argc; ++i) {
    huge_pages_asked = huge_pages_asked || !std::strcmp(argv[i], "--huge-pages");
  }
  if (options.state.host_arrays == gprs::host_arrays_t::locked && !huge_pages_asked) {
    options.state.huge_pages = false;
  }
  const char* refused = gprs_tools::state_flags_error(options, true);
#else
  const char* refused = gprs_tools::state_flags_error(options, false);
#endif
  if (refused != nullptr) {
    std::fprintf(stderr, "%s\n", refused);
    return usage();
  }
  if (options.state.huge_pages && malloc_huge) { restart_with_malloc_huge_pages(argv); }

  gprs::model_t model;
  std::string error;
  if (!gprs::read_csr_dump(path, model, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }

  std::chrono::steady_clock::time_point call_begin = std::chrono::steady_clock::now();
  gprs::result_t result                            = gprs::presolve(model, options);
  double call_seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - call_begin).count();
#ifdef GPRS_WITH_DEVICE
  // Without the context and the warm-up of the first call.
  call_seconds = gprs::tool_call_seconds();
#endif
  gprs_tools::warn_state_fallback(result);
  if (!dump_path.empty() &&
      (result.status == gprs::status_t::reduced || result.status == gprs::status_t::unchanged ||
       result.status == gprs::status_t::reduced_to_empty) &&
      !gprs::write_csr_dump(dump_path, result.reduced, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  gprs::result_t again;
  left = left &&
         (result.status == gprs::status_t::reduced || result.status == gprs::status_t::unchanged);
  if (left) {
    gprs::options_t one_round = options;
    one_round.max_rounds      = 1;
    again                     = gprs::presolve(result.reduced, one_round);
  }
  write_report(stdout, path, model, options, result, left ? &again : nullptr, call_seconds);
  if (!json_path.empty()) {
    std::string tmp = json_path + ".tmp";
    FILE* out       = std::fopen(tmp.c_str(), "w");
    if (!out) {
      std::fprintf(stderr, "cannot open %s\n", tmp.c_str());
      return 1;
    }
    write_report(out, path, model, options, result, left ? &again : nullptr, call_seconds);
    if (std::fclose(out) != 0 || std::rename(tmp.c_str(), json_path.c_str()) != 0) {
      std::fprintf(stderr, "cannot write %s\n", json_path.c_str());
      return 1;
    }
  }
  return result.status == gprs::status_t::failed ? 3 : 0;
}
