/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The command line flags of the state build (options_t::state) and of the phase hashes, and
// the keys of the report that say how the state of a call was built; shared by the tools that
// run the engine, with and without a device.
//   --state-build <auto|host|device>     who builds the state (state_build_t)
//   --state-build-min-nnz <n>            input nonzeros from which auto takes the device
//   --memory-path <auto|pinned|managed>  memory_path_t
//   --host-arrays <zero_filled|prefault|untouched|locked>   host_arrays_t
//   --huge-pages                         huge_pages on
//   --on-device-failure <host|error>     device_failure_t
//   --byte-budget <bytes>                device bytes a state build may take; 0: no budget
//   --transfer <auto|staged|locked|shared>   transfer_mode_t: how arrays cross between host
//                                        and device memory (shared is not built)
//   --transfer-threads <n>               helper threads of the transfer layer, at least 1
//   --transfer-page-delay <microseconds> a test aid: the helpers wait before every huge page
//                                        of the block of the state (state_options_t)
//   --transfer-parts <bits>              the parts of the locked mode that are on (the bits of
//                                        transfer_part in presolve.hpp; 31: all)
//   --phase-hashes                       options_t::phase_hashes on: the report gets
//                                        "build_hash" and "phase_hashes"
// Every one of them changes seconds only. A tool without a device takes them all and builds
// every state on the host; it refuses --state-build device (state_flags_error).

#include <gprs/presolve.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gprs_tools {

constexpr const char* state_usage =
  "[--state-build <auto|host|device>] [--state-build-min-nnz <n>] "
  "[--memory-path <auto|pinned|managed>] "
  "[--host-arrays <zero_filled|prefault|untouched|locked>] [--huge-pages] "
  "[--on-device-failure <host|error>] [--byte-budget <bytes>] "
  "[--transfer <auto|staged|locked|shared>] [--transfer-threads <n>] "
  "[--transfer-parts <bits>] [--transfer-page-delay <microseconds>] [--phase-hashes]";

// By the values of the enumerations of presolve.hpp.
constexpr const char* state_build_names[]    = {"auto", "host", "device"};
constexpr const char* memory_path_names[]    = {"auto", "pinned", "managed"};
constexpr const char* host_arrays_names[]    = {"zero_filled", "prefault", "untouched", "locked"};
constexpr const char* device_failure_names[] = {"host", "error"};
constexpr const char* transfer_names[]       = {"auto", "staged", "locked", "shared"};
constexpr const char* built_by_names[]       = {"host", "device", "host_after_device"};
constexpr const char* fallback_names[]       = {
  "none", "byte_budget", "device_memory", "host_memory", "size_plan"};

// The index of `text` among `count` names, or -1.
inline int state_name_index(const char* const* names, int count, const char* text)
{
  for (int k = 0; k < count; ++k) {
    if (!std::strcmp(names[k], text)) { return k; }
  }
  return -1;
}

// A count that is not negative, written in digits; false for anything else, a count above the
// largest int64_t included.
inline bool state_count(const char* text, int64_t& value)
{
  if (text[0] < '0' || text[0] > '9') { return false; }
  char* end       = nullptr;
  errno           = 0;
  long long count = std::strtoll(text, &end, 10);
  if (*end != '\0' || count < 0 || errno == ERANGE) { return false; }
  value = count;
  return true;
}

// Reads the flag at argv[i] when it is one of the list above, with its value. Returns 1 when
// it took the flag (i is then at its last argument), 0 when argv[i] is none of them, and -1
// for a value that is missing or not one the flag takes.
inline int take_state_flag(int argc, char** argv, int& i, gprs::options_t& o)
{
  const char* arg          = argv[i];
  gprs::state_options_t& s = o.state;
  auto flag                = [arg](const char* name) { return !std::strcmp(arg, name); };
  if (flag("--huge-pages")) {
    s.huge_pages = true;
    return 1;
  }
  if (flag("--phase-hashes")) {
    o.phase_hashes = true;
    return 1;
  }
  bool named = flag("--state-build") || flag("--memory-path") || flag("--host-arrays") ||
               flag("--on-device-failure") || flag("--transfer");
  bool count = flag("--state-build-min-nnz") || flag("--byte-budget") ||
               flag("--transfer-threads") || flag("--transfer-parts") ||
               flag("--transfer-page-delay");
  if (!named && !count) { return 0; }
  if (i + 1 >= argc) { return -1; }
  const char* text = argv[++i];
  if (flag("--state-build-min-nnz")) { return state_count(text, s.state_build_min_nnz) ? 1 : -1; }
  if (flag("--byte-budget")) { return state_count(text, s.byte_budget) ? 1 : -1; }
  if (flag("--transfer-threads")) {
    int64_t threads = 0;
    if (!state_count(text, threads) || threads < 1 || threads > 1024) { return -1; }
    s.transfer_threads = (int32_t)threads;
    return 1;
  }
  if (flag("--transfer-page-delay")) {
    int64_t delay = 0;
    if (!state_count(text, delay) || delay > 1000000) { return -1; }
    s.transfer_page_delay = (int32_t)delay;
    return 1;
  }
  if (flag("--transfer-parts")) {
    int64_t parts = 0;
    if (!state_count(text, parts) || parts > gprs::transfer_part::all) { return -1; }
    s.transfer_parts = (uint32_t)parts;
    return 1;
  }
  int index = -1;
  if (flag("--state-build")) {
    index = state_name_index(state_build_names, 3, text);
    if (index >= 0) { s.state_build = (gprs::state_build_t)index; }
  } else if (flag("--memory-path")) {
    index = state_name_index(memory_path_names, 3, text);
    if (index >= 0) { s.memory_path = (gprs::memory_path_t)index; }
  } else if (flag("--host-arrays")) {
    index = state_name_index(host_arrays_names, 4, text);
    if (index >= 0) { s.host_arrays = (gprs::host_arrays_t)index; }
  } else if (flag("--transfer")) {
    index = state_name_index(transfer_names, 4, text);
    if (index >= 0) { s.transfer = (gprs::transfer_mode_t)index; }
  } else {
    index = state_name_index(device_failure_names, 2, text);
    if (index >= 0) { s.on_device_failure = (gprs::device_failure_t)index; }
  }
  return index >= 0 ? 1 : -1;
}

// What the flags ask and a tool cannot give: the text of the usage error, or null. Called once
// after the last flag. `have_device`: the tool has a state source.
inline const char* state_flags_error(const gprs::options_t& o, bool have_device)
{
  const gprs::state_options_t& s = o.state;
  if (s.state_build == gprs::state_build_t::device && !have_device) {
    return "--state-build device: this tool has no device";
  }
  // Page-locked blocks come from the CUDA runtime: no table may be read as huge pages there.
  if (s.huge_pages && s.host_arrays == gprs::host_arrays_t::locked) {
    return "--huge-pages has no effect with --host-arrays locked";
  }
  if (s.transfer == gprs::transfer_mode_t::shared) {
    return "--transfer shared: not built (host and device have two memories here)";
  }
  return nullptr;
}

// The setting of the system for transparent huge pages ("always", "madvise", "never"), or
// "unknown": what a request of the library for huge pages can get.
inline const char* system_huge_pages()
{
  static char setting[16] = "unknown";
  FILE* in                = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
  if (in == nullptr) { return setting; }
  char text[128] = "";
  if (std::fgets(text, sizeof(text), in) != nullptr) {
    const char* open  = std::strchr(text, '[');
    const char* close = open != nullptr ? std::strchr(open, ']') : nullptr;
    if (close != nullptr && close - open - 1 < (long)sizeof(setting)) {
      std::memcpy(setting, open + 1, close - open - 1);
      setting[close - open - 1] = 0;
    }
  }
  std::fclose(in);
  return setting;
}

// The line "transfer" of a report: what the transfer layer of a device did in the call.
inline void write_transfer(FILE* out, const gprs::result_t& result)
{
  const gprs::transfer_report_t& t = result.transfer;
  bool ran                         = t.threads > 0 || t.bytes_up + t.bytes_down > 0;
  std::fprintf(out,
               "  \"transfer\": {\"mode\": \"%s\", \"threads\": %d, "
               "\"system_huge_pages\": \"%s\", "
               "\"bytes_up\": %lld, \"bytes_down\": %lld, \"bytes_up_staged\": %lld, "
               "\"bytes_down_locked\": %lld, \"bytes_prepared\": %lld, "
               "\"bytes_locked\": %lld, \"units_cut\": %lld, "
               "\"setup\": %.6f, \"up\": %.6f, \"down\": %.6f, \"wait\": %.6f, "
               "\"finish\": %.6f, "
               "\"helper_pages\": %.6f, \"helper_stage\": %.6f, \"helper_work\": %.6f, "
               "\"lock\": %.6f, \"unlock\": %.6f},\n",
               ran ? transfer_names[(int)t.mode] : "none",
               t.threads,
               system_huge_pages(),
               (long long)t.bytes_up,
               (long long)t.bytes_down,
               (long long)t.bytes_up_staged,
               (long long)t.bytes_down_locked,
               (long long)t.bytes_prepared,
               (long long)t.bytes_locked,
               (long long)t.units_cut,
               t.seconds_setup,
               t.seconds_up,
               t.seconds_down,
               t.seconds_wait,
               t.seconds_finish,
               t.seconds_pages,
               t.seconds_stage,
               t.seconds_work,
               t.seconds_lock,
               t.seconds_unlock);
}

// The one line that a tool prints to the error output when the device could not build the
// state and the host did: the warning of the fallback.
inline void warn_state_fallback(const gprs::result_t& result)
{
  if (result.state_build.built_by != gprs::built_by_t::host_after_device) { return; }
  std::fprintf(stderr,
               "warning: the device could not build the state (%s); the host built it\n",
               fallback_names[(int)result.state_build.fallback]);
}

// The parts of result_t::seconds_state and the release of the state as further keys of the
// object "seconds_outside_rules", each with a comma in front.
inline void write_state_seconds(FILE* out, const gprs::result_t& result)
{
  const gprs::state_build_report_t& r = result.state_build;
  std::fprintf(out,
               ", \"state_upload\": %.6f, \"state_device_alloc\": %.6f, \"state_device\": %.6f, "
               "\"state_device_free\": %.6f, \"state_download\": %.6f, \"state_landing\": %.6f, "
               "\"state_host\": %.6f, \"state_failed_attempt\": %.6f, \"state_release\": %.6f",
               r.seconds_upload,
               r.seconds_device_alloc,
               r.seconds_device,
               r.seconds_device_free,
               r.seconds_download,
               r.seconds_landing,
               gprs::state_host_seconds(result.seconds_state, r),
               r.seconds_failed_attempt,
               result.seconds_release);
}

// The lines "state_build" and, with phase hashes, "build_hash" and "phase_hashes" of a report,
// each ending with a comma. "memory_path" is the resolved path of a build by the device and
// "memory_path_option" what was asked. `more` is further content of the object "state_build"
// with a comma in front (the figures of a device tool), or empty.
inline void write_state_build(FILE* out,
                              const gprs::options_t& options,
                              const gprs::result_t& result,
                              const char* more = "")
{
  const gprs::state_options_t& s      = options.state;
  const gprs::state_build_report_t& r = result.state_build;
  std::fprintf(out,
               "  \"state_build\": {\"built_by\": \"%s\", \"fallback\": \"%s\", "
               "\"memory_path\": \"%s\", \"bytes_uploaded\": %lld, \"bytes_downloaded\": %lld, "
               "\"device_bytes_peak\": %lld, \"device_bytes_planned\": %lld, "
               "\"library_bytes\": %lld, \"host_bytes\": %lld, \"huge_bytes_asked\": %lld, "
               "\"minor_faults\": %lld, ",
               built_by_names[(int)r.built_by],
               fallback_names[(int)r.fallback],
               memory_path_names[(int)r.memory_path],
               (long long)r.bytes_uploaded,
               (long long)r.bytes_downloaded,
               (long long)r.device_bytes_peak,
               (long long)r.device_bytes_planned,
               (long long)r.library_bytes,
               (long long)r.host_bytes,
               (long long)r.huge_bytes_asked,
               (long long)r.minor_faults);
  std::fprintf(out,
               "\"state_build\": \"%s\", \"state_build_min_nnz\": %lld, "
               "\"memory_path_option\": \"%s\", \"host_arrays\": \"%s\", \"huge_pages\": %s, "
               "\"on_device_failure\": \"%s\", \"byte_budget\": %lld, "
               "\"transfer\": \"%s\", \"transfer_threads\": %d, "
               "\"transfer_parts\": %u%s},\n",
               state_build_names[(int)s.state_build],
               (long long)s.state_build_min_nnz,
               memory_path_names[(int)s.memory_path],
               host_arrays_names[(int)s.host_arrays],
               s.huge_pages ? "true" : "false",
               device_failure_names[(int)s.on_device_failure],
               (long long)s.byte_budget,
               transfer_names[(int)s.transfer],
               s.transfer_threads,
               s.transfer_parts,
               more);
  if (!options.phase_hashes) { return; }
  std::fprintf(out, "  \"build_hash\": \"%016llx\",\n", (unsigned long long)result.build_hash);
  std::fprintf(out, "  \"phase_hashes\": [");
  for (size_t k = 0; k < result.phase_hash.size(); ++k) {
    std::fprintf(out, "%s\"%016llx\"", k > 0 ? ", " : "", (unsigned long long)result.phase_hash[k]);
  }
  std::fprintf(out, "],\n");
}

}  // namespace gprs_tools
