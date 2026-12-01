/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// gprs::tool_presolve(): the presolve call of a host tool with the device behind it. Compiled
// without the renaming of tools/presolve_call.hpp.

#include <gprs/device/context.hpp>
#include <gprs/device/rounds.hpp>
#include <gprs/device/state_build.hpp>
#include <gprs/presolve.hpp>
#include <gprs/state_compare.hpp>
#include <gprs/state_source.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

namespace gprs {

result_t tool_presolve(const model_t& model, const options_t& options);
double tool_call_seconds();
const char* tool_device_report();

namespace {

const char* const host_part_names[] = {"auto", "host", "device", "copies"};

// The variants of the tool's state builds. GPRS_HOST_PART (host, device or copies) says who
// writes the host part; without it the host does (host_part_t::automatic on the pinned path).
// The copies of the input from the device (copies) were no gain where they were measured
// (results/hybrid/step6).
device::build_variants_t tool_variants()
{
  device::build_variants_t variants;
  const char* part = std::getenv("GPRS_HOST_PART");
  if (part != nullptr) {
    int index = 1;
    while (index < 4 && std::strcmp(part, host_part_names[index])) {
      ++index;
    }
    if (index == 4) {
      std::fprintf(stderr, "GPRS_HOST_PART=%s: host, device or copies\n", part);
      std::exit(2);
    }
    variants.host_part = (device::host_part_t)index;
  }
  return variants;
}

// The device of the process: made at the first call, alive until the process ends.
struct tool_device_t {
  device::context_t context;
  device::build_variants_t variants;
  device::state_source_t source;
  double warm_up_seconds = 0.;
  long long calls = 0, device_builds = 0, fallbacks = 0;

  tool_device_t() : variants(tool_variants()), source(context, variants) {}
};

tool_device_t* tool_device = nullptr;
std::string report_text;
double call_seconds = -1.;

// The library's call with its seconds from entry to return, for the first call of the process.
template <typename call_t>
result_t timed_call(call_t&& call)
{
  std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
  result_t result                             = call();
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  if (call_seconds < 0.) { call_seconds = seconds; }
  return result;
}

}  // namespace

double tool_call_seconds() { return call_seconds < 0. ? 0. : call_seconds; }

result_t tool_presolve(const model_t& model, const options_t& options)
{
  options_t o       = options;
  const char* build = std::getenv("GPRS_STATE_BUILD");
  if (build != nullptr) {
    if (!std::strcmp(build, "auto")) {
      o.state.state_build = state_build_t::automatic;
    } else if (!std::strcmp(build, "host")) {
      o.state.state_build = state_build_t::host;
    } else if (!std::strcmp(build, "device")) {
      o.state.state_build = state_build_t::device;
    } else {
      std::fprintf(stderr, "GPRS_STATE_BUILD=%s: auto, host or device\n", build);
      std::exit(2);
    }
  }
  for (const char* name : {"GPRS_START_FILTERS", "GPRS_DEVICE_ROUNDS"}) {
    const char* text = std::getenv(name);
    if (text == nullptr) { continue; }
    if (std::strcmp(text, "0") && std::strcmp(text, "1")) {
      std::fprintf(stderr, "%s=%s: 0 or 1\n", name, text);
      std::exit(2);
    }
    (name[5] == 'S' ? o.start_filters : o.device_rounds) = text[0] == '1';
  }
  const char* round_share = std::getenv("GPRS_DEVICE_ROUND_SHARE");
  if (round_share != nullptr) { o.device_round_share = std::atof(round_share); }
  const char* keep_share = std::getenv("GPRS_DEVICE_KEEP_SHARE");
  if (keep_share != nullptr) { o.device_keep_share = std::atof(keep_share); }
  const char* continuous = std::getenv("GPRS_DEVICE_CONTINUOUS_BOUNDS");
  if (continuous != nullptr) { o.device_continuous_bounds = continuous[0] == '1'; }
  const char* min_entries = std::getenv("GPRS_DEVICE_CONTINUOUS_MIN_ENTRIES");
  if (min_entries != nullptr) { o.device_continuous_min_entries = std::atoi(min_entries); }
  const char* doubleton = std::getenv("GPRS_DEVICE_DOUBLETON");
  if (doubleton != nullptr) { o.device_doubleton = doubleton[0] == '1'; }
  const char* singleton_cols = std::getenv("GPRS_DEVICE_SINGLETON_COLS");
  if (singleton_cols != nullptr) { o.device_singleton_cols = singleton_cols[0] == '1'; }
  const char* parallel_rows = std::getenv("GPRS_DEVICE_PARALLEL_ROWS");
  if (parallel_rows != nullptr) { o.device_parallel_rows = parallel_rows[0] == '1'; }
  if (o.state.state_build == state_build_t::host) {
    return timed_call([&] { return presolve(model, o, nullptr); });
  }
  if (tool_device == nullptr) {
    tool_device                  = new tool_device_t;
    tool_device->warm_up_seconds = device::warm_up(tool_device->source, o.state);
  }
  if (std::getenv("GPRS_STATE_COMPARE") != nullptr) {
    // The state as the device builds it against the state as the host builds it, array by
    // array, before the call: one line per array that differs.
    options_t host_options         = o;
    host_options.state.state_build = state_build_t::host;
    std::optional<state_t> by_host, by_device;
    state_build_report_t host_report, device_report;
    build_call_state(model, host_options, nullptr, by_host, host_report);
    build_call_state(model, o, &tool_device->source, by_device, device_report);
    std::string differences;
    bool equal = compare_states(*by_host, *by_device, differences);
    std::fprintf(stderr,
                 "state compare: %s, built by %s\n%s",
                 equal ? "equal" : "DIFFERENT",
                 device_report.built_by == built_by_t::device ? "device" : "host",
                 differences.c_str());
    // The layer ends before the states go, as in presolve().
    result_t unused;
    tool_device->source.settle(unused);
  }
  result_t result = timed_call([&] {
    return o.device_rounds
             ? device::presolve_rounds(tool_device->context, tool_device->source, model, o)
             : presolve(model, o, &tool_device->source);
  });
  ++tool_device->calls;
  tool_device->device_builds += result.state_build.built_by == built_by_t::device;
  tool_device->fallbacks += result.state_build.built_by == built_by_t::host_after_device;
  return result;
}

const char* tool_device_report()
{
  if (tool_device == nullptr) {
    report_text = ", \"device\": null";
    return report_text.c_str();
  }
  const device::context_info_t& info = tool_device->context.info();
  char text[512];
  std::snprintf(text,
                sizeof(text),
                ", \"device\": {\"context_seconds\": %.6f, \"warm_up_seconds\": %.6f, "
                "\"gpu\": \"%s\", \"gpu_memory_bytes\": %zu, \"cuda_runtime\": %d, \"cub\": %d, "
                "\"calls\": %lld, \"device_builds\": %lld, \"fallbacks\": %lld, "
                "\"host_part\": \"%s\"}",
                info.context_seconds,
                tool_device->warm_up_seconds,
                info.gpu_name.c_str(),
                info.gpu_memory_bytes,
                info.cuda_runtime_version,
                info.cub_version,
                tool_device->calls,
                tool_device->device_builds,
                tool_device->fallbacks,
                host_part_names[(int)tool_device->variants.host_part]);
  report_text = text;
  return report_text.c_str();
}

}  // namespace gprs
