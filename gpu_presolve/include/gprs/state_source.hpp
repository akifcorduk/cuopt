/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// How presolve() reaches a state build that is not the host's: a hook of the host library that
// the device library fills. The host library never calls the device library.

#include <gprs/filters.hpp>
#include <gprs/memory.hpp>
#include <gprs/presolve.hpp>
#include <gprs/state.hpp>

#include <optional>

namespace gprs {

// Something that can build arrays of a state for presolve(): the device.
class state_source_t {
 public:
  virtual ~state_source_t() = default;
  // The resource of the host arrays of this call's state, for these options. It outlives the
  // state. build_call_state() gives it the hint reserve(state_array_bytes(...)) before build()
  // and ends the hint with reserve(0) when the state exists or the build has failed.
  virtual memory_resource_t& host_arrays(const state_options_t& options) = 0;
  // Fills `out` (on host_arrays(options.state)) from the model on its bounds as given, with the
  // bits of state_t(model, options.tol), and sets out.groups; fills the parts of `report` that
  // are its own (the seconds but seconds_failed_attempt, the byte counts but huge_bytes_asked,
  // memory_path). False: nothing was built, `out` is empty and report.fallback says why.
  virtual bool build(const model_t& model,
                     const options_t& options,
                     built_arrays_t& out,
                     state_build_report_t& report) = 0;
  // The start filters (gprs/filters.hpp) of the state that the last build() made, when
  // options.start_filters was on with filter_source device and the source computed them: moved
  // into `filters` (from_device set, `filtered` set, `listed` not), once. False: the source has
  // none, and the caller computes them.
  virtual bool take_start_filters(start_filters_t& filters);
  // The end of the timed part of a call: whatever the source still does beside the call for
  // the state of the last build() (threads, page-locked memory) has ended when this returns,
  // and `result` has what the source reports of the call. presolve() calls it before it reads
  // the clock for result_t::seconds and before the state is destroyed.
  virtual void settle(result_t& result);
};

// The state of a call, built as presolve() builds it: by `source` when it is not null and
// options.state.state_build is device, or automatic with at least state_build_min_nnz input
// nonzeros; by the host otherwise, on plain_host_memory() or, with options.state.huge_pages, on
// huge_page_host_memory(). presolve() and the comparison tool of the device both call it, so
// that the tool compares what a call runs on. The model must be well_formed.
// When the source cannot build the state (its build() returns false, or its resource refuses
// the block of the hint: fallback_t::host_memory) and options.state.on_device_failure is host,
// the host builds it as above: report.built_by is host_after_device, report.fallback the
// reason and report.seconds_failed_attempt the seconds of the attempt.
// False only when the source could not build the state and on_device_failure is error; `state`
// is then empty.
// `report` is set from scratch. Its counters of page faults and of bytes for which huge pages
// were asked are differences of counters of the process: a call that runs beside it in another
// thread shows in them.
// With `lists_follow` the state has empty lists (built_arrays_t::lists_follow): presolve() says
// so when the start filters replace them right away.
bool build_call_state(const model_t& model,
                      const options_t& options,
                      state_source_t* source,
                      std::optional<state_t>& state,
                      state_build_report_t& report,
                      bool lists_follow = false);

// presolve(model, options, source) is declared in presolve.hpp.

}  // namespace gprs
