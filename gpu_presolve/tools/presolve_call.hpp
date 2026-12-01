/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Included first (compiler option -include) in the sources of a host tool that the device
// project builds with the device behind its presolve calls (gprs_presolve_device,
// gprs_ident_device): the calls presolve(model, options) of the tool become
// gprs::tool_presolve(model, options), defined in device/tools/tool_presolve.cpp.

#pragma once

#include <gprs/presolve.hpp>

namespace gprs {

// gprs::presolve(model, options, source) with the device as the source. The first call that is
// not a host build makes the one device context of the process and runs the warm-up build;
// their seconds are in no figure of a result.
// Where the environment has GPRS_STATE_BUILD (auto, host or device), it replaces
// options.state.state_build, so that a tool without the flags can be forced; in the same way
// GPRS_START_FILTERS (0 or 1) replaces options.start_filters, GPRS_DEVICE_ROUNDS (0 or 1)
// options.device_rounds, GPRS_DEVICE_ROUND_SHARE and GPRS_DEVICE_KEEP_SHARE (numbers) the
// two shares of the device phase, GPRS_DEVICE_CONTINUOUS_BOUNDS (0 or 1)
// options.device_continuous_bounds, GPRS_DEVICE_CONTINUOUS_MIN_ENTRIES (a number)
// options.device_continuous_min_entries, and GPRS_DEVICE_DOUBLETON,
// GPRS_DEVICE_SINGLETON_COLS and GPRS_DEVICE_PARALLEL_ROWS (0 or 1) the three sub-steps of
// the phase with a switch (options.device_doubleton, device_singleton_cols,
// device_parallel_rows). With options.device_rounds the call is
// device::presolve_rounds (gprs/device/rounds.hpp). With
// GPRS_STATE_COMPARE set, the state of the call is first built by the host and by the device
// and compared array by array (compare_states), with the result on the error output.
result_t tool_presolve(const model_t& model, const options_t& options);

// The seconds of the first presolve call of this process behind tool_presolve(), from the
// entry of the library's call to its return: without the context and the warm-up, with the
// release of the memory of the call.
double tool_call_seconds();

// Further content of the object "state_build" of a report, with a comma in front: the seconds
// of the context and of the warm-up, the GPU and the library versions, and the calls of this
// process by who built the state. Valid until the next call.
const char* tool_device_report();

}  // namespace gprs

#define presolve(...) tool_presolve(__VA_ARGS__)
