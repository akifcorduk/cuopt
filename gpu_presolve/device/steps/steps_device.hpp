/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The CUDA executor of the device steps, as the bench tool sees it (steps_device.cu).

#include "steps_driver.hpp"
#include "steps_image.hpp"

#include <string>
#include <vector>

namespace gprs {
namespace dsteps {

enum class form_t : int { prop_cols = 0, prop_sweep, prop_rows, rows_cols, rows_sweep, count };

inline const char* form_name(form_t form)
{
  static const char* names[] = {"prop_cols", "prop_sweep", "prop_rows", "rows_cols", "rows_sweep"};
  return names[(int)form];
}

inline bool form_of_family(form_t form, int family)
{
  return family == 0
           ? (form == form_t::rows_cols || form == form_t::rows_sweep)
           : (form == form_t::prop_cols || form == form_t::prop_sweep || form == form_t::prop_rows);
}

// Seconds of the repetitions of one form on one state.
struct device_times_t {
  std::vector<double> step;  // the step with its read-backs, end to end
  std::vector<double> fold;  // the fold of the marked rows after it, with a wait for its end
  // Sums over profile_reps repetitions that wait for the device after every part.
  double part[n_parts] = {0};
  int profile_reps     = 0;
  int launches         = 0;  // kernel launches and library calls of one step
  int readbacks        = 0;
  int fold_launches    = 0;
};

struct handover_t {
  int64_t bytes  = 0;
  int64_t arrays = 0;
  // Smallest and median seconds: device to host and host to device, into and out of pageable
  // memory and pinned memory that exist, and with the host memory created inside the measured
  // time (malloc and first touch; cudaHostAlloc).
  double down_pageable[2] = {0, 0}, up_pageable[2] = {0, 0};
  double down_pinned[2] = {0, 0}, up_pinned[2] = {0, 0};
  double down_pageable_create[2] = {0, 0}, down_pinned_create[2] = {0, 0};
  int reps = 0;
};

// Fixed costs of the device, in seconds, smallest and median of `reps` repetitions.
struct mocks_t {
  int kernels                     = 0;  // kernels of the mock step
  int reps                        = 0;
  double launch_sync[2]           = {0, 0};  // one empty kernel and a wait
  double launch_readback[2]       = {0, 0};  // one empty kernel and a read-back of the record
  double step_launches[2]         = {0, 0};  // `kernels` empty kernels and one read-back
  double step_graph[2]            = {0, 0};  // the same as one CUDA graph launch
  double step_graph_params[2]     = {0, 0};  // with new parameters for every node first
  double graph_instantiate[2]     = {0, 0};  // capture and instantiation of the graph
  double persistent_round_trip[2] = {0, 0};  // a command to a kernel that stays resident
  bool persistent_ok              = false;
};

struct device_run_t;

std::string device_description();
// Allocates every buffer for the state, uploads it and keeps a second copy on the device.
device_run_t* device_create(const image_t& im, double& seconds_upload);
void device_destroy(device_run_t* run);
// Restores the state, runs one step of the form, downloads the image after the step, runs the
// fold and downloads again. A list of at most small_lines lines runs in one launch with one
// thread per line, instead of one launch per class (not the fold).
void device_step(device_run_t* run,
                 form_t form,
                 int64_t small_lines,
                 const step_params_t& p,
                 const step_input_t& in,
                 step_status_t& status,
                 image_t& after_step,
                 image_t& after_fold);
// `reps` timed repetitions and `profile_reps` with a wait after every part. The state is
// restored before each one, outside the measured time.
void device_time(device_run_t* run,
                 form_t form,
                 int64_t small_lines,
                 const step_params_t& p,
                 const step_input_t& in,
                 int reps,
                 int profile_reps,
                 device_times_t& times);
void device_handover(device_run_t* run, int reps, handover_t& out);
void device_mocks(int kernels, int reps, mocks_t& out);

}  // namespace dsteps
}  // namespace gprs
