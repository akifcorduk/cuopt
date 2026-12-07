/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device as the state source of presolve(), and the warm-up.

#include "runtime.hpp"

#include <gprs/assert.hpp>
#include <gprs/device/state_build.hpp>

#include <optional>
#include <utility>

namespace gprs {
namespace device {

namespace {

// automatic is the pinned path here: the hybrid prototype runs on it.
state_options_t on_pinned(const state_options_t& options)
{
  state_options_t o = options;
  if (o.memory_path == memory_path_t::automatic) { o.memory_path = memory_path_t::pinned; }
  return o;
}

// Rows of 1 to 64 entries in every light class of the fold, rows above 64 entries and two
// rows above 8,192; finite and infinite bounds; both column types.
model_t warm_up_model()
{
  const int32_t ncols     = 16384;
  const int32_t lengths[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100, 300, 1000, 3000, 9000};
  const int32_t rows_of[] = {
    512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 64, 64, 64, 64, 2};
  const int32_t length_set = sizeof(lengths) / sizeof(lengths[0]);
  model_t m;
  m.ncols = ncols;
  m.row_start.push_back(0);
  for (int32_t k = 0; k < length_set; ++k) {
    for (int32_t r = 0; r < rows_of[k]; ++r) {
      int32_t first = (int32_t)(((int64_t)m.nrows * 37) % (ncols - lengths[k]));
      for (int32_t e = 0; e < lengths[k]; ++e) {
        m.col_index.push_back(first + e);
        m.value.push_back((e % 2 == 0 ? 1. : -1.) * (1 + (first + e) % 7));
      }
      m.row_start.push_back((int64_t)m.col_index.size());
      m.row_lower.push_back(m.nrows % 4 == 0 ? -inf : 0.);
      m.row_upper.push_back(m.nrows % 3 == 0 ? inf : 10.);
      ++m.nrows;
    }
  }
  for (int32_t j = 0; j < ncols; ++j) {
    m.col_lower.push_back(j % 5 == 0 ? -inf : 0.);
    m.col_upper.push_back(j % 3 == 0 ? inf : 10.);
    m.cost.push_back(j % 2);
    m.col_type.push_back(j % 2);
  }
  return m;
}

}  // namespace

state_source_t::state_source_t(context_t& context_, const build_variants_t& variants_)
  : context(context_), variants(variants_)
{
}

memory_resource_t& state_source_t::host_arrays(const state_options_t& options)
{
  state_options_t o = on_pinned(options);
  return context.memory(o.memory_path).host_arrays(o);
}

bool state_source_t::build(const model_t& model,
                           const options_t& options,
                           built_arrays_t& out,
                           state_build_report_t& report)
{
  // The first use of the device in a call without the device phase starts the layer.
  transfer_t& link = context.transfer();
  link.begin(options.state);
  job           = filter_job_t();
  bool computes = options.start_filters && options.filter_source == filter_source_t::device;
  if (computes) {
    job.probing_balance = options.probing_balance;
    job.near            = options.near_parallel_rows;
    job.implied_sides   = options.implied_sides;
    job.families        = filtered_families(options);
    job.huge_pages      = options.state.huge_pages;
  }
  bool built = build_state(context,
                           model,
                           options.tol,
                           on_pinned(options.state),
                           variants,
                           out,
                           report,
                           computes ? &job : nullptr,
                           has_preload ? &preloaded : nullptr);
  drop_preload();
  // Nothing more crosses in this call: what was locked for its results is unlocked. Beside
  // the host's work where the arrays of the state are parts of one block, which stays mapped
  // until the state is destroyed; before the engine starts where every array is a block of
  // its own, which the engine may free at any time.
  void* block        = nullptr;
  size_t block_bytes = 0;
  link.release_locks(!host_arrays(options.state).hint_block(block, block_bytes));
  return built;
}

void state_source_t::settle(result_t& result) { context.transfer().finish(result.transfer); }

state_source_t::~state_source_t() { drop_preload(); }

void state_source_t::preload(const device_inputs_t& inputs, std::vector<void*>&& blocks)
{
  drop_preload();
  preloaded        = inputs;
  preloaded_blocks = std::move(blocks);
  has_preload      = true;
}

void state_source_t::drop_preload()
{
  for (void* block : preloaded_blocks) {
    GPRS_CUDA_CHECK(cudaFree(block));
  }
  preloaded_blocks.clear();
  preloaded   = device_inputs_t();
  has_preload = false;
}

bool state_source_t::take_start_filters(start_filters_t& filters)
{
  if (!job.delivered) { return false; }
  filters = std::move(job.filters);
  job     = filter_job_t();
  return true;
}

double warm_up(state_source_t& source, const state_options_t& options, transfer_report_t* transfer)
{
  clock_type::time_point begin = clock_type::now();
  model_t model                = warm_up_model();
  gprs_assert(well_formed(model));
  options_t o;
  o.state                   = options;
  o.state.state_build       = state_build_t::device;
  o.state.on_device_failure = device_failure_t::host;
  // With the kernels and the sorts of the start filters.
  o.start_filters = true;
  o.filter_source = filter_source_t::device;
  std::optional<state_t> state;
  state_build_report_t report;
  build_call_state(model, o, &source, state, report);
  start_filters_t filters;
  source.take_start_filters(filters);
  // Nothing of the layer stays for the first call. It ends before the state goes, as in
  // presolve(): a helper may still be making the pages of the block of the state.
  result_t unused;
  source.settle(unused);
  state.reset();
  if (transfer != nullptr) { *transfer = unused.transfer; }
  return seconds_since(begin);
}

}  // namespace device
}  // namespace gprs
