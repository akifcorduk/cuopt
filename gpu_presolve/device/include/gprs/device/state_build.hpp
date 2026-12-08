/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The device state build: the arrays of a state built by device kernels, bit for bit as the
// host constructor builds them, and handed to the host engine as a built_arrays_t.

#pragma once

#include <gprs/device/context.hpp>
#include <gprs/device/layout.hpp>
#include <gprs/device/memory.hpp>
#include <gprs/device/variants.hpp>
#include <gprs/filters.hpp>
#include <gprs/presolve.hpp>
#include <gprs/state.hpp>
#include <gprs/state_source.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gprs {
namespace device {

const char* name(transpose_t transpose);
const char* name(memory_path_t path);
const char* name(host_arrays_t host_arrays);
const char* name(fallback_t fallback);

// The device bytes of one state build, by what they hold. A block is counted rounded up to
// memory_alignment, as image_memory_t counts it.
struct state_build_bytes_t {
  size_t inputs = 0;  // input copies on the device
  // Output blocks (pinned) or the managed arrays of the state that the device writes
  // (managed), those included that a copy on the device fills.
  size_t outputs = 0;
  // csc_start_d and csc_size_d, and an array that a kernel of a delivered group reads while
  // its own group is not delivered.
  size_t device_only = 0;
  size_t scratch     = 0;  // sort buffers and the other temporaries of the largest phase
  size_t library     = 0;  // the bound of the libraries' temporary storage in that phase
  size_t peak        = 0;  // largest sum during the build
  size_t host        = 0;  // host arrays of the device-built groups, not rounded
};

// The size plan of build_state(): a function of the sizes, the path (pinned or managed, not
// automatic), the variants, whether the build computes the start filters, and the library
// version the code was compiled with. Nothing is read from the machine. The peak is never below
// the device bytes a build measures.
state_build_bytes_t state_build_bytes(int32_t nrows,
                                      int32_t ncols,
                                      int64_t nnz,
                                      memory_path_t path,
                                      const build_variants_t& variants,
                                      bool filters = false);

// The start filters (gprs/filters.hpp) as a part of a state build: computed by kernels on the
// device arrays right after the activities exist, with the tests of the host
// (src/filter_tests.hpp), so that the masks and the keys are the host's bit for bit; only they
// are copied to the host. In: what the tests read of the options of the call. Out: `filters`
// (row_lists, col_lists, and with the family of the parallel rows keys, near, key_hash,
// key_length and sorted_keys; filtered; from_device and its seconds and bytes) when
// `delivered`. Not delivered: the build does not deliver the activities, the locks or the
// column counts (build_variants_t::groups), or the device had no memory for the filters or a
// sort asked for more than its bound; the state is built all the same, and the caller
// computes the filters on the host.
struct filter_job_t {
  double probing_balance = 1.;
  bool near              = true;
  bool implied_sides     = true;
  // start_filters_t::filtered of the call (filtered_families).
  std::array<uint8_t, rule::count> families = {};
  start_filters_t filters;
  bool delivered = false;
  // The masks and keys land on huge pages (options_t::state.huge_pages).
  bool huge_pages = false;
};

// The nine input arrays of a model as device blocks that the caller holds (the device phase,
// gprs/device/rounds.hpp): a state build on the pinned path that is given them for its model
// reads them as its inputs and uploads nothing. An array without an element may be null.
struct device_inputs_t {
  int32_t nrows            = 0;
  int32_t ncols            = 0;
  int64_t nnz              = 0;
  const int64_t* row_start = nullptr;
  const int32_t* col       = nullptr;
  const double* value      = nullptr;
  const double* row_lower  = nullptr;
  const double* row_upper  = nullptr;
  const double* col_lower  = nullptr;
  const double* col_upper  = nullptr;
  const double* cost       = nullptr;
  const uint8_t* col_type  = nullptr;
};

// The groups of built_group that build_state() delivers for these variants on this path
// (pinned or managed): variants.groups without the two groups of the host part when the host
// part is the host's (host_part_t::automatic: the device's on the managed path, the host's on
// the pinned path).
uint32_t delivered_groups(memory_path_t path, const build_variants_t& variants);

// The device state build. From the model on its bounds as given it fills the groups
// delivered_groups() of `out` with the bits of state_t(model, tol), sets out.groups, and fills
// the parts of `report` that a state source fills: the seconds but seconds_failed_attempt, the
// byte counts but huge_bytes_asked, and memory_path.
// `out` is empty and on context.memory(path).host_arrays(options), or on a resource that takes
// its blocks from that one; on the managed path its blocks must be managed memory of this
// context. The host arrays of the delivered groups are made as options.host_arrays says (pinned
// path); the hint of reserve() is the caller's (build_call_state gives it).
// False when the byte budget is below the size plan (fallback_t::byte_budget; no device memory
// is touched), the device has not the memory (device_memory), the host resource refuses a
// block (host_memory), or a library asks for more temporary storage than its bound
// (size_plan; an assertion in a build with assertions): nothing stays allocated on the device,
// `out` is empty again, report.fallback says why.
// The model must be well_formed, as for the host constructor; presolve() asserts it before it
// calls a state source. With transpose_t::cusparse the nonzeros must fit an int.
// singletons_t::in_fold counts in the fold only when the activities are delivered too; the
// singleton counts alone come from the map over the columns.
// With `filters` the build computes the start filters as well (filter_job_t); their seconds
// are in filters->filters and in no part of the report.
// With `inputs`, on the pinned path and for a model of the same sizes, the inputs are those
// device blocks, which hold the arrays of `model`: nothing is uploaded.
bool build_state(context_t& context,
                 const model_t& model,
                 const tolerances_t& tol,
                 const state_options_t& options,
                 const build_variants_t& variants,
                 built_arrays_t& out,
                 state_build_report_t& report,
                 filter_job_t* filters         = nullptr,
                 const device_inputs_t* inputs = nullptr);

// The device as the state source of presolve(): build_state() on the context, on the pinned
// path unless options.state.memory_path asks for the managed one (automatic is pinned here).
// The context outlives the source and every state built through it.
class state_source_t final : public gprs::state_source_t {
 public:
  explicit state_source_t(context_t& context,
                          const build_variants_t& variants = build_variants_t());
  memory_resource_t& host_arrays(const state_options_t& options) override;
  // With options.start_filters and filter_source device the build computes the start filters.
  bool build(const model_t& model,
             const options_t& options,
             built_arrays_t& out,
             state_build_report_t& report) override;
  bool take_start_filters(start_filters_t& filters) override;
  // Ends the transfer layer of the context for the call and reports what it did.
  void settle(result_t& result) override;
  ~state_source_t() override;

  // The inputs of the next build() are on the device already (device_inputs_t), in `blocks`
  // (cudaMalloc), which the source owns from here on and frees after that build, at the next
  // preload() or at drop_preload().
  void preload(const device_inputs_t& inputs, std::vector<void*>&& blocks);
  void drop_preload();

 private:
  context_t& context;
  build_variants_t variants;
  filter_job_t job;
  device_inputs_t preloaded;
  std::vector<void*> preloaded_blocks;
  bool has_preload = false;
};

// One state build of a fixed generated model (about 4e5 nonzeros, rows of every length class
// of the fold) through `source`, thrown away, so that the kernels and library calls of a build
// are loaded before the first timed one. Returns its seconds, the making of the model included.
// `transfer`, when given, gets the report of the transfer layer for that build.
double warm_up(state_source_t& source,
               const state_options_t& options,
               transfer_report_t* transfer = nullptr);

}  // namespace device
}  // namespace gprs
