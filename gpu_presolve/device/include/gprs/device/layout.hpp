/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The layout of the device image of a state build: one table that names every array that exists
// on the device during a build, and every array of the state that the device can deliver. The
// allocation, the upload, the landing, the size plan (state_build_bytes) and the layout check of
// the unit test all read this one table, so that an array is added in one place.
// Plain C++: no CUDA type.

#pragma once

#include <gprs/state.hpp>

#include <cstddef>
#include <cstdint>

namespace gprs {
namespace device {

// input:        a copy of an array of the model, read by the kernels;
// device_only:  exists on the device only and is one element longer than the array of the state
//               that is copied out of it;
// output:       an array of the state, with its element type, its length and its content;
// temporary:    scratch of one phase of the build, never seen by the host;
// reserved:     a name and a place in the table, no memory in this milestone.
enum class array_kind_t : uint8_t {
  input       = 0,
  device_only = 1,
  output      = 2,
  temporary   = 3,
  reserved    = 4
};

// The length of an array as a function of the rows, the columns and the nonzeros of the model.
// fold_scratch: fold_scratch_bytes() of the rows, in bytes.
enum class array_length_t : uint8_t {
  rows          = 0,
  rows_plus_one = 1,
  cols          = 2,
  cols_plus_one = 3,
  nonzeros      = 4,
  fold_scratch  = 5
};

// Whether the device delivers an array of the state in this milestone: always in a device state
// build, only with host_part = device, or never (the host derives it).
enum class delivered_t : uint8_t { never = 0, always = 1, with_host_part_device = 2 };

// The phase of the build in which an array lives on the device. build: from the start of the
// build to its end; transpose: while the column store, the locks and the singleton counts are
// made; fold: while the activities are folded. The temporaries of a phase are given back before
// those of the next are taken.
enum class build_phase_t : uint8_t { none = 0, build = 1, transpose = 2, fold = 3 };

enum class image_array_t : int {
  // The inputs.
  in_row_start = 0,
  in_col,
  in_value,
  in_row_lower,
  in_row_upper,
  in_col_lower,
  in_col_upper,
  in_cost,
  in_col_type,
  // On the device only.
  csc_start_d,
  csc_size_d,
  // The 45 arrays of the state, in the order of for_each_state_array (gprs/state_compare.hpp).
  csr_start,
  csr_used,
  csr_capacity,
  csr_size,
  csr_index,
  csr_value,
  csr_twin,
  csc_start,
  csc_used,
  csc_capacity,
  csc_size,
  csc_index,
  csc_value,
  csc_twin,
  row_lower,
  row_upper,
  row_alive,
  row_free_size,
  row_version,
  row_singletons,
  min_hi,
  min_lo,
  min_inf_count,
  min_inf_slot,
  min_max_term,
  min_updates,
  max_hi,
  max_lo,
  max_inf_count,
  max_inf_slot,
  max_max_term,
  max_updates,
  col_lower,
  col_upper,
  cost,
  col_type,
  col_status,
  down_locks,
  up_locks,
  implied_lower,
  implied_upper,
  implied_lower_row,
  implied_upper_row,
  implied_lower_version,
  implied_upper_version,
  // The temporaries.
  entry_row,
  perm,
  position,
  sorted_col,
  cursor,
  unsorted,
  row_start32,
  col_start32,
  finite_sides,
  fold_scratch,
  // Reserved: the row account (AM-53 of the GPU plan) and the dirty byte (Q4 of AM-68).
  row_left,
  row_err,
  row_flags,
  count
};

constexpr int image_arrays       = (int)image_array_t::count;
constexpr int first_state_array  = (int)image_array_t::csr_start;
constexpr int image_state_arrays = 45;

struct array_layout_t {
  image_array_t id;
  // An array of the state: its name in for_each_state_array.
  const char* name;
  // Bytes of an element; 0 for an entry position, which has 4 bytes, or 8 with wide positions.
  uint8_t element_bytes;
  array_length_t length;
  array_kind_t kind;
  // The group of built_group in which an output is handed to the state; 0 otherwise.
  uint32_t group;
  delivered_t delivered;
  build_phase_t phase;
  // An output that no kernel writes: the block its elements are copied out of (an input, or one
  // of the two device-only blocks). image_array_t::count otherwise.
  image_array_t source;
};

namespace detail {
constexpr image_array_t no_source = image_array_t::count;
using id_t                        = image_array_t;
using kind_t                      = array_kind_t;
using len_t                       = array_length_t;
using phase_t                     = build_phase_t;
constexpr uint32_t g_store        = built_group::column_store;
constexpr uint32_t g_locks        = built_group::locks;
constexpr uint32_t g_single       = built_group::singletons;
constexpr uint32_t g_acts         = built_group::activities;
constexpr uint32_t g_derived      = built_group::derived;
constexpr uint32_t g_copies       = built_group::input_copies;
constexpr delivered_t always      = delivered_t::always;
constexpr delivered_t on_device   = delivered_t::with_host_part_device;
constexpr delivered_t never       = delivered_t::never;
}  // namespace detail

// The table, indexed by image_array_t.
// clang-format off
inline constexpr array_layout_t image_layout[image_arrays] = {
  {detail::id_t::in_row_start, "input row_start", 8, detail::len_t::rows_plus_one, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::in_col, "input col", 4, detail::len_t::nonzeros, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::in_value, "input value", 8, detail::len_t::nonzeros, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::in_row_lower, "input row_lower", 8, detail::len_t::rows, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::in_row_upper, "input row_upper", 8, detail::len_t::rows, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::in_col_lower, "input col_lower", 8, detail::len_t::cols, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::in_col_upper, "input col_upper", 8, detail::len_t::cols, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::in_cost, "input cost", 8, detail::len_t::cols, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::in_col_type, "input col_type", 1, detail::len_t::cols, detail::kind_t::input, 0, detail::never, detail::phase_t::build, detail::no_source},

  {detail::id_t::csc_start_d, "csc_start_d", 8, detail::len_t::cols_plus_one, detail::kind_t::device_only, 0, detail::never, detail::phase_t::build, detail::no_source},
  {detail::id_t::csc_size_d, "csc_size_d", 4, detail::len_t::cols_plus_one, detail::kind_t::device_only, 0, detail::never, detail::phase_t::build, detail::no_source},

  {detail::id_t::csr_start, "csr.start", 8, detail::len_t::rows, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_row_start},
  {detail::id_t::csr_used, "csr.used", 4, detail::len_t::rows, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::csr_capacity, "csr.capacity", 4, detail::len_t::rows, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::csr_size, "csr.size", 4, detail::len_t::rows, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::csr_index, "csr.index", 4, detail::len_t::nonzeros, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_col},
  {detail::id_t::csr_value, "csr.value", 8, detail::len_t::nonzeros, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_value},
  {detail::id_t::csr_twin, "csr.twin", 8, detail::len_t::nonzeros, detail::kind_t::output, detail::g_store, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::csc_start, "csc.start", 8, detail::len_t::cols, detail::kind_t::output, detail::g_store, detail::always, detail::phase_t::build, detail::id_t::csc_start_d},
  {detail::id_t::csc_used, "csc.used", 4, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::csc_capacity, "csc.capacity", 4, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::csc_size, "csc.size", 4, detail::len_t::cols, detail::kind_t::output, detail::g_store, detail::always, detail::phase_t::build, detail::id_t::csc_size_d},
  {detail::id_t::csc_index, "csc.index", 4, detail::len_t::nonzeros, detail::kind_t::output, detail::g_store, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::csc_value, "csc.value", 8, detail::len_t::nonzeros, detail::kind_t::output, detail::g_store, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::csc_twin, "csc.twin", 8, detail::len_t::nonzeros, detail::kind_t::output, detail::g_store, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::row_lower, "row_lower", 8, detail::len_t::rows, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_row_lower},
  {detail::id_t::row_upper, "row_upper", 8, detail::len_t::rows, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_row_upper},
  {detail::id_t::row_alive, "row_alive", 1, detail::len_t::rows, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::row_free_size, "row_free_size", 4, detail::len_t::rows, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::row_version, "row_version", 4, detail::len_t::rows, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::row_singletons, "row_singletons", 4, detail::len_t::rows, detail::kind_t::output, detail::g_single, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::min_hi, "min_act.hi", 8, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::min_lo, "min_act.lo", 8, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::min_inf_count, "min_act.inf_count", 4, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::min_inf_slot, "min_act.inf_slot", 8, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::min_max_term, "min_act.max_term", 8, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::min_updates, "min_act.updates", 4, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::max_hi, "max_act.hi", 8, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::max_lo, "max_act.lo", 8, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::max_inf_count, "max_act.inf_count", 4, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::max_inf_slot, "max_act.inf_slot", 8, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::max_max_term, "max_act.max_term", 8, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::max_updates, "max_act.updates", 4, detail::len_t::rows, detail::kind_t::output, detail::g_acts, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::col_lower, "col_lower", 8, detail::len_t::cols, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_col_lower},
  {detail::id_t::col_upper, "col_upper", 8, detail::len_t::cols, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_col_upper},
  {detail::id_t::cost, "cost", 8, detail::len_t::cols, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_cost},
  {detail::id_t::col_type, "col_type", 1, detail::len_t::cols, detail::kind_t::output, detail::g_copies, detail::on_device, detail::phase_t::build, detail::id_t::in_col_type},
  {detail::id_t::col_status, "col_status", 1, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::down_locks, "down_locks", 4, detail::len_t::cols, detail::kind_t::output, detail::g_locks, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::up_locks, "up_locks", 4, detail::len_t::cols, detail::kind_t::output, detail::g_locks, detail::always, detail::phase_t::build, detail::no_source},
  {detail::id_t::implied_lower, "implied_lower", 8, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::implied_upper, "implied_upper", 8, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::implied_lower_row, "implied_lower_row", 4, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::implied_upper_row, "implied_upper_row", 4, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::implied_lower_version, "implied_lower_version", 4, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},
  {detail::id_t::implied_upper_version, "implied_upper_version", 4, detail::len_t::cols, detail::kind_t::output, detail::g_derived, detail::on_device, detail::phase_t::build, detail::no_source},

  {detail::id_t::entry_row, "entry_row", 4, detail::len_t::nonzeros, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::perm, "perm", 0, detail::len_t::nonzeros, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::position, "position", 0, detail::len_t::nonzeros, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::sorted_col, "sorted_col", 4, detail::len_t::nonzeros, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::cursor, "cursor", 8, detail::len_t::cols, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::unsorted, "unsorted", 0, detail::len_t::nonzeros, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::row_start32, "row_start32", 4, detail::len_t::rows_plus_one, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::col_start32, "col_start32", 4, detail::len_t::cols_plus_one, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::finite_sides, "finite_sides", 1, detail::len_t::rows, detail::kind_t::temporary, 0, detail::never, detail::phase_t::transpose, detail::no_source},
  {detail::id_t::fold_scratch, "fold_scratch", 1, detail::len_t::fold_scratch, detail::kind_t::temporary, 0, detail::never, detail::phase_t::fold, detail::no_source},

  {detail::id_t::row_left, "row_left", 8, detail::len_t::rows, detail::kind_t::reserved, 0, detail::never, detail::phase_t::none, detail::no_source},
  {detail::id_t::row_err, "row_err", 8, detail::len_t::rows, detail::kind_t::reserved, 0, detail::never, detail::phase_t::none, detail::no_source},
  {detail::id_t::row_flags, "row_flags", 1, detail::len_t::rows, detail::kind_t::reserved, 0, detail::never, detail::phase_t::none, detail::no_source},
};
// clang-format on

inline const array_layout_t& layout_of(image_array_t id) { return image_layout[(int)id]; }

// Elements of an array of the image for a model of these sizes (bytes for the fold scratch,
// whose length is fold_scratch_bytes() of the rows: `fold_scratch` is that figure).
inline size_t image_array_length(
  const array_layout_t& a, int32_t nrows, int32_t ncols, int64_t nnz, size_t fold_scratch)
{
  switch (a.length) {
    case array_length_t::rows: return (size_t)nrows;
    case array_length_t::rows_plus_one: return (size_t)nrows + 1;
    case array_length_t::cols: return (size_t)ncols;
    case array_length_t::cols_plus_one: return (size_t)ncols + 1;
    case array_length_t::nonzeros: return (size_t)nnz;
    case array_length_t::fold_scratch: return fold_scratch;
  }
  return 0;
}

// The bytes of an element; `wide` says whether an entry position has 8 bytes.
inline size_t image_element_bytes(const array_layout_t& a, bool wide)
{
  return a.element_bytes != 0 ? a.element_bytes : (wide ? 8 : 4);
}

// Calls visit(id, array) for each of the 45 arrays of the state, in the order of the table.
// `arrays` is a built_arrays_t or a state_t (const or not): both name their arrays alike.
template <typename Arrays, typename F>
void for_each_built_array(Arrays& arrays, F&& visit)
{
  using id_t = image_array_t;
  visit(id_t::csr_start, arrays.csr.start);
  visit(id_t::csr_used, arrays.csr.used);
  visit(id_t::csr_capacity, arrays.csr.capacity);
  visit(id_t::csr_size, arrays.csr.size);
  visit(id_t::csr_index, arrays.csr.index);
  visit(id_t::csr_value, arrays.csr.value);
  visit(id_t::csr_twin, arrays.csr.twin);
  visit(id_t::csc_start, arrays.csc.start);
  visit(id_t::csc_used, arrays.csc.used);
  visit(id_t::csc_capacity, arrays.csc.capacity);
  visit(id_t::csc_size, arrays.csc.size);
  visit(id_t::csc_index, arrays.csc.index);
  visit(id_t::csc_value, arrays.csc.value);
  visit(id_t::csc_twin, arrays.csc.twin);
  visit(id_t::row_lower, arrays.row_lower);
  visit(id_t::row_upper, arrays.row_upper);
  visit(id_t::row_alive, arrays.row_alive);
  visit(id_t::row_free_size, arrays.row_free_size);
  visit(id_t::row_version, arrays.row_version);
  visit(id_t::row_singletons, arrays.row_singletons);
  visit(id_t::min_hi, arrays.min_act.hi);
  visit(id_t::min_lo, arrays.min_act.lo);
  visit(id_t::min_inf_count, arrays.min_act.inf_count);
  visit(id_t::min_inf_slot, arrays.min_act.inf_slot);
  visit(id_t::min_max_term, arrays.min_act.max_term);
  visit(id_t::min_updates, arrays.min_act.updates);
  visit(id_t::max_hi, arrays.max_act.hi);
  visit(id_t::max_lo, arrays.max_act.lo);
  visit(id_t::max_inf_count, arrays.max_act.inf_count);
  visit(id_t::max_inf_slot, arrays.max_act.inf_slot);
  visit(id_t::max_max_term, arrays.max_act.max_term);
  visit(id_t::max_updates, arrays.max_act.updates);
  visit(id_t::col_lower, arrays.col_lower);
  visit(id_t::col_upper, arrays.col_upper);
  visit(id_t::cost, arrays.cost);
  visit(id_t::col_type, arrays.col_type);
  visit(id_t::col_status, arrays.col_status);
  visit(id_t::down_locks, arrays.down_locks);
  visit(id_t::up_locks, arrays.up_locks);
  visit(id_t::implied_lower, arrays.implied_lower);
  visit(id_t::implied_upper, arrays.implied_upper);
  visit(id_t::implied_lower_row, arrays.implied_lower_row);
  visit(id_t::implied_upper_row, arrays.implied_upper_row);
  visit(id_t::implied_lower_version, arrays.implied_lower_version);
  visit(id_t::implied_upper_version, arrays.implied_upper_version);
}

// Calls visit(id, vector) for each of the nine arrays of the model that the build can upload.
template <typename F>
void for_each_model_input(const model_t& model, F&& visit)
{
  using id_t = image_array_t;
  visit(id_t::in_row_start, model.row_start);
  visit(id_t::in_col, model.col_index);
  visit(id_t::in_value, model.value);
  visit(id_t::in_row_lower, model.row_lower);
  visit(id_t::in_row_upper, model.row_upper);
  visit(id_t::in_col_lower, model.col_lower);
  visit(id_t::in_col_upper, model.col_upper);
  visit(id_t::in_cost, model.cost);
  visit(id_t::in_col_type, model.col_type);
}

}  // namespace device
}  // namespace gprs
