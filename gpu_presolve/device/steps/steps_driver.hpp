/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The steps as sequences of kernels, written once for an executor X: the CUDA executor of
// steps_device.cu or the host loop of steps_host_exec.hpp. X gives
//   reset_status()                              a status record of zeros
//   select_rows(mask, out)                      rows of sched_rows whose mask word has a bit of
//   mask select_cols(step, out)                      columns of sched_cols with col_touch == step
//   scan_offsets(list, n, out)                  exclusive sums of 2 * used over a row list
//   sort(key, n, bits, skey, perm)              stable sort by the low `bits` bits of the key
//   groups(f, list, counts, classes)            f over thread groups, the lines by class
//                                               (line_class and row_class of steps_core.hpp)
//   fold_serial(f, list, first, n)              the fold of rows with a dead slot
//   threads(f, n)                               f(i) for i < n, one thread each
//   read_status(out)                            waits for the kernels and reads the record back
//   part(id)                                    a mark between two parts, for the part times

#include "steps_core.hpp"
#include "steps_image.hpp"

namespace gprs {
namespace dsteps {

// Parts of a step, for the times.
constexpr int part_reset    = 0;  // the status record of zeros
constexpr int part_select   = 1;  // the mask or the marks into an index list
constexpr int part_find     = 2;  // marks of columns, candidates, classes
constexpr int part_sort     = 3;  // offsets and the sort of the row-driven form
constexpr int part_apply    = 4;  // reduction, bounds, deletions, marks of rows
constexpr int part_readback = 5;  // waiting for the last kernel and the copy of the record
constexpr int part_fold     = 6;
constexpr int n_parts       = 7;

inline const char* part_name(int part)
{
  static const char* names[n_parts] = {
    "reset", "select", "find", "sort", "apply", "readback", "fold"};
  return names[part];
}

inline int key_bits(uint32_t largest)
{
  int bits = 1;
  while (bits < 32 && (largest >> bits) != 0) {
    ++bits;
  }
  return bits;
}

inline void class_counts(const unsigned long long* from, int classes, int64_t* to)
{
  for (int c = 0; c < classes; ++c) {
    to[c] = (int64_t)from[c];
  }
}

// One propagation step, column-driven: the listed rows mark their columns, the marked columns
// are listed, and the thread group of each computes its candidates, reduces them, writes its
// bounds and marks its rows. Two read-backs: the number of marked columns by class, the status.
template <class X>
void prop_step_cols(X& x,
                    const state_view_t& s,
                    const scratch_view_t& w,
                    const step_params_t& p,
                    const step_input_t& in,
                    step_status_t& out)
{
  x.reset_status();
  x.part(part_reset);
  x.select_rows(p.list_bit, w.row_list);
  x.part(part_select);
  x.groups(prop_touch_f{s, p}, w.row_list, in.listed_class, n_row_classes);
  x.part(part_find);
  step_status_t mid;
  x.read_status(mid);
  x.part(part_readback);
  int64_t touched[n_col_classes];
  class_counts(mid.touched_class, n_col_classes, touched);
  x.select_cols(p.step, w.col_list);
  x.part(part_select);
  x.groups(prop_col_f{s, p, 0}, w.col_list, touched, n_col_classes);
  x.part(part_apply);
  x.read_status(out);
  x.part(part_readback);
}

// One propagation step, column-driven over all columns: no list, no marks of columns, one
// read-back.
template <class X>
void prop_step_sweep(X& x,
                     const state_view_t& s,
                     const scratch_view_t& w,
                     const step_params_t& p,
                     const int64_t* col_class_count,
                     step_status_t& out)
{
  x.reset_status();
  x.part(part_reset);
  x.threads(prop_clear_f{s, p}, s.nrows);
  x.part(part_find);
  x.groups(prop_col_f{s, p, 1}, w.sched_cols, col_class_count, n_col_classes);
  x.part(part_apply);
  x.read_status(out);
  x.part(part_readback);
}

// One propagation step, row-driven: the candidates of the listed rows into a buffer, a stable
// sort by (column, side), and one thread per column that reduces, writes and marks. One
// read-back.
template <class X>
void prop_step_rows(X& x,
                    const state_view_t& s,
                    const scratch_view_t& w,
                    const step_params_t& p,
                    const step_input_t& in,
                    const int64_t* col_class_count,
                    bool keep_raw,
                    step_status_t& out)
{
  uint32_t invalid = 2u * (uint32_t)s.ncols;
  int64_t slots    = 2 * in.listed_slots;
  x.reset_status();
  x.part(part_reset);
  x.select_rows(p.list_bit, w.row_list);
  x.part(part_select);
  x.scan_offsets(w.row_list, in.listed, w.offset);
  x.part(part_sort);
  x.groups(
    prop_row_cand_f{s, p, w.offset, w.key, w.val, w.src, keep_raw ? w.raw : nullptr, invalid},
    w.row_list,
    in.listed_class,
    n_row_classes);
  x.part(part_find);
  x.sort(w.key, slots, key_bits(invalid), w.skey, w.perm);
  x.part(part_sort);
  x.threads(prop_head_f{s, p, w.skey, w.perm, w.val, w.src, slots, invalid}, slots);
  // The long columns of the model: their blocks walk the ones that changed.
  int64_t before_heavy = 0, heavy[n_col_classes] = {0};
  for (int c = 0; c < heavy_class; ++c) {
    before_heavy += col_class_count[c];
  }
  for (int c = heavy_class; c < n_col_classes; ++c) {
    heavy[c] = col_class_count[c];
  }
  x.groups(prop_walk_f{s, p}, w.sched_cols + before_heavy, heavy, n_col_classes);
  x.part(part_apply);
  x.read_status(out);
  x.part(part_readback);
}

// One row-rule step: classes, the deletions without a bound, the columns with a candidate, the
// deletions of the rows that gave a bound. With `sweep` every kernel is launched, the column
// kernel over all columns, and the step has one read-back. Without, the record is read back
// after FIND: the marked columns are listed, and a phase without a row is left out.
template <class X>
void rows_step(X& x,
               const state_view_t& s,
               const scratch_view_t& w,
               const step_params_t& p,
               const step_input_t& in,
               bool sweep,
               const int64_t* col_class_count,
               step_status_t& out)
{
  x.reset_status();
  x.part(part_reset);
  x.select_rows(p.list_bit, w.row_list);
  x.part(part_select);
  x.threads(rows_classify_f{s, p, w.row_list}, in.listed);
  x.part(part_find);
  // With the read-back after FIND the driver knows whether a phase has anything to do.
  bool phase_1 = true, phase_3 = true;
  step_status_t mid{};
  if (!sweep) {
    x.read_status(mid);
    x.part(part_readback);
    phase_1 = mid.deleted > 0;
    phase_3 = mid.givers > 0;
  }
  if (phase_1) {
    x.groups(rows_unlink_f{s, p, 1}, w.row_list, in.listed_class, n_row_classes);
    x.groups(rows_event_f{s, p, 1}, w.row_list, in.listed_class, n_row_classes);
    x.part(part_apply);
  }
  if (phase_3) {
    if (sweep) {
      x.groups(rows_col_f{s, p}, w.sched_cols, col_class_count, n_col_classes);
    } else {
      int64_t touched[n_col_classes];
      class_counts(mid.touched_class, n_col_classes, touched);
      x.select_cols(p.step, w.col_list);
      x.part(part_select);
      x.groups(rows_col_f{s, p}, w.col_list, touched, n_col_classes);
    }
    x.groups(rows_decide_f{s, p}, w.row_list, in.listed_class, n_row_classes);
    x.groups(rows_unlink_f{s, p, 3}, w.row_list, in.listed_class, n_row_classes);
    x.groups(rows_event_f{s, p, 3}, w.row_list, in.listed_class, n_row_classes);
    x.part(part_apply);
  }
  x.read_status(out);
  x.part(part_readback);
}

// The fold of the rows that a step marked; dirty_class is the status record's.
template <class X>
void fold_step(X& x,
               const state_view_t& s,
               const scratch_view_t& w,
               const unsigned long long* dirty_class)
{
  int64_t counts[n_row_classes];
  class_counts(dirty_class, n_row_classes, counts);
  int64_t before_serial = 0;
  for (int c = 0; c < serial_class; ++c) {
    before_serial += counts[c];
  }
  x.select_rows(dirty_bit, w.dirty_list);
  x.part(part_select);
  x.groups(fold_f{s}, w.dirty_list, counts, serial_class);
  x.fold_serial(
    fold_f{s}, w.dirty_list, before_serial, counts[serial_class] + counts[serial_heavy]);
  x.part(part_fold);
}

}  // namespace dsteps
}  // namespace gprs
