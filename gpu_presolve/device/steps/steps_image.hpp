/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The arrays of a device state in host memory (image_t): what is uploaded before a step and
// what is downloaded after it for the comparison. One list of arrays serves the host loop, the
// upload, the download and the hand-over measurement.

#include "steps_core.hpp"

#include <gprs/state.hpp>

#include <cstdint>
#include <vector>

namespace gprs {
namespace dsteps {

// X(element type, name in image_t, member of state_view_t, 1 for the arrays of the stores that no
// step of these two families writes, 2 for the other arrays of the state, 0 for scratch of a
// step)
#define GPRS_STEP_ARRAYS(X)                                    \
  X(int64_t, csr_start, csr.start, 1)                          \
  X(int32_t, csr_used, csr.used, 1)                            \
  X(int32_t, csr_size, csr.size, 2)                            \
  X(int32_t, csr_index, csr.index, 1)                          \
  X(double, csr_value, csr.value, 1)                           \
  X(int64_t, csr_twin, csr.twin, 1)                            \
  X(int64_t, csc_start, csc.start, 1)                          \
  X(int32_t, csc_used, csc.used, 1)                            \
  X(int32_t, csc_size, csc.size, 2)                            \
  X(int32_t, csc_index, csc.index, 1)                          \
  X(double, csc_value, csc.value, 1)                           \
  X(int64_t, csc_twin, csc.twin, 1)                            \
  X(double, row_lower, row_lower, 2)                           \
  X(double, row_upper, row_upper, 2)                           \
  X(uint8_t, row_alive, row_alive, 2)                          \
  X(int32_t, row_free_size, row_free_size, 2)                  \
  X(int32_t, row_singletons, row_singletons, 2)                \
  X(uint32_t, row_version, row_version, 2)                     \
  X(uint32_t, row_mask, row_mask, 2)                           \
  X(double, min_hi, min_act.hi, 2)                             \
  X(double, min_lo, min_act.lo, 2)                             \
  X(double, min_max_term, min_act.max_term, 2)                 \
  X(uint16_t, min_inf_count, min_act.inf_count, 2)             \
  X(int32_t, min_inf_rank, min_act.inf_rank, 2)                \
  X(uint32_t, min_updates, min_act.updates, 2)                 \
  X(uint8_t, min_fresh, min_act.fresh, 2)                      \
  X(double, max_hi, max_act.hi, 2)                             \
  X(double, max_lo, max_act.lo, 2)                             \
  X(double, max_max_term, max_act.max_term, 2)                 \
  X(uint16_t, max_inf_count, max_act.inf_count, 2)             \
  X(int32_t, max_inf_rank, max_act.inf_rank, 2)                \
  X(uint32_t, max_updates, max_act.updates, 2)                 \
  X(uint8_t, max_fresh, max_act.fresh, 2)                      \
  X(double, col_lower, col_lower, 2)                           \
  X(double, col_upper, col_upper, 2)                           \
  X(double, cost, cost, 2)                                     \
  X(uint8_t, col_type, col_type, 2)                            \
  X(uint8_t, col_status, col_status, 2)                        \
  X(int32_t, down_locks, down_locks, 2)                        \
  X(int32_t, up_locks, up_locks, 2)                            \
  X(double, implied_lower, implied_lower, 2)                   \
  X(double, implied_upper, implied_upper, 2)                   \
  X(int32_t, implied_lower_row, implied_lower_row, 2)          \
  X(int32_t, implied_upper_row, implied_upper_row, 2)          \
  X(uint32_t, implied_lower_version, implied_lower_version, 2) \
  X(uint32_t, implied_upper_version, implied_upper_version, 2) \
  X(uint32_t, col_mask, col_mask, 2)                           \
  X(uint8_t, prop_pending, prop_pending, 2)                    \
  X(uint8_t, prop_steps, prop_steps, 2)                        \
  X(uint32_t, row_step, row_step, 0)                           \
  X(double, single_lo, single_lo, 0)                           \
  X(double, single_up, single_up, 0)                           \
  X(int32_t, single_col, single_col, 0)                        \
  X(int32_t, col_touch, col_touch, 0)                          \
  X(int32_t, col_evt, col_evt, 0)                              \
  X(uint32_t, col_step, col_step, 0)                           \
  X(double, old_lower, old_lower, 0)                           \
  X(double, old_upper, old_upper, 0)                           \
  X(double, red_lower, red_lower, 0)                           \
  X(double, red_upper, red_upper, 0)                           \
  X(int32_t, red_lower_row, red_lower_row, 0)                  \
  X(int32_t, red_upper_row, red_upper_row, 0)                  \
  X(double, app_lower, app_lower, 0)                           \
  X(double, app_upper, app_upper, 0)

// Lists and buffers of a step. Their sizes are fixed for a state: no step allocates.
struct scratch_view_t {
  const int32_t* sched_rows;  // the rows by class, ascending inside a class
  const int32_t* sched_cols;
  int32_t* row_list;    // the rows of the step, in the order of sched_rows
  int32_t* col_list;    // the columns of the step
  int32_t* dirty_list;  // the rows to fold
  // Row-driven form.
  int64_t* offset;  // per listed row, the first candidate slot
  uint32_t* key;
  double* val;
  int32_t* src;
  double* raw;
  uint32_t* skey;
  uint32_t* perm;
};

struct image_t {
  int32_t nrows = 0;
  int32_t ncols = 0;
  tolerances_t tol;
#define X(type, name, path, kind) std::vector<type> name;
  GPRS_STEP_ARRAYS(X)
#undef X
  step_status_t status;
  std::vector<int32_t> sched_rows, sched_cols;
  int64_t row_class_count[n_row_classes] = {0};
  int64_t col_class_count[n_col_classes] = {0};
  // Host buffers of the lists and of the row-driven form (the host loop only).
  std::vector<int32_t> row_list, col_list, dirty_list, src;
  std::vector<int64_t> offset;
  std::vector<uint32_t> key, skey, perm;
  std::vector<double> val, raw;

  state_view_t view()
  {
    state_view_t v;
    v.nrows = nrows;
    v.ncols = ncols;
    v.tol   = tol;
#define X(type, name, path, kind) v.path = name.data();
    GPRS_STEP_ARRAYS(X)
#undef X
    v.status = &status;
    return v;
  }

  scratch_view_t scratch()
  {
    int64_t slots = csr_index.size();
    row_list.resize(nrows);
    col_list.resize(ncols);
    dirty_list.resize(nrows);
    offset.resize((size_t)nrows + 1);
    key.resize(2 * slots);
    skey.resize(2 * slots);
    perm.resize(2 * slots);
    src.resize(2 * slots);
    val.resize(2 * slots);
    raw.resize(2 * slots);
    scratch_view_t w;
    w.sched_rows = sched_rows.data();
    w.sched_cols = sched_cols.data();
    w.row_list   = row_list.data();
    w.col_list   = col_list.data();
    w.dirty_list = dirty_list.data();
    w.offset     = offset.data();
    w.key        = key.data();
    w.val        = val.data();
    w.src        = src.data();
    w.raw        = raw.data();
    w.skey       = skey.data();
    w.perm       = perm.data();
    return w;
  }

  // Bytes of the state without the scratch of a step: what a hand-over moves.
  int64_t state_bytes() const
  {
    int64_t bytes = 0;
#define X(type, name, path, kind) \
  if (kind != 0) { bytes += (int64_t)(name.size() * sizeof(type)); }
    GPRS_STEP_ARRAYS(X)
#undef X
    return bytes;
  }
};

// What the driver knows of a step before it starts: the sizes that the status record of the
// step before carries.
struct step_input_t {
  int64_t listed                      = 0;  // rows on the list, dead ones included
  int64_t listed_class[n_row_classes] = {0};
  int64_t listed_slots                = 0;  // the used slots of its live rows
};

// The image of a host state. `list` goes onto the list `own_list` of the rows; pending and
// steps are the data of bound propagation (empty: zeros).
inline void make_image(const state_t& st,
                       const std::vector<int32_t>& list,
                       int32_t own_list,
                       const std::vector<uint8_t>& pending,
                       const std::vector<uint8_t>& steps,
                       image_t& im,
                       step_input_t& in)
{
  int32_t nrows = st.nrows, ncols = st.ncols;
  im.nrows = nrows;
  im.ncols = ncols;
  im.tol   = st.tol;
  im.csr_start.assign(st.csr.start.begin(), st.csr.start.end());
  im.csr_used  = st.csr.used;
  im.csr_size  = st.csr.size;
  im.csr_index = st.csr.index;
  im.csr_value = st.csr.value;
  im.csr_twin  = st.csr.twin;
  im.csc_start.assign(st.csc.start.begin(), st.csc.start.end());
  im.csc_used       = st.csc.used;
  im.csc_size       = st.csc.size;
  im.csc_index      = st.csc.index;
  im.csc_value      = st.csc.value;
  im.csc_twin       = st.csc.twin;
  im.row_lower      = st.row_lower;
  im.row_upper      = st.row_upper;
  im.row_alive      = st.row_alive;
  im.row_free_size  = st.row_free_size;
  im.row_singletons = st.row_singletons;
  im.row_version    = st.row_version;
  im.row_mask.assign(st.row_frontier.pending.begin(), st.row_frontier.pending.end());
  for (int side = 0; side < 2; ++side) {
    const activity_t& act            = side == 0 ? st.min_act : st.max_act;
    std::vector<double>& hi          = side == 0 ? im.min_hi : im.max_hi;
    std::vector<double>& lo          = side == 0 ? im.min_lo : im.max_lo;
    std::vector<double>& max_term    = side == 0 ? im.min_max_term : im.max_max_term;
    std::vector<uint16_t>& inf_count = side == 0 ? im.min_inf_count : im.max_inf_count;
    std::vector<int32_t>& inf_rank   = side == 0 ? im.min_inf_rank : im.max_inf_rank;
    std::vector<uint32_t>& updates   = side == 0 ? im.min_updates : im.max_updates;
    std::vector<uint8_t>& fresh      = side == 0 ? im.min_fresh : im.max_fresh;
    hi                               = act.hi;
    lo                               = act.lo;
    max_term                         = act.max_term;
    updates                          = act.updates;
    inf_count.resize(nrows);
    inf_rank.resize(nrows);
    fresh.resize(nrows);
    for (int32_t i = 0; i < nrows; ++i) {
      inf_count[i] = (uint16_t)(act.inf_count[i] > 2 ? 2 : act.inf_count[i]);
      inf_rank[i]  = act.inf_count[i] == 1 ? (int32_t)(act.inf_slot[i] - st.csr.start[i]) : -1;
      fresh[i]     = act.updates[i] + (uint32_t)act.inf_count[i] == (uint32_t)st.csr.size[i];
    }
  }
  im.col_lower = st.col_lower;
  im.col_upper = st.col_upper;
  im.cost      = st.cost;
  im.col_type.resize(ncols);
  im.col_status.resize(ncols);
  for (int32_t j = 0; j < ncols; ++j) {
    im.col_type[j]   = (uint8_t)st.col_type[j];
    im.col_status[j] = (uint8_t)st.col_status[j];
  }
  im.down_locks            = st.down_locks;
  im.up_locks              = st.up_locks;
  im.implied_lower         = st.implied_lower;
  im.implied_upper         = st.implied_upper;
  im.implied_lower_row     = st.implied_lower_row;
  im.implied_upper_row     = st.implied_upper_row;
  im.implied_lower_version = st.implied_lower_version;
  im.implied_upper_version = st.implied_upper_version;
  im.col_mask.assign(st.col_frontier.pending.begin(), st.col_frontier.pending.end());
  im.prop_pending = pending;
  im.prop_pending.resize(ncols, 0);
  im.prop_steps = steps;
  im.prop_steps.resize(2 * (size_t)ncols, 0);
  im.row_step.assign(nrows, 0);
  im.single_lo.assign(nrows, 0.);
  im.single_up.assign(nrows, 0.);
  im.single_col.assign(nrows, -1);
  im.col_touch.assign(ncols, 0);
  im.col_evt.assign(ncols, 0);
  im.col_step.assign(ncols, 0);
  im.old_lower.assign(ncols, 0.);
  im.old_upper.assign(ncols, 0.);
  im.red_lower.assign(ncols, 0.);
  im.red_upper.assign(ncols, 0.);
  im.red_lower_row.assign(ncols, -1);
  im.red_upper_row.assign(ncols, -1);
  im.app_lower.assign(ncols, 0.);
  im.app_upper.assign(ncols, 0.);

  // Scheduling lists: a stable partition by class.
  std::vector<int> row_cls(nrows), col_cls(ncols);
  for (int c = 0; c < n_row_classes; ++c) {
    im.row_class_count[c] = 0;
  }
  for (int c = 0; c < n_col_classes; ++c) {
    im.col_class_count[c] = 0;
  }
  for (int32_t i = 0; i < nrows; ++i) {
    // A dead row is on no list for long; it gets the cheapest class.
    row_cls[i] = st.row_alive[i] ? row_class(st.csr.used[i], st.csr.size[i]) : 0;
    ++im.row_class_count[row_cls[i]];
  }
  for (int32_t j = 0; j < ncols; ++j) {
    col_cls[j] = line_class(st.csc.used[j]);
    ++im.col_class_count[col_cls[j]];
  }
  im.sched_rows.resize(nrows);
  im.sched_cols.resize(ncols);
  int64_t row_at[n_row_classes], col_at[n_col_classes];
  int64_t next = 0;
  for (int c = 0; c < n_row_classes; ++c) {
    row_at[c] = next;
    next += im.row_class_count[c];
  }
  next = 0;
  for (int c = 0; c < n_col_classes; ++c) {
    col_at[c] = next;
    next += im.col_class_count[c];
  }
  for (int32_t i = 0; i < nrows; ++i) {
    im.sched_rows[row_at[row_cls[i]]++] = i;
  }
  for (int32_t j = 0; j < ncols; ++j) {
    im.sched_cols[col_at[col_cls[j]]++] = j;
  }

  in = step_input_t();
  for (int32_t row : list) {
    im.row_mask[row] |= 1u << own_list;
    ++in.listed;
    ++in.listed_class[row_cls[row]];
    in.listed_slots += st.row_alive[row] ? st.csr.used[row] : 0;
  }
}

}  // namespace dsteps
}  // namespace gprs
