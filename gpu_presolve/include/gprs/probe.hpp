/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Scratch probes of milestone M0 of the Stage 1 GPU plan (stage1_gpu_design/PLAN.md, AM-33 (d)):
// the state without history, one switch per change. Every switch is read once from the
// environment. With none of the variables set the engine is the one without this file, bit for
// bit. Nothing here is a design: the probes measure what a change does to the reduced models and
// to the host time before milestones M3 and M5 build it.
//
// GPRS_PROBE_ACT      lazy | lazyrow
//   Activities as values. No operation updates a stored activity. A change of a bound, of an
//   entry or of the slots of a row marks the row, and the row is folded again
//   (state_t::recompute_row_activity, the lane order of numerics.hpp) before its next reader.
//   The counts of infinite terms and the slot of a single infinite entry are outputs of that
//   fold. lazy marks the side whose terms changed, lazyrow the whole row.
// GPRS_PROBE_LISTS    scan | sort
//   Work lists as sets served in ascending index. scan: take() scans the mask of all rows or
//   columns. sort: take() sorts the list of first events. Both serve the same order.
// GPRS_PROBE_ROWSUMS  lanes
//   Every floating-point sum along a row that is not an activity is a lane fold by slot position
//   (row_dd_sum_t, row_plain_sum_t below) instead of a running sum in storage order.
// GPRS_PROBE_STORAGE  sorted
//   After every family call that deleted or renamed an entry, the rows it touched hold their
//   entries in ascending column index without a dead entry, and the columns that got a new entry
//   hold their live entries in ascending row index (state_t::normalize_storage).
// GPRS_PROBE_REPORT   1
//   gprs_presolve adds the counters below to its report without a switch being on.
// GPRS_PROBE_TRACE    <file>
//   One line per family call: round, family, findings, work, live rows, columns and nonzeros.

#include <gprs/numerics.hpp>

#include <cstdint>

namespace gprs {

struct probe_t {
  // 0 off, 1 lazy (a mark per side), 2 lazyrow (one mark per row).
  int32_t activities = 0;
  // 0 off, 1 scan of the mask, 2 sort of the list.
  int32_t lists = 0;
  // 0 running sums in storage order, 1 lane folds by slot position.
  int32_t row_sums = 0;
  // 0 off, 1 sorted rows and merged columns after every family call.
  int32_t storage = 0;
  bool report     = false;

  bool any() const { return activities != 0 || lists != 0 || row_sums != 0 || storage != 0; }
};

// The switches of the process, read from the environment before main.
extern const probe_t probe_switches;
inline const probe_t& probe() { return probe_switches; }

// What the probes count of one presolve; no part of the model.
struct probe_counters_t {
  // Rows summed from scratch after the construction, and their used slots.
  int64_t folds      = 0;
  int64_t fold_slots = 0;
  // Of them, folds of a marked row before a reader (GPRS_PROBE_ACT).
  int64_t lazy_folds      = 0;
  int64_t lazy_fold_slots = 0;
  // Marks set on a side that was clean.
  int64_t marks = 0;
  // Terms removed from or added to a stored activity by an update (two per bound change of an
  // entry); 0 with GPRS_PROBE_ACT.
  int64_t term_updates = 0;
  // Largest number of slots of the column store, and the columns moved to its end.
  int64_t peak_csc_slots = 0;
  int64_t moved_columns  = 0;
  // Mask words that take() scanned (GPRS_PROBE_LISTS=scan).
  int64_t scanned_words = 0;
  // normalize_storage: calls with work, rows compacted, rows sorted, columns sorted, slots read.
  int64_t normalize_calls = 0;
  int64_t rows_compacted  = 0;
  int64_t rows_sorted     = 0;
  int64_t cols_sorted     = 0;
  int64_t normalize_slots = 0;
  // Rows out of ascending column order, and rows with a dead entry, when the reduced model is
  // read from the state.
  int64_t final_rows_unsorted = 0;
  int64_t final_rows_dead     = 0;
};

// A compensated sum of products along one row that is not an activity, in the form of the
// switch. Running: the terms in the order of the calls. Lanes: the term of the live entry with
// rank k in storage order goes to lane k mod activity_lanes(live entries), each lane adds its
// terms in order, and the lanes are merged by the tree of numerics.hpp; an entry without a term
// leaves its lane as it is.
struct row_dd_sum_t {
  explicit row_dd_sum_t(int32_t live_entries) : lanes_form(probe().row_sums != 0)
  {
    if (!lanes_form) { return; }
    lanes = activity_lanes(live_entries);
    for (int32_t l = 0; l < lanes; ++l) {
      hi[l] = 0.;
      lo[l] = 0.;
    }
  }

  void add_product(int32_t rank, double a, double b)
  {
    if (!lanes_form) {
      dd_add_product(total, a, b);
      return;
    }
    int32_t l = rank & (lanes - 1);
    dd_t s{hi[l], lo[l]};
    dd_add_product(s, a, b);
    hi[l] = s.hi;
    lo[l] = s.lo;
  }

  void sub_product(int32_t rank, double a, double b)
  {
    if (!lanes_form) {
      dd_sub_product(total, a, b);
      return;
    }
    int32_t l = rank & (lanes - 1);
    dd_t s{hi[l], lo[l]};
    dd_sub_product(s, a, b);
    hi[l] = s.hi;
    lo[l] = s.lo;
  }

  // The sum; the lanes are merged in place, so it is asked for once.
  dd_t sum()
  {
    if (!lanes_form) { return total; }
    for (int32_t off = lanes / 2; off > 0; off /= 2) {
      for (int32_t l = 0; l < off; ++l) {
        dd_t merged = dd_add(dd_t{hi[l], lo[l]}, dd_t{hi[l + off], lo[l + off]});
        hi[l]       = merged.hi;
        lo[l]       = merged.lo;
      }
    }
    return dd_t{hi[0], lo[0]};
  }

  bool lanes_form;
  int32_t lanes = 1;
  dd_t total;
  double hi[max_activity_lanes];
  double lo[max_activity_lanes];
};

// The same for a sum of doubles in plain arithmetic.
struct row_plain_sum_t {
  explicit row_plain_sum_t(int32_t live_entries) : lanes_form(probe().row_sums != 0)
  {
    if (!lanes_form) { return; }
    lanes = activity_lanes(live_entries);
    for (int32_t l = 0; l < lanes; ++l) {
      lane[l] = 0.;
    }
  }

  void add(int32_t rank, double term)
  {
    if (!lanes_form) {
      total += term;
      return;
    }
    lane[rank & (lanes - 1)] += term;
  }

  double sum()
  {
    if (!lanes_form) { return total; }
    for (int32_t off = lanes / 2; off > 0; off /= 2) {
      for (int32_t l = 0; l < off; ++l) {
        lane[l] += lane[l + off];
      }
    }
    return lane[0];
  }

  bool lanes_form;
  int32_t lanes = 1;
  double total  = 0.;
  double lane[max_activity_lanes];
};

}  // namespace gprs
