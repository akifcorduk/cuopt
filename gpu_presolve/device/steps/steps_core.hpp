/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Device steps outside the engine (Stage 1 GPU plan, milestone M0, amendment AM-33 (a)): one
// propagation step in a column-driven and in a row-driven form, one row-rule step, and the fold
// of the rows that a step marks. Scratch code of the milestone; nothing of the engine calls it.
//
// This header holds what a thread does: the state as arrays (state_view_t), the status record
// and one functor per kernel. Every function is GPRS_HD, so the same source runs in a CUDA
// kernel (steps_device.cu) and in a host loop that plays the threads one after the other
// (steps_host_exec.hpp), which is how the logic is tested without a GPU. The arithmetic is the
// engine's: the value functions of numerics.hpp and implied.hpp and the fold of
// device/test/bits_fold.hpp (task M0-bits). Three pieces of arithmetic sit inside engine
// functions that take the state and are repeated here as functions of values, with the same
// calls in the same order: candidate_of_finite_rest (implied.hpp), improvement_step
// (rules_propagation.cpp) and the tests of decide_row (rules_rows.cpp).
//
// Layout of the state, as section 6 of the plan: both line stores in index order with slots
// and twins, per-row activity arrays (hi, lo, largest term, a count of infinite terms capped
// at 2, the slot position of the single infinite entry), one 32-bit mask word per row and per
// column that is changed by atomicOr only, and scheduling lists of the rows and the columns by
// length class. Two things are carried only because the dumped states are today's: the update
// count of an activity (it enters the error bound of a candidate) and a flag that says whether
// a stored activity is fresh (to see where today's engine sums a row again inside a step).
//
// Rules of the kernels: no floating-point atomic; integer atomics for counters, locks, sizes,
// the mask words (atomicOr) and two claims (atomicExch of a step number); a reduction over a
// column is a tree over the lanes of the thread group that owns the column, under the total
// order (value, source row).

#include "../../src/implied.hpp"
#include "../test/bits_fold.hpp"

#include <gprs/numerics.hpp>
#include <gprs/state.hpp>

#include <cmath>
#include <cstdint>

// GPRS_STEPS_WRONG=<n> builds a wrong device step, to show that the comparison of step_bench
// sees it (steps/wrong_steps.sh): 1 the tie rule of the reduction reversed (the larger source
// row wins among equal values); 2 an integer candidate is not rounded before the reduction;
// 3 the fold takes the bounds of a column the wrong way round; 4 every row of a changed column
// goes on the propagation list, whatever its sides; 5 a singleton column is not looked for
// after a deletion.
#ifndef GPRS_STEPS_WRONG
#define GPRS_STEPS_WRONG 0
#endif

namespace gprs {
namespace dsteps {

constexpr uint32_t dirty_bit = 0x80000000u;
constexpr int heavy_class    = 6;  // the first class of long lines
constexpr int n_long_classes = 6;
constexpr int n_col_classes  = 12;
constexpr int serial_class   = 12;
constexpr int serial_heavy   = 13;
constexpr int n_row_classes  = 14;
constexpr int group_threads  = 256;
// Records that the blocks of a device kernel add their counts into (steps_device.cu). 128
// records were tried: the read-back of a step went from 11 to 31 microseconds and no kernel
// got faster, so it is one record.
constexpr int status_stripes = 1;
constexpr int32_t no_index   = 0x7fffffff;

// What a step did to a column (col_step, low byte).
constexpr uint32_t ch_lower   = 1;
constexpr uint32_t ch_upper   = 2;
constexpr uint32_t ch_fixed   = 4;
constexpr uint32_t ch_touched = 0x80;
// row_step, low byte: the class of the row-rule step (rules_rows.cpp), 1 for a row of a
// propagation step, and this bit when the step deleted the row.
constexpr uint32_t cls_deleted = 0x40;
constexpr uint32_t cls_mask    = 0x3f;

// Scheduling classes of a line by its slots. Classes 0 to 5: at most 2 << c slots, served by
// 1 << c lanes of a warp. Classes 6 to 11, long lines: at most 1,024, 4,096, 16,384, 65,536 and
// 262,144 slots, and more. A kernel with a reduction over the line gives a long line one block
// of 256 threads; a kernel without one splits it over long_split(c) blocks, so that a thread
// has about four slots whatever the length. Rows only, classes 12 and 13: the row has a dead
// slot, so the rank of an entry is not its slot position and the fold walks it with one
// thread; for every other kernel a row of class 12 (at most 64 slots) gets one thread and a
// row of class 13 a block.
GPRS_HD inline int line_class(int32_t used)
{
  if (used <= max_light_row) {
    int c = 0;
    while ((2 << c) < used) {
      ++c;
    }
    return c;
  }
  int c         = heavy_class;
  int64_t limit = 1024;
  while (c < heavy_class + n_long_classes - 1 && used > limit) {
    ++c;
    limit *= 4;
  }
  return c;
}

GPRS_HD inline int long_split(int c) { return 1 << (2 * (c - heavy_class)); }

GPRS_HD inline int row_class(int32_t used, int32_t size)
{
  if (used == size) { return line_class(used); }
  return used > max_light_row ? serial_heavy : serial_class;
}

// ---- Atomics: integer only ----

GPRS_HD inline uint32_t atomic_or(uint32_t* p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  return atomicOr(p, v);
#else
  uint32_t old = *p;
  *p           = old | v;
  return old;
#endif
}

GPRS_HD inline int32_t atomic_add(int32_t* p, int32_t v)
{
#ifdef __CUDA_ARCH__
  return atomicAdd(p, v);
#else
  int32_t old = *p;
  *p          = old + v;
  return old;
#endif
}

GPRS_HD inline void atomic_add64(unsigned long long* p, long long v)
{
#ifdef __CUDA_ARCH__
  atomicAdd(p, (unsigned long long)v);
#else
  *p += (unsigned long long)v;
#endif
}

GPRS_HD inline void atomic_max(int32_t* p, int32_t v)
{
#ifdef __CUDA_ARCH__
  atomicMax(p, v);
#else
  if (v > *p) { *p = v; }
#endif
}

GPRS_HD inline int32_t atomic_exch(int32_t* p, int32_t v)
{
#ifdef __CUDA_ARCH__
  return atomicExch(p, v);
#else
  int32_t old = *p;
  *p          = v;
  return old;
#endif
}

// ---- The status record ----

#define GPRS_STEP_COUNTERS(X) \
  X(findings)                 \
  X(records)                  \
  X(limited)                  \
  X(work)                     \
  X(work_today)               \
  X(refresh)                  \
  X(crossings)                \
  X(kept)                     \
  X(deleted)                  \
  X(candidates)               \
  X(givers)                   \
  X(live)                     \
  X(listed_entries)           \
  X(touched_entries)          \
  X(d_live_rows)              \
  X(d_live_cols)              \
  X(d_live_nnz)               \
  X(d_fixed_nnz)              \
  X(d_bound_changes)

// One per step, read back once. The counters are sums of what the threads counted; the d_
// fields are changes of the counters of the state (two's complement).
// work: the integer function of AM-14 as this task defines it: 8 + live entries per listed live
// row, plus the findings of the step. It reads no slot count of a column and nothing of a fold.
// work_today: the units that today's engine charges for the same step (rules.hpp).
// refresh: rows where today's engine sums the activities again inside the step; the device
// step does not, so its result differs from the host's when this is not zero.
// row_list_new / col_list_new: indices that the step put on a list they were not on.
// dirty_class: rows marked for the fold, by scheduling class. touched_class: columns that the
// listed rows reach, by class.
// infeasible_row_key / infeasible_col_key: 0 when no row (column) was found infeasible, else
// no_index less the smallest such index, so that a record of zeros is the empty record.
struct step_status_t {
  int infeasible_row_key;
  int infeasible_col_key;
#define X(name) unsigned long long name;
  GPRS_STEP_COUNTERS(X)
#undef X
  unsigned long long row_list_new[row_list::count];
  unsigned long long col_list_new[col_list::count];
  unsigned long long dirty_class[n_row_classes];
  unsigned long long touched_class[n_col_classes];
};

// The counts of a block of threads into the record of the step.
GPRS_HD inline void add_status(step_status_t* to, const step_status_t* from)
{
#define X(name) \
  if (from->name != 0) { atomic_add64(&to->name, (long long)from->name); }
  GPRS_STEP_COUNTERS(X)
#undef X
  for (int l = 0; l < row_list::count; ++l) {
    if (from->row_list_new[l] != 0) {
      atomic_add64(&to->row_list_new[l], (long long)from->row_list_new[l]);
    }
  }
  for (int l = 0; l < col_list::count; ++l) {
    if (from->col_list_new[l] != 0) {
      atomic_add64(&to->col_list_new[l], (long long)from->col_list_new[l]);
    }
  }
  for (int c = 0; c < n_row_classes; ++c) {
    if (from->dirty_class[c] != 0) {
      atomic_add64(&to->dirty_class[c], (long long)from->dirty_class[c]);
    }
  }
  for (int c = 0; c < n_col_classes; ++c) {
    if (from->touched_class[c] != 0) {
      atomic_add64(&to->touched_class[c], (long long)from->touched_class[c]);
    }
  }
}

// One per bit of `set`: indices that an event put on a list.
GPRS_HD inline void count_new_bits(unsigned long long* counters, uint32_t set, int lists)
{
  for (int l = 0; l < lists; ++l) {
    if ((set >> l) & 1) { atomic_add64(&counters[l], 1); }
  }
}

// What one thread counted; added to the status record when the thread ends. It is 268 bytes
// of the thread's own memory, cleared and then read again field by field: a thread that owns
// a line (lane 0 of a row, the thread that applies a column) uses one, a thread that only walks
// entries does not and adds the few things it finds to the record directly. With a tally in
// every thread the marks of 27 million entries took 2.5 ms, most of it the tallies.
struct tally_t {
#define X(name) long long name;
  GPRS_STEP_COUNTERS(X)
#undef X
  int32_t row_new[row_list::count];
  int32_t col_new[col_list::count];
  int32_t dirty[n_row_classes];
  int32_t touched[n_col_classes];

  GPRS_HD void clear()
  {
#define X(name) name = 0;
    GPRS_STEP_COUNTERS(X)
#undef X
    for (int l = 0; l < row_list::count; ++l) {
      row_new[l] = 0;
    }
    for (int l = 0; l < col_list::count; ++l) {
      col_new[l] = 0;
    }
    for (int c = 0; c < n_row_classes; ++c) {
      dirty[c] = 0;
    }
    for (int c = 0; c < n_col_classes; ++c) {
      touched[c] = 0;
    }
  }

  GPRS_HD void flush(step_status_t* st) const
  {
#define X(name) \
  if (name != 0) { atomic_add64(&st->name, name); }
    GPRS_STEP_COUNTERS(X)
#undef X
    for (int l = 0; l < row_list::count; ++l) {
      if (row_new[l] != 0) { atomic_add64(&st->row_list_new[l], row_new[l]); }
    }
    for (int l = 0; l < col_list::count; ++l) {
      if (col_new[l] != 0) { atomic_add64(&st->col_list_new[l], col_new[l]); }
    }
    for (int c = 0; c < n_row_classes; ++c) {
      if (dirty[c] != 0) { atomic_add64(&st->dirty_class[c], dirty[c]); }
    }
    for (int c = 0; c < n_col_classes; ++c) {
      if (touched[c] != 0) { atomic_add64(&st->touched_class[c], touched[c]); }
    }
  }
};

// ---- The state as arrays ----

struct store_view_t {
  int64_t* start;
  int32_t* used;
  int32_t* size;
  int32_t* index;
  double* value;
  int64_t* twin;
};

struct act_view_t {
  double* hi;
  double* lo;
  double* max_term;
  uint16_t* inf_count;  // 0, 1, or 2 for more
  int32_t* inf_rank;    // slot position in the row of the single infinite entry, -1 otherwise
  uint32_t* updates;    // today's states only
  uint8_t* fresh;       // today's states only: the stored sum is a fold
};

struct state_view_t {
  int32_t nrows;
  int32_t ncols;
  tolerances_t tol;
  store_view_t csr;
  store_view_t csc;
  double* row_lower;
  double* row_upper;
  uint8_t* row_alive;
  int32_t* row_free_size;
  int32_t* row_singletons;
  uint32_t* row_version;
  uint32_t* row_mask;  // bit l: on row list l; dirty_bit: marked for the fold
  act_view_t min_act;
  act_view_t max_act;
  double* col_lower;
  double* col_upper;
  double* cost;
  uint8_t* col_type;
  uint8_t* col_status;
  int32_t* down_locks;
  int32_t* up_locks;
  double* implied_lower;
  double* implied_upper;
  int32_t* implied_lower_row;
  int32_t* implied_upper_row;
  uint32_t* implied_lower_version;
  uint32_t* implied_upper_version;
  uint32_t* col_mask;
  uint8_t* prop_pending;
  uint8_t* prop_steps;  // 2 per column
  // Scratch of a step. A word that holds the step number in its upper 24 bits is valid for
  // that step only, so nothing is cleared between steps.
  uint32_t* row_step;  // (step << 8) | class
  double* single_lo;   // the candidates of a singleton row, and their column
  double* single_up;
  int32_t* single_col;
  int32_t* col_touch;  // step number: the column has a candidate row in the step
  int32_t* col_evt;    // claim of the singleton test of a column
  uint32_t* col_step;  // (step << 8) | ch_ bits, written by the thread that owns the column
  double* old_lower;   // bounds before the step, of the columns with col_step of the step
  double* old_upper;
  double* red_lower;  // result of the reduction, and what was handed to the tightening
  double* red_upper;
  int32_t* red_lower_row;
  int32_t* red_upper_row;
  double* app_lower;
  double* app_upper;
  step_status_t* status;
};

struct step_params_t {
  int32_t step;             // step number, from 1, below 2^22
  int32_t explicit_bounds;  // propagation: after the switch to explicit bounds
  int32_t round_first;      // AM-2: an integer candidate is rounded before the reduction
  int32_t am1;              // AM-1: no verdict from two row-rule candidates that cross
  uint32_t list_bit;        // the mask bit of the family's own list
};

GPRS_HD inline uint32_t step_word(int32_t step, uint32_t low)
{
  return ((uint32_t)step << 8) | low;
}

// ---- Values ----

// rules_propagation.cpp, improvement_step.
GPRS_HD inline double improvement_step(const tolerances_t& tol, double bound)
{
  double step =
    tol.implied_bound_step * std::fmax(tol.feasibility, tol.side_error * std::fabs(bound));
  return std::fmax(step, implied_tolerance(tol, bound));
}

// The candidate of one side of a row for the column of its entry at slot position k, as
// collect_side and collect_entry of rules_propagation.cpp give it: the readable side, the count
// of infinite terms, candidate_of_finite_rest, then the move outward and the rounding. 1 with
// `bound` (what enters the reduction) and `raw` (the quotient); 0 without a candidate.
// `guarded` is set when the error guard dropped it.
GPRS_HD inline int prop_candidate(const state_view_t& s,
                                  const step_params_t& p,
                                  int32_t row,
                                  double a,
                                  int32_t k,
                                  bool upper_side,
                                  double col_lower,
                                  double col_upper,
                                  bool integer,
                                  double& bound,
                                  double& raw,
                                  bool& guarded)
{
  double side = upper_side ? s.row_upper[row] : s.row_lower[row];
  if (std::isinf(side) || std::fabs(side) * s.tol.side_error > s.tol.feasibility) { return 0; }
  const act_view_t& act = upper_side ? s.min_act : s.max_act;
  int32_t infinite      = act.inf_count[row];
  if (infinite > 1) { return 0; }
  if (infinite == 1 && act.inf_rank[row] != k) { return 0; }
  candidate_t c;
  c.a              = a;
  c.side           = side;
  c.rest           = dd_t{act.hi[row], act.lo[row]};
  uint32_t updates = act.updates[row];
  if (infinite == 0) {
    double own = upper_side ? min_activity_bound(a, col_lower, col_upper)
                            : max_activity_bound(a, col_lower, col_upper);
    dd_sub_product(c.rest, a, own);
    ++updates;
  }
  c.error = activity_error(updates, act.max_term[row]);
  if (c.error > s.tol.activity_error_share * s.tol.feasibility * std::fabs(a)) {
    guarded = true;
    return 0;
  }
  c.bound = dd_residual(c.side, c.rest) / c.a;
  if (!std::isfinite(c.bound)) { return 0; }
  raw           = c.bound;
  bool is_upper = (a > 0) == upper_side;
  double b      = c.bound;
  if (integer) {
    double rounding = bound_rounding(b);
    b               = is_upper ? b + rounding : b - rounding;
    if (p.round_first && GPRS_STEPS_WRONG != 2) {
      b = is_upper ? round_upper_integer(b, s.tol) : round_lower_integer(b, s.tol);
    }
  } else {
    double slack = candidate_slack(c);
    b            = is_upper ? b + slack : b - slack;
  }
  bound = b;
  return 1;
}

// Units that today's engine charges a propagation visit of a live row before any finding.
GPRS_HD inline int64_t prop_row_work_today(const state_view_t& s, int32_t row)
{
  int64_t units = 8;
  for (int side_index = 0; side_index < 2; ++side_index) {
    bool upper_side = side_index == 0;
    double side     = upper_side ? s.row_upper[row] : s.row_lower[row];
    if (std::isinf(side) || std::fabs(side) * s.tol.side_error > s.tol.feasibility) { continue; }
    int32_t infinite = (upper_side ? s.min_act : s.max_act).inf_count[row];
    if (infinite > 1) { continue; }
    units += infinite == 1 ? 1 : s.csr.used[row];
  }
  return units;
}

// The best candidates of one column: the largest lower and the smallest upper one; among equal
// values (so +0 and -0) the one of the smaller source row. A row of -1 means no candidate.
struct best_t {
  double lo;
  double up;
  int32_t lo_row;
  int32_t up_row;
};

GPRS_HD inline void best_init(best_t& b)
{
  b.lo     = 0.;
  b.up     = 0.;
  b.lo_row = -1;
  b.up_row = -1;
}

GPRS_HD inline void best_lower(best_t& b, double value, int32_t row)
{
  if (b.lo_row < 0 || value > b.lo ||
      (value == b.lo && (GPRS_STEPS_WRONG == 1 ? row > b.lo_row : row < b.lo_row))) {
    b.lo     = value;
    b.lo_row = row;
  }
}

GPRS_HD inline void best_upper(best_t& b, double value, int32_t row)
{
  if (b.up_row < 0 || value < b.up ||
      (value == b.up && (GPRS_STEPS_WRONG == 1 ? row > b.up_row : row < b.up_row))) {
    b.up     = value;
    b.up_row = row;
  }
}

GPRS_HD inline void best_merge(best_t& a, const best_t& b)
{
  if (b.lo_row >= 0) { best_lower(a, b.lo, b.lo_row); }
  if (b.up_row >= 0) { best_upper(a, b.up, b.up_row); }
}

// A column while its owner applies bounds to it.
struct col_work_t {
  double lower;
  double upper;
  uint32_t flags;
  bool live;
  bool integer;
};

GPRS_HD inline void fix_at(
  const state_view_t& s, int32_t col, double value, col_work_t& w, tally_t& t)
{
  t.d_bound_changes += (w.lower != value) + (w.upper != value);
  w.lower = value;
  w.upper = value;
  w.live  = false;
  w.flags |= ch_fixed;
  t.d_live_cols -= 1;
  t.d_fixed_nnz += s.csc.size[col];
}

// tighten_lower / tighten_upper of rules_bounds.cpp on the column in w. False: infeasible.
GPRS_HD inline bool tighten(
  const state_view_t& s, int32_t col, bool is_upper, double v, col_work_t& w, tally_t& t)
{
  if (w.integer) { v = is_upper ? round_upper_integer(v, s.tol) : round_lower_integer(v, s.tol); }
  if (!is_upper) {
    if (!(v > w.lower)) { return true; }
    if (v == inf || v - w.upper > s.tol.feasibility) { return false; }
    if (v >= w.upper) {
      fix_at(s, col, w.upper, w, t);
    } else {
      w.lower = v;
      w.flags |= ch_lower;
      ++t.d_bound_changes;
    }
  } else {
    if (!(v < w.upper)) { return true; }
    if (v == -inf || w.lower - v > s.tol.feasibility) { return false; }
    if (v <= w.lower) {
      fix_at(s, col, w.lower, w, t);
    } else {
      w.upper = v;
      w.flags |= ch_upper;
      ++t.d_bound_changes;
    }
  }
  ++t.findings;
  ++t.work;
  t.work_today += s.csc.used[col];
  return true;
}

GPRS_HD inline void col_begin(const state_view_t& s, int32_t col, col_work_t& w)
{
  w.lower   = s.col_lower[col];
  w.upper   = s.col_upper[col];
  w.flags   = 0;
  w.live    = true;
  w.integer = s.col_type[col] == 1;
}

// Writes the column back and returns the ch_ bits. The bounds of before stay in old_lower and
// old_upper for the rows that read them later in the step.
GPRS_HD inline uint32_t col_end(const state_view_t& s,
                                const step_params_t& p,
                                int32_t col,
                                const col_work_t& w)
{
  s.old_lower[col] = s.col_lower[col];
  s.old_upper[col] = s.col_upper[col];
  s.col_lower[col] = w.lower;
  s.col_upper[col] = w.upper;
  if (w.flags & ch_fixed) { s.col_status[col] = 1; }
  s.col_step[col] = step_word(p.step, w.flags | ch_touched);
  return w.flags;
}

// apply_best of rules_propagation.cpp for one side of the column in w. False: infeasible.
GPRS_HD inline bool prop_apply_side(const state_view_t& s,
                                    const step_params_t& p,
                                    int32_t col,
                                    bool is_upper,
                                    double bound,
                                    int32_t row,
                                    col_work_t& w,
                                    tally_t& t)
{
  constexpr uint8_t lower_pending = 1, upper_pending = 2, lower_stale = 4, upper_stale = 8;
  constexpr uint8_t max_explicit_steps = 16;
  bool pending                         = false;
  if (w.integer) {
    pending = true;
  } else {
    double step = improvement_step(s.tol, bound);
    bool lost   = false;
    if (is_upper) {
      int32_t source = s.implied_upper_row[col];
      bool valid =
        source >= 0 && s.row_alive[source] && s.row_version[source] == s.implied_upper_version[col];
      double record = valid ? s.implied_upper[col] : inf;
      lost          = !valid && source >= 0;
      if (bound < record - step) {
        s.implied_upper[col]         = bound;
        s.implied_upper_row[col]     = row;
        s.implied_upper_version[col] = s.row_version[row];
        ++t.records;
      }
      pending = bound < w.upper - step;
    } else {
      int32_t source = s.implied_lower_row[col];
      bool valid =
        source >= 0 && s.row_alive[source] && s.row_version[source] == s.implied_lower_version[col];
      double record = valid ? s.implied_lower[col] : -inf;
      lost          = !valid && source >= 0;
      if (bound > record + step) {
        s.implied_lower[col]         = bound;
        s.implied_lower_row[col]     = row;
        s.implied_lower_version[col] = s.row_version[row];
        ++t.records;
      }
      pending = bound > w.lower + step;
    }
    if (!p.explicit_bounds) {
      if (pending || lost) {
        uint8_t marks = 0;
        if (pending) { marks |= is_upper ? upper_pending : lower_pending; }
        if (lost) { marks |= is_upper ? upper_stale : lower_stale; }
        s.prop_pending[col] |= marks;
      }
      pending = false;
    } else if (pending) {
      uint8_t& steps = s.prop_steps[2 * (int64_t)col + is_upper];
      if (steps == max_explicit_steps) {
        t.limited = 1;
        pending   = false;
      } else {
        ++steps;
      }
    }
  }
  if (!pending) { return true; }
  return tighten(s, col, is_upper, bound, w, t);
}

// The reduced candidates of one live column of a propagation step become its bounds or its
// records (batch_step of rules_propagation.cpp, APPLY). Returns the ch_ bits.
GPRS_HD inline uint32_t prop_apply(
  const state_view_t& s, const step_params_t& p, int32_t col, const best_t& b, tally_t& t)
{
  s.red_lower[col]     = b.lo_row >= 0 ? b.lo : -inf;
  s.red_upper[col]     = b.up_row >= 0 ? b.up : inf;
  s.red_lower_row[col] = b.lo_row;
  s.red_upper_row[col] = b.up_row;
  col_work_t w;
  col_begin(s, col, w);
  bool feasible = true;
  if (b.lo_row >= 0 && b.up_row >= 0 && (w.integer || p.explicit_bounds)) {
    double lo = b.lo, up = b.up;
    if (w.integer) {
      lo = round_lower_integer(lo, s.tol);
      up = round_upper_integer(up, s.tol);
    }
    feasible = !(lo - up > s.tol.feasibility);
  }
  if (feasible && b.lo_row >= 0) {
    feasible = prop_apply_side(s, p, col, false, b.lo, b.lo_row, w, t);
  }
  if (feasible && b.up_row >= 0 && w.live) {
    feasible = prop_apply_side(s, p, col, true, b.up, b.up_row, w, t);
  }
  if (!feasible) { atomic_max(&s.status->infeasible_col_key, no_index - col); }
  return col_end(s, p, col, w);
}

// The rows of a column whose bounds a step changed: marks for the fold, list masks, and for a
// fixed column the free sizes and singleton counts (set_col_bound and fix_col of state_ops.cpp
// without the activities). Lane l of `lanes` over the n slots of the column.
GPRS_HD inline void walk_changed_column(const state_view_t& s,
                                        int32_t col,
                                        uint32_t flags,
                                        int32_t l,
                                        int32_t lanes,
                                        int32_t n,
                                        tally_t& t)
{
  int64_t begin = s.csc.start[col];
  bool size_one = s.csc.size[col] == 1;
  for (int32_t k = l; k < n; k += lanes) {
    int64_t slot = begin + k;
    int32_t row  = s.csc.index[slot];
    if (row == dead_index || !s.row_alive[row]) { continue; }
    double a      = s.csc.value[slot];
    uint32_t mask = dirty_bit;
    if (flags & ch_lower) {
      bool propagates = a > 0 ? s.row_upper[row] < inf : s.row_lower[row] > -inf;
      propagates      = propagates || GPRS_STEPS_WRONG == 4;
      mask |= propagates ? (uint32_t)row_event::activity : (uint32_t)row_event::activity_unread;
    }
    if (flags & ch_upper) {
      bool propagates = a > 0 ? s.row_lower[row] > -inf : s.row_upper[row] < inf;
      propagates      = propagates || GPRS_STEPS_WRONG == 4;
      mask |= propagates ? (uint32_t)row_event::activity : (uint32_t)row_event::activity_unread;
    }
    if (flags & ch_fixed) {
      mask |= (uint32_t)row_event::entries;
      atomic_add(&s.row_free_size[row], -1);
      if (size_one) { atomic_add(&s.row_singletons[row], -1); }
    }
    uint32_t set = mask & ~atomic_or(&s.row_mask[row], mask);
    if (set == 0) { continue; }
    if (set & dirty_bit) { ++t.dirty[row_class(s.csr.used[row], s.csr.size[row])]; }
    for (int list = 0; list < row_list::count; ++list) {
      t.row_new[list] += (set >> list) & 1;
    }
  }
}

// ---- Kernels over thread groups. A functor F gives
//   length(line)                          slots of the line
//   init(acc)                             the neutral accumulator of a lane
//   gather(line, pos, l, lanes, n, acc)   lane l of `lanes` over the n slots
//   merge(a, b)                           a = a (+) b, the tree lane[l] (+)= lane[l + off]
//   finish(line, pos, acc, res)           by lane 0, with the merged accumulator
//   post(line, pos, l, lanes, n, res)     every lane again, with the result of finish
//   lane_order                            the result depends on the lanes (the fold): the
//                                         functor cannot run with one thread per line
//   active(line)                          false when the functor has nothing to do for the line
//                                         (a block of a long line then ends at once)
// Every call gets `sink`, the status record that its counts go to: the record of the step on
// the host, a record of the block on the device, which the block adds to the record of the step
// once at its end. Otherwise every thread would add to the same few words of device memory.
// pos is the position of the line in the list that the kernel runs over. ----

// Marks the columns that the listed rows of a propagation step can give a candidate (column-
// driven form), marks the rows as rows of the step and takes them off the list.
struct prop_touch_f {
  state_view_t s;
  step_params_t p;
  struct acc_t {
    int32_t unused;
  };
  struct res_t {
    int32_t unused;
  };
  static constexpr bool has_reduce = false;
  static constexpr bool has_post   = false;
  static constexpr bool lane_order = false;

  GPRS_HD int32_t length(int32_t row) const { return s.csr.used[row]; }
  GPRS_HD bool active(int32_t) const { return true; }
  GPRS_HD void init(acc_t&) const {}
  GPRS_HD static void merge(acc_t&, const acc_t&) {}
  GPRS_HD void finish(int32_t, int64_t, const acc_t&, res_t&, step_status_t*) const {}
  GPRS_HD void post(int32_t, int64_t, int32_t, int32_t, int32_t, const res_t&, step_status_t*) const
  {
  }

  GPRS_HD void gather(
    int32_t row, int64_t, int32_t l, int32_t lanes, int32_t n, acc_t&, step_status_t* sink) const
  {
    bool alive = s.row_alive[row];
    if (l == 0) {
      s.row_mask[row] &= ~p.list_bit;
      if (alive) {
        tally_t t;
        t.clear();
        s.row_step[row] = step_word(p.step, 1);
        ++t.live;
        t.listed_entries += s.csr.size[row];
        t.work += 8 + s.csr.size[row];
        t.work_today += prop_row_work_today(s, row);
        t.flush(sink);
      }
    }
    if (alive) {
      bool open = false;
      for (int side_index = 0; side_index < 2; ++side_index) {
        double side = side_index == 0 ? s.row_upper[row] : s.row_lower[row];
        if (std::isinf(side) || std::fabs(side) * s.tol.side_error > s.tol.feasibility) {
          continue;
        }
        open = open || (side_index == 0 ? s.min_act : s.max_act).inf_count[row] <= 1;
      }
      int64_t begin = s.csr.start[row];
      for (int32_t k = l; open && k < n; k += lanes) {
        int32_t col = s.csr.index[begin + k];
        if (col == dead_index || s.col_status[col] != 0) { continue; }
        if (atomic_exch(&s.col_touch[col], p.step) != p.step) {
          atomic_add64(&sink->touched_class[line_class(s.csc.used[col])], 1);
          atomic_add64(&sink->touched_entries, s.csc.used[col]);
        }
      }
    }
  }
};

// The candidates of the rows of the step for one column, their reduction, the new bounds and
// records of the column, and the marks of its rows (column-driven form). With `sweep` the
// kernel runs over all columns, after prop_clear_f, and no column is marked beforehand.
struct prop_col_f {
  state_view_t s;
  step_params_t p;
  int32_t sweep;
  using acc_t = best_t;
  struct res_t {
    uint32_t flags;
  };
  static constexpr bool has_reduce = true;
  static constexpr bool has_post   = true;
  static constexpr bool lane_order = false;

  GPRS_HD int32_t length(int32_t col) const { return s.csc.used[col]; }
  GPRS_HD bool active(int32_t) const { return true; }
  GPRS_HD void init(acc_t& acc) const { best_init(acc); }
  GPRS_HD static void merge(acc_t& a, const acc_t& b) { best_merge(a, b); }

  // Not the list bit of the row: this kernel sets that bit again for the rows of a changed
  // column.
  GPRS_HD bool row_in_step(int32_t row) const { return s.row_step[row] == step_word(p.step, 1); }

  GPRS_HD void gather(int32_t col,
                      int64_t,
                      int32_t l,
                      int32_t lanes,
                      int32_t n,
                      acc_t& acc,
                      step_status_t* sink) const
  {
    if (s.col_status[col] != 0 || (!sweep && s.col_touch[col] != p.step)) { return; }
    double lower  = s.col_lower[col];
    double upper  = s.col_upper[col];
    bool integer  = s.col_type[col] == 1;
    int64_t begin = s.csc.start[col];
    int64_t stale = 0;
    for (int32_t k = l; k < n; k += lanes) {
      int64_t slot = begin + k;
      int32_t row  = s.csc.index[slot];
      if (row == dead_index || !row_in_step(row)) { continue; }
      double a     = s.csc.value[slot];
      int32_t rank = (int32_t)(s.csc.twin[slot] - s.csr.start[row]);
      for (int side_index = 0; side_index < 2; ++side_index) {
        bool upper_side = side_index == 0;
        double bound = 0., raw = 0.;
        bool guarded = false;
        if (prop_candidate(
              s, p, row, a, rank, upper_side, lower, upper, integer, bound, raw, guarded)) {
          if ((a > 0) == upper_side) {
            best_upper(acc, bound, row);
          } else {
            best_lower(acc, bound, row);
          }
        }
        if (guarded && !(upper_side ? s.min_act : s.max_act).fresh[row]) { ++stale; }
      }
    }
    if (stale != 0) { atomic_add64(&sink->refresh, stale); }
  }

  GPRS_HD void finish(int32_t col, int64_t, const acc_t& acc, res_t& res, step_status_t* sink) const
  {
    res.flags = 0;
    if (acc.lo_row < 0 && acc.up_row < 0) { return; }
    tally_t t;
    t.clear();
    res.flags = prop_apply(s, p, col, acc, t) & (ch_lower | ch_upper | ch_fixed);
    t.flush(sink);
  }

  GPRS_HD void post(int32_t col,
                    int64_t,
                    int32_t l,
                    int32_t lanes,
                    int32_t n,
                    const res_t& res,
                    step_status_t* sink) const
  {
    if (res.flags == 0) { return; }
    tally_t t;
    t.clear();
    walk_changed_column(s, col, res.flags, l, lanes, n, t);
    t.flush(sink);
  }
};

// One thread per row, all rows: before a sweep, takes the rows of the step off the list, marks
// the live ones as rows of the step and counts them.
struct prop_clear_f {
  state_view_t s;
  step_params_t p;

  GPRS_HD void operator()(int64_t row, step_status_t* sink) const
  {
    uint32_t mask = s.row_mask[row];
    if (!(mask & p.list_bit)) { return; }
    s.row_mask[row] = mask & ~p.list_bit;
    if (!s.row_alive[row]) { return; }
    s.row_step[row] = step_word(p.step, 1);
    // Four counts per row, added one by one: no tally in a thread per row of the model.
    atomic_add64(&sink->live, 1);
    atomic_add64(&sink->listed_entries, s.csr.size[row]);
    atomic_add64(&sink->work, 8 + s.csr.size[row]);
    atomic_add64(&sink->work_today, prop_row_work_today(s, (int32_t)row));
  }
};

// Row-driven form: the candidates of the listed rows into a buffer, two slots per slot of a
// row (upper side, lower side). A slot without a candidate gets the key `invalid`.
struct prop_row_cand_f {
  state_view_t s;
  step_params_t p;
  const int64_t* offset;
  uint32_t* key;
  double* val;
  int32_t* src;
  double* raw;  // may be null
  uint32_t invalid;
  struct acc_t {
    int32_t unused;
  };
  struct res_t {
    int32_t unused;
  };
  static constexpr bool has_reduce = false;
  static constexpr bool has_post   = false;
  static constexpr bool lane_order = false;

  GPRS_HD int32_t length(int32_t row) const { return s.csr.used[row]; }
  GPRS_HD bool active(int32_t) const { return true; }
  GPRS_HD void init(acc_t&) const {}
  GPRS_HD static void merge(acc_t&, const acc_t&) {}
  GPRS_HD void finish(int32_t, int64_t, const acc_t&, res_t&, step_status_t*) const {}
  GPRS_HD void post(int32_t, int64_t, int32_t, int32_t, int32_t, const res_t&, step_status_t*) const
  {
  }

  GPRS_HD void gather(int32_t row,
                      int64_t pos,
                      int32_t l,
                      int32_t lanes,
                      int32_t n,
                      acc_t&,
                      step_status_t* sink) const
  {
    bool alive = s.row_alive[row];
    if (l == 0) {
      s.row_mask[row] &= ~p.list_bit;
      if (alive) {
        tally_t t;
        t.clear();
        ++t.live;
        t.listed_entries += s.csr.size[row];
        t.work += 8 + s.csr.size[row];
        t.work_today += prop_row_work_today(s, row);
        t.flush(sink);
      }
    }
    // A dead row of the list has no candidate slot.
    if (!alive) { return; }
    int64_t begin = s.csr.start[row];
    int64_t base  = offset[pos];
    for (int32_t k = l; k < n; k += lanes) {
      int32_t col = s.csr.index[begin + k];
      bool usable = alive && col != dead_index && s.col_status[col] == 0;
      double a    = s.csr.value[begin + k];
      for (int side_index = 0; side_index < 2; ++side_index) {
        bool upper_side  = side_index == 0;
        uint32_t out_key = invalid;
        double bound = 0., quotient = 0.;
        if (usable) {
          bool guarded = false;
          if (prop_candidate(s,
                             p,
                             row,
                             a,
                             k,
                             upper_side,
                             s.col_lower[col],
                             s.col_upper[col],
                             s.col_type[col] == 1,
                             bound,
                             quotient,
                             guarded)) {
            out_key = 2u * (uint32_t)col + ((a > 0) == upper_side);
          }
          if (guarded && !(upper_side ? s.min_act : s.max_act).fresh[row]) {
            atomic_add64(&sink->refresh, 1);
          }
        }
        int64_t at = base + 2 * (int64_t)k + side_index;
        key[at]    = out_key;
        val[at]    = bound;
        src[at]    = row;
        if (raw) { raw[at] = quotient; }
      }
    }
  }
};

// Row-driven form, after the stable sort of the candidates by key (2 * column + is_upper): one
// thread per sorted position; the first position of a column reduces the candidates of the
// column, applies them and walks the column.
struct prop_head_f {
  state_view_t s;
  step_params_t p;
  const uint32_t* skey;
  const uint32_t* perm;
  const double* val;
  const int32_t* src;
  int64_t n;
  uint32_t invalid;

  GPRS_HD void operator()(int64_t i, step_status_t* sink) const
  {
    uint32_t first = skey[i];
    if (first >= invalid) { return; }
    uint32_t col = first >> 1;
    if (i > 0 && (skey[i - 1] >> 1) == col) { return; }
    best_t acc;
    best_init(acc);
    for (int64_t j = i; j < n; ++j) {
      uint32_t k = skey[j];
      if ((k >> 1) != col) { break; }
      uint32_t at = perm[j];
      if (k & 1) {
        best_upper(acc, val[at], src[at]);
      } else {
        best_lower(acc, val[at], src[at]);
      }
    }
    tally_t t;
    t.clear();
    uint32_t flags = prop_apply(s, p, (int32_t)col, acc, t) & (ch_lower | ch_upper | ch_fixed);
    // A long column is walked by its block afterwards (prop_walk_f).
    if (flags != 0 && s.csc.used[col] <= max_light_row) {
      walk_changed_column(s, (int32_t)col, flags, 0, 1, s.csc.used[col], t);
    }
    t.flush(sink);
  }
};

// Row-driven form: the rows of the columns of more than 64 slots whose bounds prop_head_f
// changed, by one block per such column of the model.
struct prop_walk_f {
  state_view_t s;
  step_params_t p;
  struct acc_t {
    int32_t unused;
  };
  struct res_t {
    int32_t unused;
  };
  static constexpr bool has_reduce = false;
  static constexpr bool has_post   = false;
  static constexpr bool lane_order = false;

  GPRS_HD int32_t length(int32_t col) const { return s.csc.used[col]; }
  GPRS_HD bool active(int32_t col) const
  {
    uint32_t word = s.col_step[col];
    return (word >> 8) == (uint32_t)p.step && (word & (ch_lower | ch_upper | ch_fixed)) != 0;
  }
  GPRS_HD void init(acc_t&) const {}
  GPRS_HD static void merge(acc_t&, const acc_t&) {}
  GPRS_HD void finish(int32_t, int64_t, const acc_t&, res_t&, step_status_t*) const {}
  GPRS_HD void post(int32_t, int64_t, int32_t, int32_t, int32_t, const res_t&, step_status_t*) const
  {
  }

  GPRS_HD void gather(
    int32_t col, int64_t, int32_t l, int32_t lanes, int32_t n, acc_t&, step_status_t* sink) const
  {
    uint32_t word = s.col_step[col];
    if ((word >> 8) != (uint32_t)p.step || (word & (ch_lower | ch_upper | ch_fixed)) == 0) {
      return;
    }
    tally_t t;
    t.clear();
    walk_changed_column(s, col, word & (ch_lower | ch_upper | ch_fixed), l, lanes, n, t);
    t.flush(sink);
  }
};

// ---- The fold of the marked rows ----

struct fold_acc_t {
  double hi[2];
  double lo[2];
  double max_term[2];
  int64_t inf_rank[2];
  int32_t inf_count[2];
  uint32_t terms[2];
};

// One entry into a lane, both sides: fold_entry of bits_fold.hpp.
GPRS_HD inline void fold_into(
  fold_acc_t& acc, double a, double lower, double upper, int64_t position, const tolerances_t& tol)
{
  bits::fold_side_t min_side, max_side;
  dd_t lane_min{acc.hi[0], acc.lo[0]};
  dd_t lane_max{acc.hi[1], acc.lo[1]};
  min_side.max_term = acc.max_term[0];
  max_side.max_term = acc.max_term[1];
  if (GPRS_STEPS_WRONG == 3) {
    bits::fold_entry(min_side, lane_min, max_side, lane_max, a, upper, lower, position, tol);
  } else {
    bits::fold_entry(min_side, lane_min, max_side, lane_max, a, lower, upper, position, tol);
  }
  acc.hi[0]       = lane_min.hi;
  acc.lo[0]       = lane_min.lo;
  acc.hi[1]       = lane_max.hi;
  acc.lo[1]       = lane_max.lo;
  acc.max_term[0] = min_side.max_term;
  acc.max_term[1] = max_side.max_term;
  acc.inf_rank[0] += min_side.inf_rank;
  acc.inf_rank[1] += max_side.inf_rank;
  acc.inf_count[0] += min_side.inf_count;
  acc.inf_count[1] += max_side.inf_count;
  acc.terms[0] += min_side.terms;
  acc.terms[1] += max_side.terms;
}

struct fold_f {
  state_view_t s;
  using acc_t = fold_acc_t;
  struct res_t {
    int32_t unused;
  };
  static constexpr bool has_reduce = true;
  static constexpr bool has_post   = false;
  static constexpr bool lane_order = true;

  GPRS_HD int32_t length(int32_t row) const { return s.csr.used[row]; }
  GPRS_HD bool active(int32_t) const { return true; }
  // Lanes of the fold of a row with a dead slot (class 7).
  GPRS_HD int32_t serial_lanes(int32_t row) const { return activity_lanes(s.csr.size[row]); }

  GPRS_HD void init(acc_t& acc) const
  {
    for (int side = 0; side < 2; ++side) {
      acc.hi[side]        = 0.;
      acc.lo[side]        = 0.;
      acc.max_term[side]  = 0.;
      acc.inf_rank[side]  = 0;
      acc.inf_count[side] = 0;
      acc.terms[side]     = 0;
    }
  }

  // Without a dead slot the rank of an entry is its slot position.
  GPRS_HD void gather(
    int32_t row, int64_t, int32_t l, int32_t lanes, int32_t n, acc_t& acc, step_status_t*) const
  {
    if (!s.row_alive[row]) { return; }
    int64_t begin = s.csr.start[row];
    for (int32_t k = l; k < n; k += lanes) {
      int32_t col = s.csr.index[begin + k];
      fold_into(acc, s.csr.value[begin + k], s.col_lower[col], s.col_upper[col], k, s.tol);
    }
  }

  // One thread walks the row and deals entry of rank r to lane r mod lanes.
  GPRS_HD void gather_serial(int32_t row, acc_t* lane, int32_t lanes) const
  {
    if (!s.row_alive[row]) { return; }
    int64_t begin = s.csr.start[row];
    int32_t n     = s.csr.used[row];
    int32_t rank  = 0;
    for (int32_t k = 0; k < n; ++k) {
      int32_t col = s.csr.index[begin + k];
      if (col == dead_index) { continue; }
      fold_into(lane[rank & (lanes - 1)],
                s.csr.value[begin + k],
                s.col_lower[col],
                s.col_upper[col],
                k,
                s.tol);
      ++rank;
    }
  }

  GPRS_HD static void merge(acc_t& a, const acc_t& b)
  {
    for (int side = 0; side < 2; ++side) {
      dd_t sum          = dd_add(dd_t{a.hi[side], a.lo[side]}, dd_t{b.hi[side], b.lo[side]});
      a.hi[side]        = sum.hi;
      a.lo[side]        = sum.lo;
      a.max_term[side]  = b.max_term[side] > a.max_term[side] ? b.max_term[side] : a.max_term[side];
      a.inf_rank[side]  = a.inf_rank[side] + b.inf_rank[side];
      a.inf_count[side] = a.inf_count[side] + b.inf_count[side];
      a.terms[side]     = a.terms[side] + b.terms[side];
    }
  }

  GPRS_HD void finish(int32_t row, int64_t, const acc_t& acc, res_t&, step_status_t*) const
  {
    s.row_mask[row] &= ~dirty_bit;
    if (!s.row_alive[row]) { return; }
    for (int side = 0; side < 2; ++side) {
      const act_view_t& act = side == 0 ? s.min_act : s.max_act;
      act.hi[row]           = acc.hi[side];
      act.lo[row]           = acc.lo[side];
      act.max_term[row]     = acc.max_term[side];
      act.inf_count[row]    = (uint16_t)(acc.inf_count[side] > 2 ? 2 : acc.inf_count[side]);
      act.inf_rank[row]     = acc.inf_count[side] == 1 ? (int32_t)acc.inf_rank[side] : -1;
      act.updates[row]      = acc.terms[side];
      act.fresh[row]        = 1;
    }
  }
  GPRS_HD void post(int32_t, int64_t, int32_t, int32_t, int32_t, const res_t&, step_status_t*) const
  {
  }
};

// ---- The row-rule step ----

constexpr uint32_t class_none        = 0;
constexpr uint32_t class_empty       = 1;
constexpr uint32_t class_redundant   = 2;
constexpr uint32_t class_singleton   = 3;
constexpr uint32_t class_forcing_min = 4;
constexpr uint32_t class_forcing_max = 5;
constexpr uint32_t class_infeasible  = 6;

GPRS_HD inline void touch_column(const state_view_t& s, int32_t step, int32_t col, tally_t& t)
{
  if (atomic_exch(&s.col_touch[col], step) != step) {
    ++t.touched[line_class(s.csc.used[col])];
    t.touched_entries += s.csc.used[col];
  }
}

// A row of the step is deleted: its flag, its sizes and activities and what the step counts
// (delete_row of state_ops.cpp for the row itself). Its columns follow in rows_unlink_f.
GPRS_HD inline void delete_row_itself(
  const state_view_t& s, const step_params_t& p, int32_t row, uint32_t kind, tally_t& t)
{
  t.d_live_nnz -= s.csr.size[row];
  t.d_live_rows -= 1;
  ++t.findings;
  ++t.work;
  ++t.deleted;
  s.csr.size[row]       = 0;
  s.row_free_size[row]  = 0;
  s.row_singletons[row] = 0;
  s.row_alive[row]      = 0;
  for (int side = 0; side < 2; ++side) {
    const act_view_t& act = side == 0 ? s.min_act : s.max_act;
    act.hi[row]           = 0.;
    act.lo[row]           = 0.;
    act.max_term[row]     = 0.;
    act.inf_count[row]    = 0;
    act.inf_rank[row]     = -1;
    act.updates[row]      = 0;
    act.fresh[row]        = 1;
  }
  s.row_step[row] = step_word(p.step, kind | cls_deleted);
}

// FIND of the row rules: one thread per listed row gives the row its class with the tests of
// decide_row (rules_rows.cpp) in their order; the class of most rows needs no scan. A singleton
// row stores its candidates, and the columns of a singleton or forcing row are marked.
struct rows_classify_f {
  state_view_t s;
  step_params_t p;
  const int32_t* list;

  GPRS_HD uint32_t decide(int32_t row, tally_t& t) const
  {
    constexpr double bound_rounding_units   = 4.;
    constexpr double forcing_rounding_units = 8.;
    const tolerances_t& tol                 = s.tol;
    int64_t begin                           = s.csr.start[row];
    int32_t used                            = s.csr.used[row];
    t.work_today += 8;
    if (s.row_free_size[row] == 0) {
      dd_t constant;
      for (int32_t k = 0; k < used; ++k) {
        int32_t col = s.csr.index[begin + k];
        if (col == dead_index) { continue; }
        dd_add_product(constant, s.csr.value[begin + k], s.col_lower[col]);
      }
      t.work_today += used;
      double value = dd_value(constant);
      if (value > s.row_upper[row] + tol.feasibility ||
          value < s.row_lower[row] - tol.feasibility) {
        return class_infeasible;
      }
      return class_empty;
    }
    double min_error = activity_error(s.min_act.updates[row], s.min_act.max_term[row]);
    double max_error = activity_error(s.max_act.updates[row], s.max_act.max_term[row]);
    double limit     = tol.zero * tol.feasibility;
    if ((min_error > limit && !s.min_act.fresh[row]) ||
        (max_error > limit && !s.max_act.fresh[row])) {
      ++t.refresh;
    }
    double lower    = s.row_lower[row];
    double upper    = s.row_upper[row];
    double feas     = tol.feasibility;
    bool min_finite = s.min_act.inf_count[row] == 0;
    bool max_finite = s.max_act.inf_count[row] == 0;
    dd_t min_sum{s.min_act.hi[row], s.min_act.lo[row]};
    dd_t max_sum{s.max_act.hi[row], s.max_act.lo[row]};
    double upper_gap = upper < inf && min_finite ? dd_residual(upper, min_sum) : inf;
    double lower_gap = lower > -inf && max_finite ? dd_residual(lower, max_sum) : -inf;
    if (upper_gap < -(feas + min_error) || lower_gap > feas + max_error) {
      return class_infeasible;
    }
    bool upper_redundant =
      upper == inf || (max_finite && dd_residual(upper, max_sum) >= max_error - feas);
    bool lower_redundant =
      lower == -inf || (min_finite && dd_residual(lower, min_sum) <= feas - min_error);
    if (upper_redundant && lower_redundant) { return class_redundant; }

    if (s.row_free_size[row] == 1) {
      dd_t fixed_terms;
      int32_t free_at = -1;
      for (int32_t k = 0; k < used; ++k) {
        int32_t j = s.csr.index[begin + k];
        if (j == dead_index) { continue; }
        if (s.col_status[j] == 0) {
          free_at = k;
        } else {
          dd_add_product(fixed_terms, s.csr.value[begin + k], s.col_lower[j]);
        }
      }
      t.work_today += used;
      int32_t col = s.csr.index[begin + free_at];
      double a    = s.csr.value[begin + free_at];
      double lo = -inf, up = inf;
      if (lower > -inf) { (a > 0 ? lo : up) = dd_residual(lower, fixed_terms) / a; }
      if (upper < inf) { (a > 0 ? up : lo) = dd_residual(upper, fixed_terms) / a; }
      bool integer = s.col_type[col] == 1;
      if (integer) {
        if (std::isfinite(lo)) { lo -= bound_rounding_units * rounding_unit * std::fabs(lo); }
        if (std::isfinite(up)) { up += bound_rounding_units * rounding_unit * std::fabs(up); }
      }
      double magnitude = std::fabs(a);
      if (lo > s.col_upper[col] && magnitude * (lo - s.col_upper[col]) <= feas) {
        lo = s.col_upper[col];
      }
      if (up < s.col_lower[col] && magnitude * (s.col_lower[col] - up) <= feas) {
        up = s.col_lower[col];
      }
      if (integer && round_lower_integer(lo, tol) > round_upper_integer(up, tol)) {
        return class_infeasible;
      }
      if (lo == inf || up == -inf || lo - s.col_upper[col] > feas || s.col_lower[col] - up > feas) {
        return class_infeasible;
      }
      s.single_lo[row]  = lo;
      s.single_up[row]  = up;
      s.single_col[row] = col;
      touch_column(s, p.step, col, t);
      ++t.candidates;
      return class_singleton;
    }

    for (int pass = 0; pass < 2; ++pass) {
      bool at_minimum = pass == 0;
      double gap      = at_minimum ? upper_gap : lower_gap;
      double error    = at_minimum ? min_error : max_error;
      if (at_minimum ? !(upper_gap < inf) : !(lower_gap > -inf)) { continue; }
      if (!(std::fabs(gap) + error <= feas)) { continue; }
      double smallest = inf, largest = 0., size = 0.;
      bool continuous = false;
      for (int32_t k = 0; k < used; ++k) {
        int32_t col = s.csr.index[begin + k];
        if (col == dead_index || s.col_status[col] != 0) { continue; }
        double a         = s.csr.value[begin + k];
        double magnitude = std::fabs(a);
        if (magnitude < smallest) { smallest = magnitude; }
        if (magnitude > largest) { largest = magnitude; }
        double value = at_minimum ? min_activity_bound(a, s.col_lower[col], s.col_upper[col])
                                  : max_activity_bound(a, s.col_lower[col], s.col_upper[col]);
        size += std::fabs(a * value);
        continuous = continuous || s.col_type[col] != 1;
      }
      t.work_today += used;
      double tolerance = feas * smallest / (largest > 1. ? largest : 1.);
      if (!(std::fabs(gap) + error <= tolerance)) { continue; }
      double slack = at_minimum ? gap : -gap;
      if (continuous && slack > error + forcing_rounding_units * rounding_unit * size) { continue; }
      for (int32_t k = 0; k < used; ++k) {
        int32_t col = s.csr.index[begin + k];
        if (col == dead_index || s.col_status[col] != 0) { continue; }
        touch_column(s, p.step, col, t);
        ++t.candidates;
      }
      return at_minimum ? class_forcing_min : class_forcing_max;
    }
    return class_none;
  }

  GPRS_HD void operator()(int64_t i, step_status_t* sink) const
  {
    int32_t row = list[i];
    s.row_mask[row] &= ~p.list_bit;
    if (!s.row_alive[row]) { return; }
    tally_t t;
    t.clear();
    ++t.live;
    t.listed_entries += s.csr.size[row];
    t.work += 8 + s.csr.size[row];
    uint32_t kind = decide(row, t);
    if (kind == class_empty || kind == class_redundant) {
      // Phase 1 of APPLY for the row itself: nothing of this kernel reads another row.
      delete_row_itself(s, p, row, kind, t);
    } else {
      s.row_step[row] = step_word(p.step, kind);
      if (kind >= class_singleton && kind <= class_forcing_max) { ++t.givers; }
    }
    if (kind == class_infeasible) { atomic_max(&s.status->infeasible_row_key, no_index - row); }
    t.flush(sink);
  }
};

// APPLY of the row rules, the deletions. Phase 1 deletes the empty and the redundant rows:
// rows_classify_f has deleted the row itself, rows_unlink_f takes it out of its columns. Phase
// 3, after the bounds are written: rows_decide_f deletes a row that gave a bound when the
// bounds of its columns are at least as tight as its rounded candidates and lists it again
// otherwise; rows_unlink_f follows. A deletion is the flag of the row and integer changes of
// the locks and sizes of its columns (delete_row of state_ops.cpp without the tombstones).

GPRS_HD inline bool deleted_in_phase(uint32_t word, int32_t step, int32_t phase)
{
  if ((word >> 8) != (uint32_t)step || !(word & cls_deleted)) { return false; }
  uint32_t kind = word & cls_mask;
  return (phase == 1) == (kind == class_empty || kind == class_redundant);
}

// Phase 3: the test of a row that gave a bound, over the thread group of the row.
struct rows_decide_f {
  state_view_t s;
  step_params_t p;
  struct acc_t {
    int32_t ok;
  };
  struct res_t {
    int32_t unused;
  };
  static constexpr bool has_reduce = true;
  static constexpr bool has_post   = false;
  static constexpr bool lane_order = false;

  GPRS_HD int32_t length(int32_t row) const { return s.csr.used[row]; }
  GPRS_HD bool active(int32_t row) const
  {
    uint32_t word = s.row_step[row];
    uint32_t kind = word & 0xff;
    return (word >> 8) == (uint32_t)p.step && kind >= class_singleton && kind <= class_forcing_max;
  }
  GPRS_HD void init(acc_t& acc) const { acc.ok = 1; }
  GPRS_HD static void merge(acc_t& a, const acc_t& b) { a.ok = a.ok & b.ok; }
  GPRS_HD void post(int32_t, int64_t, int32_t, int32_t, int32_t, const res_t&, step_status_t*) const
  {
  }

  GPRS_HD void gather(
    int32_t row, int64_t, int32_t l, int32_t lanes, int32_t n, acc_t& acc, step_status_t*) const
  {
    if (!active(row)) { return; }
    const tolerances_t& tol = s.tol;
    uint32_t kind           = s.row_step[row] & 0xff;
    if (kind == class_singleton) {
      if (l != 0) { return; }
      int32_t col = s.single_col[row];
      double lo = s.single_lo[row], up = s.single_up[row];
      if (s.col_type[col] == 1) {
        lo = round_lower_integer(lo, tol);
        up = round_upper_integer(up, tol);
      }
      acc.ok = lo <= s.col_lower[col] && up >= s.col_upper[col];
      return;
    }
    bool at_minimum = kind == class_forcing_min;
    int64_t begin   = s.csr.start[row];
    bool all        = true;
    for (int32_t k = l; k < n; k += lanes) {
      int32_t col = s.csr.index[begin + k];
      if (col == dead_index) { continue; }
      // The columns that were live when the row was tested, with their bounds of then.
      bool in_step = (s.col_step[col] >> 8) == (uint32_t)p.step;
      if (s.col_status[col] != 0 && !(in_step && (s.col_step[col] & ch_fixed))) { continue; }
      double lower = in_step ? s.old_lower[col] : s.col_lower[col];
      double upper = in_step ? s.old_upper[col] : s.col_upper[col];
      double a     = s.csr.value[begin + k];
      double value =
        at_minimum ? min_activity_bound(a, lower, upper) : max_activity_bound(a, lower, upper);
      double lo = value, up = value;
      if (s.col_type[col] == 1) {
        lo = round_lower_integer(lo, tol);
        up = round_upper_integer(up, tol);
      }
      all = all && lo <= s.col_lower[col] && up >= s.col_upper[col];
    }
    acc.ok = all;
  }

  GPRS_HD void finish(int32_t row, int64_t, const acc_t& acc, res_t&, step_status_t* sink) const
  {
    if (!active(row)) { return; }
    tally_t t;
    t.clear();
    if (acc.ok) {
      delete_row_itself(s, p, row, s.row_step[row] & 0xff, t);
    } else {
      ++t.kept;
      uint32_t set = p.list_bit & ~atomic_or(&s.row_mask[row], p.list_bit);
      for (int list_index = 0; list_index < row_list::count; ++list_index) {
        t.row_new[list_index] += (set >> list_index) & 1;
      }
    }
    t.flush(sink);
  }
};

// The entries of the rows that a phase deleted leave their columns: locks, sizes, list masks.
struct rows_unlink_f {
  state_view_t s;
  step_params_t p;
  int32_t phase;
  struct acc_t {
    int32_t unused;
  };
  struct res_t {
    int32_t unused;
  };
  static constexpr bool has_reduce = false;
  static constexpr bool has_post   = false;
  static constexpr bool lane_order = false;

  GPRS_HD int32_t length(int32_t row) const { return s.csr.used[row]; }
  GPRS_HD bool active(int32_t row) const
  {
    return deleted_in_phase(s.row_step[row], p.step, phase);
  }
  GPRS_HD void init(acc_t&) const {}
  GPRS_HD static void merge(acc_t&, const acc_t&) {}
  GPRS_HD void finish(int32_t, int64_t, const acc_t&, res_t&, step_status_t*) const {}
  GPRS_HD void post(int32_t, int64_t, int32_t, int32_t, int32_t, const res_t&, step_status_t*) const
  {
  }

  GPRS_HD void gather(
    int32_t row, int64_t, int32_t l, int32_t lanes, int32_t n, acc_t&, step_status_t* sink) const
  {
    if (!active(row)) { return; }
    long long fixed      = 0;
    int32_t lower_finite = s.row_lower[row] > -inf;
    int32_t upper_finite = s.row_upper[row] < inf;
    int64_t begin        = s.csr.start[row];
    for (int32_t k = l; k < n; k += lanes) {
      int32_t col = s.csr.index[begin + k];
      if (col == dead_index) { continue; }
      bool positive = s.csr.value[begin + k] > 0;
      int32_t up    = positive ? upper_finite : lower_finite;
      int32_t down  = positive ? lower_finite : upper_finite;
      if (up != 0) { atomic_add(&s.up_locks[col], -up); }
      if (down != 0) { atomic_add(&s.down_locks[col], -down); }
      int32_t size = atomic_add(&s.csc.size[col], -1) - 1;
      if (s.col_status[col] == 1) {
        ++fixed;
        continue;
      }
      uint32_t events = (uint32_t)col_event::locks;
      if (s.col_status[col] == 0 && s.csc.used[col] - size > size) {
        events |= (uint32_t)col_event::sparse;
      }
      uint32_t set = events & ~atomic_or(&s.col_mask[col], events);
      if (set != 0) { count_new_bits(sink->col_list_new, set, col_list::count); }
    }
    if (fixed != 0) { atomic_add64(&sink->d_fixed_nnz, -fixed); }
  }
};

// After a deletion phase: a live column that is left with one live entry is a singleton column
// of the row of that entry (note_singleton of state_ops.cpp). The thread groups of the rows
// that the phase deleted look at their columns; one of the threads that see a column takes it.
struct rows_event_f {
  state_view_t s;
  step_params_t p;
  int32_t phase;
  struct acc_t {
    int32_t unused;
  };
  struct res_t {
    int32_t unused;
  };
  static constexpr bool has_reduce = false;
  static constexpr bool has_post   = false;
  static constexpr bool lane_order = false;

  GPRS_HD int32_t length(int32_t row) const { return s.csr.used[row]; }
  GPRS_HD bool active(int32_t row) const
  {
    return deleted_in_phase(s.row_step[row], p.step, phase);
  }
  GPRS_HD void init(acc_t&) const {}
  GPRS_HD static void merge(acc_t&, const acc_t&) {}
  GPRS_HD void finish(int32_t, int64_t, const acc_t&, res_t&, step_status_t*) const {}
  GPRS_HD void post(int32_t, int64_t, int32_t, int32_t, int32_t, const res_t&, step_status_t*) const
  {
  }

  GPRS_HD void gather(
    int32_t row, int64_t, int32_t l, int32_t lanes, int32_t n, acc_t&, step_status_t* sink) const
  {
    if (!active(row)) { return; }
    int32_t claim = 4 * p.step + phase;
    int64_t begin = s.csr.start[row];
    for (int32_t k = l; k < n; k += lanes) {
      int32_t col = s.csr.index[begin + k];
      if (col == dead_index || s.col_status[col] != 0 || s.csc.size[col] != 1) { continue; }
      if (GPRS_STEPS_WRONG == 5) { continue; }
      if (atomic_exch(&s.col_evt[col], claim) == claim) { continue; }
      int64_t col_begin = s.csc.start[col];
      int32_t col_used  = s.csc.used[col];
      for (int32_t q = 0; q < col_used; ++q) {
        int32_t other = s.csc.index[col_begin + q];
        if (other == dead_index || !s.row_alive[other]) { continue; }
        atomic_add(&s.row_singletons[other], 1);
        uint32_t event = (uint32_t)row_event::singleton;
        uint32_t set   = event & ~atomic_or(&s.row_mask[other], event);
        if (set != 0) { count_new_bits(sink->row_list_new, set, row_list::count); }
        break;
      }
    }
  }
};

// SELECT and APPLY of the row rules for one column: the candidates of its singleton and forcing
// rows, each rounded first (AM-2), reduced under (value, source row); the crossing rule
// (AM-1); the bounds; the marks of its rows.
struct rows_col_f {
  state_view_t s;
  step_params_t p;
  using acc_t = best_t;
  struct res_t {
    uint32_t flags;
  };
  static constexpr bool has_reduce = true;
  static constexpr bool has_post   = true;
  static constexpr bool lane_order = false;

  GPRS_HD int32_t length(int32_t col) const { return s.csc.used[col]; }
  GPRS_HD bool active(int32_t col) const { return s.col_touch[col] == p.step; }
  GPRS_HD void init(acc_t& acc) const
  {
    acc.lo     = -inf;
    acc.up     = inf;
    acc.lo_row = no_index;
    acc.up_row = no_index;
  }
  // The larger lower and the smaller upper value; of equal values the one of the smaller row.
  GPRS_HD static void merge(acc_t& a, const acc_t& b)
  {
    if (b.lo > a.lo ||
        (b.lo == a.lo && (GPRS_STEPS_WRONG == 1 ? b.lo_row > a.lo_row : b.lo_row < a.lo_row))) {
      a.lo     = b.lo;
      a.lo_row = b.lo_row;
    }
    if (b.up < a.up || (b.up == a.up && b.up_row < a.up_row)) {
      a.up     = b.up;
      a.up_row = b.up_row;
    }
  }

  GPRS_HD void gather(
    int32_t col, int64_t, int32_t l, int32_t lanes, int32_t n, acc_t& acc, step_status_t*) const
  {
    if (s.col_status[col] != 0 || s.col_touch[col] != p.step) { return; }
    double lower  = s.col_lower[col];
    double upper  = s.col_upper[col];
    bool integer  = s.col_type[col] == 1;
    int64_t begin = s.csc.start[col];
    for (int32_t k = l; k < n; k += lanes) {
      int64_t slot = begin + k;
      int32_t row  = s.csc.index[slot];
      if (row == dead_index) { continue; }
      uint32_t word = s.row_step[row];
      if ((word >> 8) != (uint32_t)p.step) { continue; }
      uint32_t kind = word & 0xff;
      acc_t one;
      one.lo_row = row;
      one.up_row = row;
      if (kind == class_singleton) {
        one.lo = s.single_lo[row];
        one.up = s.single_up[row];
      } else if (kind == class_forcing_min || kind == class_forcing_max) {
        double a = s.csc.value[slot];
        one.lo   = kind == class_forcing_min ? min_activity_bound(a, lower, upper)
                                             : max_activity_bound(a, lower, upper);
        one.up   = one.lo;
      } else {
        continue;
      }
      if (integer && p.round_first) {
        one.lo = round_lower_integer(one.lo, s.tol);
        one.up = round_upper_integer(one.up, s.tol);
      }
      merge(acc, one);
    }
  }

  GPRS_HD void finish(int32_t col, int64_t, const acc_t& acc, res_t& res, step_status_t* sink) const
  {
    res.flags = 0;
    if (acc.lo_row == no_index) { return; }
    tally_t t;
    t.clear();
    s.red_lower[col] = acc.lo;
    s.red_upper[col] = acc.up;
    col_work_t w;
    col_begin(s, col, w);
    double lo = acc.lo, up = acc.up;
    if (w.integer && !p.round_first) {
      lo = round_lower_integer(lo, s.tol);
      up = round_upper_integer(up, s.tol);
    }
    bool feasible = true;
    if (lo - up > s.tol.feasibility) {
      if (p.am1) {
        ++t.crossings;
      } else {
        feasible = false;
      }
    }
    if (lo > up) { lo = up; }
    s.app_lower[col] = lo;
    s.app_upper[col] = up;
    if (feasible && lo > -inf) { feasible = tighten(s, col, false, lo, w, t); }
    if (feasible && up < inf && w.live) { feasible = tighten(s, col, true, up, w, t); }
    if (!feasible) { atomic_max(&s.status->infeasible_col_key, no_index - col); }
    res.flags = col_end(s, p, col, w) & (ch_lower | ch_upper | ch_fixed);
    t.flush(sink);
  }

  GPRS_HD void post(int32_t col,
                    int64_t,
                    int32_t l,
                    int32_t lanes,
                    int32_t n,
                    const res_t& res,
                    step_status_t* sink) const
  {
    if (res.flags == 0) { return; }
    tally_t t;
    t.clear();
    walk_changed_column(s, col, res.flags, l, lanes, n, t);
    t.flush(sink);
  }
};

}  // namespace dsteps
}  // namespace gprs
