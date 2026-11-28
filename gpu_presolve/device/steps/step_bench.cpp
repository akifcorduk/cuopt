/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Device steps against the host batch prototype (Stage 1 GPU plan, milestone M0, AM-33 (a)).
// Scratch tool of the milestone.
//
//   step_bench <file.step> [--reps <n>] [--host-reps <n>] [--profile-reps <n>]
//              [--small-lines <n>]
//              [--forms <form,...>] [--emulate] [--interleave] [--no-device] [--fresh]
//              [--handover <reps>] [--mocks <reps>] [--json <file>]
//
// Reads a step file of the batch prototype (gprs/step_dump.hpp): the state before one step of
// the row rules or of bound propagation, the list of the step and what the host did. Then
//   1. runs the step with the host engine (the replay of the step file) and keeps its result;
//   2. runs the same step in every form of the device executor (propagation: prop_cols,
//      prop_sweep, prop_rows; row rules: rows_cols, rows_sweep) and compares every output
//      array with the host's, bit for bit, then the fold of the marked rows with the host's
//      fold of the same rows;
//   3. times the host step and the device steps (--reps, default 30).
// --emulate runs the device algorithm as a host loop as well (steps_host_exec.hpp); a build
// without CUDA (GPRS_STEPS_NO_DEVICE) has only that. --interleave makes the host loop play the
// phases of a group kernel over all groups.
// --small-lines (default 4096, 0 for off): every form is run a second time, named
// <form>/one, in which a list of at most that many lines takes one launch with one thread per
// line instead of one launch per class of lines.
// --fresh sums every activity of the dumped state from scratch before the step, as the plan's
// state without history has it, and runs host and device on that state; the arrays of the step
// file that record the host's intermediate results are then not compared.
// Exit code 0 when every compared array agrees, 1 on a difference, 2 on a usage or read error.

#include "steps_host_exec.hpp"
#ifndef GPRS_STEPS_NO_DEVICE
#include "steps_device.hpp"
#else
#include "steps_device.hpp"
#endif

#include <gprs/batch_proto.hpp>
#include <gprs/presolve.hpp>
#include <gprs/step_dump.hpp>

#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace gprs;
using namespace gprs::dsteps;

struct checks_t {
  struct item_t {
    std::string name;
    int64_t compared;
    int64_t differing;
    bool informative;
  };
  std::vector<item_t> items;

  void add(const std::string& name, int64_t compared, int64_t differing)
  {
    items.push_back({name, compared, differing, false});
  }
  // Reported, and no failure.
  void note(const std::string& name, int64_t compared, int64_t value)
  {
    items.push_back({name, compared, value, true});
  }
  int64_t failures() const
  {
    int64_t n = 0;
    for (const item_t& it : items) {
      if (!it.informative && it.differing != 0) { ++n; }
    }
    return n;
  }
  int64_t arrays() const
  {
    int64_t n = 0;
    for (const item_t& it : items) {
      n += !it.informative;
    }
    return n;
  }
};

template <typename T>
int64_t bits_differ(const T* a, const T* b, size_t n)
{
  int64_t bad = 0;
  for (size_t i = 0; i < n; ++i) {
    bad += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  }
  return bad;
}

template <typename T>
void check_vec(checks_t& c,
               const std::string& name,
               const std::vector<T>& a,
               const std::vector<T>& b)
{
  if (a.size() != b.size()) {
    c.add(name + " (length)", 1, 1);
    return;
  }
  c.add(name, a.size(), bits_differ(a.data(), b.data(), a.size()));
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

// What the host did with the step.
struct host_ref_t {
  const step_dump::file_t* file = nullptr;
  bool use_file                 = true;  // the file records the run that `after` is the result of
  int family                    = 0;
  const state_t* before         = nullptr;
  state_t* after                = nullptr;
  rule_result_t result;
  int64_t work = 0;
  std::vector<int32_t> list;
};

// Rows that are alive after the step and hold a live entry in a column whose bound changed.
std::vector<uint8_t> expected_dirty(const host_ref_t& h)
{
  const state_t& b = *h.before;
  const state_t& a = *h.after;
  std::vector<uint8_t> dirty(b.nrows, 0);
  for (int32_t col = 0; col < b.ncols; ++col) {
    if (same_bits(b.col_lower[col], a.col_lower[col]) &&
        same_bits(b.col_upper[col], a.col_upper[col])) {
      continue;
    }
    for (int64_t p = b.csc.begin(col); p < b.csc.end(col); ++p) {
      int32_t row = b.csc.index[p];
      if (row != dead_index && a.row_alive[row]) { dirty[row] = 1; }
    }
  }
  return dirty;
}

void compare_step(const host_ref_t& h,
                  const image_t& before,
                  const image_t& d,
                  const step_status_t& s,
                  const step_params_t& p,
                  checks_t& c)
{
  const state_t& b0 = *h.before;
  const state_t& a  = *h.after;
  int32_t nrows = b0.nrows, ncols = b0.ncols;
  bool host_infeasible = h.result.outcome != rule_outcome_t::ok;
  bool dev_infeasible  = s.infeasible_row_key != 0 || s.infeasible_col_key != 0;
  c.add("status/outcome", 1, host_infeasible != dev_infeasible);
  c.note("rows that today's engine sums again inside the step", 1, (int64_t)s.refresh);
  if (host_infeasible) { return; }

  check_vec(c, "col_lower", d.col_lower, a.col_lower);
  check_vec(c, "col_upper", d.col_upper, a.col_upper);
  int64_t bad = 0;
  for (int32_t j = 0; j < ncols; ++j) {
    bad += d.col_status[j] != (uint8_t)a.col_status[j];
  }
  c.add("col_status", ncols, bad);
  check_vec(c, "implied_lower", d.implied_lower, a.implied_lower);
  check_vec(c, "implied_upper", d.implied_upper, a.implied_upper);
  check_vec(c, "implied_lower_row", d.implied_lower_row, a.implied_lower_row);
  check_vec(c, "implied_upper_row", d.implied_upper_row, a.implied_upper_row);
  check_vec(c, "implied_lower_version", d.implied_lower_version, a.implied_lower_version);
  check_vec(c, "implied_upper_version", d.implied_upper_version, a.implied_upper_version);
  check_vec(c, "row_alive", d.row_alive, a.row_alive);
  check_vec(c, "row_free_size", d.row_free_size, a.row_free_size);
  check_vec(c, "row_singletons", d.row_singletons, a.row_singletons);
  check_vec(c, "row_version", d.row_version, a.row_version);
  check_vec(c, "csr/size", d.csr_size, a.csr.size);
  check_vec(c, "csc/size", d.csc_size, a.csc.size);
  check_vec(c, "down_locks", d.down_locks, a.down_locks);
  check_vec(c, "up_locks", d.up_locks, a.up_locks);

  // List masks. A dead row can carry bits of events that today's order of deletions gave it
  // before it died; they are counted apart.
  const uint32_t row_bits = (1u << row_list::count) - 1;
  const uint32_t col_bits = (1u << col_list::count) - 1;
  int64_t alive = 0, bad_alive = 0, bad_dead = 0;
  for (int32_t i = 0; i < nrows; ++i) {
    bool differs = (d.row_mask[i] & row_bits) != a.row_frontier.pending[i];
    if (a.row_alive[i]) {
      ++alive;
      bad_alive += differs;
    } else {
      bad_dead += differs;
    }
  }
  c.add("row list masks (live rows)", alive, bad_alive);
  c.note("row list masks that differ on dead rows", nrows - alive, bad_dead);
  bad = 0;
  for (int32_t j = 0; j < ncols; ++j) {
    bad += (d.col_mask[j] & col_bits) != a.col_frontier.pending[j];
  }
  c.add("col list masks", ncols, bad);

  // Counters of the state.
  c.add("counters/live_rows", 1, (int64_t)s.d_live_rows != a.live_rows - b0.live_rows);
  c.add("counters/live_cols", 1, (int64_t)s.d_live_cols != a.live_cols - b0.live_cols);
  c.add("counters/live_nnz", 1, (int64_t)s.d_live_nnz != a.live_nnz - b0.live_nnz);
  c.add("counters/fixed_nnz", 1, (int64_t)s.d_fixed_nnz != a.fixed_nnz - b0.fixed_nnz);
  c.add(
    "counters/bound_changes", 1, (int64_t)s.d_bound_changes != a.bound_changes - b0.bound_changes);

  // The status record.
  c.add("status/findings", 1, (int64_t)s.findings != h.result.findings);
  c.add("status/records", 1, (int64_t)s.records != h.result.records);
  c.add("status/limited", 1, (s.limited != 0) != h.result.limited);
  int64_t live = 0, entries = 0;
  for (int32_t row : h.list) {
    if (!b0.row_alive[row]) { continue; }
    ++live;
    entries += b0.csr.size[row];
  }
  c.add("status/visited rows", 1, (int64_t)s.live != live);
  c.add("status/entries of the list", 1, (int64_t)s.listed_entries != entries);
  c.add("status/work (8 per row + entries + findings)",
        1,
        (int64_t)s.work != 8 * live + entries + h.result.findings);
  if (s.refresh == 0) {
    c.add("status/work in today's units", 1, (int64_t)s.work_today != h.work);
  } else {
    c.note("status/work in today's units, device less host", 1, (int64_t)s.work_today - h.work);
  }
  // Sizes of the next lists: the record against the masks of the device, and against the host.
  uint32_t own       = p.list_bit;
  int64_t record_bad = 0, host_diff = 0;
  for (int l = 0; l < row_list::count; ++l) {
    int64_t grown = 0;
    for (int32_t i = 0; i < nrows; ++i) {
      grown += ((d.row_mask[i] & ~(before.row_mask[i] & ~own)) >> l) & 1;
    }
    record_bad += grown != (int64_t)s.row_list_new[l];
    int64_t host_before = ((1u << l) == own) ? 0 : (int64_t)b0.row_frontier.list[l].size();
    host_diff += std::llabs((int64_t)a.row_frontier.list[l].size() - host_before - grown);
  }
  c.add("status/next row list sizes (record against masks)", row_list::count, record_bad);
  if (bad_dead == 0) {
    c.add("status/next row list sizes (against the host)", row_list::count, host_diff != 0);
  } else {
    c.note("status/next row list sizes, host less device (dead rows)", row_list::count, host_diff);
  }
  record_bad = 0;
  host_diff  = 0;
  for (int l = 0; l < col_list::count; ++l) {
    int64_t grown = 0;
    for (int32_t j = 0; j < ncols; ++j) {
      grown += ((d.col_mask[j] & ~before.col_mask[j]) >> l) & 1;
    }
    record_bad += grown != (int64_t)s.col_list_new[l];
    host_diff += std::llabs((int64_t)a.col_frontier.list[l].size() -
                            (int64_t)b0.col_frontier.list[l].size() - grown);
  }
  c.add("status/next col list sizes (record against masks)", col_list::count, record_bad);
  c.add("status/next col list sizes (against the host)", col_list::count, host_diff != 0);

  // Marks for the fold.
  std::vector<uint8_t> dirty = expected_dirty(h);
  bad                        = 0;
  int64_t marked = 0, marked_class[n_row_classes] = {0};
  for (int32_t i = 0; i < nrows; ++i) {
    bool mark = (d.row_mask[i] & dirty_bit) != 0;
    if (mark) { ++marked_class[b0.row_alive[i] ? row_class(b0.csr.used[i], b0.csr.size[i]) : 0]; }
    if (!a.row_alive[i]) { continue; }
    marked += dirty[i];
    bad += mark != (dirty[i] != 0);
  }
  c.add("marks of the rows to fold (live rows)", alive, bad);
  bad = 0;
  for (int k = 0; k < n_row_classes; ++k) {
    bad += marked_class[k] != (int64_t)s.dirty_class[k];
  }
  c.add("status/marked rows by class (record against marks)", n_row_classes, bad);
  c.note("rows marked for the fold", alive, marked);

  // Records of the step: the columns it fixed, ascending, and the objective offset as the
  // running sum over them that today's engine keeps.
  bad               = 0;
  int64_t fixed     = 0;
  dd_t offset       = b0.objective_offset;
  uint32_t step_tag = (uint32_t)p.step;
  for (int32_t j = 0; j < ncols; ++j) {
    bool dev_fixed = (d.col_step[j] >> 8) == step_tag && (d.col_step[j] & ch_fixed);
    bool host_fixed =
      b0.col_status[j] == col_status_t::live && a.col_status[j] == col_status_t::fixed;
    bad += dev_fixed != host_fixed;
    if (dev_fixed) {
      ++fixed;
      dd_add_product(offset, b0.cost[j], d.col_lower[j]);
    }
  }
  c.add("records: fixed columns", ncols, bad);
  c.add(
    "records: objective offset as a running sum over them",
    2,
    !same_bits(offset.hi, a.objective_offset.hi) + !same_bits(offset.lo, a.objective_offset.lo));
  c.note("columns fixed", ncols, fixed);

  if (!h.use_file) { return; }
  const step_dump::file_t& f = *h.file;

  // SELECT: the result of the reduction per column with a candidate.
  std::vector<int32_t> reduce_col  = f.get<int32_t>("reduce/col");
  std::vector<double> reduce_lower = f.get<double>("reduce/lower");
  std::vector<double> reduce_upper = f.get<double>("reduce/upper");
  int64_t touched                  = 0;
  for (int32_t j = 0; j < ncols; ++j) {
    touched += (d.col_step[j] >> 8) == step_tag;
  }
  bad = touched != (int64_t)reduce_col.size();
  for (int32_t col : reduce_col) {
    bad += (d.col_step[col] >> 8) != step_tag;
  }
  c.add("reduce/col", reduce_col.size(), bad);
  int64_t bad_lower = 0, bad_upper = 0;
  for (size_t k = 0; k < reduce_col.size(); ++k) {
    bad_lower += !same_bits(d.red_lower[reduce_col[k]], reduce_lower[k]);
    bad_upper += !same_bits(d.red_upper[reduce_col[k]], reduce_upper[k]);
  }
  c.add("reduce/lower", reduce_col.size(), bad_lower);
  c.add("reduce/upper", reduce_col.size(), bad_upper);

  if (h.family == 1) {
    std::vector<int32_t> lower_row = f.get<int32_t>("reduce/lower_row");
    std::vector<int32_t> upper_row = f.get<int32_t>("reduce/upper_row");
    bad_lower = bad_upper = 0;
    for (size_t k = 0; k < reduce_col.size(); ++k) {
      bad_lower += d.red_lower_row[reduce_col[k]] != lower_row[k];
      bad_upper += d.red_upper_row[reduce_col[k]] != upper_row[k];
    }
    c.add("reduce/lower_row", reduce_col.size(), bad_lower);
    c.add("reduce/upper_row", reduce_col.size(), bad_upper);
    std::vector<uint8_t> pending = f.get<uint8_t>("after/prop/pending");
    std::vector<uint8_t> steps   = f.get<uint8_t>("after/prop/steps");
    pending.resize(ncols, 0);
    steps.resize(2 * (size_t)ncols, 0);
    check_vec(c, "after/prop/pending", d.prop_pending, pending);
    check_vec(c, "after/prop/steps", d.prop_steps, steps);
    return;
  }

  // Row rules: classes, the candidates of the singleton rows, what was handed to the
  // tightening, deleted and kept rows.
  std::vector<int32_t> find_row  = f.get<int32_t>("find/row");
  std::vector<uint8_t> find_kind = f.get<uint8_t>("find/class");
  bad                            = 0;
  for (size_t k = 0; k < find_row.size(); ++k) {
    uint32_t word = d.row_step[find_row[k]];
    bad += (word >> 8) != step_tag || (word & cls_mask) != find_kind[k];
  }
  c.add("find/class", find_row.size(), bad);
  std::vector<int32_t> bound_row = f.get<int32_t>("find/bound/row");
  std::vector<int32_t> bound_col = f.get<int32_t>("find/bound/col");
  std::vector<double> lower_raw  = f.get<double>("find/bound/lower_raw");
  std::vector<double> upper_raw  = f.get<double>("find/bound/upper_raw");
  bad                            = 0;
  int64_t singles                = 0;
  for (size_t k = 0; k < bound_row.size(); ++k) {
    int32_t row = bound_row[k];
    if ((d.row_step[row] & cls_mask) != class_singleton) { continue; }
    ++singles;
    bad += d.single_col[row] != bound_col[k] || !same_bits(d.single_lo[row], lower_raw[k]) ||
           !same_bits(d.single_up[row], upper_raw[k]);
  }
  c.add("find/bound of singleton rows (col, lower_raw, upper_raw)", singles, bad);
  c.add("status/candidates", 1, (int64_t)s.candidates != (int64_t)bound_row.size());
  std::vector<double> apply_lower = f.get<double>("apply/lower");
  std::vector<double> apply_upper = f.get<double>("apply/upper");
  bad_lower = bad_upper = 0;
  for (size_t k = 0; k < reduce_col.size() && k < apply_lower.size(); ++k) {
    bad_lower += !same_bits(d.app_lower[reduce_col[k]], apply_lower[k]);
    bad_upper += !same_bits(d.app_upper[reduce_col[k]], apply_upper[k]);
  }
  c.add("apply/lower", apply_lower.size(), bad_lower + (apply_lower.size() != reduce_col.size()));
  c.add("apply/upper", apply_upper.size(), bad_upper + (apply_upper.size() != reduce_col.size()));
  std::vector<int32_t> deleted = f.get<int32_t>("apply/deleted");
  std::vector<int32_t> kept    = f.get<int32_t>("apply/kept");
  std::vector<uint8_t> is_deleted(nrows, 0), is_kept(nrows, 0);
  for (int32_t row : deleted) {
    is_deleted[row] = 1;
  }
  for (int32_t row : kept) {
    is_kept[row] = 1;
  }
  int64_t bad_deleted = 0, bad_kept = 0;
  for (int32_t i = 0; i < nrows; ++i) {
    uint32_t word    = d.row_step[i];
    bool in_step     = (word >> 8) == step_tag;
    uint32_t kind    = word & cls_mask;
    bool dev_deleted = in_step && (word & cls_deleted);
    bool dev_kept = in_step && !dev_deleted && kind >= class_singleton && kind <= class_forcing_max;
    bad_deleted += dev_deleted != (is_deleted[i] != 0);
    bad_kept += dev_kept != (is_kept[i] != 0);
  }
  c.add("apply/deleted", nrows, bad_deleted);
  c.add("apply/kept", nrows, bad_kept);
  c.add("status/deleted", 1, (int64_t)s.deleted != (int64_t)deleted.size());
  c.add("status/kept", 1, (int64_t)s.kept != (int64_t)kept.size());
}

// The candidates of the row-driven form, in the order of the step file.
void compare_candidates(
  const host_ref_t& h, const image_t& before, const image_t& d, const step_params_t& p, checks_t& c)
{
  if (!h.use_file) { return; }
  const step_dump::file_t& f = *h.file;
  // The first candidate slot of every listed row: the rows of the list in the order of the
  // scheduling list, two slots per used slot.
  uint32_t invalid = 2u * (uint32_t)before.ncols;
  std::vector<int64_t> base(before.nrows, -1);
  int64_t next = 0;
  for (int32_t row : before.sched_rows) {
    if (!(before.row_mask[row] & p.list_bit)) { continue; }
    if (!before.row_alive[row]) { continue; }
    base[row] = next;
    next += 2 * (int64_t)before.csr_used[row];
  }
  std::vector<int32_t> row      = f.get<int32_t>("find/cand/row");
  std::vector<int64_t> slot     = f.get<int64_t>("find/cand/slot");
  std::vector<int32_t> col      = f.get<int32_t>("find/cand/col");
  std::vector<uint8_t> is_upper = f.get<uint8_t>("find/cand/is_upper");
  std::vector<uint8_t> attempt  = f.get<uint8_t>("find/cand/attempt");
  std::vector<double> raw       = f.get<double>("find/cand/raw");
  std::vector<double> bound     = f.get<double>("find/cand/bound");
  // The order of the file: ascending row, the upper side before the lower side, storage order.
  size_t i          = 0;
  int64_t bad_place = 0, bad_raw = 0, bad_bound = 0, extra = 0;
  for (int32_t r = 0; r < before.nrows; ++r) {
    if (base[r] < 0) { continue; }
    int32_t used = before.csr_used[r];
    for (int side = 0; side < 2; ++side) {
      for (int32_t k = 0; k < used; ++k) {
        int64_t at = base[r] + 2 * (int64_t)k + side;
        if (d.key[at] == invalid) { continue; }
        if (i >= row.size()) {
          ++extra;
          continue;
        }
        bad_place += r != row[i] || before.csr_start[r] + k != slot[i] ||
                     (int32_t)(d.key[at] >> 1) != col[i] || (d.key[at] & 1) != is_upper[i] ||
                     attempt[i] != 0 || d.src[at] != row[i];
        bad_raw += !same_bits(d.raw[at], raw[i]);
        bad_bound += !same_bits(d.val[at], bound[i]);
        ++i;
      }
    }
  }
  c.add("find/cand (number of candidates)", row.size(), extra + (int64_t)(row.size() - i));
  c.add("find/cand/row, slot, col, is_upper", row.size(), bad_place);
  c.add("find/cand/raw", row.size(), bad_raw);
  c.add("find/cand/bound", row.size(), bad_bound);
}

// The activities after the fold: a marked row against the host's fold of the row on the state
// after the step, every other live row against its stored activity of before.
void compare_fold(const host_ref_t& h, const image_t& before, const image_t& d, checks_t& c)
{
  state_t& a                 = *h.after;
  std::vector<uint8_t> dirty = expected_dirty(h);
  int64_t folded = 0, bad_folded = 0, kept = 0, bad_kept = 0, still_marked = 0, host_updated = 0;
  int64_t folded_entries = 0;
  for (int32_t row = 0; row < a.nrows; ++row) {
    still_marked += (d.row_mask[row] & dirty_bit) != 0;
    if (!a.row_alive[row]) { continue; }
    for (int side = 0; side < 2; ++side) {
      const std::vector<double>& hi          = side == 0 ? d.min_hi : d.max_hi;
      const std::vector<double>& lo          = side == 0 ? d.min_lo : d.max_lo;
      const std::vector<double>& max_term    = side == 0 ? d.min_max_term : d.max_max_term;
      const std::vector<uint16_t>& inf_count = side == 0 ? d.min_inf_count : d.max_inf_count;
      const std::vector<int32_t>& inf_rank   = side == 0 ? d.min_inf_rank : d.max_inf_rank;
      const std::vector<uint32_t>& updates   = side == 0 ? d.min_updates : d.max_updates;
      if (dirty[row]) {
        side_sum_t min_side, max_side;
        a.fold_row_activity(row, min_side, max_side);
        const side_sum_t& sum    = side == 0 ? min_side : max_side;
        const activity_t& stored = side == 0 ? a.min_act : a.max_act;
        int32_t capped           = sum.inf_count > 2 ? 2 : sum.inf_count;
        int32_t rank = sum.inf_count == 1 ? (int32_t)(sum.inf_slot - a.csr.start[row]) : -1;
        bool bad     = !same_bits(hi[row], sum.sum.hi) || !same_bits(lo[row], sum.sum.lo) ||
                   !same_bits(max_term[row], sum.max_term) || inf_count[row] != capped ||
                   inf_rank[row] != rank || updates[row] != sum.terms;
        ++folded;
        bad_folded += bad;
        host_updated +=
          !same_bits(stored.hi[row], sum.sum.hi) || !same_bits(stored.lo[row], sum.sum.lo);
        if (side == 0) { folded_entries += a.csr.size[row]; }
      } else {
        const std::vector<double>& hi0 = side == 0 ? before.min_hi : before.max_hi;
        const std::vector<double>& lo0 = side == 0 ? before.min_lo : before.max_lo;
        const std::vector<double>& max_term0 =
          side == 0 ? before.min_max_term : before.max_max_term;
        const std::vector<uint16_t>& inf_count0 =
          side == 0 ? before.min_inf_count : before.max_inf_count;
        const std::vector<int32_t>& inf_rank0 =
          side == 0 ? before.min_inf_rank : before.max_inf_rank;
        const std::vector<uint32_t>& updates0 = side == 0 ? before.min_updates : before.max_updates;
        ++kept;
        bad_kept += !same_bits(hi[row], hi0[row]) || !same_bits(lo[row], lo0[row]) ||
                    !same_bits(max_term[row], max_term0[row]) ||
                    inf_count[row] != inf_count0[row] || inf_rank[row] != inf_rank0[row] ||
                    updates[row] != updates0[row];
      }
    }
  }
  c.add("fold: activities of the marked rows (hi, lo, largest term, count, rank, terms)",
        folded,
        bad_folded);
  c.add("fold: activities of the other live rows unchanged", kept, bad_kept);
  c.add("fold: marks cleared", a.nrows, still_marked);
  c.note("fold: entries of the marked rows", folded / 2, folded_entries);
  c.note(
    "fold: sides where the host's updated sum is not the fold in (hi, lo)", folded, host_updated);
}

double seconds_now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct pair_t {
  double smallest = 0., median = 0., largest = 0.;
};

pair_t summary(std::vector<double> v)
{
  pair_t out;
  if (v.empty()) { return out; }
  std::sort(v.begin(), v.end());
  out.smallest = v.front();
  out.median   = v[v.size() / 2];
  out.largest  = v.back();
  return out;
}

std::string load_average()
{
  std::ifstream in("/proc/loadavg");
  std::string a, b, c;
  if (in >> a >> b >> c) { return a + " " + b + " " + c; }
  return "";
}

struct form_result_t {
  std::string name;
  bool emulated = false;
  checks_t checks;
  step_status_t status;
  bool timed = false;
  device_times_t times;
};

void print_checks(const form_result_t& r)
{
  std::printf("%s%s: %lld arrays and values compared, %lld differ\n",
              r.name.c_str(),
              r.emulated ? " (host loop)" : " (device)",
              (long long)r.checks.arrays(),
              (long long)r.checks.failures());
  for (const checks_t::item_t& it : r.checks.items) {
    if (it.informative) {
      std::printf("    note  %-72s %lld (of %lld)\n",
                  it.name.c_str(),
                  (long long)it.differing,
                  (long long)it.compared);
    } else if (it.differing != 0) {
      std::printf("    DIFF  %-72s %lld of %lld\n",
                  it.name.c_str(),
                  (long long)it.differing,
                  (long long)it.compared);
    }
  }
}

void json_status(FILE* out, const step_status_t& s)
{
  std::fprintf(out, "\"status\": {");
#define X(name) std::fprintf(out, "\"%s\": %lld, ", #name, (long long)s.name);
  GPRS_STEP_COUNTERS(X)
#undef X
  std::fprintf(out,
               "\"infeasible_row_key\": %d, \"infeasible_col_key\": %d, ",
               s.infeasible_row_key,
               s.infeasible_col_key);
  std::fprintf(out, "\"row_list_new\": [");
  for (int l = 0; l < row_list::count; ++l) {
    std::fprintf(out, "%s%lld", l ? ", " : "", (long long)s.row_list_new[l]);
  }
  std::fprintf(out, "], \"col_list_new\": [");
  for (int l = 0; l < col_list::count; ++l) {
    std::fprintf(out, "%s%lld", l ? ", " : "", (long long)s.col_list_new[l]);
  }
  std::fprintf(out, "], \"dirty_class\": [");
  for (int k = 0; k < n_row_classes; ++k) {
    std::fprintf(out, "%s%lld", k ? ", " : "", (long long)s.dirty_class[k]);
  }
  std::fprintf(out, "], \"touched_class\": [");
  for (int k = 0; k < n_col_classes; ++k) {
    std::fprintf(out, "%s%lld", k ? ", " : "", (long long)s.touched_class[k]);
  }
  std::fprintf(out, "]}");
}

void json_triple(FILE* out, const char* name, const std::vector<double>& v)
{
  pair_t t = summary(v);
  std::fprintf(out,
               "\"%s\": {\"smallest\": %.9f, \"median\": %.9f, \"largest\": %.9f, \"n\": %zu}",
               name,
               t.smallest,
               t.median,
               t.largest,
               v.size());
}

int usage()
{
  std::fprintf(stderr,
               "usage: step_bench <file.step> [--reps <n>] [--host-reps <n>] [--profile-reps <n>]\n"
               "       [--forms <form,...>] [--emulate] [--interleave] [--no-device] [--fresh]\n"
               "       [--handover <reps>] [--mocks <reps>] [--json <file>]\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 2) { return usage(); }
  std::string path = argv[1];
  int reps = 30, host_reps = -1, profile_reps = 5, handover_reps = 0, mock_reps = 0;
  int64_t small_lines = 4096;
  bool emulate = false, interleave = false, fresh = false;
#ifdef GPRS_STEPS_NO_DEVICE
  bool device = false;
#else
  bool device = true;
#endif
  std::string forms_arg, json_path;
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    auto value      = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
    if (arg == "--reps") {
      reps = std::atoi(value());
    } else if (arg == "--host-reps") {
      host_reps = std::atoi(value());
    } else if (arg == "--profile-reps") {
      profile_reps = std::atoi(value());
    } else if (arg == "--small-lines") {
      small_lines = std::atoll(value());
    } else if (arg == "--forms") {
      forms_arg = value();
    } else if (arg == "--json") {
      json_path = value();
    } else if (arg == "--handover") {
      handover_reps = std::atoi(value());
    } else if (arg == "--mocks") {
      mock_reps = std::atoi(value());
    } else if (arg == "--emulate") {
      emulate = true;
    } else if (arg == "--interleave") {
      interleave = true;
    } else if (arg == "--no-device") {
      device = false;
    } else if (arg == "--fresh") {
      fresh = true;
    } else {
      return usage();
    }
  }
  if (host_reps < 0) { host_reps = reps; }

  step_dump::file_t file;
  std::string error;
  double t_load = seconds_now();
  if (!file.load(path, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  step_dump::replay_t replay;
  state_t st0 = step_dump::empty_state();
  postsolve_t ps0;
  if (!replay.load(file, st0, ps0, error)) {
    std::fprintf(stderr, "%s: %s\n", path.c_str(), error.c_str());
    return 2;
  }
  t_load               = seconds_now() - t_load;
  std::string instance = file.text("meta/instance");
  int64_t call         = file.scalar<int64_t>("meta/call");
  int64_t step_index   = file.scalar<int64_t>("meta/step");
  int family           = replay.family;
  proto::set_mode(replay.mode);
  step_dump::set_step_limit(1);
  char hostname[256] = "";
  gethostname(hostname, sizeof(hostname) - 1);
  std::printf("%s: %s, %s, call %lld step %lld, GPRS_BATCH %d, %zu listed rows; %s, load %s\n",
              path.c_str(),
              instance.c_str(),
              family == 0 ? "row rules" : "propagation",
              (long long)call,
              (long long)step_index,
              replay.mode,
              replay.list.size(),
              hostname,
              load_average().c_str());

  int64_t refreshed_in_file = 0;
  for (uint8_t r : file.get<uint8_t>("find/refreshed")) {
    refreshed_in_file += r;
  }
  if (fresh) {
    for (int32_t row = 0; row < st0.nrows; ++row) {
      if (st0.row_alive[row]) { st0.recompute_row_activity(row); }
    }
  }

  // The host's result of the step.
  host_ref_t host;
  host.file     = &file;
  host.use_file = !fresh;
  host.family   = family;
  host.before   = &st0;
  host.list     = replay.list;
  state_t after = st0;
  {
    postsolve_t stack = ps0;
    replay.run(after, stack, host.result, host.work);
  }
  host.after = &after;
  // The replay against the file, on the arrays that the comparison takes from the replay.
  int64_t replay_differs = 0;
  if (!fresh) {
    replay_differs += bits_differ(
      after.col_lower.data(), file.get<double>("after/col_lower").data(), after.col_lower.size());
    replay_differs += bits_differ(
      after.col_upper.data(), file.get<double>("after/col_upper").data(), after.col_upper.size());
    replay_differs += bits_differ(
      after.row_alive.data(), file.get<uint8_t>("after/row_alive").data(), after.row_alive.size());
    replay_differs += bits_differ(after.row_frontier.pending.data(),
                                  file.get<uint16_t>("after/row_frontier/pending").data(),
                                  after.row_frontier.pending.size());
    replay_differs += bits_differ(after.min_act.hi.data(),
                                  file.get<double>("after/min_act/hi").data(),
                                  after.min_act.hi.size());
    replay_differs += host.result.findings != file.scalar<int64_t>("status/findings");
    replay_differs += host.work != file.scalar<int64_t>("status/work");
    std::printf(
      "replay against the file (bounds, live rows, row masks, min activity, findings, "
      "work): %lld differ\n",
      (long long)replay_differs);
  }

  // Host seconds: the whole call of the family (it allocates its work arrays), and FIND plus
  // APPLY as the step index of the dump tool times them.
  std::vector<double> host_call, host_step;
  {
    std::string dir =
      json_path.empty() ? std::string("/tmp") : json_path.substr(0, json_path.find_last_of('/'));
    std::string name = "step_bench_" + std::to_string((long long)getpid());
    step_dump::configure(dir, "none", name);
    for (int rep = 0; rep < host_reps; ++rep) {
      state_t copy      = st0;
      postsolve_t stack = ps0;
      rule_result_t result;
      int64_t work = 0;
      host_call.push_back(replay.run(copy, stack, result, work));
    }
    step_dump::configure("", "none", name);
    std::string index = dir + "/" + name + ".steps.csv";
    std::ifstream in(index);
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
      std::vector<std::string> cells;
      std::stringstream ss(line);
      std::string cell;
      while (std::getline(ss, cell, ',')) {
        cells.push_back(cell);
      }
      if (cells.size() >= 18) {
        host_step.push_back(std::atof(cells[16].c_str()) + std::atof(cells[17].c_str()));
      }
    }
    in.close();
    std::remove(index.c_str());
  }
  pair_t hc = summary(host_call), hs = summary(host_step);
  std::printf(
    "host step: FIND + APPLY smallest %.1f us, median %.1f us; whole call smallest %.1f us, "
    "median %.1f us; %d runs\n",
    1e6 * hs.smallest,
    1e6 * hs.median,
    1e6 * hc.smallest,
    1e6 * hc.median,
    host_reps);

  // The image and what the driver knows before the step.
  image_t im0;
  step_input_t in;
  int32_t own = family == 0 ? row_list::row_rules : row_list::propagation;
  make_image(st0, replay.list, own, replay.pending, replay.steps, im0, in);
  step_params_t p;
  p.step            = 1;
  p.explicit_bounds = replay.explicit_bounds;
  p.round_first     = (replay.mode & proto::am2_round_first) != 0;
  p.am1             = (replay.mode & proto::am1_no_verdict) != 0;
  p.list_bit        = 1u << own;

  std::vector<form_t> forms;
  for (int k = 0; k < (int)form_t::count; ++k) {
    form_t form = (form_t)k;
    if (!form_of_family(form, family)) { continue; }
    if (!forms_arg.empty() &&
        ("," + forms_arg + ",").find(std::string(",") + form_name(form) + ",") ==
          std::string::npos) {
      continue;
    }
    forms.push_back(form);
  }

  std::vector<form_result_t> results;
  int64_t failures = replay_differs;

  // Each form twice: one launch per class of lines, and (name + "/one") one launch with one
  // thread per line for a list of at most small_lines lines.
  std::vector<int64_t> variants = {0};
  if (small_lines > 0) { variants.push_back(small_lines); }

  if (emulate) {
    for (size_t k = 0; k < forms.size() * variants.size(); ++k) {
      form_t form     = forms[k / variants.size()];
      int64_t variant = variants[k % variants.size()];
      form_result_t r;
      r.name     = std::string(form_name(form)) + (variant ? "/one" : "");
      r.emulated = true;
      image_t im = im0;
      host_exec_t x;
      x.im             = &im;
      x.interleave     = interleave;
      x.small_lines    = variant;
      state_view_t s   = im.view();
      scratch_view_t w = im.scratch();
      switch (form) {
        case form_t::prop_cols: prop_step_cols(x, s, w, p, in, r.status); break;
        case form_t::prop_sweep: prop_step_sweep(x, s, w, p, im.col_class_count, r.status); break;
        case form_t::prop_rows:
          prop_step_rows(x, s, w, p, in, im.col_class_count, true, r.status);
          break;
        case form_t::rows_cols:
          rows_step(x, s, w, p, in, false, im.col_class_count, r.status);
          break;
        case form_t::rows_sweep:
          rows_step(x, s, w, p, in, true, im.col_class_count, r.status);
          break;
        default: break;
      }
      compare_step(host, im0, im, r.status, p, r.checks);
      if (form == form_t::prop_rows) { compare_candidates(host, im0, im, p, r.checks); }
      if (host.result.outcome == rule_outcome_t::ok) {
        fold_step(x, s, w, r.status.dirty_class);
        compare_fold(host, im0, im, r.checks);
      }
      print_checks(r);
      failures += r.checks.failures();
      results.push_back(std::move(r));
    }
  }

  double upload_seconds = 0.;
  handover_t handover;
  mocks_t mocks;
  std::string device_text;
#ifndef GPRS_STEPS_NO_DEVICE
  if (device) {
    device_text       = device_description();
    device_run_t* run = device_create(im0, upload_seconds);
    std::printf("device: %s; state %.1f MiB, upload %.3f s\n",
                device_text.c_str(),
                im0.state_bytes() / 1048576.,
                upload_seconds);
    for (size_t k = 0; k < forms.size() * variants.size(); ++k) {
      form_t form     = forms[k / variants.size()];
      int64_t variant = variants[k % variants.size()];
      form_result_t r;
      r.name = std::string(form_name(form)) + (variant ? "/one" : "");
      // Only the arrays that a step can write come back from the device.
      image_t after_step, after_fold;
      device_step(run, form, variant, p, in, r.status, after_step, after_fold);
      compare_step(host, im0, after_step, r.status, p, r.checks);
      if (form == form_t::prop_rows) { compare_candidates(host, im0, after_step, p, r.checks); }
      if (host.result.outcome == rule_outcome_t::ok) {
        compare_fold(host, im0, after_fold, r.checks);
      }
      print_checks(r);
      failures += r.checks.failures();
      if (reps > 0) {
        device_time(run, form, variant, p, in, reps, profile_reps, r.times);
        r.timed   = true;
        pair_t ts = summary(r.times.step), tf = summary(r.times.fold);
        std::printf(
          "    device step: smallest %.1f us, median %.1f us; fold after it: smallest %.1f us, "
          "median %.1f us; %d launches, %d read-backs; %d runs\n",
          1e6 * ts.smallest,
          1e6 * ts.median,
          1e6 * tf.smallest,
          1e6 * tf.median,
          r.times.launches,
          r.times.readbacks,
          reps);
        if (r.times.profile_reps > 0) {
          std::printf("    parts (mean of %d runs that wait after each part, us):",
                      r.times.profile_reps);
          for (int part = 0; part < n_parts; ++part) {
            std::printf(
              " %s %.1f", part_name(part), 1e6 * r.times.part[part] / r.times.profile_reps);
          }
          std::printf("\n");
        }
      }
      results.push_back(std::move(r));
    }
    if (handover_reps > 0) {
      device_handover(run, handover_reps, handover);
      std::printf(
        "hand-over of %.1f MiB in %lld arrays: down pageable %.1f us, pinned %.1f us, "
        "pageable created %.1f us, pinned created %.1f us; up pageable %.1f us, pinned %.1f us "
        "(smallest of %d)\n",
        handover.bytes / 1048576.,
        (long long)handover.arrays,
        1e6 * handover.down_pageable[0],
        1e6 * handover.down_pinned[0],
        1e6 * handover.down_pageable_create[0],
        1e6 * handover.down_pinned_create[0],
        1e6 * handover.up_pageable[0],
        1e6 * handover.up_pinned[0],
        handover.reps);
    }
    device_destroy(run);
    if (mock_reps > 0) {
      device_mocks(8, mock_reps, mocks);
      std::printf(
        "fixed costs (smallest, us): launch + wait %.1f; launch + read-back %.1f; %d launches + "
        "read-back %.1f; as a graph %.1f; graph with new parameters %.1f; resident kernel "
        "round trip %.1f%s\n",
        1e6 * mocks.launch_sync[0],
        1e6 * mocks.launch_readback[0],
        mocks.kernels,
        1e6 * mocks.step_launches[0],
        1e6 * mocks.step_graph[0],
        1e6 * mocks.step_graph_params[0],
        1e6 * mocks.persistent_round_trip[0],
        mocks.persistent_ok ? "" : " (not run)");
    }
  }
#else
  (void)device;
  (void)profile_reps;
  (void)handover_reps;
  (void)mock_reps;
#endif

  if (!json_path.empty()) {
    FILE* out = std::fopen(json_path.c_str(), "w");
    if (!out) {
      std::fprintf(stderr, "cannot write %s\n", json_path.c_str());
      return 2;
    }
    int64_t live = 0, entries = 0;
    for (int32_t row : replay.list) {
      if (st0.row_alive[row]) {
        ++live;
        entries += st0.csr.size[row];
      }
    }
    std::fprintf(out,
                 "{\"instance\": \"%s\", \"family\": \"%s\", \"call\": %lld, \"step\": %lld, ",
                 instance.c_str(),
                 family == 0 ? "rows" : "prop",
                 (long long)call,
                 (long long)step_index);
    std::fprintf(
      out,
      "\"batch_mode\": %d, \"fresh\": %s, \"host\": \"%s\", \"load\": \"%s\", \"device\": \"%s\", ",
      replay.mode,
      fresh ? "true" : "false",
      hostname,
      load_average().c_str(),
      device_text.c_str());
    std::fprintf(
      out,
      "\"nrows\": %d, \"ncols\": %d, \"slots\": %lld, \"live_nnz\": %lld, \"live_rows\": %d, "
      "\"live_cols\": %d, \"state_bytes\": %lld, ",
      st0.nrows,
      st0.ncols,
      (long long)st0.csr.slots(),
      (long long)st0.live_nnz,
      st0.live_rows,
      st0.live_cols,
      (long long)im0.state_bytes());
    std::fprintf(out, "\"small_lines\": %lld, ", (long long)small_lines);
    std::fprintf(
      out,
      "\"listed\": %lld, \"listed_live\": %lld, \"listed_entries\": %lld, \"listed_slots\": %lld, "
      "\"refreshed_in_file\": %lld, \"replay_differs\": %lld, ",
      (long long)in.listed,
      (long long)live,
      (long long)entries,
      (long long)in.listed_slots,
      (long long)refreshed_in_file,
      (long long)replay_differs);
    std::fprintf(out,
                 "\"host_result\": {\"findings\": %lld, \"records\": %lld, \"work_today\": %lld, "
                 "\"outcome\": %d}, ",
                 (long long)host.result.findings,
                 (long long)host.result.records,
                 (long long)host.work,
                 (int)host.result.outcome);
    std::fprintf(
      out, "\"file_seconds\": {\"load\": %.6f, \"upload\": %.6f}, ", t_load, upload_seconds);
    std::fprintf(out, "\"host_seconds\": {");
    json_triple(out, "find_apply", host_step);
    std::fprintf(out, ", ");
    json_triple(out, "call", host_call);
    std::fprintf(out, "}, \"forms\": [");
    for (size_t k = 0; k < results.size(); ++k) {
      const form_result_t& r = results[k];
      std::fprintf(
        out,
        "%s{\"form\": \"%s\", \"executor\": \"%s\", \"compared\": %lld, \"differing\": %lld, ",
        k ? ", " : "",
        r.name.c_str(),
        r.emulated ? "host loop" : "device",
        (long long)r.checks.arrays(),
        (long long)r.checks.failures());
      std::fprintf(out, "\"checks\": [");
      for (size_t i = 0; i < r.checks.items.size(); ++i) {
        const checks_t::item_t& it = r.checks.items[i];
        std::fprintf(out,
                     "%s{\"name\": \"%s\", \"n\": %lld, \"%s\": %lld}",
                     i ? ", " : "",
                     it.name.c_str(),
                     (long long)it.compared,
                     it.informative ? "value" : "differ",
                     (long long)it.differing);
      }
      std::fprintf(out, "], ");
      json_status(out, r.status);
      if (r.timed) {
        std::fprintf(out, ", \"seconds\": {");
        json_triple(out, "step", r.times.step);
        std::fprintf(out, ", ");
        json_triple(out, "fold", r.times.fold);
        std::fprintf(out,
                     ", \"launches\": %d, \"readbacks\": %d, \"fold_launches\": %d, "
                     "\"profile_reps\": %d, \"parts\": {",
                     r.times.launches,
                     r.times.readbacks,
                     r.times.fold_launches,
                     r.times.profile_reps);
        for (int part = 0; part < n_parts; ++part) {
          std::fprintf(out,
                       "%s\"%s\": %.9f",
                       part ? ", " : "",
                       part_name(part),
                       r.times.profile_reps > 0 ? r.times.part[part] / r.times.profile_reps : 0.);
        }
        std::fprintf(out, "}}");
      }
      std::fprintf(out, "}");
    }
    std::fprintf(out, "]");
    if (handover.reps > 0) {
      std::fprintf(out,
                   ", \"handover\": {\"bytes\": %lld, \"arrays\": %lld, \"reps\": %d, "
                   "\"down_pageable\": [%.9f, %.9f], \"up_pageable\": [%.9f, %.9f], "
                   "\"down_pinned\": [%.9f, %.9f], \"up_pinned\": [%.9f, %.9f], "
                   "\"down_pageable_create\": [%.9f, %.9f], \"down_pinned_create\": [%.9f, %.9f]}",
                   (long long)handover.bytes,
                   (long long)handover.arrays,
                   handover.reps,
                   handover.down_pageable[0],
                   handover.down_pageable[1],
                   handover.up_pageable[0],
                   handover.up_pageable[1],
                   handover.down_pinned[0],
                   handover.down_pinned[1],
                   handover.up_pinned[0],
                   handover.up_pinned[1],
                   handover.down_pageable_create[0],
                   handover.down_pageable_create[1],
                   handover.down_pinned_create[0],
                   handover.down_pinned_create[1]);
    }
    if (mocks.reps > 0) {
      std::fprintf(out,
                   ", \"mocks\": {\"kernels\": %d, \"reps\": %d, \"launch_sync\": [%.9f, %.9f], "
                   "\"launch_readback\": [%.9f, %.9f], \"step_launches\": [%.9f, %.9f], "
                   "\"step_graph\": [%.9f, %.9f], \"step_graph_params\": [%.9f, %.9f], "
                   "\"graph_instantiate\": [%.9f, %.9f], \"persistent_round_trip\": [%.9f, %.9f], "
                   "\"persistent_ok\": %s}",
                   mocks.kernels,
                   mocks.reps,
                   mocks.launch_sync[0],
                   mocks.launch_sync[1],
                   mocks.launch_readback[0],
                   mocks.launch_readback[1],
                   mocks.step_launches[0],
                   mocks.step_launches[1],
                   mocks.step_graph[0],
                   mocks.step_graph[1],
                   mocks.step_graph_params[0],
                   mocks.step_graph_params[1],
                   mocks.graph_instantiate[0],
                   mocks.graph_instantiate[1],
                   mocks.persistent_round_trip[0],
                   mocks.persistent_round_trip[1],
                   mocks.persistent_ok ? "true" : "false");
    }
    std::fprintf(out, "}\n");
    std::fclose(out);
  }
  std::printf("%s: %lld differences\n", failures == 0 ? "EQUAL" : "DIFFERENT", (long long)failures);
  return failures == 0 ? 0 : 1;
}
