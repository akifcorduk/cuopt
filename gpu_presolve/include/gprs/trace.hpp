/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Measurement only (width and depth of the Stage 1 work). Not part of the engine: nothing here
// is read by a rule, a budget or the driver. Level 0: off. Level 1: one line per call of a
// family, per list generation inside a call and per part outside the rules, with seconds.
// Level 2: level 1 plus the footprints of the findings of every call (units), from which the
// end of the call computes batches and chains.
//
// Milestone M0 of the Stage 1 GPU plan: the instrumentation of the measurement step of the
// design round, behind the compile flag GPRS_TRACE (CMake -DGPRS_TRACE=ON; build_host_local.sh
// with GPRS_TRACE_BUILD=1 builds a third tree, trace). Without the flag no source includes this
// header, src/trace.cpp is empty and every source is the one of the project branch, token for
// token: every line of the instrumentation sits inside #ifdef GPRS_TRACE (unifdef -UGPRS_TRACE
// gives the sources without it). With the flag, the level is the environment variable
// GPRS_TRACE of tools/gprs_presolve (1 or 2; unset or 0: nothing is written), and the trace
// goes to <json file>.trace. analysis/gpu_s1_measure reads the traces.
// The sequential loops are instrumented, not the batch rounds of gprs/batch_proto.hpp: with
// GPRS_BATCH bits 1 or 2 the calls of those families have no generations and no units.

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace gprs {

struct state_t;

namespace trace {

// Cells that a unit reads or writes.
constexpr uint8_t k_row         = 0;  // sides, entries and liveness of a row
constexpr uint8_t k_col_entries = 1;  // entries, lock counts and length of a column
constexpr uint8_t k_col_bounds  = 2;  // bounds and status of a column
constexpr uint8_t k_col_cost    = 3;  // cost of a column
// Whether a live column has exactly one live entry (a singleton column): written when the number
// of its live entries passes between 1 and 2 (state_ops.cpp, note_singleton).
constexpr uint8_t k_col_single = 4;
constexpr uint8_t kinds        = 5;
constexpr uint8_t m_kind       = 7;
constexpr uint8_t m_write      = 8;
// A write that another write of the same cell cannot be merged with: every change of a row, a
// cost, the removal of a column, an entry appended to a column. Not exclusive: lock counts and
// lengths (integer counters), tombstones and values of single entries, and bounds that tighten
// (a minimum or maximum).
constexpr uint8_t m_exclusive = 16;

using clock_t_ = std::chrono::steady_clock;

struct tracer_t {
  int level = 0;
  FILE* out = nullptr;

  int32_t call_id = -1;
  int32_t rule    = -1;
  int32_t round   = 0;
  int32_t pass    = 0;
  bool in_call    = false;

  // Set by the family during a call.
  int64_t listed   = 0;
  int64_t items    = 0;
  int64_t extra[8] = {};
  double secs[4]   = {};
  int64_t fanout   = 0;  // row activities updated by bound changes and fixings
  // Alias forest of a doubleton call: edges between a substituted column and its root.
  int64_t depth_hist[8] = {};
  int64_t depth_max     = 0;
  int64_t depth_sum     = 0;

  // Generations: one per take of the family's list inside a call.
  int32_t gen        = -1;
  int64_t gen_listed = 0;
  int64_t gen_live   = 0;
  int64_t gen_nnz    = 0;
  int64_t gen_find0  = 0;
  int64_t gen_work0  = 0;
  int64_t gen_items0 = 0;
  clock_t_::time_point gen_begin;
  struct gen_record_t {
    int32_t gen;
    int64_t listed, live, nnz, items, findings, work;
    double seconds;
  };
  // Written at the end of the call, outside its seconds.
  std::vector<gen_record_t> gen_records;

  // Units of the call that is running.
  bool unit_open        = false;
  bool row_reads_bounds = false;  // delete_row also registers a read of the bounds of its columns
  int32_t skip_col      = -1;     // the bounds of this column are not registered as read
  int64_t unit_writes   = 0;
  size_t unit_begin_pos = 0;
  std::vector<uint32_t> cell;
  std::vector<uint8_t> tag;
  std::vector<size_t> unit_end;
  std::vector<int64_t> unit_weight;
  // Work units that the family spent in the visit of the unit.
  std::vector<int64_t> unit_work;

  // Per cell, all zero between calls: the largest chain level of a unit that wrote the cell.
  std::vector<int32_t> wlevel[kinds];
  // Per line (0: rows, 1: columns): units of the call on it.
  std::vector<uint32_t> lstamp[2];
  std::vector<uint32_t> lcount[2];
  // Batches under one sharing rule; see trace.cpp.
  struct scheme_t {
    int32_t rule = 0;      // 0: reservation, 1: strict, 2: merge
    bool floored = false;  // a unit comes after the batches of the units whose writes it reads
    std::vector<uint64_t> wmask[kinds];
    std::vector<uint64_t> rmask[kinds];
    std::vector<uint64_t> xmask[kinds];
    std::vector<uint64_t> lmask[2];
    std::vector<uint8_t> wbatch[kinds];
  };
  scheme_t scheme[6];
};

extern tracer_t g;

inline bool on() { return g.level > 0; }
inline bool units() { return g.level > 1; }

void open(const char* path, int level, const char* name, int32_t nrows, int32_t ncols, int64_t nnz);
void close();

// A part outside the calls of the families.
void part(const char* name, double seconds, int64_t a = 0, int64_t b = 0, int64_t c = 0);

void begin_call(int32_t rule);
void end_call(const char* name,
              int64_t findings,
              int64_t records,
              int64_t work,
              double seconds,
              bool stopped,
              bool limited,
              int64_t rows_removed,
              int64_t cols_removed,
              int64_t nnz_removed,
              int64_t rows_before,
              int64_t cols_before,
              int64_t nnz_before);

// Called at every take of the list and, with listed < 0, when the call ends.
void generation(int64_t listed, int64_t live, int64_t nnz, int64_t findings, int64_t work);

inline void add(uint8_t t, int32_t index)
{
  g.cell.push_back((uint32_t)index);
  g.tag.push_back(t);
}

inline void unit_begin(bool row_reads_bounds = false)
{
  if (g.level < 2 || !g.in_call) { return; }
  g.unit_open        = true;
  g.unit_begin_pos   = g.cell.size();
  g.unit_writes      = 0;
  g.skip_col         = -1;
  g.row_reads_bounds = row_reads_bounds;
}

// The unit is kept when it wrote a cell. `work`: the work units of its visit.
void unit_end(int64_t weight, int64_t work);

inline void rd(uint8_t kind, int32_t index)
{
  if (g.unit_open) { add(kind, index); }
}

inline void wr(uint8_t kind, int32_t index, bool exclusive = false)
{
  if (g.unit_open) {
    add(kind | m_write | (exclusive || kind == k_row || kind == k_col_cost ? m_exclusive : 0),
        index);
    ++g.unit_writes;
  }
}

// Reads the row and the bounds of the columns of its live entries (but skip_col).
void read_row_bounds(const state_t& st, int32_t row);
// Reads the row and, with `entries`, the entry cells of the live columns of its live entries.
void read_row_cols(const state_t& st, int32_t row, bool entries);

// The column whose bounds are the only cells the open unit has written, or -1.
int32_t single_written_col();
// Drops what the open unit registered from position `mark` on (g.cell.size() before).
inline void rollback(size_t mark)
{
  if (!g.unit_open) { return; }
  for (size_t k = mark; k < g.cell.size(); ++k) {
    if (g.tag[k] & m_write) { --g.unit_writes; }
  }
  g.cell.resize(mark);
  g.tag.resize(mark);
}

// Depth statistics of the alias forest of one doubleton call.
void forest_depth(int32_t depth);

}  // namespace trace
}  // namespace gprs
