/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Dumps of single steps of the batch prototype (gprs/batch_proto.hpp), for the device task of
// milestone M0: the state as a step found it and everything the step produced, so that another
// executor can compute the same step and compare bits. Scratch code behind a switch; nothing
// here is read by a rule.
//
// Switches (environment, read at the first batch step):
//   GPRS_STEP_DUMP=<dir>     on. Writes <dir>/<instance>.steps.csv, one line per batch step of
//                            the row rules and of propagation (the families that GPRS_BATCH
//                            runs as batch rounds), and one file per chosen step,
//                            <dir>/<instance>.<rows|prop>.c<call>.s<step>.step.
//   GPRS_STEP_SELECT=<list>  which steps get a file; comma separated. Default "auto".
//                              none        the index only
//                              all         every step
//                              auto        per family: the first step of the first call, and
//                                          for each of 1e2, 1e3, 1e4, 1e5, 1e6 the first step
//                                          whose list has between half and twice that many rows
//                              rows:C:S    step S of call C of the row rules (both from 0)
//                              prop:C:S    the same for propagation
//   GPRS_STEP_AFTER_STORES=1 the part after/ also holds both matrix stores.
// Calls and steps are counted per process and family. tools/step_select.py picks, from an index,
// the steps closest to the sizes above.
//
// File format. Little endian, as the host writes it. 8 bytes "GPRSSTP1", then arrays until the
// end of the file, each:
//   uint32 length of the name      uint32 type      uint64 count
//   the name, zero padded to a multiple of 8 bytes
//   count elements, zero padded to a multiple of 8 bytes
// Types: 1 int32, 2 int64, 3 double, 4 uint8, 5 uint16, 6 uint32. A scalar is an array of one.
//
// Arrays of a step file. S is the state (struct state_t, state.hpp); every array of S has the
// name of its member.
//   meta/version, meta/family (0 row rules, 1 propagation), meta/call, meta/step,
//   meta/batch_mode (GPRS_BATCH), meta/instance (uint8 text), meta/tolerances (the ten doubles
//   of tolerances_t in declaration order), meta/state_hash_before (uint64 as two uint32: low,
//   high; state_hash of the state as dumped).
//   before/...   S after the step took its list (the family's own list is empty and its bit is
//                cleared in the masks) and before anything else: nrows, ncols, csr/* and csc/*
//                (start, used, capacity, size per line; index, value, twin per slot),
//                row_lower, row_upper, row_alive, row_free_size, row_version, row_singletons,
//                min_act/* and max_act/* (hi, lo, inf_count, inf_slot, max_term, updates),
//                col_lower, col_upper, cost, col_type, col_status, down_locks, up_locks,
//                implied_lower, implied_upper, implied_lower_row, implied_upper_row,
//                implied_lower_version, implied_upper_version, objective_offset (hi, lo),
//                counters (live_rows, live_cols, live_nnz, fixed_nnz, bound_changes,
//                side_changes, coefficient_changes, slot_visits as int64),
//                row_frontier/pending, row_frontier/list/<l>, col_frontier/pending,
//                col_frontier/list/<l>.
//                Propagation also: before/prop/explicit_bounds, before/prop/pending (per column,
//                empty before the first mark), before/prop/steps (2 per column, empty before
//                the switch to explicit bounds).
//   list         the rows of the step, ascending (dead rows included).
//   find/row     the listed rows that are alive, ascending: the rows the step visits.
//   find/refreshed  per visited row, 1 when FIND summed its activities from scratch.
//   find/min_act/*, find/max_act/*  the activities of every row after FIND and before APPLY.
//   Row rules:
//     find/class    per visited row: 0 nothing, 1 empty row, 2 redundant row, 3 singleton row,
//                   4 forcing row at its minimum, 5 forcing row at its maximum, 6 infeasible.
//     find/bound/row, col, lower_raw, upper_raw, lower, upper   the candidates in the order of
//                   the reduction (ascending row, entries in storage order): as the row gives
//                   them, and as they enter the reduction (rounded with bit 16).
//     reduce/col, lower, upper   per touched column, ascending: the result of the reduction.
//     apply/lower, upper         per touched column: what was handed to tighten_lower and
//                                tighten_upper (after rounding and the crossing rule).
//     apply/deleted              the rows deleted in the step, in the order of deletion.
//     apply/kept                 the rows that gave a bound and stay (listed again).
//   Propagation:
//     find/cand/row, slot, col, is_upper, attempt, raw, bound   the candidates in the order of
//                   the reduction (ascending row; upper side, then lower side; entries in
//                   storage order; attempt 1 after a refresh): raw is dd_residual / a, bound
//                   what enters the reduction (moved outward, rounded with bit 16).
//     reduce/col, lower, lower_row, upper, upper_row   per touched column, ascending; row -1
//                   and an infinite value where the column has no candidate on that side.
//     after/prop/explicit_bounds, pending, steps.
//   after/...    S after the step, as before/ but without csr/* and csc/* per slot (index,
//                value, twin) unless GPRS_STEP_AFTER_STORES is set.
//   status/outcome (0 ok, 1 infeasible, 2 unbounded or infeasible), status/findings,
//   status/records, status/work, status/limited, status/row_list_sizes, status/col_list_sizes
//   (the lists after the step), status/state_hash_after, status/seconds_find,
//   status/seconds_apply (host seconds of this run; they include the recording).
// With an outcome other than ok the step stops where the engine stops and the state after it is
// not meaningful.
// Not in the file: the record stack. The two families push one kind of record, a fixed column
// (tighten_lower / tighten_upper when the bounds meet). The records of a step are the columns
// that are live in before/col_status and fixed in after/col_status, in ascending column index
// (the order of APPLY), each with the value after/col_lower. status/records counts the
// implied-bound records of propagation (rule_result_t::records), which are in after/implied_*.
// Activities in a file are the stored ones, which today's engine updates and does not recompute:
// an executor that is compared with find/ and after/ has to start from before/min_act/* and
// before/max_act/*, and a row with find/refreshed = 1 was summed from scratch inside FIND
// (find/min_act/*, find/max_act/* hold the result).

#include <gprs/rules.hpp>
#include <gprs/state.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

namespace gprs {
namespace step_dump {

constexpr uint32_t t_i32 = 1;
constexpr uint32_t t_i64 = 2;
constexpr uint32_t t_f64 = 3;
constexpr uint32_t t_u8  = 4;
constexpr uint32_t t_u16 = 5;
constexpr uint32_t t_u32 = 6;

inline size_t type_size(uint32_t type)
{
  return type == t_u8 ? 1 : type == t_u16 ? 2 : type == t_i32 || type == t_u32 ? 4 : 8;
}

template <typename T>
constexpr uint32_t type_of()
{
  return sizeof(T) == 1             ? t_u8
         : sizeof(T) == 2           ? t_u16
         : sizeof(T) == 8           ? (std::is_floating_point<T>::value ? t_f64 : t_i64)
         : std::is_signed<T>::value ? t_i32
                                    : t_u32;
}

// ---- Reader ----

struct array_t {
  uint32_t type  = 0;
  uint64_t count = 0;
  std::vector<unsigned char> bytes;
};

struct file_t {
  std::vector<std::string> names;  // in the order of the file
  std::map<std::string, array_t> arrays;

  // False with a text in `error` when the file cannot be read or is no step file.
  bool load(const std::string& path, std::string& error);
  const array_t* find(const std::string& name) const
  {
    auto it = arrays.find(name);
    return it == arrays.end() ? nullptr : &it->second;
  }
  // The array as a vector of T; empty when the file has no such array. The type must match in
  // size (an enum of one byte reads a uint8 array).
  template <typename T>
  std::vector<T> get(const std::string& name) const
  {
    std::vector<T> out;
    const array_t* a = find(name);
    if (!a || type_size(a->type) != sizeof(T)) { return out; }
    out.resize(a->count);
    if (a->count > 0) { std::memcpy((void*)out.data(), a->bytes.data(), a->count * sizeof(T)); }
    return out;
  }
  template <typename T>
  T scalar(const std::string& name, T fallback = T()) const
  {
    std::vector<T> v = get<T>(name);
    return v.size() == 1 ? v[0] : fallback;
  }
  std::string text(const std::string& name) const
  {
    std::vector<uint8_t> v = get<uint8_t>(name);
    return std::string(v.begin(), v.end());
  }
  uint64_t word(const std::string& name) const
  {
    std::vector<uint32_t> v = get<uint32_t>(name);
    return v.size() == 2 ? ((uint64_t)v[1] << 32) | v[0] : 0;
  }
};

// Fills every member of the state from the arrays below `prefix` ("before/"). The state can
// have been built from any model. False with a text when an array is missing.
bool read_state(const file_t& file, const std::string& prefix, state_t& st, std::string& error);

// ---- Writer ----

struct writer_t {
  FILE* out = nullptr;

  bool open(const std::string& path);
  void close();
  void put(const std::string& name, uint32_t type, const void* data, uint64_t count);
  template <typename T>
  void array(const std::string& name, const std::vector<T>& v)
  {
    put(name, type_of<T>(), v.data(), v.size());
  }
  template <typename T>
  void scalar(const std::string& name, T value)
  {
    put(name, type_of<T>(), &value, 1);
  }
  void word(const std::string& name, uint64_t value)
  {
    uint32_t parts[2] = {(uint32_t)value, (uint32_t)(value >> 32)};
    put(name, t_u32, parts, 2);
  }
};

void write_state(writer_t& w, const std::string& prefix, const state_t& st, bool stores);

// ---- Replay: the step of a step file, run again by the host engine ----

// The number of arrays of `a` that differ from `b` in type, length or a byte or that `b` does
// not hold, plus the arrays that only `b` holds. meta/call, meta/step, meta/instance and the
// seconds are left out. `compared` gets the number of arrays of `a` that were looked at. With
// `out`, one line per such array is printed there.
int compare_files(const file_t& a, const file_t& b, int64_t& compared, FILE* out = nullptr);

// A state without rows and columns, for read_state and replay_t::load to fill.
state_t empty_state();

struct replay_t {
  int family = 0;  // meta/family
  int mode   = 0;  // meta/batch_mode
  tolerances_t tol;
  std::vector<int32_t> list;
  // What bound propagation keeps between calls.
  bool explicit_bounds = false;
  std::vector<uint8_t> pending, steps;

  // Reads what a replay needs of the file: the above, the state the step found (into a state
  // made by empty_state()) and a record stack that can take its fixed columns. False with a
  // text when the file is not complete.
  bool load(const file_t& file, state_t& st, postsolve_t& ps, std::string& error);
  // Lists the rows of the step again and calls the family once; under set_step_limit(1) that
  // call is the step. The position of GPRS_BATCH is the caller's (proto::set_mode). Returns
  // the seconds of the call; `work` gets the work units it spent.
  double run(state_t& st, postsolve_t& ps, rule_result_t& result, int64_t& work) const;
};

// ---- The switch ----

namespace detail {
extern bool active_value;
extern int64_t step_limit_value;
}  // namespace detail

// GPRS_STEP_DUMP is set, or configure() switched the dumps on.
inline bool active() { return detail::active_value; }
// For tools: the directory (empty switches off), the selection and the name of the instance.
// Starts a new index file.
void configure(const std::string& dir, const std::string& select, const std::string& instance);
// The name in the file names; the tools pass the base name of the model file.
void set_instance(const std::string& name);
// A batch call ends after this many steps and leaves the rest of its list; 0 for no limit.
// Only for the replay of a dumped step.
void set_step_limit(int64_t steps);
inline int64_t step_limit() { return detail::step_limit_value; }

// One batch step, on the stack of the family. With the switch off the constructor and every
// member return at once.
class scope_t {
 public:
  // After the family took and sorted its list.
  scope_t(int family,
          int64_t step,
          const state_t& st,
          const std::vector<int32_t>& list,
          const rule_result_t& result,
          const work_budget_t& budget);
  ~scope_t();
  scope_t(const scope_t&)            = delete;
  scope_t& operator=(const scope_t&) = delete;

  // The step gets a file: the family records what it finds and writes its arrays.
  bool recording() const { return file_open; }
  writer_t& file() { return writer; }
  // Clock marks: start() after the family wrote its part of before/, found() after FIND (it
  // writes the activities), applied() after APPLY.
  void start();
  void found(const state_t& st);
  void applied();
  // What the index reports of the step.
  int64_t candidates = 0;
  int64_t touched    = 0;
  int64_t deleted    = 0;
  int64_t kept       = 0;
  // Writes after/ and status/, closes the file and writes the index line.
  void finish(const state_t& st, const rule_result_t& result, const work_budget_t& budget);

 private:
  using clock_type     = std::chrono::steady_clock;
  bool on              = false;
  bool file_open       = false;
  bool finished        = false;
  int family           = 0;
  int64_t call         = 0;
  int64_t step         = 0;
  int64_t listed       = 0;
  int64_t live         = 0;
  int64_t entries      = 0;
  int64_t findings     = 0;
  int64_t records      = 0;
  int64_t work         = 0;
  double seconds_find  = 0.;
  double seconds_apply = 0.;
  clock_type::time_point mark;
  std::string path;
  writer_t writer;
};

}  // namespace step_dump

namespace proto {
// The data of bound propagation that outlives a call, for the dump and its replay.
void export_propagation_work(const bound_propagation_t& family,
                             bool& explicit_bounds,
                             std::vector<uint8_t>& pending,
                             std::vector<uint8_t>& steps);
void import_propagation_work(bound_propagation_t& family,
                             bool explicit_bounds,
                             const std::vector<uint8_t>& pending,
                             const std::vector<uint8_t>& steps);
}  // namespace proto

}  // namespace gprs
