/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Scratch code of milestone M0; see gprs/step_dump.hpp.

#include <gprs/batch_proto.hpp>
#include <gprs/presolve.hpp>
#include <gprs/step_dump.hpp>

#include <cstdlib>
#include <cstring>
#include <limits>

namespace gprs {
namespace step_dump {

namespace {

constexpr char magic[9]        = "GPRSSTP1";
constexpr int32_t file_version = 1;
constexpr int32_t auto_sizes   = 5;

struct selector_t {
  int family;
  int64_t call;
  int64_t step;
};

struct config_t {
  std::string dir;
  std::string instance = "model";
  bool select_all      = false;
  bool select_auto     = false;
  bool after_stores    = false;
  std::vector<selector_t> chosen;
  // auto: the first step of the first call and one step per size, per family.
  bool auto_first[2]            = {false, false};
  bool auto_size[2][auto_sizes] = {{false}, {false}};
  FILE* index                   = nullptr;
};

config_t& config()
{
  static config_t c;
  return c;
}

void parse_select(config_t& c, const std::string& select)
{
  c.select_all  = false;
  c.select_auto = false;
  c.chosen.clear();
  for (int f = 0; f < 2; ++f) {
    c.auto_first[f] = false;
    for (int k = 0; k < auto_sizes; ++k) {
      c.auto_size[f][k] = false;
    }
  }
  size_t begin = 0;
  while (begin <= select.size()) {
    size_t end = select.find(',', begin);
    if (end == std::string::npos) { end = select.size(); }
    std::string item = select.substr(begin, end - begin);
    begin            = end + 1;
    if (item.empty() || item == "none") { continue; }
    if (item == "all") {
      c.select_all = true;
    } else if (item == "auto") {
      c.select_auto = true;
    } else {
      selector_t s{item.compare(0, 5, "prop:") == 0 ? 1 : 0, 0, 0};
      size_t first  = item.find(':');
      size_t second = first == std::string::npos ? first : item.find(':', first + 1);
      if (second == std::string::npos ||
          (item.compare(0, 5, "rows:") != 0 && item.compare(0, 5, "prop:") != 0)) {
        std::fprintf(stderr, "GPRS_STEP_SELECT: cannot read '%s'\n", item.c_str());
        std::exit(2);
      }
      s.call = std::atoll(item.c_str() + first + 1);
      s.step = std::atoll(item.c_str() + second + 1);
      c.chosen.push_back(s);
    }
  }
}

void open_index(config_t& c)
{
  if (c.index) {
    std::fclose(c.index);
    c.index = nullptr;
  }
  if (c.dir.empty()) { return; }
  std::string path = c.dir + "/" + c.instance + ".steps.csv";
  c.index          = std::fopen(path.c_str(), "w");
  if (!c.index) {
    std::fprintf(stderr, "GPRS_STEP_DUMP: cannot write %s\n", path.c_str());
    std::exit(2);
  }
  std::fprintf(c.index,
               "family,call,step,batch_mode,listed,live,entries,work,findings,records,deleted,"
               "kept,candidates,touched,next_listed,outcome,seconds_find,seconds_apply,file\n");
}

bool init_from_env()
{
  const char* dir = std::getenv("GPRS_STEP_DUMP");
  if (!dir || !*dir) { return false; }
  config_t& c        = config();
  c.dir              = dir;
  const char* select = std::getenv("GPRS_STEP_SELECT");
  const char* stores = std::getenv("GPRS_STEP_AFTER_STORES");
  const char* inst   = std::getenv("GPRS_STEP_INSTANCE");
  c.after_stores     = stores && std::atoi(stores) != 0;
  if (inst && *inst) { c.instance = inst; }
  parse_select(c, select ? select : "auto");
  return true;
}

bool selected(config_t& c, int family, int64_t call, int64_t step, int64_t listed)
{
  if (c.select_all) { return true; }
  for (const selector_t& s : c.chosen) {
    if (s.family == family && s.call == call && s.step == step) { return true; }
  }
  if (!c.select_auto) { return false; }
  bool take = false;
  if (call == 0 && step == 0 && !c.auto_first[family]) {
    c.auto_first[family] = true;
    take                 = true;
  }
  int64_t size = 100;
  for (int k = 0; k < auto_sizes; ++k, size *= 10) {
    if (!c.auto_size[family][k] && 2 * listed >= size && listed <= 2 * size) {
      c.auto_size[family][k] = true;
      take                   = true;
    }
  }
  return take;
}

template <typename T>
void put_enum(writer_t& w, const std::string& name, const std::vector<T>& v)
{
  w.put(name, t_u8, v.data(), v.size());
}

void write_store(writer_t& w, const std::string& p, const line_store_t& s, bool slots)
{
  w.array(p + "start", s.start);
  w.array(p + "used", s.used);
  w.array(p + "capacity", s.capacity);
  w.array(p + "size", s.size);
  if (!slots) { return; }
  w.array(p + "index", s.index);
  w.array(p + "value", s.value);
  w.array(p + "twin", s.twin);
}

void write_activity(writer_t& w, const std::string& p, const activity_t& a)
{
  w.array(p + "hi", a.hi);
  w.array(p + "lo", a.lo);
  w.array(p + "inf_count", a.inf_count);
  w.array(p + "inf_slot", a.inf_slot);
  w.array(p + "max_term", a.max_term);
  w.array(p + "updates", a.updates);
}

void write_frontier(writer_t& w, const std::string& p, const frontier_set_t& f)
{
  w.array(p + "pending", f.pending);
  w.scalar(p + "lists", (int32_t)f.list.size());
  for (size_t l = 0; l < f.list.size(); ++l) {
    w.array(p + "list/" + std::to_string(l), f.list[l]);
  }
}

template <typename T>
bool take(const file_t& file, const std::string& name, std::vector<T>& out, std::string& error)
{
  const array_t* a = file.find(name);
  if (!a || type_size(a->type) != sizeof(T)) {
    error = "no array " + name;
    return false;
  }
  out = file.get<T>(name);
  return true;
}

bool read_store(const file_t& file, const std::string& p, line_store_t& s, std::string& error)
{
  return take(file, p + "start", s.start, error) && take(file, p + "used", s.used, error) &&
         take(file, p + "capacity", s.capacity, error) && take(file, p + "size", s.size, error) &&
         take(file, p + "index", s.index, error) && take(file, p + "value", s.value, error) &&
         take(file, p + "twin", s.twin, error);
}

bool read_activity(const file_t& file, const std::string& p, activity_t& a, std::string& error)
{
  return take(file, p + "hi", a.hi, error) && take(file, p + "lo", a.lo, error) &&
         take(file, p + "inf_count", a.inf_count, error) &&
         take(file, p + "inf_slot", a.inf_slot, error) &&
         take(file, p + "max_term", a.max_term, error) &&
         take(file, p + "updates", a.updates, error);
}

bool read_frontier(const file_t& file, const std::string& p, frontier_set_t& f, std::string& error)
{
  if (!take(file, p + "pending", f.pending, error)) { return false; }
  int32_t lists = file.scalar<int32_t>(p + "lists", -1);
  if (lists < 0) {
    error = "no array " + p + "lists";
    return false;
  }
  f.list.assign(lists, std::vector<int32_t>());
  for (int32_t l = 0; l < lists; ++l) {
    if (!take(file, p + "list/" + std::to_string(l), f.list[l], error)) { return false; }
  }
  return true;
}

}  // namespace

namespace detail {
bool active_value        = init_from_env();
int64_t step_limit_value = 0;
}  // namespace detail

void configure(const std::string& dir, const std::string& select, const std::string& instance)
{
  config_t& c = config();
  c.dir       = dir;
  if (!instance.empty()) { c.instance = instance; }
  parse_select(c, select);
  detail::active_value = !dir.empty();
  open_index(c);
}

void set_instance(const std::string& name)
{
  config_t& c = config();
  if (std::getenv("GPRS_STEP_INSTANCE")) { return; }
  c.instance = name;
  if (c.index) { open_index(c); }
}

void set_step_limit(int64_t steps) { detail::step_limit_value = steps; }

// ---- File ----

bool writer_t::open(const std::string& path)
{
  out = std::fopen(path.c_str(), "wb");
  if (!out) { return false; }
  std::fwrite(magic, 1, 8, out);
  return true;
}

void writer_t::close()
{
  if (out) { std::fclose(out); }
  out = nullptr;
}

void writer_t::put(const std::string& name, uint32_t type, const void* data, uint64_t count)
{
  static const char zeros[8] = {};
  uint32_t length            = name.size();
  std::fwrite(&length, 4, 1, out);
  std::fwrite(&type, 4, 1, out);
  std::fwrite(&count, 8, 1, out);
  std::fwrite(name.data(), 1, length, out);
  std::fwrite(zeros, 1, (8 - length % 8) % 8, out);
  uint64_t bytes = count * type_size(type);
  if (bytes > 0) { std::fwrite(data, 1, bytes, out); }
  std::fwrite(zeros, 1, (8 - bytes % 8) % 8, out);
}

bool file_t::load(const std::string& path, std::string& error)
{
  names.clear();
  arrays.clear();
  FILE* in = std::fopen(path.c_str(), "rb");
  if (!in) {
    error = "cannot open " + path;
    return false;
  }
  char head[8];
  bool ok = std::fread(head, 1, 8, in) == 8 && std::memcmp(head, magic, 8) == 0;
  if (!ok) { error = path + " is no step file"; }
  while (ok) {
    uint32_t length, type;
    uint64_t count;
    if (std::fread(&length, 4, 1, in) != 1) { break; }
    ok = std::fread(&type, 4, 1, in) == 1 && std::fread(&count, 8, 1, in) == 1 && type >= 1 &&
         type <= 6 && length < 4096;
    if (!ok) {
      error = path + ": broken array header";
      break;
    }
    std::string name((length + 7) / 8 * 8, '\0');
    ok = std::fread(&name[0], 1, name.size(), in) == name.size();
    name.resize(length);
    array_t a;
    a.type         = type;
    a.count        = count;
    uint64_t bytes = count * type_size(type);
    a.bytes.resize((bytes + 7) / 8 * 8);
    ok = ok && std::fread(a.bytes.data(), 1, a.bytes.size(), in) == a.bytes.size();
    a.bytes.resize(bytes);
    if (!ok) {
      error = path + ": array " + name + " is cut short";
      break;
    }
    names.push_back(name);
    arrays[name] = std::move(a);
  }
  std::fclose(in);
  return ok;
}

void write_state(writer_t& w, const std::string& p, const state_t& st, bool stores)
{
  w.scalar(p + "nrows", st.nrows);
  w.scalar(p + "ncols", st.ncols);
  write_store(w, p + "csr/", st.csr, stores);
  write_store(w, p + "csc/", st.csc, stores);
  w.array(p + "row_lower", st.row_lower);
  w.array(p + "row_upper", st.row_upper);
  w.array(p + "row_alive", st.row_alive);
  w.array(p + "row_free_size", st.row_free_size);
  w.array(p + "row_version", st.row_version);
  w.array(p + "row_singletons", st.row_singletons);
  write_activity(w, p + "min_act/", st.min_act);
  write_activity(w, p + "max_act/", st.max_act);
  w.array(p + "col_lower", st.col_lower);
  w.array(p + "col_upper", st.col_upper);
  w.array(p + "cost", st.cost);
  put_enum(w, p + "col_type", st.col_type);
  put_enum(w, p + "col_status", st.col_status);
  w.array(p + "down_locks", st.down_locks);
  w.array(p + "up_locks", st.up_locks);
  w.array(p + "implied_lower", st.implied_lower);
  w.array(p + "implied_upper", st.implied_upper);
  w.array(p + "implied_lower_row", st.implied_lower_row);
  w.array(p + "implied_upper_row", st.implied_upper_row);
  w.array(p + "implied_lower_version", st.implied_lower_version);
  w.array(p + "implied_upper_version", st.implied_upper_version);
  double offset[2] = {st.objective_offset.hi, st.objective_offset.lo};
  w.put(p + "objective_offset", t_f64, offset, 2);
  int64_t counters[8] = {st.live_rows,
                         st.live_cols,
                         st.live_nnz,
                         st.fixed_nnz,
                         st.bound_changes,
                         st.side_changes,
                         st.coefficient_changes,
                         st.slot_visits};
  w.put(p + "counters", t_i64, counters, 8);
  write_frontier(w, p + "row_frontier/", st.row_frontier);
  write_frontier(w, p + "col_frontier/", st.col_frontier);
}

bool read_state(const file_t& file, const std::string& p, state_t& st, std::string& error)
{
  st.nrows = file.scalar<int32_t>(p + "nrows", -1);
  st.ncols = file.scalar<int32_t>(p + "ncols", -1);
  std::vector<double> offset;
  std::vector<int64_t> counters;
  bool ok = st.nrows >= 0 && st.ncols >= 0 && read_store(file, p + "csr/", st.csr, error) &&
            read_store(file, p + "csc/", st.csc, error) &&
            take(file, p + "row_lower", st.row_lower, error) &&
            take(file, p + "row_upper", st.row_upper, error) &&
            take(file, p + "row_alive", st.row_alive, error) &&
            take(file, p + "row_free_size", st.row_free_size, error) &&
            take(file, p + "row_version", st.row_version, error) &&
            take(file, p + "row_singletons", st.row_singletons, error) &&
            read_activity(file, p + "min_act/", st.min_act, error) &&
            read_activity(file, p + "max_act/", st.max_act, error) &&
            take(file, p + "col_lower", st.col_lower, error) &&
            take(file, p + "col_upper", st.col_upper, error) &&
            take(file, p + "cost", st.cost, error) &&
            take(file, p + "col_type", st.col_type, error) &&
            take(file, p + "col_status", st.col_status, error) &&
            take(file, p + "down_locks", st.down_locks, error) &&
            take(file, p + "up_locks", st.up_locks, error) &&
            take(file, p + "implied_lower", st.implied_lower, error) &&
            take(file, p + "implied_upper", st.implied_upper, error) &&
            take(file, p + "implied_lower_row", st.implied_lower_row, error) &&
            take(file, p + "implied_upper_row", st.implied_upper_row, error) &&
            take(file, p + "implied_lower_version", st.implied_lower_version, error) &&
            take(file, p + "implied_upper_version", st.implied_upper_version, error) &&
            take(file, p + "objective_offset", offset, error) && offset.size() == 2 &&
            take(file, p + "counters", counters, error) && counters.size() == 8 &&
            read_frontier(file, p + "row_frontier/", st.row_frontier, error) &&
            read_frontier(file, p + "col_frontier/", st.col_frontier, error);
  if (!ok) {
    if (error.empty()) { error = "the state below " + p + " is not complete"; }
    return false;
  }
  st.objective_offset    = dd_t{offset[0], offset[1]};
  st.live_rows           = counters[0];
  st.live_cols           = counters[1];
  st.live_nnz            = counters[2];
  st.fixed_nnz           = counters[3];
  st.bound_changes       = counters[4];
  st.side_changes        = counters[5];
  st.coefficient_changes = counters[6];
  st.slot_visits         = counters[7];
  st.lane_scratch.resize(2 * max_activity_lanes);
  return true;
}

// ---- Replay ----

int compare_files(const file_t& a, const file_t& b, int64_t& compared, FILE* out)
{
  auto left_out = [](const std::string& name) {
    return name == "meta/call" || name == "meta/step" || name == "meta/instance" ||
           name == "status/seconds_find" || name == "status/seconds_apply";
  };
  static const char* type_names[7] = {"?", "int32", "int64", "double", "uint8", "uint16", "uint32"};
  int differing                    = 0;
  compared                         = 0;
  for (const std::string& name : a.names) {
    if (left_out(name)) { continue; }
    const array_t* x = a.find(name);
    const array_t* y = b.find(name);
    ++compared;
    if (!y) {
      if (out) { std::fprintf(out, "  only in the first file: %s\n", name.c_str()); }
      ++differing;
      continue;
    }
    if (x->type != y->type || x->count != y->count) {
      if (out) {
        std::fprintf(out,
                     "  %s: %s[%llu] against %s[%llu]\n",
                     name.c_str(),
                     type_names[x->type],
                     (unsigned long long)x->count,
                     type_names[y->type],
                     (unsigned long long)y->count);
      }
      ++differing;
      continue;
    }
    if (x->bytes != y->bytes) {
      size_t at = 0;
      while (x->bytes[at] == y->bytes[at]) {
        ++at;
      }
      if (out) {
        std::fprintf(out,
                     "  %s: differs from element %llu\n",
                     name.c_str(),
                     (unsigned long long)(at / type_size(x->type)));
      }
      ++differing;
    }
  }
  for (const std::string& name : b.names) {
    if (!left_out(name) && !a.find(name)) {
      if (out) { std::fprintf(out, "  only in the second file: %s\n", name.c_str()); }
      ++differing;
    }
  }
  return differing;
}

state_t empty_state()
{
  model_t empty;
  empty.row_start.push_back(0);
  return state_t(empty, tolerances_t());
}

bool replay_t::load(const file_t& file, state_t& st, postsolve_t& ps, std::string& error)
{
  std::vector<double> t = file.get<double>("meta/tolerances");
  if (t.size() != 10 || !file.find("meta/family") || !file.find("list")) {
    error = "no meta/tolerances, meta/family or list";
    return false;
  }
  family                   = file.scalar<int32_t>("meta/family");
  mode                     = file.scalar<int32_t>("meta/batch_mode");
  tol.feasibility          = t[0];
  tol.dual                 = t[1];
  tol.zero                 = t[2];
  tol.integrality          = t[3];
  tol.infinite_term        = t[4];
  tol.activity_error_share = t[5];
  tol.implied_bound_step   = t[6];
  tol.side_error           = t[7];
  tol.cancellation         = t[8];
  tol.integral_drift_share = t[9];
  list                     = file.get<int32_t>("list");
  explicit_bounds          = file.scalar<int32_t>("before/prop/explicit_bounds") != 0;
  pending                  = file.get<uint8_t>("before/prop/pending");
  steps                    = file.get<uint8_t>("before/prop/steps");
  st.tol                   = tol;
  if (!read_state(file, "before/", st, error)) { return false; }
  ps       = postsolve_t();
  ps.nrows = st.nrows;
  ps.ncols = st.ncols;
  ps.col_type.resize(st.ncols);
  ps.col_removed.resize(st.ncols);
  for (int32_t j = 0; j < st.ncols; ++j) {
    ps.col_type[j]    = st.is_integer(j);
    ps.col_removed[j] = !st.is_live(j);
  }
  return true;
}

double replay_t::run(state_t& st, postsolve_t& ps, rule_result_t& result, int64_t& work) const
{
  options_t opt;
  opt.tol     = tol;
  int32_t own = family == 0 ? row_list::row_rules : row_list::propagation;
  for (int32_t row : list) {
    st.row_frontier.push(list_bit(own), row);
  }
  work_budget_t budget;
  budget.limit       = std::numeric_limits<int64_t>::max();
  budget.stall_limit = std::numeric_limits<int64_t>::max();
  std::chrono::steady_clock::time_point begin;
  if (family == 0) {
    row_rules_t rules;
    begin  = std::chrono::steady_clock::now();
    result = rules.run(st, budget, ps, opt);
  } else {
    bound_propagation_t propagation;
    proto::import_propagation_work(propagation, explicit_bounds, pending, steps);
    begin  = std::chrono::steady_clock::now();
    result = propagation.run(st, budget, ps, opt);
  }
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  work           = budget.used;
  return seconds;
}

// ---- One step ----

scope_t::scope_t(int family_,
                 int64_t step_,
                 const state_t& st,
                 const std::vector<int32_t>& list,
                 const rule_result_t& result,
                 const work_budget_t& budget)
{
  if (!active()) { return; }
  config_t& c = config();
  if (!c.index) { open_index(c); }
  on       = true;
  family   = family_;
  step     = step_;
  call     = proto::counters().calls[family];
  listed   = list.size();
  findings = result.findings;
  records  = result.records;
  work     = budget.used;
  for (int32_t row : list) {
    if (!st.row_alive[row]) { continue; }
    ++live;
    entries += st.csr.size[row];
  }
  if (selected(c, family, call, step, listed)) {
    path = c.instance + (family == 0 ? ".rows.c" : ".prop.c") + std::to_string(call) + ".s" +
           std::to_string(step) + ".step";
    if (!writer.open(c.dir + "/" + path)) {
      std::fprintf(stderr, "GPRS_STEP_DUMP: cannot write %s/%s\n", c.dir.c_str(), path.c_str());
      std::exit(2);
    }
    file_open = true;
    writer.scalar("meta/version", file_version);
    writer.scalar("meta/family", (int32_t)family);
    writer.scalar("meta/call", call);
    writer.scalar("meta/step", step);
    writer.scalar("meta/batch_mode", (int32_t)proto::mode());
    writer.put("meta/instance", t_u8, c.instance.data(), c.instance.size());
    const tolerances_t& t = st.tol;
    double tolerances[10] = {t.feasibility,
                             t.dual,
                             t.zero,
                             t.integrality,
                             t.infinite_term,
                             t.activity_error_share,
                             t.implied_bound_step,
                             t.side_error,
                             t.cancellation,
                             t.integral_drift_share};
    writer.put("meta/tolerances", t_f64, tolerances, 10);
    writer.word("meta/state_hash_before", state_hash(st));
    write_state(writer, "before/", st, true);
    writer.array("list", list);
  }
  mark = clock_type::now();
}

scope_t::~scope_t()
{
  if (file_open) { writer.close(); }
}

void scope_t::start()
{
  if (on) { mark = clock_type::now(); }
}

void scope_t::found(const state_t& st)
{
  if (!on) { return; }
  seconds_find = std::chrono::duration<double>(clock_type::now() - mark).count();
  if (file_open) {
    write_activity(writer, "find/min_act/", st.min_act);
    write_activity(writer, "find/max_act/", st.max_act);
  }
  mark = clock_type::now();
}

void scope_t::applied()
{
  if (on) { seconds_apply = std::chrono::duration<double>(clock_type::now() - mark).count(); }
}

void scope_t::finish(const state_t& st, const rule_result_t& result, const work_budget_t& budget)
{
  if (!on || finished) { return; }
  finished    = true;
  config_t& c = config();
  int outcome = result.outcome == rule_outcome_t::ok           ? 0
                : result.outcome == rule_outcome_t::infeasible ? 1
                                                               : 2;
  if (file_open) {
    write_state(writer, "after/", st, c.after_stores);
    writer.scalar("status/outcome", (int32_t)outcome);
    writer.scalar("status/findings", result.findings - findings);
    writer.scalar("status/records", result.records - records);
    writer.scalar("status/work", budget.used - work);
    writer.scalar("status/limited", (int32_t)result.limited);
    std::vector<int64_t> sizes;
    for (const std::vector<int32_t>& l : st.row_frontier.list) {
      sizes.push_back(l.size());
    }
    writer.array("status/row_list_sizes", sizes);
    sizes.clear();
    for (const std::vector<int32_t>& l : st.col_frontier.list) {
      sizes.push_back(l.size());
    }
    writer.array("status/col_list_sizes", sizes);
    writer.word("status/state_hash_after", state_hash(st));
    writer.scalar("status/seconds_find", seconds_find);
    writer.scalar("status/seconds_apply", seconds_apply);
    writer.close();
    file_open = false;
  }
  int own_list = family == 0 ? row_list::row_rules : row_list::propagation;
  std::fprintf(c.index,
               "%s,%lld,%lld,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%d,%.9f,"
               "%.9f,%s\n",
               family == 0 ? "rows" : "prop",
               (long long)call,
               (long long)step,
               proto::mode(),
               (long long)listed,
               (long long)live,
               (long long)entries,
               (long long)(budget.used - work),
               (long long)(result.findings - findings),
               (long long)(result.records - records),
               (long long)deleted,
               (long long)kept,
               (long long)candidates,
               (long long)touched,
               (long long)st.row_frontier.list[own_list].size(),
               outcome,
               seconds_find,
               seconds_apply,
               path.c_str());
  std::fflush(c.index);
}

}  // namespace step_dump
}  // namespace gprs
