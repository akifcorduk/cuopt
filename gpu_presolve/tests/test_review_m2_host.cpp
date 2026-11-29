/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The review of the host tasks of the device state build (memory resource, array type,
// comparison of states, options and hook, reserved row account): what a reviewer tried against
// them, kept as tests.

#include "../tools/state_flags.hpp"
#include "harness.hpp"
#include "oracle.hpp"
#include "test_state_support.hpp"

#include <gprs/array.hpp>
#include <gprs/memory.hpp>
#include <gprs/presolve.hpp>
#include <gprs/state.hpp>
#include <gprs/state_compare.hpp>
#include <gprs/state_source.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace gprs;

namespace {

using state_test::rng_t;

// Plain memory with a ledger. Every block it hands out is filled with the byte `poison`, so that
// an element nobody wrote is neither zero nor a value of the engine, and lies between two fences
// that are looked at when it comes back. A block that comes back and is not out, or comes back
// with another size, is counted and not freed. An allocation can be refused by its number.
class ledger_memory_t final : public memory_resource_t {
 public:
  static constexpr unsigned char poison = 0xa5;
  static constexpr unsigned char fence  = 0x3c;
  static constexpr size_t fence_bytes   = memory_alignment;

  void* allocate(size_t bytes) override
  {
    if (bytes == 0) {
      ++zero_requests;
      return nullptr;
    }
    if (refuse_in > 0 && --refuse_in == 0) {
      ++refused;
      return nullptr;
    }
    unsigned char* whole = (unsigned char*)plain_host_memory().allocate(bytes + 2 * fence_bytes);
    if (whole == nullptr) { return nullptr; }
    std::memset(whole, fence, fence_bytes);
    std::memset(whole + fence_bytes, poison, bytes);
    std::memset(whole + fence_bytes + bytes, fence, fence_bytes);
    void* block = whole + fence_bytes;
    out[block]  = bytes;
    ++allocations;
    return block;
  }

  void deallocate(void* block, size_t bytes) noexcept override
  {
    auto found = out.find(block);
    if (found == out.end()) {
      ++foreign;
      return;
    }
    size_t real = found->second;
    wrong_size += real != bytes;
    unsigned char* whole = (unsigned char*)block - fence_bytes;
    for (size_t k = 0; k < fence_bytes; ++k) {
      fences_broken += whole[k] != fence || whole[fence_bytes + real + k] != fence;
    }
    out.erase(found);
    ++deallocations;
    plain_host_memory().deallocate(whole, real + 2 * fence_bytes);
  }

  memory_counters_t counters() const override
  {
    memory_counters_t c;
    for (const std::pair<void* const, size_t>& block : out) {
      c.bytes_now += block.second;
    }
    c.allocations = allocations;
    return c;
  }
  const char* name() const override { return "ledger"; }

  bool holds(const void* block) const { return out.count((void*)block) > 0; }
  // Nothing went wrong so far; blocks may be out.
  bool sound() const
  {
    return foreign == 0 && wrong_size == 0 && fences_broken == 0 && zero_requests == 0;
  }
  // The same, and every block is back.
  bool clean() const { return sound() && out.empty(); }

  std::map<void*, size_t> out;
  int64_t allocations   = 0;
  int64_t deallocations = 0;
  int64_t foreign       = 0;
  int64_t wrong_size    = 0;
  int64_t fences_broken = 0;
  int64_t zero_requests = 0;
  int64_t refused       = 0;
  // The allocation with this number from now on is refused; 0: none.
  int64_t refuse_in = 0;
};

template <typename T>
bool every_byte_is(const T* first, size_t n, unsigned char byte)
{
  const unsigned char* p = (const unsigned char*)first;
  for (size_t k = 0; k < n * sizeof(T); ++k) {
    if (p[k] != byte) { return false; }
  }
  return true;
}

template <typename T>
bool every_element_is(const T* first, size_t n, const T& value)
{
  for (size_t k = 0; k < n; ++k) {
    if (std::memcmp(first + k, &value, sizeof(T)) != 0) { return false; }
  }
  return true;
}

// What the engine relies on after a resize: new elements are zero, whatever the block held and
// whatever the array held there before it shrank; elements below the old size keep their value.
template <typename T>
void resize_leaves_what_a_vector_leaves(T value)
{
  ledger_memory_t memory;
  {
    array_t<T> a(memory);
    a.resize(37);
    GPRS_CHECK(every_byte_is(a.data(), 37, 0));
    std::fill(a.begin(), a.end(), value);
    a.resize(5);
    a.resize(37);
    GPRS_CHECK(every_element_is(a.data(), 5, value));
    GPRS_CHECK(every_byte_is(a.data() + 5, 32, 0));
    std::fill(a.begin(), a.end(), value);
    a.clear();
    GPRS_CHECK(a.empty() && a.capacity() >= 37);
    a.resize(20);
    GPRS_CHECK(every_byte_is(a.data(), 20, 0));
    // Elements that resize_for_overwrite left unwritten are zero after a resize down and up.
    a.resize_for_overwrite(37);
    GPRS_CHECK(every_byte_is(a.data(), 20, 0));
    a.resize(20);
    a.resize(37);
    GPRS_CHECK(every_byte_is(a.data(), 37, 0));
    // Growth into a new block: the elements move, the new ones are zero.
    std::fill(a.begin(), a.end(), value);
    size_t capacity = a.capacity();
    a.resize(capacity + 100);
    GPRS_CHECK(a.capacity() >= 2 * capacity);
    GPRS_CHECK(every_element_is(a.data(), 37, value));
    GPRS_CHECK(every_byte_is(a.data() + 37, capacity + 100 - 37, 0));
    a.assign(11, value);
    a.resize(64);
    GPRS_CHECK(every_element_is(a.data(), 11, value));
    GPRS_CHECK(every_byte_is(a.data() + 11, 53, 0));
    a.resize(3);
    a.resize(9, value);
    GPRS_CHECK(every_element_is(a.data(), 9, value));
    // A shrinking assign writes its elements and nothing behind them.
    a.resize(40);
    a.assign(4, value);
    GPRS_CHECK(a.size() == 4 && every_element_is(a.data(), 4, value));
    a.resize(40);
    GPRS_CHECK(every_byte_is(a.data() + 4, 36, 0));

    // resize_for_overwrite on a fresh block writes nothing, or 0xff with assertions; the
    // elements it keeps stay when a resize moves them.
    array_t<T> b(memory);
    b.resize_for_overwrite(13);
#if defined(GPRS_ASSERT) && GPRS_ASSERT
    unsigned char unwritten = 0xff;
#else
    unsigned char unwritten = ledger_memory_t::poison;
#endif
    GPRS_CHECK(every_byte_is(b.data(), 13, unwritten));
    b.resize(4 * b.capacity() + 1);
    GPRS_CHECK(every_byte_is(b.data(), 13, unwritten));
    GPRS_CHECK(every_byte_is(b.data() + 13, b.size() - 13, 0));
    b.resize_for_overwrite(2);
    GPRS_CHECK(b.size() == 2 && every_byte_is(b.data(), 2, unwritten));
  }
  GPRS_CHECK(memory.clean());
  GPRS_CHECK_EQ(memory.allocations, memory.deallocations);
}

model_t random_model(uint64_t seed, int32_t nrows, int32_t ncols, double density, int32_t long_rows)
{
  rng_t rng(seed);
  state_test::model_options_t o;
  o.nrows       = nrows;
  o.ncols       = ncols;
  o.density     = density;
  o.long_rows   = long_rows;
  model_t model = state_test::random_model(rng, o);
  // Both variable types in every model with two columns.
  if (ncols > 1) {
    model.col_type[0] = 1;
    model.col_type[1] = 0;
  }
  return model;
}

// Every byte of every array of the list, with the lengths.
struct digest_t {
  uint64_t h = 0xcbf29ce484222325ull;
  void bytes(const void* p, size_t n)
  {
    const unsigned char* b = (const unsigned char*)p;
    for (size_t k = 0; k < n; ++k) {
      h ^= b[k];
      h *= 0x100000001b3ull;
    }
  }
  template <typename A>
  void operator()(const char*, const A& array)
  {
    uint64_t n = array.size();
    bytes(&n, sizeof(n));
    if (n > 0) { bytes(array.data(), n * sizeof(typename A::value_type)); }
  }
};

uint64_t array_digest(const state_t& st)
{
  digest_t digest;
  for_each_state_array(st, digest);
  return digest.h;
}

bool equal_states(const state_t& a, const state_t& b, std::string* why = nullptr)
{
  std::string report;
  bool equal = compare_states(a, b, report);
  if (why != nullptr) { *why = report; }
  return equal && report.empty();
}

// The arrays of a state that live on a memory resource (array_t): how many there are, how many
// hold elements, how many are not on `memory`, and their bytes.
struct arrays_t {
  const memory_resource_t* memory = nullptr;
  int32_t arrays                  = 0;
  int32_t vectors                 = 0;
  int32_t filled                  = 0;
  int32_t others                  = 0;
  int32_t misaligned              = 0;
  size_t object_bytes             = 0;
  size_t bytes                    = 0;
  size_t rounded                  = 0;
  uintptr_t low                   = std::numeric_limits<uintptr_t>::max();
  uintptr_t high                  = 0;
  template <typename T>
  void operator()(const char*, const array_t<T>& a)
  {
    ++arrays;
    object_bytes += sizeof(a);
    others += &a.memory() != memory;
    size_t n = a.size() * sizeof(T);
    bytes += n;
    rounded += (n + memory_alignment - 1) / memory_alignment * memory_alignment;
    if (n == 0) { return; }
    ++filled;
    misaligned += (uintptr_t)a.data() % memory_alignment != 0;
    low  = std::min(low, (uintptr_t)a.data());
    high = std::max(high, (uintptr_t)a.data() + n);
  }
  template <typename T>
  void operator()(const char*, const std::vector<T>&)
  {
    ++vectors;
  }
};

arrays_t arrays_of(const state_t& st, const memory_resource_t& memory)
{
  arrays_t count;
  count.memory = &memory;
  for_each_state_array(st, count);
  return count;
}

// Arrays of the state that are not on `memory`, the pointer of the state included.
int32_t arrays_not_on(const state_t& st, const memory_resource_t& memory)
{
  return arrays_of(st, memory).others + (st.memory != &memory);
}

// The names and lengths of the list.
struct listed_t {
  std::vector<std::string> names;
  std::vector<size_t> sizes;
  template <typename A>
  void operator()(const char* name, const A& array)
  {
    names.push_back(name);
    sizes.push_back(array.size());
  }
};

// One change of the array with the number `target` of the list.
//   kind 0, 1, 2: one bit of its first, of a middle, of its last element;
//   kind 3: one element less; kind 4: one element more.
struct change_t {
  change_t(int32_t target_array, int32_t change_kind) : target(target_array), kind(change_kind) {}
  int32_t target;
  int32_t kind;
  int32_t index = 0;
  int64_t place = -1;
  bool done     = false;
  template <typename A>
  void operator()(const char*, A& array)
  {
    if (index++ != target) { return; }
    size_t n = array.size();
    if (kind <= 2) {
      if (n == 0) { return; }
      place                  = kind == 0 ? 0 : (kind == 1 ? n / 2 : n - 1);
      unsigned char* element = (unsigned char*)(array.data() + place);
      element[0] ^= 1;
      done = true;
    } else if (kind == 3) {
      if (n == 0) { return; }
      array.pop_back();
      done = true;
    } else {
      array.push_back(typename A::value_type());
      done = true;
    }
  }
};

// The bits of a double into the last element of the floating-point array with the number
// `target` of the list.
struct plant_t {
  plant_t(int32_t target_array, uint64_t pattern) : target(target_array), bits(pattern) {}
  int32_t target;
  uint64_t bits;
  int32_t index = 0;
  bool done     = false;
  std::string name;
  void operator()(const char* array_name, array_t<double>& a)
  {
    if (index++ != target || a.empty()) { return; }
    std::memcpy(&a[a.size() - 1], &bits, sizeof(bits));
    name = array_name;
    done = true;
  }
  template <typename A>
  void operator()(const char*, A&)
  {
    ++index;
  }
};

// Changes one bit of every element of the arrays that are named, and keeps their blocks.
struct mark_t {
  std::vector<const char*> names;
  std::map<std::string, const void*> blocks;
  template <typename T>
  void mark(const char* name, array_t<T>& a)
  {
    for (const char* wanted : names) {
      if (std::strcmp(wanted, name) != 0 || a.empty()) { continue; }
      for (T& element : a) {
        ((unsigned char*)&element)[0] ^= 2;
      }
      blocks[name] = a.data();
    }
  }
};

// Arrays of the list whose block is the one kept under their name.
struct same_block_t {
  explicit same_block_t(const std::map<std::string, const void*>& kept) : blocks(&kept) {}
  const std::map<std::string, const void*>* blocks;
  int32_t same = 0;
  template <typename A>
  void operator()(const char* name, const A& a)
  {
    auto found = blocks->find(name);
    same += found != blocks->end() && found->second == (const void*)a.data();
  }
};

// A live entry of a live column, as its row slot, or -1.
int64_t some_free_entry(const state_t& st, rng_t& rng)
{
  if (st.nrows == 0) { return -1; }
  int32_t first = rng.below(st.nrows);
  for (int32_t k = 0; k < st.nrows; ++k) {
    int32_t i = (first + k) % st.nrows;
    if (!st.row_alive[i] || st.csr.used[i] == 0) { continue; }
    int32_t skip = rng.below(st.csr.used[i]);
    for (int32_t t = 0; t < st.csr.used[i]; ++t) {
      int64_t e = st.csr.begin(i) + (skip + t) % st.csr.used[i];
      if (st.csr.live(e) && st.is_live(st.csr.index[e])) { return e; }
    }
  }
  return -1;
}

// One operation that moves, deletes or compacts entries, the same on every state of the list
// (they are equal, so one choice fits all). False when there was nothing to do.
bool storage_step(const std::vector<state_t*>& states,
                  rng_t& rng,
                  int64_t& moves,
                  int64_t& rebuilds)
{
  const state_t& st = *states[0];
  int32_t draw      = rng.below(100);
  if (draw < 6) {
    for (state_t* s : states) {
      s->rebuild();
    }
    ++rebuilds;
    return true;
  }
  if (draw < 14) {
    for (state_t* s : states) {
      s->compact_sparse_lines();
    }
    return true;
  }
  int64_t e = some_free_entry(st, rng);
  if (e < 0) { return false; }
  int32_t row = st.csc.index[st.csr.twin[e]];
  if (draw < 24) {
    for (state_t* s : states) {
      s->delete_entry(e);
    }
    return true;
  }
  if (draw < 34) {
    double value = 1 + rng.below(9);
    for (state_t* s : states) {
      s->set_coefficient(e, value);
    }
    return true;
  }
  // The entry moves into a live column that the row does not hold: the column gets a slot, and
  // a column without a free slot moves to the end of the store, which grows.
  for (int32_t attempt = 0; attempt < 12; ++attempt) {
    int32_t col = rng.below(st.ncols);
    if (!st.is_live(col) || st.find_entry(row, col) >= 0) { continue; }
    double value = (rng.chance(0.5) ? -1. : 1.) * (1 + rng.below(9));
    for (state_t* s : states) {
      s->move_entry(e, col, value);
    }
    ++moves;
    return true;
  }
  return false;
}

// A state source of the review: the arrays come from a state that the host builds on `memory`,
// which also is the memory of the call's state; `groups` says which of the four groups of a
// device build are handed over.
class review_source_t final : public state_source_t {
 public:
  memory_resource_t& host_arrays(const state_options_t&) override { return *memory; }

  bool build(const model_t& model,
             const options_t& options,
             built_arrays_t& out,
             state_build_report_t& report) override
  {
    ++calls;
    if (fail != fallback_t::none) {
      report.fallback       = fail;
      report.seconds_device = 1.;
      report.seconds_upload = 1.;
      return false;
    }
    state_t st(model, options.tol, *memory);
    if (groups & built_group::column_store) {
      out.csc.start = std::move(st.csc.start);
      out.csc.size  = std::move(st.csc.size);
      out.csc.index = std::move(st.csc.index);
      out.csc.value = std::move(st.csc.value);
      out.csc.twin  = std::move(st.csc.twin);
      out.csr.twin  = std::move(st.csr.twin);
    }
    if (groups & built_group::locks) {
      out.down_locks = std::move(st.down_locks);
      out.up_locks   = std::move(st.up_locks);
    }
    if (groups & built_group::singletons) { out.row_singletons = std::move(st.row_singletons); }
    if (groups & built_group::activities) {
      out.min_act = std::move(st.min_act);
      out.max_act = std::move(st.max_act);
    }
    out.groups = groups & (built_group::column_store | built_group::locks |
                           built_group::singletons | built_group::activities);
    return true;
  }

  memory_resource_t* memory = &plain_host_memory();
  uint32_t groups           = 0;
  fallback_t fail           = fallback_t::none;
  int32_t calls             = 0;
};

// What a presolve returns but its seconds and how its state was built.
bool same_result(const result_t& a, const result_t& b)
{
  return a.status == b.status && a.hash == b.hash && a.phase_hash == b.phase_hash &&
         a.build_hash == b.build_hash && a.rounds == b.rounds && a.rebuilds == b.rebuilds &&
         a.fixed_point == b.fixed_point && a.dual_findings == b.dual_findings &&
         model_hash(a.reduced) == model_hash(b.reduced) &&
         postsolve_hash(a.postsolve) == postsolve_hash(b.postsolve);
}

int take_flag(std::vector<const char*> words, options_t& o)
{
  std::vector<char*> argv;
  for (const char* word : words) {
    argv.push_back((char*)word);
  }
  int i = 0;
  return gprs_tools::take_state_flag((int)argv.size(), argv.data(), i, o);
}

// The arrays of one group, moved out of a state into `built`.
void move_group(state_t& donor, uint32_t group, built_arrays_t& built)
{
  if (group == built_group::column_store) {
    built.csc.start = std::move(donor.csc.start);
    built.csc.size  = std::move(donor.csc.size);
    built.csc.index = std::move(donor.csc.index);
    built.csc.value = std::move(donor.csc.value);
    built.csc.twin  = std::move(donor.csc.twin);
    built.csr.twin  = std::move(donor.csr.twin);
  } else if (group == built_group::locks) {
    built.down_locks = std::move(donor.down_locks);
    built.up_locks   = std::move(donor.up_locks);
  } else if (group == built_group::singletons) {
    built.row_singletons = std::move(donor.row_singletons);
  } else if (group == built_group::activities) {
    built.min_act = std::move(donor.min_act);
    built.max_act = std::move(donor.max_act);
  } else if (group == built_group::derived) {
    built.csr.used              = std::move(donor.csr.used);
    built.csr.capacity          = std::move(donor.csr.capacity);
    built.csr.size              = std::move(donor.csr.size);
    built.csc.used              = std::move(donor.csc.used);
    built.csc.capacity          = std::move(donor.csc.capacity);
    built.row_alive             = std::move(donor.row_alive);
    built.row_free_size         = std::move(donor.row_free_size);
    built.row_version           = std::move(donor.row_version);
    built.col_status            = std::move(donor.col_status);
    built.implied_lower         = std::move(donor.implied_lower);
    built.implied_upper         = std::move(donor.implied_upper);
    built.implied_lower_row     = std::move(donor.implied_lower_row);
    built.implied_upper_row     = std::move(donor.implied_upper_row);
    built.implied_lower_version = std::move(donor.implied_lower_version);
    built.implied_upper_version = std::move(donor.implied_upper_version);
  } else {
    built.csr.start = std::move(donor.csr.start);
    built.csr.index = std::move(donor.csr.index);
    built.csr.value = std::move(donor.csr.value);
    built.row_lower = std::move(donor.row_lower);
    built.row_upper = std::move(donor.row_upper);
    built.col_lower = std::move(donor.col_lower);
    built.col_upper = std::move(donor.col_upper);
    built.cost      = std::move(donor.cost);
    built.col_type  = std::move(donor.col_type);
  }
  built.groups = group;
}

void mark_arrays(mark_t& marker, built_arrays_t& built)
{
  marker.mark("csc.value", built.csc.value);
  marker.mark("csc.twin", built.csc.twin);
  marker.mark("csr.twin", built.csr.twin);
  marker.mark("down_locks", built.down_locks);
  marker.mark("up_locks", built.up_locks);
  marker.mark("row_singletons", built.row_singletons);
  marker.mark("min_act.hi", built.min_act.hi);
  marker.mark("min_act.lo", built.min_act.lo);
  marker.mark("min_act.inf_count", built.min_act.inf_count);
  marker.mark("min_act.inf_slot", built.min_act.inf_slot);
  marker.mark("min_act.max_term", built.min_act.max_term);
  marker.mark("min_act.updates", built.min_act.updates);
  marker.mark("max_act.hi", built.max_act.hi);
  marker.mark("max_act.lo", built.max_act.lo);
  marker.mark("max_act.inf_count", built.max_act.inf_count);
  marker.mark("max_act.inf_slot", built.max_act.inf_slot);
  marker.mark("max_act.max_term", built.max_act.max_term);
  marker.mark("max_act.updates", built.max_act.updates);
  marker.mark("row_alive", built.row_alive);
  marker.mark("row_free_size", built.row_free_size);
  marker.mark("row_version", built.row_version);
  marker.mark("col_status", built.col_status);
  marker.mark("implied_lower", built.implied_lower);
  marker.mark("implied_upper", built.implied_upper);
  marker.mark("implied_lower_row", built.implied_lower_row);
  marker.mark("implied_upper_row", built.implied_upper_row);
  marker.mark("implied_lower_version", built.implied_lower_version);
  marker.mark("implied_upper_version", built.implied_upper_version);
  marker.mark("cost", built.cost);
  marker.mark("col_type", built.col_type);
}

}  // namespace

GPRS_TEST(review_m2_array_resize_down_and_up_is_zero)
{
  resize_leaves_what_a_vector_leaves<double>(-2.5);
  resize_leaves_what_a_vector_leaves<int32_t>(-7);
  resize_leaves_what_a_vector_leaves<int64_t>(int64_t(1) << 40);
  resize_leaves_what_a_vector_leaves<uint8_t>(1);
  resize_leaves_what_a_vector_leaves<uint32_t>(0xfffffffe);
  resize_leaves_what_a_vector_leaves<col_status_t>(col_status_t::removed);
  resize_leaves_what_a_vector_leaves<col_type_t>(col_type_t::integer);
}

GPRS_TEST(review_m2_array_assigned_to_itself_and_swapped)
{
  ledger_memory_t first, second;
  {
    array_t<int64_t> a(first);
    a.assign(100, 7);
    a[3]                  = -1;
    const int64_t* data   = a.data();
    array_t<int64_t>& too = a;
    a                     = too;
    GPRS_CHECK(a.size() == 100 && a.data() == data && a[3] == -1 && a[99] == 7);
    a = std::move(too);
    GPRS_CHECK(a.size() == 100 && a.data() == data && a[3] == -1 && a[99] == 7);
    GPRS_CHECK_EQ(first.allocations, 1);

    // A swap exchanges blocks and resources; each block goes back where it came from.
    array_t<int64_t> b(second);
    b.assign(20, 2);
    const int64_t* other = b.data();
    std::swap(a, b);
    GPRS_CHECK(a.data() == other && &a.memory() == &second && a.size() == 20);
    GPRS_CHECK(b.data() == data && &b.memory() == &first && b.size() == 100);
    GPRS_CHECK(second.holds(a.data()) && first.holds(b.data()));
    // A move assignment gives the block of the target back to the target's resource.
    b = std::move(a);
    GPRS_CHECK(first.out.empty() && first.deallocations == 1);
    GPRS_CHECK(b.data() == other && &b.memory() == &second);
    GPRS_CHECK(a.empty() && a.data() == nullptr && a.capacity() == 0);
    // The array that was moved from can be used again.
    a.resize(4);
    GPRS_CHECK(a.size() == 4 && a[3] == 0);
    // A copy assignment keeps the resource of the target; a copy lives with its source.
    array_t<int64_t> c(first);
    c = b;
    GPRS_CHECK(&c.memory() == &first && c == b && c.data() != b.data() && first.holds(c.data()));
    array_t<int64_t> d(c);
    GPRS_CHECK(&d.memory() == &first && d == c && d.data() != c.data());
    array_t<int64_t> none(second);
    c = none;
    GPRS_CHECK(c.empty() && &c.memory() == &first);
    c = std::vector<int64_t>{4, 5, 6};
    GPRS_CHECK(c.size() == 3 && c[2] == 6 && &c.memory() == &first);
  }
  GPRS_CHECK(first.clean() && second.clean());
  GPRS_CHECK_EQ(first.allocations, first.deallocations);
  GPRS_CHECK_EQ(second.allocations, second.deallocations);
}

GPRS_TEST(review_m2_array_compares_as_a_vector)
{
  double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> v{1., -0., nan}, w{1., 0., nan}, zeros{0., -0.}, other_zeros{-0., 0.};
  std::vector<double> short_one{1., 0.};
  array_t<double> a, b, z;
  a                                = v;
  b                                = w;
  z                                = zeros;
  const array_t<double>& a_too     = a;
  const std::vector<double>& v_too = v;
  // As for two vectors: a NaN equals nothing, the two zeros are equal.
  GPRS_CHECK((a == a_too) == (v == v_too) && (a == v) == (v == v_too) && (v == a) == (v == v_too));
  GPRS_CHECK((a != b) == (v != w) && (a != w) == (v != w) && (w != a) == (w != v));
  GPRS_CHECK(z == other_zeros && !(z != other_zeros) && other_zeros == z);
  a.resize(2);
  b.resize(2);
  GPRS_CHECK(a == b && !(a != b));
  b.resize(1);
  GPRS_CHECK(a != b && !(a == b) && !(b == short_one) && short_one != b);
  array_t<double> none, none_too;
  GPRS_CHECK(none == none_too && none == std::vector<double>() && none != a);
}

GPRS_TEST(review_m2_state_refused_block_leaves_nothing_out)
{
  // The build of a state asks for one block per array. Each of them refused in turn: the
  // constructor throws, and every block that was handed out before is back.
  model_t model = random_model(21, 9, 14, 0.4, 1);
  ledger_memory_t probe;
  {
    state_t st(model, tolerances_t(), probe);
  }
  int64_t blocks = probe.allocations;
  GPRS_CHECK_EQ(blocks, (int64_t)state_arrays);
  GPRS_CHECK(probe.clean());
  int32_t thrown = 0;
  for (int64_t k = 1; k <= blocks; ++k) {
    ledger_memory_t memory;
    memory.refuse_in = k;
    try {
      state_t st(model, tolerances_t(), memory);
    } catch (const std::bad_alloc&) {
      ++thrown;
    }
    GPRS_CHECK(memory.clean() && memory.refused == 1);
    GPRS_CHECK_EQ(memory.allocations, k - 1);
  }
  GPRS_CHECK_EQ(thrown, (int32_t)blocks);
  // The same while a state takes arrays that something else built: the source's arrays, the
  // taken ones and the derived ones are all back.
  int32_t thrown_in_call = 0;
  for (int64_t k = 1; k <= 2 * blocks; ++k) {
    ledger_memory_t memory;
    review_source_t source;
    source.memory    = &memory;
    source.groups    = built_group::column_store | built_group::activities;
    memory.refuse_in = k;
    bool threw       = false;
    options_t options;
    options.state.state_build = state_build_t::device;
    try {
      std::optional<state_t> state;
      state_build_report_t report;
      build_call_state(model, options, &source, state, report);
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    GPRS_CHECK(memory.clean());
    GPRS_CHECK(threw == (memory.refused == 1));
    thrown_in_call += threw;
  }
  // The source's state and what the call's state derives beside the 18 arrays it takes.
  GPRS_CHECK_EQ(thrown_in_call, (int32_t)(2 * blocks - 18));
}

GPRS_TEST(review_m2_state_grows_and_rebuilds_on_its_memory)
{
  // Entries move between columns until the column store has grown many times, lines are
  // compacted and the stores rebuilt: a state on the ledger (poisoned blocks, fences) and one
  // on plain memory stay equal byte for byte, a copy taken on the way too, and every block of
  // the ledger comes back with its size.
  int64_t moves = 0, rebuilds = 0, grown = 0, replaced = 0;
  for (uint64_t seed = 1; seed <= 12; ++seed) {
    rng_t rng(900 + seed);
    int32_t nrows = 8 + rng.below(30), ncols = 8 + rng.below(30);
    model_t model = random_model(seed, nrows, ncols, 0.25, seed % 3 == 0 ? 1 : 0);
    tolerances_t tol;
    if (seed % 4 == 0) { tol.infinite_term = 50.; }
    ledger_memory_t memory, copy_memory;
    {
      state_t on_ledger(model, tol, memory);
      size_t build_blocks = memory.out.size();
      state_t plain(model, tol);
      GPRS_CHECK(equal_states(on_ledger, plain));
      std::optional<state_t> copy;
      bool assigned = false;
      for (int32_t step = 0; step < 1500; ++step) {
        size_t slots      = on_ledger.csc.index.size();
        uintptr_t columns = (uintptr_t)on_ledger.csc.index.data();
        std::vector<state_t*> states{&on_ledger, &plain};
        if (copy.has_value()) { states.push_back(&*copy); }
        if (!storage_step(states, rng, moves, rebuilds)) { continue; }
        grown += on_ledger.csc.index.size() > slots;
        replaced += (uintptr_t)on_ledger.csc.index.data() != columns;
        if (step % 16 == 0 || step < 40) {
          std::string why;
          if (!equal_states(on_ledger, plain, &why)) {
            GPRS_CHECK(why.empty());
            GPRS_CHECK_EQ(step, -1);
            return;
          }
          GPRS_CHECK_EQ(state_hash(on_ledger), state_hash(plain));
          GPRS_CHECK(arrays_not_on(on_ledger, memory) == 0 && memory.sound());
        }
        if (!copy.has_value() && step >= 300) {
          // A copy lives on the memory of its source and goes on alone.
          copy.emplace(on_ledger);
          GPRS_CHECK(arrays_not_on(*copy, memory) == 0);
        }
        if (!assigned && step >= 700) {
          assigned = true;
          // An assigned state has its arrays on the memory of its source; the blocks it held
          // before go back to their resource.
          state_t elsewhere(model, tol, copy_memory);
          GPRS_CHECK_EQ(copy_memory.out.size(), build_blocks);
          elsewhere = on_ledger;
          GPRS_CHECK(copy_memory.clean());
          GPRS_CHECK(arrays_not_on(elsewhere, memory) == 0);
          GPRS_CHECK(equal_states(elsewhere, on_ledger));
          // The other way round, and a swap: every state knows where its arrays are.
          state_t back(model, tol, copy_memory);
          std::swap(back, elsewhere);
          GPRS_CHECK(arrays_not_on(back, memory) == 0 && equal_states(back, on_ledger));
          GPRS_CHECK(arrays_not_on(elsewhere, copy_memory) == 0);
          GPRS_CHECK(elsewhere.consistency_error().empty());
          state_t& self = back;
          back          = self;
          GPRS_CHECK(arrays_not_on(back, memory) == 0 && equal_states(back, on_ledger));
        }
      }
      GPRS_CHECK(on_ledger.consistency_error().empty());
      GPRS_CHECK(copy.has_value() && assigned && equal_states(*copy, on_ledger));
      GPRS_CHECK_EQ(array_digest(on_ledger), array_digest(plain));
      on_ledger.rebuild();
      plain.rebuild();
      GPRS_CHECK(equal_states(on_ledger, plain));
      GPRS_CHECK(arrays_not_on(on_ledger, memory) == 0);
      // The source goes first; its copy still holds its own blocks.
      state_t last(std::move(on_ledger));
      GPRS_CHECK(arrays_not_on(last, memory) == 0 && equal_states(last, plain));
    }
    GPRS_CHECK(memory.clean() && copy_memory.clean());
    GPRS_CHECK_EQ(memory.allocations, memory.deallocations);
  }
  std::printf(
    "    %lld moved entries, %lld steps that grew the column store, %lld that replaced "
    "its block, %lld rebuilds\n",
    (long long)moves,
    (long long)grown,
    (long long)replaced,
    (long long)rebuilds);
  GPRS_CHECK(moves >= 5000 && grown >= 500 && replaced >= 100 && rebuilds >= 300);
}

GPRS_TEST(review_m2_presolve_on_the_ledger_gives_the_host_result)
{
  // Whole presolves whose state lives on the ledger (through the hook, with the host building
  // every group, or a part of the device's four): results, phase hashes and record stacks are
  // those of a call without a source, on models with integer and continuous columns, and every
  // block is back afterwards with its fences whole.
  oracle::generator_options_t mixed;
  mixed.max_rows                      = 9;
  mixed.max_enum_cols                 = 6;
  mixed.max_line_cols                 = 4;
  oracle::generator_options_t columns = mixed;
  columns.p_singleton_col             = 0.5;
  columns.max_singleton_cols          = 4;
  options_t host_options;
  host_options.phase_hashes = true;
  options_t options         = host_options;
  options.state.state_build = state_build_t::device;
  int32_t reduced = 0, integer_columns = 0, continuous_columns = 0, rebuilt = 0, grew = 0;
  int64_t later_blocks = 0;
  for (uint64_t seed = 1; seed <= 400; ++seed) {
    oracle::case_t c     = oracle::generate(5000 + seed, seed % 2 == 0 ? mixed : columns);
    const model_t& model = c.model;
    result_t host        = presolve(model, host_options);
    ledger_memory_t memory;
    review_source_t source;
    source.memory   = &memory;
    source.groups   = seed % 3 == 0 ? 0 : (uint32_t)(seed % 16);
    result_t result = presolve(model, options, &source);
    if (!same_result(host, result)) {
      GPRS_CHECK(same_result(host, result));
      GPRS_CHECK_EQ(seed, (uint64_t)0);
      return;
    }
    GPRS_CHECK(result.state_build.built_by == built_by_t::device && source.calls == 1);
    GPRS_CHECK(memory.clean());
    GPRS_CHECK_EQ(memory.allocations, memory.deallocations);
    if (source.groups == 0) {
      // The source builds a state and hands nothing over, and the call's state is built again:
      // every block beyond the two builds is growth or a replaced store.
      state_t built(model, options.tol);
      int64_t later = memory.allocations - 2 * arrays_of(built, plain_host_memory()).filled;
      GPRS_CHECK(later >= 0);
      later_blocks += later;
      grew += later > 0;
    }
    reduced += host.status == status_t::reduced || host.status == status_t::reduced_to_empty;
    rebuilt += host.rebuilds > 0;
    for (uint8_t type : model.col_type) {
      integer_columns += type == 1;
      continuous_columns += type == 0;
    }
  }
  // Small models seldom move a column to the end of the store; the instances do (the review ran
  // them through the same source).
  std::printf(
    "    400 cases: %d reduced, %d with a rebuild, %d integer and %d continuous columns; "
    "of 133 cases %d took %lld blocks after the build\n",
    reduced,
    rebuilt,
    integer_columns,
    continuous_columns,
    grew,
    (long long)later_blocks);
  GPRS_CHECK(reduced >= 100 && rebuilt >= 100);
  GPRS_CHECK(integer_columns >= 500 && continuous_columns >= 300);
}

GPRS_TEST(review_m2_memory_blocks_are_aligned_at_every_size)
{
  for (memory_resource_t* memory : {&plain_host_memory(), &huge_page_host_memory()}) {
    memory_counters_t before = memory->counters();
    std::vector<std::pair<void*, size_t>> blocks;
    std::vector<size_t> sizes;
    for (size_t bytes = 1; bytes <= 300; ++bytes) {
      sizes.push_back(bytes);
    }
    for (size_t bytes : {huge_page_bytes - 1, huge_page_bytes, huge_page_bytes + 1}) {
      sizes.push_back(bytes);
    }
    size_t sum = 0;
    for (size_t bytes : sizes) {
      unsigned char* block = (unsigned char*)memory->allocate(bytes);
      GPRS_REQUIRE(block != nullptr);
      GPRS_CHECK((uintptr_t)block % memory_alignment == 0);
      block[0]         = 1;
      block[bytes - 1] = 2;
      blocks.push_back({block, bytes});
      sum += bytes;
    }
    GPRS_CHECK_EQ(memory->counters().bytes_now, before.bytes_now + sum);
    GPRS_CHECK(memory->counters().bytes_peak >= before.bytes_now + sum);
    GPRS_CHECK_EQ(memory->counters().allocations, before.allocations + (int64_t)sizes.size());
    for (const std::pair<void*, size_t>& block : blocks) {
      memory->deallocate(block.first, block.second);
    }
    GPRS_CHECK_EQ(memory->counters().bytes_now, before.bytes_now);
  }
}

GPRS_TEST(review_m2_memory_sizes_that_cannot_be_had_are_refused)
{
  // Read through a volatile, so that no compiler sees a constant size above the largest object.
  volatile size_t top_value      = std::numeric_limits<size_t>::max();
  size_t top                     = top_value;
  memory_resource_t& plain       = plain_host_memory();
  memory_resource_t& huge        = huge_page_host_memory();
  memory_counters_t plain_before = plain.counters(), huge_before = huge.counters();
  // Half the address space, and sizes that pass the end of it when they are rounded up to
  // whole huge pages.
  for (size_t bytes : {top / 2, top - 100, top - (huge_page_bytes - 1), top - huge_page_bytes}) {
    GPRS_CHECK(huge.allocate(bytes) == nullptr);
    GPRS_CHECK(!huge.reserve(bytes));
    GPRS_CHECK(plain.reserve(bytes));  // ignored
  }
  GPRS_CHECK(plain.allocate(top / 2) == nullptr);
  GPRS_CHECK(huge.reserve(0));
  GPRS_CHECK_EQ(huge.counters().bytes_now, huge_before.bytes_now);
  GPRS_CHECK_EQ(huge.counters().bytes_peak, huge_before.bytes_peak);
  GPRS_CHECK_EQ(huge.counters().allocations, huge_before.allocations);
  GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before.bytes_now);
  GPRS_CHECK_EQ(plain.counters().allocations, plain_before.allocations);
  // Both resources still work, and an array that asks for such a block keeps what it has.
  for (memory_resource_t* memory : {&plain, &huge}) {
    array_t<double> a(*memory);
    a.assign(3, 1.5);
    for (size_t n : {top / 16, top / 8 - 10}) {
      bool threw = false;
      try {
        a.resize(n);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      GPRS_CHECK(threw && a.size() == 3 && a[2] == 1.5);
    }
    a.resize(1000);
    GPRS_CHECK(a[2] == 1.5 && a[999] == 0.);
  }
  GPRS_CHECK_EQ(huge.counters().bytes_now, huge_before.bytes_now);
}

GPRS_TEST(review_m2_memory_hint_serves_a_state_from_one_block)
{
  // For shapes with empty dimensions and with lengths around the alignment: the bytes of the
  // hint are the bytes of the arrays as they are, each rounded up to the alignment, and a
  // state built behind the hint takes one block from the system.
  memory_resource_t& huge = huge_page_host_memory();
  int32_t shapes[][2]     = {{0, 0},
                             {0, 7},
                             {7, 0},
                             {1, 1},
                             {3, 300},
                             {15, 16},
                             {16, 17},
                             {17, 15},
                             {64, 63},
                             {511, 9},
                             {9, 513},
                             {40, 1025}};
  for (const auto& shape : shapes) {
    for (double density : {0., 0.3}) {
      model_t model            = random_model(77 + shape[0], shape[0], shape[1], density, 0);
      size_t hint              = state_array_bytes(model.nrows, model.ncols, model.nnz());
      memory_counters_t before = huge.counters(), plain_before = plain_host_memory().counters();
      {
        GPRS_CHECK(huge.reserve(hint));
        state_t st(model, tolerances_t(), huge);
        GPRS_CHECK(huge.reserve(0));
        // The real arrays, counted from their lengths and element sizes.
        arrays_t real = arrays_of(st, huge);
        GPRS_CHECK_EQ(real.rounded, hint);
        GPRS_CHECK_EQ(real.misaligned, 0);
        GPRS_CHECK_EQ(real.others, 0);
        GPRS_CHECK_EQ(huge.counters().bytes_now, before.bytes_now + real.bytes);
        GPRS_CHECK_EQ(huge.counters().allocations, before.allocations + (hint > 0 ? 1 : 0));
        if (hint > 0) { GPRS_CHECK(real.high - real.low <= hint); }
        state_t plain(model, tolerances_t());
        GPRS_CHECK(equal_states(st, plain));
      }
      GPRS_CHECK_EQ(huge.counters().bytes_now, before.bytes_now);
      GPRS_CHECK_EQ(plain_host_memory().counters().bytes_now, plain_before.bytes_now);
#if !defined(__linux__)
      GPRS_CHECK_EQ(huge.counters().huge_bytes_asked, (size_t)0);
#endif
    }
  }
  // A hint that no allocation follows, a hint that replaces one with parts out, and a hint that
  // is ended twice: every block goes back.
  memory_counters_t before = huge.counters(), plain_before = plain_host_memory().counters();
  GPRS_CHECK(huge.reserve(1000) && huge.reserve(0) && huge.reserve(0));
  GPRS_CHECK(huge.reserve(4096));
  uintptr_t first = (uintptr_t)huge.allocate(100);
  GPRS_CHECK(huge.reserve(8192));
  uintptr_t second = (uintptr_t)huge.allocate(100);
  uintptr_t third  = (uintptr_t)huge.allocate(100);
  GPRS_CHECK(first != 0 && second != 0 && third == second + 128 && second != first + 128);
  huge.deallocate((void*)second, 100);
  huge.deallocate((void*)first, 100);
  GPRS_CHECK(huge.reserve(0));
  // The block of the second hint has a part out and deals no further one.
  uintptr_t alone = (uintptr_t)huge.allocate(100);
  GPRS_CHECK(alone != 0 && alone != third + 128);
  huge.deallocate((void*)alone, 100);
  huge.deallocate((void*)third, 100);
  GPRS_CHECK_EQ(huge.counters().bytes_now, before.bytes_now);
  GPRS_CHECK_EQ(plain_host_memory().counters().bytes_now, plain_before.bytes_now);
  GPRS_CHECK_EQ(state_array_bytes(0, 0, 0), (size_t)0);
}

GPRS_TEST(review_m2_memory_create_pages_stays_inside_the_block)
{
  size_t page = 16384;
  std::vector<unsigned char> buffer(6 * page, 0x77);
  size_t offsets[] = {0, 1, 63, page - 1, page, page + 5};
  size_t lengths[] = {0, 1, 2, page - 1, page, page + 1, 3 * page + 7};
  for (size_t offset : offsets) {
    for (size_t length : lengths) {
      std::fill(buffer.begin(), buffer.end(), (unsigned char)0x77);
      create_pages(buffer.data() + offset, length);
      bool outside = true;
      for (size_t k = 0; k < buffer.size(); ++k) {
        if (k < offset || k >= offset + length) { outside = outside && buffer[k] == 0x77; }
      }
      GPRS_CHECK(outside);
    }
  }
}

GPRS_TEST(review_m2_compare_names_every_array_at_every_place)
{
  // Two equal states with every array of a build filled. For every array of the list: one bit
  // of its first, of a middle and of its last element, then one element less and one more;
  // each is reported for that array alone, with the place.
  model_t model = random_model(5, 13, 17, 0.4, 1);
  state_t base(model, tolerances_t());
  // Lists and masks with content beyond the construction.
  base.delete_row(2);
  double upper = base.col_lower[3] > -inf ? base.col_lower[3] + 1. : 5.;
  if (upper != base.col_upper[3]) { base.set_col_upper(3, upper); }
  listed_t listed;
  for_each_state_array(base, listed);
  int32_t arrays = (int32_t)listed.names.size();
  GPRS_CHECK_EQ(arrays,
                state_arrays + reserved_state_arrays + 2 + row_list::count + col_list::count);
  int32_t expected = 0;
  for (int32_t k = 0; k < arrays; ++k) {
    expected += listed.sizes[k] > 0 ? 5 : 1;
    if (k < state_arrays) { GPRS_CHECK(listed.sizes[k] > 0); }
  }

  int32_t found = 0, tried = 0;
  for (int32_t target = 0; target < arrays; ++target) {
    for (int32_t kind = 0; kind < 5; ++kind) {
      state_t changed(base);
      change_t change{target, kind};
      for_each_state_array(changed, change);
      if (!change.done) { continue; }
      ++tried;
      state_comparison_t result = compare_states(base, changed);
      bool named                = !result.equal && result.differences.size() == 1 &&
                   result.differences[0].name == listed.names[target];
      if (named && kind <= 2) {
        // A changed bit can make a double a NaN, which is reported beside the difference.
        const array_difference_t& d = result.differences[0];
        named = d.different == 1 && d.first == change.place && d.length_a == d.length_b;
      } else if (named) {
        const array_difference_t& d = result.differences[0];
        named                       = d.length_a == (int64_t)listed.sizes[target] &&
                d.length_b == d.length_a + (kind == 3 ? -1 : 1) && d.different == 0;
      }
      if (!named) {
        GPRS_CHECK(named);
        GPRS_CHECK_EQ(listed.names[target], std::string("(the array above)"));
        GPRS_CHECK_EQ(kind, -1);
      }
      found += named;
      std::string report;
      GPRS_CHECK(!compare_states(changed, base, report));
      GPRS_CHECK(report.find(listed.names[target]) != std::string::npos);
    }
  }
  GPRS_CHECK_EQ(tried, expected);
  GPRS_CHECK_EQ(found, tried);
}

GPRS_TEST(review_m2_compare_list_holds_every_member)
{
  // Member by member: the bytes of state_t are the arrays of the list, the two frontiers, the
  // scalars that compare_states names, and the three members it leaves out by intent.
  state_t st(random_model(6, 3, 4, 0.5, 0), tolerances_t());
  arrays_t count = arrays_of(st, plain_host_memory());
  GPRS_CHECK_EQ(count.arrays, state_arrays + reserved_state_arrays);
  GPRS_CHECK_EQ(count.vectors, 2 + row_list::count + col_list::count);
  size_t scalars = sizeof(st.nrows) + sizeof(st.ncols) + sizeof(st.tol) +
                   sizeof(st.objective_offset) + sizeof(st.live_rows) + sizeof(st.live_cols) +
                   sizeof(st.live_nnz) + sizeof(st.fixed_nnz) + sizeof(st.bound_changes) +
                   sizeof(st.side_changes) + sizeof(st.coefficient_changes);
  size_t left_out  = sizeof(st.slot_visits) + sizeof(st.lane_scratch) + sizeof(st.memory);
  size_t frontiers = sizeof(st.row_frontier) + sizeof(st.col_frontier);
  GPRS_CHECK_EQ(count.object_bytes + frontiers + scalars + left_out, sizeof(state_t));
  GPRS_CHECK_EQ(sizeof(frontier_set_t),
                sizeof(st.row_frontier.pending) + sizeof(st.row_frontier.list));
  GPRS_CHECK_EQ(sizeof(tolerances_t), 10 * sizeof(double));

  // Each scalar that the comparison names is reported when it differs, the three others not.
  state_t base(st);
  auto differs = [&base](state_t& changed, const char* name) {
    state_comparison_t result = compare_states(base, changed);
    return !result.equal && result.differences.empty() && result.scalars.size() == 1 &&
           result.scalars[0].find(name) == 0;
  };
  double* tolerances[] = {&st.tol.feasibility,
                          &st.tol.dual,
                          &st.tol.zero,
                          &st.tol.integrality,
                          &st.tol.infinite_term,
                          &st.tol.activity_error_share,
                          &st.tol.implied_bound_step,
                          &st.tol.side_error,
                          &st.tol.cancellation,
                          &st.tol.integral_drift_share};
  for (double* value : tolerances) {
    double kept = *value;
    *value      = kept * 2. + 1.;
    GPRS_CHECK(differs(st, "tol."));
    *value = kept;
  }
  st.objective_offset.hi   = -0.;
  base.objective_offset.hi = 0.;
  GPRS_CHECK(differs(st, "objective_offset.hi"));
  st.objective_offset.hi = 0.;
  st.objective_offset.lo += 1.;
  GPRS_CHECK(differs(st, "objective_offset.lo"));
  st.objective_offset.lo -= 1.;
  int32_t* small[]          = {&st.nrows, &st.ncols, &st.live_rows, &st.live_cols};
  const char* small_names[] = {"nrows", "ncols", "live_rows", "live_cols"};
  for (int32_t k = 0; k < 4; ++k) {
    ++*small[k];
    GPRS_CHECK(differs(st, small_names[k]));
    --*small[k];
  }
  int64_t* wide[] = {
    &st.live_nnz, &st.fixed_nnz, &st.bound_changes, &st.side_changes, &st.coefficient_changes};
  const char* wide_names[] = {
    "live_nnz", "fixed_nnz", "bound_changes", "side_changes", "coefficient_changes"};
  for (int32_t k = 0; k < 5; ++k) {
    ++*wide[k];
    GPRS_CHECK(differs(st, wide_names[k]));
    --*wide[k];
  }
  st.lane_scratch.pop_back();
  GPRS_CHECK(differs(st, "lane_scratch.size()"));
  st.lane_scratch.push_back(dd_t());
  st.slot_visits += 5;
  st.lane_scratch[0].hi = 99.;
  ledger_memory_t elsewhere;
  st.memory = &elsewhere;
  GPRS_CHECK(compare_states(base, st).equal);
  st.memory = base.memory;
}

GPRS_TEST(review_m2_compare_reports_nan_and_masks)
{
  model_t model = random_model(8, 9, 11, 0.5, 1);
  state_t base(model, tolerances_t());
  // A NaN of every kind, in every floating-point array, in one state and in both.
  uint64_t patterns[] = {0x7ff8000000000000ull,
                         0xfff8000000000000ull,
                         0x7ff0000000000001ull,
                         0xffffffffffffffffull,
                         0x7ff4000000000000ull};
  int32_t planted     = 0;
  for (int32_t target = 0; target < state_arrays; ++target) {
    for (uint64_t bits : patterns) {
      state_t one(base), both_a(base), both_b(base);
      plant_t plant{target, bits};
      for_each_state_array(one, plant);
      if (!plant.done) { continue; }
      ++planted;
      state_comparison_t result = compare_states(base, one);
      GPRS_CHECK(!result.equal && result.nan == 1 && result.differences.size() == 1);
      GPRS_CHECK(result.differences[0].name == plant.name && result.differences[0].nan_b == 1);
      plant_t again{target, bits}, third{target, bits};
      for_each_state_array(both_a, again);
      for_each_state_array(both_b, third);
      result = compare_states(both_a, both_b);
      GPRS_CHECK(!result.equal && result.nan == 2 && result.differences.size() == 1);
      GPRS_CHECK(result.differences[0].different == 0 && result.differences[0].nan_a == 1);
      std::string report;
      GPRS_CHECK(!compare_states(both_a, both_b, report));
      GPRS_CHECK(report.find(plant.name + ": 1 NaN") != std::string::npos);
    }
  }
  // 15 of the 45 arrays hold doubles.
  GPRS_CHECK_EQ(planted, 15 * 5);
  // An integer array whose bytes read as a NaN is no NaN.
  state_t integers(base);
  for (int64_t& twin : integers.csr.twin) {
    twin = (int64_t)0x7ff8000000000000ull;
  }
  state_comparison_t same = compare_states(integers, integers);
  GPRS_CHECK(same.equal && same.nan == 0);
  // The masks are in no hash: the comparison alone sees them.
  state_t masks(base);
  masks.row_frontier.pending[1] ^= 0x8000;
  GPRS_CHECK_EQ(state_hash(masks), state_hash(base));
  state_comparison_t result = compare_states(base, masks);
  GPRS_CHECK(!result.equal && result.differences.size() == 1);
  GPRS_CHECK(result.differences[0].name == "row_frontier.pending");
  GPRS_CHECK_EQ(result.differences[0].first, 1);
  masks.row_frontier.pending[1] ^= 0x8000;
  masks.col_frontier.pending.back() ^= 1;
  result = compare_states(base, masks);
  GPRS_CHECK(!result.equal && result.differences[0].name == "col_frontier.pending");
  // The two zeros differ.
  state_t zero(base);
  zero.cost[0] = 0.;
  state_t minus(zero);
  minus.cost[0] = -0.;
  GPRS_CHECK(!compare_states(zero, minus).equal);
}

GPRS_TEST(review_m2_constructor_takes_blocks_and_recomputes_nothing)
{
  // Arrays that the constructor takes are the blocks that were handed in, with their content
  // as it is: values that the host would not compute stay, nothing is allocated for them, and
  // everything that was not handed in is what the host builds.
  model_t model = random_model(31, 12, 15, 0.4, 1);
  tolerances_t tol;
  state_t host(model, tol);
  struct group_t {
    uint32_t group;
    // Arrays of the group that no later step of the build reads.
    std::vector<const char*> marked;
  };
  std::vector<group_t> groups = {{built_group::column_store, {"csc.value", "csc.twin", "csr.twin"}},
                                 {built_group::locks, {"down_locks", "up_locks"}},
                                 {built_group::singletons, {"row_singletons"}},
                                 {built_group::activities,
                                  {"min_act.hi",
                                   "min_act.lo",
                                   "min_act.inf_count",
                                   "min_act.inf_slot",
                                   "min_act.max_term",
                                   "min_act.updates",
                                   "max_act.hi",
                                   "max_act.lo",
                                   "max_act.inf_count",
                                   "max_act.inf_slot",
                                   "max_act.max_term",
                                   "max_act.updates"}},
                                 {built_group::derived,
                                  {"row_alive",
                                   "row_free_size",
                                   "row_version",
                                   "col_status",
                                   "implied_lower",
                                   "implied_upper",
                                   "implied_lower_row",
                                   "implied_upper_row",
                                   "implied_lower_version",
                                   "implied_upper_version"}},
                                 {built_group::input_copies, {"cost", "col_type"}}};
  for (const group_t& g : groups) {
    ledger_memory_t memory;
    {
      // A whole state on the ledger gives the arrays of the group; the rest of it is dropped.
      state_t donor(model, tol, memory);
      built_arrays_t built(memory);
      move_group(donor, g.group, built);
      mark_t marker;
      marker.names = g.marked;
      mark_arrays(marker, built);
      GPRS_CHECK_EQ(marker.blocks.size(), g.marked.size());

      int64_t before = memory.allocations;
      state_t st(model, tol, memory, std::move(built));
      // One block for every array of the groups that were not handed in.
      GPRS_CHECK_EQ(arrays_of(st, memory).filled, state_arrays);
      GPRS_CHECK_EQ(memory.allocations - before, (int64_t)arrays_of(donor, memory).filled);
      GPRS_CHECK(arrays_not_on(st, memory) == 0);

      // Exactly the marked arrays differ from the host's, in every element, and they are the
      // blocks that were handed in.
      state_comparison_t result = compare_states(host, st);
      GPRS_CHECK_EQ(result.differences.size(), g.marked.size());
      for (const array_difference_t& d : result.differences) {
        GPRS_CHECK(marker.blocks.count(d.name) == 1 && d.different == d.length_a);
      }
      same_block_t same_block(marker.blocks);
      for_each_state_array(st, same_block);
      GPRS_CHECK_EQ(same_block.same, (int32_t)g.marked.size());
      GPRS_CHECK(result.scalars.empty());
    }
    GPRS_CHECK(memory.clean());
  }
}

GPRS_TEST(review_m2_constructor_with_every_subset_of_the_groups)
{
  // All 64 subsets, on models with no row, no column, no entry, lengths around the alignment
  // and a row above the light rows, with two infinite-term limits: the state equals the host's
  // byte for byte, has its hash, and only the arrays that were not handed in are allocated.
  struct shape_t {
    int32_t nrows, ncols;
    double density;
    int32_t long_rows;
  };
  std::vector<shape_t> shapes = {{0, 0, 0., 0},
                                 {0, 5, 0., 0},
                                 {6, 0, 0., 0},
                                 {5, 7, 0., 0},
                                 {1, 1, 1., 1},
                                 {9, 13, 0.4, 0},
                                 {16, 17, 0.3, 1},
                                 {3, 300, 0.1, 1},
                                 {65, 63, 0.1, 0}};
  uint32_t all_groups[]       = {built_group::column_store,
                                 built_group::locks,
                                 built_group::singletons,
                                 built_group::activities,
                                 built_group::derived,
                                 built_group::input_copies};
  int32_t built_states        = 0;
  for (size_t s = 0; s < shapes.size(); ++s) {
    const shape_t& shape = shapes[s];
    model_t model = random_model(100 + s, shape.nrows, shape.ncols, shape.density, shape.long_rows);
    tolerances_t tol;
    if (s % 2 == 1) { tol.infinite_term = 50.; }
    state_t host(model, tol);
    uint64_t hash       = state_hash(host);
    int32_t host_filled = arrays_of(host, plain_host_memory()).filled;
    for (uint32_t groups = 0; groups <= built_group::all; ++groups) {
      ledger_memory_t memory;
      {
        state_t donor(model, tol, memory);
        built_arrays_t built(memory);
        for (uint32_t group : all_groups) {
          if (groups & group) { move_group(donor, group, built); }
        }
        built.groups   = groups;
        int64_t before = memory.allocations;
        state_t st(model, tol, memory, std::move(built));
        ++built_states;
        std::string why;
        if (!equal_states(host, st, &why) || state_hash(st) != hash) {
          GPRS_CHECK(why.empty());
          GPRS_CHECK_EQ(state_hash(st), hash);
          GPRS_CHECK_EQ(groups, (uint32_t)999);
          return;
        }
        GPRS_CHECK(arrays_not_on(st, memory) == 0 && st.consistency_error().empty());
        GPRS_CHECK_EQ(memory.allocations - before, (int64_t)arrays_of(donor, memory).filled);
        GPRS_CHECK_EQ(arrays_of(st, memory).filled, host_filled);
        GPRS_CHECK_EQ(st.lane_scratch.size(), host.lane_scratch.size());
      }
      GPRS_CHECK(memory.clean());
    }
  }
  GPRS_CHECK_EQ(built_states, 9 * 64);
}

GPRS_TEST(review_m2_size_switch_at_its_edges)
{
  model_t model = random_model(41, 10, 12, 0.4, 0);
  int64_t nnz   = model.nnz();
  GPRS_REQUIRE(nnz > 2);
  state_t host(model, tolerances_t());
  struct edge_t {
    state_build_t position;
    int64_t min_nnz;
    bool by_source;
  };
  int64_t largest           = std::numeric_limits<int64_t>::max();
  std::vector<edge_t> edges = {{state_build_t::automatic, nnz, true},
                               {state_build_t::automatic, nnz - 1, true},
                               {state_build_t::automatic, nnz + 1, false},
                               {state_build_t::automatic, 0, true},
                               {state_build_t::automatic, largest, false},
                               {state_build_t::host, 0, false},
                               {state_build_t::host, largest, false},
                               {state_build_t::device, nnz + 1, true},
                               {state_build_t::device, largest, true},
                               {state_build_t::device, 0, true}};
  for (const edge_t& edge : edges) {
    options_t options;
    options.state.state_build         = edge.position;
    options.state.state_build_min_nnz = edge.min_nnz;
    review_source_t source;
    source.groups = built_group::column_store;
    std::optional<state_t> state;
    state_build_report_t report;
    GPRS_CHECK(build_call_state(model, options, &source, state, report));
    GPRS_CHECK_EQ(source.calls, edge.by_source ? 1 : 0);
    GPRS_CHECK(report.built_by == (edge.by_source ? built_by_t::device : built_by_t::host));
    GPRS_CHECK(report.fallback == fallback_t::none && state.has_value());
    GPRS_CHECK(equal_states(*state, host));
    // Without a source every position is a host build, the forced one too.
    state_build_report_t alone;
    GPRS_CHECK(build_call_state(model, options, nullptr, state, alone));
    GPRS_CHECK(alone.built_by == built_by_t::host && equal_states(*state, host));
  }
  // A model without an entry has zero nonzeros: the default position sends it to the source
  // only with a threshold of zero.
  model_t empty = random_model(42, 3, 4, 0., 0);
  GPRS_REQUIRE(empty.nnz() == 0);
  for (int64_t min_nnz : {(int64_t)0, (int64_t)1}) {
    options_t options;
    options.state.state_build_min_nnz = min_nnz;
    review_source_t source;
    std::optional<state_t> state;
    state_build_report_t report;
    GPRS_CHECK(build_call_state(empty, options, &source, state, report));
    GPRS_CHECK_EQ(source.calls, min_nnz == 0 ? 1 : 0);
  }
  // The flags: the largest count is taken, a larger one and anything but digits are refused.
  options_t o;
  GPRS_CHECK_EQ(take_flag({"--state-build-min-nnz", "9223372036854775807"}, o), 1);
  GPRS_CHECK_EQ(o.state.state_build_min_nnz, largest);
  GPRS_CHECK_EQ(take_flag({"--state-build-min-nnz", "0"}, o), 1);
  GPRS_CHECK_EQ(o.state.state_build_min_nnz, 0);
  for (const char* text : {"9223372036854775808",
                           "99999999999999999999999",
                           "-1",
                           "+1",
                           " 1",
                           "1 ",
                           "1e6",
                           "0x10",
                           ""}) {
    GPRS_CHECK_EQ(take_flag({"--state-build-min-nnz", text}, o), -1);
    GPRS_CHECK_EQ(take_flag({"--byte-budget", text}, o), -1);
  }
  GPRS_CHECK_EQ(o.state.state_build_min_nnz, 0);
  GPRS_CHECK_EQ(o.state.byte_budget, 0);
}

GPRS_TEST(review_m2_failed_source_leaves_no_block_and_no_hint)
{
  // A source on the huge-page resource that fails after the hint: the host builds the state on
  // plain memory, and the block of the hint is back; with the switch at error nothing is built.
  model_t model            = random_model(51, 20, 25, 0.3, 1);
  memory_resource_t& huge  = huge_page_host_memory();
  memory_resource_t& plain = plain_host_memory();
  state_t host(model, tolerances_t());
  fallback_t reasons[] = {fallback_t::byte_budget,
                          fallback_t::device_memory,
                          fallback_t::host_memory,
                          fallback_t::size_plan};
  for (fallback_t reason : reasons) {
    for (device_failure_t failure : {device_failure_t::host, device_failure_t::error}) {
      memory_counters_t huge_before = huge.counters(), plain_before = plain.counters();
      {
        options_t options;
        options.state.state_build       = state_build_t::device;
        options.state.on_device_failure = failure;
        review_source_t source;
        source.memory = &huge;
        source.fail   = reason;
        std::optional<state_t> state;
        state_build_report_t report;
        bool built = build_call_state(model, options, &source, state, report);
        GPRS_CHECK_EQ(built, failure == device_failure_t::host);
        GPRS_CHECK(report.fallback == reason && source.calls == 1);
        GPRS_CHECK(report.seconds_upload == 0. && report.seconds_device == 0.);
        GPRS_CHECK(report.seconds_failed_attempt > 0.);
        // The block of the hint is back, and the thread has no hint left: a block that it asks
        // for now comes from the system on its own.
        GPRS_CHECK_EQ(huge.counters().bytes_now, huge_before.bytes_now);
        GPRS_CHECK_EQ(huge.counters().allocations, huge_before.allocations + 1);
        void* block = huge.allocate(64);
        GPRS_CHECK_EQ(huge.counters().allocations, huge_before.allocations + 2);
        huge.deallocate(block, 64);
        if (built) {
          GPRS_CHECK(report.built_by == built_by_t::host_after_device);
          GPRS_CHECK(arrays_not_on(*state, plain) == 0 && equal_states(*state, host));
        } else {
          GPRS_CHECK(!state.has_value() && report.built_by == built_by_t::host);
        }
        result_t result = presolve(model, options, &source);
        result_t alone  = presolve(model, options_t());
        if (built) {
          GPRS_CHECK(same_result(result, alone));
          GPRS_CHECK(result.state_build.built_by == built_by_t::host_after_device);
        } else {
          GPRS_CHECK(result.status == status_t::failed && result.state_build.fallback == reason);
          GPRS_CHECK(result.reduced.nrows == 0 && result.reduced.ncols == 0);
          GPRS_CHECK(result.rounds == 0 && result.phase_hash.empty());
          GPRS_CHECK_EQ(result.seconds_release, 0.);
        }
      }
      GPRS_CHECK_EQ(huge.counters().bytes_now, huge_before.bytes_now);
      GPRS_CHECK_EQ(plain.counters().bytes_now, plain_before.bytes_now);
    }
  }
}

GPRS_TEST(review_m2_row_account_is_in_no_hash)
{
  // The two reserved arrays are empty after a build and after a rebuild; filled by hand they
  // change no hash, and the state then fails its check and the comparison.
  model_t model = random_model(61, 8, 9, 0.5, 0);
  state_t st(model, tolerances_t());
  GPRS_CHECK(st.row_left.empty() && st.row_err.empty());
  GPRS_CHECK(st.consistency_error().empty());
  uint64_t hash = state_hash(st);
  st.rebuild();
  GPRS_CHECK(st.row_left.empty() && st.row_err.empty());
  state_t filled(model, tolerances_t());
  filled.row_left.assign(model.nrows, 1.);
  filled.row_err.assign(model.nrows, 2.);
  GPRS_CHECK_EQ(state_hash(filled), hash);
  GPRS_CHECK(!filled.consistency_error().empty());
  GPRS_CHECK(!compare_states(filled, state_t(model, tolerances_t())).equal);
  // The hint of a state does not count them: 22 arrays per row.
  GPRS_CHECK_EQ(state_array_bytes(1, 0, 0), (size_t)(22 * memory_alignment));
}
