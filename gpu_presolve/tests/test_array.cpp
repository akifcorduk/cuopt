/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "harness.hpp"
#include "test_state_support.hpp"

#include <gprs/array.hpp>
#include <gprs/state.hpp>
#include <gprs/state_compare.hpp>

#include <cmath>
#include <cstring>
#include <map>
#include <new>
#include <utility>
#include <vector>

using namespace gprs;

namespace {

// An array becomes a vector by name only: an array passed where a vector is expected, or
// assigned to one, does not compile, so no line copies an array of a state without saying so.
static_assert(!std::is_convertible<array_t<double>, std::vector<double>>::value &&
                !std::is_convertible<const array_t<int32_t>&, std::vector<int32_t>>::value &&
                !std::is_assignable<std::vector<double>&, const array_t<double>&>::value,
              "no implicit copy of an array into a vector");
static_assert(std::is_constructible<std::vector<double>, const array_t<double>&>::value,
              "std::vector<T>(array) is the named conversion");

// Plain memory that fills every block it hands out with the byte 0x5a, so that a test sees
// which bytes an array wrote; that puts guard bytes in front of every block and behind it and
// looks at them when the block comes back; and that checks the size of every block it gets back.
class marked_memory_t final : public memory_resource_t {
 public:
  static constexpr unsigned char mark  = 0x5a;
  static constexpr unsigned char guard = 0xc3;
  static constexpr size_t guard_bytes  = memory_alignment;

  void* allocate(size_t bytes) override
  {
    if (refuse || bytes == 0) { return nullptr; }
    unsigned char* whole = (unsigned char*)plain_host_memory().allocate(bytes + 2 * guard_bytes);
    std::memset(whole, guard, guard_bytes);
    std::memset(whole + guard_bytes, mark, bytes);
    std::memset(whole + guard_bytes + bytes, guard, guard_bytes);
    void* block   = whole + guard_bytes;
    blocks[block] = bytes;
    ++allocations;
    rounded_bytes += (bytes + memory_alignment - 1) / memory_alignment * memory_alignment;
    return block;
  }

  void deallocate(void* block, size_t bytes) noexcept override
  {
    auto found = blocks.find(block);
    if (found == blocks.end() || found->second != bytes) {
      ++wrong_returns;
    } else {
      blocks.erase(found);
    }
    ++deallocations;
    unsigned char* whole = (unsigned char*)block - guard_bytes;
    for (size_t k = 0; k < guard_bytes; ++k) {
      guards_written += whole[k] != guard || whole[guard_bytes + bytes + k] != guard;
    }
    plain_host_memory().deallocate(whole, bytes + 2 * guard_bytes);
  }

  memory_counters_t counters() const override
  {
    memory_counters_t c;
    for (const std::pair<void* const, size_t>& block : blocks) {
      c.bytes_now += block.second;
    }
    c.allocations = allocations;
    return c;
  }
  const char* name() const override { return "marked"; }

  size_t bytes_of(const void* block) const
  {
    auto found = blocks.find((void*)block);
    return found == blocks.end() ? 0 : found->second;
  }

  // Nothing is out, every block came back with its size, and no guard byte was written.
  bool clean() const { return blocks.empty() && wrong_returns == 0 && guards_written == 0; }
  // At the end of every test that used it, after its arrays are gone.
  ~marked_memory_t() { GPRS_CHECK(clean()); }

  std::map<void*, size_t> blocks;
  int64_t allocations    = 0;
  int64_t deallocations  = 0;
  int64_t wrong_returns  = 0;
  int64_t guards_written = 0;
  size_t rounded_bytes   = 0;
  bool refuse            = false;
};

template <typename T>
bool every_byte(const T* first, size_t n, unsigned char byte)
{
  const unsigned char* p = (const unsigned char*)first;
  for (size_t k = 0; k < n * sizeof(T); ++k) {
    if (p[k] != byte) { return false; }
  }
  return true;
}

template <typename T>
bool same(const array_t<T>& a, const std::vector<T>& v)
{
  if (a.size() != v.size() || a.empty() != v.empty()) { return false; }
  if (a.capacity() < a.size() || (size_t)(a.end() - a.begin()) != v.size()) { return false; }
  if (!(a == v) || !(v == a) || a != v || v != a) { return false; }
  for (size_t k = 0; k < v.size(); ++k) {
    if (std::memcmp(&a[k], &v[k], sizeof(T)) != 0 || a.data() + k != &a[k]) { return false; }
  }
  size_t k = 0;
  for (const T& x : a) {
    if (std::memcmp(&x, &v[k++], sizeof(T)) != 0) { return false; }
  }
  return true;
}

// Random sequences of every member, each mirrored on a std::vector.
template <typename T, typename Make>
void against_vector(uint64_t seed, Make make)
{
  state_test::rng_t rng(seed);
  marked_memory_t memory, other_memory;
  {
    array_t<T> a(memory);
    std::vector<T> v;
    for (int32_t step = 0; step < 4000; ++step) {
      int32_t op = rng.below(20);
      size_t n   = rng.chance(0.1) ? 0 : (size_t)rng.below(rng.chance(0.2) ? 600 : 40);
      T value    = make(rng);
      if (op == 0) {
        a.resize(n);
        v.resize(n);
      } else if (op == 1) {
        a.resize(n, value);
        v.resize(n, value);
      } else if (op == 2) {
        a.assign(n, value);
        v.assign(n, value);
      } else if (op == 3) {
        std::vector<T> source(n);
        for (T& x : source) {
          x = make(rng);
        }
        a.assign(source.begin(), source.end());
        v.assign(source.begin(), source.end());
      } else if (op == 4) {
        a.clear();
        v.clear();
      } else if (op == 5) {
        // The new elements get values at once, as after resize_for_overwrite.
        size_t old = a.size();
        a.resize_for_overwrite(n);
        v.resize(n);
        for (size_t k = old; k < n; ++k) {
          a[k] = v[k] = make(rng);
        }
      } else if (op == 6) {
        a.push_back(value);
        v.push_back(value);
      } else if (op == 7 && !v.empty()) {
        a.pop_back();
        v.pop_back();
      } else if (op == 8) {
        a.reserve(n);
        v.reserve(n);
      } else if (op == 9) {
        a.shrink_to_fit();
        GPRS_CHECK_EQ(a.capacity(), a.size());
      } else if (op == 10) {
        // A copy lives on the memory of its source and is a block of its own.
        array_t<T> copy(a);
        GPRS_CHECK(&copy.memory() == &memory && same(copy, v));
        GPRS_CHECK(copy.empty() || copy.data() != a.data());
        GPRS_CHECK_EQ(copy.capacity(), copy.size());
      } else if (op == 11) {
        // An assignment keeps the memory of the target.
        array_t<T> target(other_memory);
        target.resize(rng.below(50), value);
        target = a;
        GPRS_CHECK(&target.memory() == &other_memory && same(target, v));
        a = target;
        GPRS_CHECK(&a.memory() == &memory);
      } else if (op == 12) {
        array_t<T> moved(std::move(a));
        GPRS_CHECK(a.empty() && a.data() == nullptr && a.capacity() == 0);
        GPRS_CHECK(&moved.memory() == &memory && same(moved, v));
        a = std::move(moved);
        GPRS_CHECK(moved.empty() && moved.data() == nullptr);
      } else if (op == 13) {
        std::vector<T> source(n, value);
        a = source;
        v = source;
      } else if (op == 14 && !v.empty()) {
        size_t k = rng.below((int32_t)v.size());
        a[k] = v[k] = value;
      } else if (op == 15 && !v.empty()) {
        // A value of the array itself, while the array grows.
        size_t k = rng.below((int32_t)v.size());
        a.resize(a.size() + n, a[k]);
        v.resize(v.size() + n, T(v[k]));
        a.push_back(a[k]);
        v.push_back(T(v[k]));
      } else if (op == 16) {
        std::vector<T> as_vector(a);
        GPRS_CHECK(as_vector == v);
      } else if (op == 17) {
        std::fill(a.begin(), a.end(), value);
        std::fill(v.begin(), v.end(), value);
      } else if (op == 18) {
        const array_t<T>& read = a;
        GPRS_CHECK(read.data() == a.data() && read.begin() == a.begin() && read.end() == a.end());
      }
      if (!same(a, v)) {
        GPRS_CHECK(same(a, v));
        return;
      }
    }
  }
  GPRS_CHECK(memory.clean() && other_memory.clean());
  GPRS_CHECK_EQ(memory.allocations, memory.deallocations);
}

model_t small_model(uint64_t seed, int32_t nrows, int32_t ncols)
{
  state_test::rng_t rng(seed);
  state_test::model_options_t o;
  o.nrows   = nrows;
  o.ncols   = ncols;
  o.density = 0.3;
  return state_test::random_model(rng, o);
}

// Counts the arrays of a state that are on its memory resource (array_t) and those of them that
// are on another resource than `memory`; the masks and the lists are vectors.
struct on_memory_t {
  const memory_resource_t* memory;
  int32_t arrays = 0;
  int32_t others = 0;
  template <typename T>
  void operator()(const char*, const array_t<T>& a)
  {
    ++arrays;
    others += &a.memory() != memory;
  }
  template <typename T>
  void operator()(const char*, const std::vector<T>&)
  {
  }
};

// Arrays of the state that are not on `memory`, of the 45 that a build fills and the two
// reserved ones.
int32_t arrays_elsewhere(const state_t& st, const memory_resource_t& memory)
{
  on_memory_t count{&memory};
  for_each_state_array(st, count);
  GPRS_CHECK_EQ(count.arrays, state_arrays + reserved_state_arrays);
  return count.others;
}

}  // namespace

GPRS_TEST(array_matches_vector_double)
{
  for (uint64_t seed = 1; seed <= 6; ++seed) {
    against_vector<double>(seed, [](state_test::rng_t& rng) {
      return rng.chance(0.05) ? -0. : state_test::random_bound_value(rng);
    });
  }
}

GPRS_TEST(array_matches_vector_integers)
{
  for (uint64_t seed = 1; seed <= 4; ++seed) {
    against_vector<int32_t>(seed, [](state_test::rng_t& rng) { return (int32_t)rng.next(); });
    against_vector<int64_t>(seed, [](state_test::rng_t& rng) { return (int64_t)rng.next(); });
    against_vector<uint8_t>(seed, [](state_test::rng_t& rng) { return (uint8_t)rng.next(); });
    against_vector<uint32_t>(seed, [](state_test::rng_t& rng) { return (uint32_t)rng.next(); });
    against_vector<col_status_t>(seed,
                                 [](state_test::rng_t& rng) { return (col_status_t)rng.below(3); });
  }
}

GPRS_TEST(array_default_is_empty_on_plain_memory)
{
  array_t<double> a;
  GPRS_CHECK(a.empty() && a.size() == 0 && a.capacity() == 0);
  GPRS_CHECK(a.data() == nullptr && a.begin() == a.end());
  GPRS_CHECK(&a.memory() == &plain_host_memory());
  memory_counters_t before = plain_host_memory().counters();
  a.resize(1000);
  GPRS_CHECK_EQ(plain_host_memory().counters().bytes_now, before.bytes_now + 8000);
  GPRS_CHECK((uintptr_t)a.data() % memory_alignment == 0);
  array_t<double> copy(a);
  GPRS_CHECK(&copy.memory() == &plain_host_memory());
  a = array_t<double>();
  copy.clear();
  copy.shrink_to_fit();
  GPRS_CHECK_EQ(plain_host_memory().counters().bytes_now, before.bytes_now);
  // An empty array holds no block, whatever it is asked.
  marked_memory_t memory;
  array_t<int32_t> empty(memory);
  empty.resize(0);
  empty.assign(0, 7);
  empty.resize_for_overwrite(0);
  empty.reserve(0);
  empty.shrink_to_fit();
  empty = std::vector<int32_t>();
  array_t<int32_t> second(empty);
  second = empty;
  GPRS_CHECK_EQ(memory.allocations, 0);
  GPRS_CHECK(empty.data() == nullptr && second.data() == nullptr);
}

GPRS_TEST(array_growth_is_geometric)
{
  // One element at a time, by each of the growing members: the capacity at least doubles when
  // it changes, so the blocks are few and the copies linear.
  for (int32_t member = 0; member < 4; ++member) {
    marked_memory_t memory;
    array_t<int64_t> a(memory);
    size_t capacity = 0;
    int32_t changes = 0;
    for (int64_t n = 1; n <= 100000; ++n) {
      if (member == 0) {
        a.resize(n);
        a[n - 1] = n;
      } else if (member == 1) {
        a.resize(n, n);
      } else if (member == 2) {
        a.resize_for_overwrite(n);
        a[n - 1] = n;
      } else {
        a.push_back(n);
      }
      if (a.capacity() != capacity) {
        GPRS_CHECK(a.capacity() >= 2 * capacity);
        GPRS_CHECK_EQ(memory.bytes_of(a.data()), a.capacity() * sizeof(int64_t));
        capacity = a.capacity();
        ++changes;
      }
    }
    GPRS_CHECK(changes <= 18);
    GPRS_CHECK_EQ(memory.allocations, changes);
    GPRS_CHECK_EQ(memory.blocks.size(), (size_t)1);
    bool kept = true;
    for (int64_t n = 1; n <= 100000; ++n) {
      kept = kept && a[n - 1] == n;
    }
    GPRS_CHECK(kept);
  }
  // The step of move_column_to_end: the slots of a store grow by one column at a time.
  marked_memory_t memory;
  array_t<int32_t> slots(memory);
  slots.resize(1000, 3);
  int64_t before = memory.allocations;
  for (int32_t k = 0; k < 1000; ++k) {
    slots.resize(slots.size() + 8, -1);
  }
  GPRS_CHECK(memory.allocations - before <= 4);
  GPRS_CHECK(slots[999] == 3 && slots[1000] == -1 && slots[8999] == -1);
  // A jump past twice the capacity takes what it needs.
  slots.resize(10 * slots.capacity() + 1);
  GPRS_CHECK(slots.capacity() >= slots.size());
  // assign, reserve, a copy and an assignment take blocks of exactly their size.
  array_t<double> exact(memory);
  exact.assign(77, 1.5);
  GPRS_CHECK_EQ(exact.capacity(), (size_t)77);
  exact.reserve(100);
  GPRS_CHECK(exact.capacity() == 100 && exact.size() == 77 && exact[76] == 1.5);
  exact.reserve(10);
  GPRS_CHECK_EQ(exact.capacity(), (size_t)100);
  std::vector<double> source(333, 2.5);
  exact.assign(source.begin(), source.end());
  GPRS_CHECK(exact.capacity() == 333 && exact.size() == 333);
  exact = std::vector<double>(500, 3.5);
  GPRS_CHECK(exact.capacity() == 500 && exact[499] == 3.5);
  array_t<double> copy(exact);
  GPRS_CHECK_EQ(copy.capacity(), (size_t)500);
  // A smaller size keeps the block.
  const double* block = exact.data();
  exact.resize(3);
  exact.assign(20, 0.);
  exact.resize_for_overwrite(400);
  exact.clear();
  GPRS_CHECK(exact.data() == block && exact.capacity() == 500);
}

GPRS_TEST(array_resize_for_overwrite_writes_nothing)
{
#if defined(GPRS_ASSERT) && GPRS_ASSERT
  // A build with assertions marks what nobody wrote.
  constexpr unsigned char unwritten = 0xff;
#else
  constexpr unsigned char unwritten = marked_memory_t::mark;
#endif
  marked_memory_t memory;
  array_t<int32_t> a(memory);
  a.resize_for_overwrite(100);
  GPRS_CHECK_EQ(a.size(), (size_t)100);
  GPRS_CHECK(every_byte(a.data(), 100, unwritten));
  for (int32_t k = 0; k < 100; ++k) {
    a[k] = k + 1;
  }
  // Smaller and larger again inside the block: the elements below the smaller size stay.
  a.resize_for_overwrite(40);
  a.resize_for_overwrite(100);
  bool kept = true, rest = true;
  for (int32_t k = 0; k < 40; ++k) {
    kept = kept && a[k] == k + 1;
  }
  for (int32_t k = 40; k < 100; ++k) {
#if defined(GPRS_ASSERT) && GPRS_ASSERT
    rest = rest && a[k] == -1;
#else
    rest = rest && a[k] == k + 1;
#endif
  }
  GPRS_CHECK(kept && rest);
  // Into a new block: the old elements are copied and nothing else is written.
  for (int32_t k = 0; k < 100; ++k) {
    a[k] = k + 1;
  }
  a.resize_for_overwrite(150);
  kept = true;
  for (int32_t k = 0; k < 100; ++k) {
    kept = kept && a[k] == k + 1;
  }
  GPRS_CHECK(kept);
  GPRS_CHECK_EQ(a.capacity(), (size_t)200);
  GPRS_CHECK(every_byte(a.data() + 100, 50, unwritten));
  GPRS_CHECK(every_byte(a.data() + 150, 50, marked_memory_t::mark));

  // The other members write what std::vector writes, in every build.
  array_t<double> zero(memory);
  zero.resize(50);
  GPRS_CHECK(every_byte(zero.data(), 50, 0));
  array_t<int32_t> filled(memory);
  filled.resize(50, -1);
  GPRS_CHECK(every_byte(filled.data(), 50, 0xff));
  array_t<double> nan(memory);
  nan.resize_for_overwrite(4);
#if defined(GPRS_ASSERT) && GPRS_ASSERT
  GPRS_CHECK(std::isnan(nan[0]) && std::isnan(nan[3]));
#endif
}

GPRS_TEST(array_move_takes_the_block)
{
  marked_memory_t memory, other;
  array_t<double> a(memory);
  a.assign(1000, 4.5);
  const double* block  = a.data();
  int64_t allocations  = memory.allocations;
  int64_t deallocation = memory.deallocations;
  // Every byte of the block outside the elements is as the resource left it.
  a.resize(10);
  array_t<double> moved(std::move(a));
  GPRS_CHECK(moved.data() == block && moved.size() == 10 && moved.capacity() == 1000);
  GPRS_CHECK(&moved.memory() == &memory);
  GPRS_CHECK(a.data() == nullptr && a.size() == 0 && a.capacity() == 0);
  GPRS_CHECK(&a.memory() == &memory);
  GPRS_CHECK(moved[9] == 4.5 && moved.data()[999] == 4.5);
  GPRS_CHECK_EQ(memory.allocations, allocations);
  GPRS_CHECK_EQ(memory.deallocations, deallocation);

  // A move assignment gives the block of the target back and takes block and resource.
  array_t<double> target(other);
  target.assign(64, 1.);
  GPRS_CHECK_EQ(other.blocks.size(), (size_t)1);
  target = std::move(moved);
  GPRS_CHECK(other.blocks.empty() && other.deallocations == 1);
  GPRS_CHECK(target.data() == block && &target.memory() == &memory);
  GPRS_CHECK(moved.data() == nullptr && moved.empty());
  GPRS_CHECK_EQ(memory.allocations, allocations);
  // The source can be used again.
  moved.assign(5, 2.);
  GPRS_CHECK(moved.size() == 5 && moved[4] == 2.);

  // A copy assignment keeps the resource of the target and copies the elements.
  array_t<double> kept(other);
  kept = target;
  GPRS_CHECK(&kept.memory() == &other && kept.data() != block && kept == target);
  GPRS_CHECK_EQ(other.bytes_of(kept.data()), 10 * sizeof(double));
  // A copy lives where its source lives.
  array_t<double> copy(target);
  GPRS_CHECK(&copy.memory() == &memory && copy.data() != block && copy == target);
  // A move or a copy onto itself changes nothing.
  array_t<double>& self = target;
  target                = std::move(self);
  GPRS_CHECK(target.data() == block && target.size() == 10);
  const array_t<double>& same_array = target;
  target                            = same_array;
  GPRS_CHECK(target.data() == block && target.size() == 10 && target[9] == 4.5);
}

GPRS_TEST(array_returns_every_block)
{
  marked_memory_t memory;
  {
    array_t<int64_t> a(memory), b(memory);
    a.resize(10);
    a.resize(1000);
    a.assign(5000, 1);
    b = a;
    b.push_back(2);
    a = std::move(b);
    a.shrink_to_fit();
    a.reserve(100000);
    array_t<int64_t> c(a);
    c.resize_for_overwrite(200000);
    GPRS_CHECK_EQ(memory.counters().bytes_now, (size_t)(100000 + 200000) * 8);
  }
  GPRS_CHECK(memory.clean());
  GPRS_CHECK_EQ(memory.allocations, memory.deallocations);
}

GPRS_TEST(array_refused_allocation_throws)
{
  marked_memory_t memory;
  array_t<int32_t> a(memory);
  a.assign(10, 7);
  const int32_t* block = a.data();
  memory.refuse        = true;
  int32_t thrown       = 0;
  auto expect_throw    = [&thrown](auto&& call) {
    try {
      call();
    } catch (const std::bad_alloc&) {
      ++thrown;
    }
  };
  expect_throw([&a]() { a.resize(100); });
  expect_throw([&a]() { a.resize(100, 3); });
  expect_throw([&a]() { a.resize_for_overwrite(100); });
  expect_throw([&a]() { a.assign(100, 3); });
  expect_throw([&a]() { a.reserve(100); });
  expect_throw([&a]() { a.push_back(1); });
  expect_throw([&a]() { array_t<int32_t> copy(a); });
  expect_throw([&a]() { a = std::vector<int32_t>(100, 1); });
  GPRS_CHECK_EQ(thrown, 8);
  // The array is as it was.
  GPRS_CHECK(a.data() == block && a.size() == 10 && a.capacity() == 10);
  GPRS_CHECK(a == std::vector<int32_t>(10, 7));
  // What needs no block goes through.
  a.resize(3);
  a.assign(10, 5);
  memory.refuse = false;
  a.push_back(6);
  GPRS_CHECK(a.size() == 11 && a[10] == 6 && a[9] == 5);
}

GPRS_TEST(array_compares_as_a_vector)
{
  array_t<double> a, b;
  std::vector<double> v;
  GPRS_CHECK(a == b && a == v && v == a && !(a != b) && !(a != v) && !(v != a));
  a.assign(3, 1.);
  v.assign(3, 1.);
  b = a;
  GPRS_CHECK(a == b && a == v && v == a);
  b[2] = 2.;
  v[0] = 2.;
  GPRS_CHECK(a != b && a != v && v != a && !(a == b) && !(a == v) && !(v == a));
  b.resize(2);
  v.resize(2);
  v[0] = 1.;
  GPRS_CHECK(a != b && a != v && v != a);
  // By value, as two vectors: a NaN differs from itself and the two zeros are equal.
  a.assign(1, std::nan(""));
  b = a;
  GPRS_CHECK(a != b);
  a[0] = 0.;
  b[0] = -0.;
  GPRS_CHECK(a == b);
  GPRS_CHECK(a == std::vector<double>{0.});
  array_t<col_type_t> types;
  types.assign(2, col_type_t::integer);
  GPRS_CHECK(types == (std::vector<col_type_t>{col_type_t::integer, col_type_t::integer}));
}

GPRS_TEST(array_state_lives_on_its_memory)
{
  model_t model = small_model(3, 37, 53);
  tolerances_t tol;
  marked_memory_t memory;
  {
    state_t plain(model, tol);
    GPRS_CHECK(plain.memory == &plain_host_memory());
    GPRS_CHECK_EQ(arrays_elsewhere(plain, plain_host_memory()), 0);

    state_t st(model, tol, memory);
    GPRS_CHECK(st.memory == &memory);
    GPRS_CHECK_EQ(arrays_elsewhere(st, memory), 0);
    // The blocks of a build are what state_array_bytes counts, and nothing was given back.
    GPRS_CHECK_EQ(memory.rounded_bytes, state_array_bytes(model.nrows, model.ncols, model.nnz()));
    GPRS_CHECK_EQ(memory.allocations, 45);
    GPRS_CHECK_EQ(memory.deallocations, 0);
    GPRS_CHECK(st.consistency_error().empty());
    GPRS_CHECK(st.csr.index == plain.csr.index && st.csc.twin == plain.csc.twin);
    GPRS_CHECK(st.min_act.hi == plain.min_act.hi && st.max_act.lo == plain.max_act.lo);
    GPRS_CHECK(st.up_locks == plain.up_locks && st.row_singletons == plain.row_singletons);

    // A copy and what is moved out of it live on the same memory.
    state_t copy(st);
    GPRS_CHECK(copy.memory == &memory);
    GPRS_CHECK_EQ(arrays_elsewhere(copy, memory), 0);
    state_t moved(std::move(copy));
    GPRS_CHECK(moved.memory == &memory);
    GPRS_CHECK_EQ(arrays_elsewhere(moved, memory), 0);
    // An assignment takes the memory of its source.
    plain = st;
    GPRS_CHECK(plain.memory == &memory);
    GPRS_CHECK_EQ(arrays_elsewhere(plain, memory), 0);
    GPRS_CHECK(plain.consistency_error().empty());
    state_t back(model, tol);
    moved = back;
    GPRS_CHECK(moved.memory == &plain_host_memory());
    GPRS_CHECK_EQ(arrays_elsewhere(moved, plain_host_memory()), 0);
    moved = std::move(st);
    GPRS_CHECK(moved.memory == &memory);
    GPRS_CHECK_EQ(arrays_elsewhere(moved, memory), 0);
    GPRS_CHECK(moved.consistency_error().empty());
  }
  GPRS_CHECK(memory.clean());
}

GPRS_TEST(array_state_keeps_its_memory_through_a_rebuild)
{
  model_t model = small_model(5, 30, 24);
  tolerances_t tol;
  marked_memory_t memory;
  {
    state_t st(model, tol, memory);
    // Entries move to other columns, so that columns leave their place in the store and a
    // rebuild has to make a new column store.
    int32_t moved = 0;
    for (int32_t row = 0; row < st.nrows && moved < 12; ++row) {
      if (st.csr.size[row] == 0) { continue; }
      int64_t slot = st.csr.begin(row);
      for (int32_t col = 0; col < st.ncols; ++col) {
        if (st.find_entry(row, col) < 0) {
          st.move_entry(slot, col, 2.);
          ++moved;
          break;
        }
      }
    }
    GPRS_REQUIRE(moved > 0);
    GPRS_CHECK(st.csc.slots() > model.nnz());
    GPRS_CHECK_EQ(arrays_elsewhere(st, memory), 0);
    st.rebuild();
    GPRS_CHECK(st.consistency_error().empty());
    GPRS_CHECK_EQ(st.csc.slots(), st.live_nnz);
    GPRS_CHECK(st.memory == &memory);
    GPRS_CHECK_EQ(arrays_elsewhere(st, memory), 0);
  }
  GPRS_CHECK(memory.clean());
}
