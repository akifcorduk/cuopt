/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <gprs/assert.hpp>
#include <gprs/memory.hpp>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <new>
#include <type_traits>
#include <vector>

namespace gprs {

// The array type of the state: the part of std::vector that the engine and its tests use, on
// memory of a memory_resource_t. T is trivially copyable. It holds three pointers (first
// element, end of the elements, end of the block) and the resource.
// Every member that std::vector has leaves what std::vector leaves. Only resize_for_overwrite
// leaves memory unwritten.
// When the size passes the capacity in resize, resize_for_overwrite or push_back, the new
// capacity is at least twice the old one; assign, reserve and a copy take a block of exactly
// the size they are given.
// An allocation that the resource refuses throws std::bad_alloc and leaves the array as it was.
template <typename T>
class array_t {
  static_assert(std::is_trivially_copyable<T>::value, "an array is copied and moved as bytes");

 public:
  using value_type = T;

  array_t() noexcept = default;  // memory of plain_host_memory()
  explicit array_t(memory_resource_t& memory) noexcept : memory_(&memory) {}
  // A copy on the memory of `other`.
  array_t(const array_t& other) : memory_(other.memory_) { assign(other.first_, other.last_); }
  // Takes the block; no element is touched.
  array_t(array_t&& other) noexcept
    : first_(other.first_), last_(other.last_), limit_(other.limit_), memory_(other.memory_)
  {
    other.first_ = other.last_ = other.limit_ = nullptr;
  }
  // Keeps its own memory resource.
  array_t& operator=(const array_t& other)
  {
    if (this != &other) { assign(other.first_, other.last_); }
    return *this;
  }
  // Takes block and resource of `other`.
  array_t& operator=(array_t&& other) noexcept
  {
    if (this != &other) {
      release();
      first_       = other.first_;
      last_        = other.last_;
      limit_       = other.limit_;
      memory_      = other.memory_;
      other.first_ = other.last_ = other.limit_ = nullptr;
    }
    return *this;
  }
  // A copy of the elements.
  array_t& operator=(const std::vector<T>& other)
  {
    assign(other.data(), other.data() + other.size());
    return *this;
  }
  ~array_t() { release(); }

  size_t size() const noexcept { return last_ - first_; }
  size_t capacity() const noexcept { return limit_ - first_; }
  bool empty() const noexcept { return first_ == last_; }
  T* data() noexcept { return first_; }
  const T* data() const noexcept { return first_; }
  T& operator[](size_t i) noexcept { return first_[i]; }
  const T& operator[](size_t i) const noexcept { return first_[i]; }
  T* begin() noexcept { return first_; }
  T* end() noexcept { return last_; }
  const T* begin() const noexcept { return first_; }
  const T* end() const noexcept { return last_; }

  // As std::vector: new elements are value-initialised (zero), or copies of `value`.
  void resize(size_t n)
  {
    size_t old = size();
    if (n > old) {
      if (n > capacity()) { grow(n); }
      std::fill(first_ + old, first_ + n, T());
    }
    last_ = first_ + n;
  }
  void resize(size_t n, const T& value)
  {
    size_t old = size();
    if (n > old) {
      T copy = value;
      if (n > capacity()) { grow(n); }
      std::fill(first_ + old, first_ + n, copy);
    }
    last_ = first_ + n;
  }
  void assign(size_t n, const T& value)
  {
    T copy = value;
    if (n > capacity()) { replace_block(n); }
    std::fill(first_, first_ + n, copy);
    last_ = first_ + n;
  }
  // [first, last) is no part of this array.
  template <typename It, typename = typename std::iterator_traits<It>::iterator_category>
  void assign(It first, It last)
  {
    size_t n = std::distance(first, last);
    if (n > capacity()) { replace_block(n); }
    std::copy(first, last, first_);
    last_ = first_ + n;
  }
  void clear() noexcept { last_ = first_; }
  void push_back(const T& value)
  {
    T copy = value;
    if (last_ == limit_) { grow(size() + 1); }
    *last_++ = copy;
  }
  void pop_back() noexcept { --last_; }
  void reserve(size_t n)
  {
    if (n > capacity()) { move_to_block(n); }
  }
  void shrink_to_fit()
  {
    if (capacity() > size()) { move_to_block(size()); }
  }

  // Size n with undefined content: nothing is written. The caller writes every element before
  // anything reads it. Elements below the old size keep their value when the array grows.
  // A build with assertions fills the new elements with the byte 0xff, so that an element
  // nobody wrote is a NaN or -1 and not a plausible zero.
  void resize_for_overwrite(size_t n)
  {
    size_t old = size();
    if (n > old) {
      if (n > capacity()) { grow(n); }
#if defined(GPRS_ASSERT) && GPRS_ASSERT
      std::memset((void*)(first_ + old), 0xff, (n - old) * sizeof(T));
#endif
    }
    last_ = first_ + n;
  }

  memory_resource_t& memory() const noexcept
  {
    return memory_ != nullptr ? *memory_ : plain_host_memory();
  }

  // A copy of the elements as a vector, by name only: std::vector<T>(array) or a static_cast.
  // A state array passed where a vector is expected does not compile, so nothing copies an
  // array without saying so. The engine never converts.
  explicit operator std::vector<T>() const { return std::vector<T>(first_, last_); }

 private:
  static T* obtain(memory_resource_t& memory, size_t n)
  {
    // The bytes of n elements are a size_t: no model has so many rows, columns or entries that
    // the product wraps.
    gprs_assert(n <= (size_t)-1 / sizeof(T));
    void* block = memory.allocate(n * sizeof(T));
    if (block == nullptr) { throw std::bad_alloc(); }
    return (T*)block;
  }

  void release() noexcept
  {
    if (first_ != nullptr) { memory().deallocate(first_, capacity() * sizeof(T)); }
  }

  // The elements move to a block of n >= size() elements; no block for n == 0.
  void move_to_block(size_t n)
  {
    size_t kept = size();
    T* block    = nullptr;
    if (n > 0) {
      block = obtain(memory(), n);
      if (kept > 0) { std::memcpy((void*)block, (const void*)first_, kept * sizeof(T)); }
    }
    release();
    first_ = block;
    last_  = block + kept;
    limit_ = block + n;
  }

  // A block for n > capacity() elements that keeps the elements: at least twice the capacity.
  void grow(size_t n)
  {
    size_t wanted = 2 * capacity();
    move_to_block(wanted < n ? n : wanted);
  }

  // A block of exactly n > capacity() elements; the elements are dropped.
  void replace_block(size_t n)
  {
    T* block = obtain(memory(), n);
    release();
    first_ = block;
    last_  = block;
    limit_ = block + n;
  }

  T* first_                  = nullptr;
  T* last_                   = nullptr;
  T* limit_                  = nullptr;
  memory_resource_t* memory_ = nullptr;  // null: plain_host_memory()
};

// Sizes and elements, as for two vectors.
template <typename T>
bool operator==(const array_t<T>& a, const array_t<T>& b)
{
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}
template <typename T>
bool operator==(const array_t<T>& a, const std::vector<T>& b)
{
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}
template <typename T>
bool operator==(const std::vector<T>& a, const array_t<T>& b)
{
  return b == a;
}
template <typename T>
bool operator!=(const array_t<T>& a, const array_t<T>& b)
{
  return !(a == b);
}
template <typename T>
bool operator!=(const array_t<T>& a, const std::vector<T>& b)
{
  return !(a == b);
}
template <typename T>
bool operator!=(const std::vector<T>& a, const array_t<T>& b)
{
  return !(b == a);
}

}  // namespace gprs
