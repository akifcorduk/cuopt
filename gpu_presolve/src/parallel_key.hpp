/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The key of a row among the parallel rows (rules.hpp (e)): the hash and the number of its core
// entries, and the order of the keys that puts the rows of one bucket next to each other.
// Shared by the family (src/rules_parallel_rows.cpp) and by the start filter of the family
// (src/filters.cpp), which gives every row the key that the family would give it.

#include <gprs/assert.hpp>
#include <gprs/filters.hpp>
#include <gprs/state.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace gprs {
namespace parallel_key {

// A normalised coefficient enters the hash with its mantissa rounded to this many bits: far
// coarser than tol.zero, so that two rows that are parallel within the tolerance differ in
// their hash only when a coefficient lies on a rounding boundary.
constexpr int32_t hash_mantissa_bits = 20;

GPRS_HD inline uint64_t mix(uint64_t x)
{
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

GPRS_HD inline uint64_t entry_hash(int32_t col, double normalised)
{
  // The fields of a double.
  constexpr int32_t fraction_bits = 52, sign_bit = 63, exponent_values = 2048;
  constexpr int32_t exponent_of_half = 1022;
  constexpr int32_t dropped_bits     = fraction_bits + 1 - hash_mantissa_bits;
  constexpr uint64_t one             = 1;
  int exponent                       = 0;
  int64_t grid                       = 0;
  uint64_t bits;
  std::memcpy(&bits, &normalised, sizeof(bits));
  int32_t biased = (bits >> fraction_bits) % exponent_values;
  if (biased != 0 && biased != exponent_values - 1) {
    // A normal number, where the bits give what frexp, ldexp and llround give below: the
    // mantissa in [1/2, 1) is 1/2 + fraction / 2^53, and llround rounds a tie away from zero.
    uint64_t fraction = bits % (one << fraction_bits);
    grid =
      (1 << (hash_mantissa_bits - 1)) + ((fraction + (one << (dropped_bits - 1))) >> dropped_bits);
    exponent = biased - exponent_of_half;
    if (bits >> sign_bit) { grid = -grid; }
  } else if (std::isfinite(normalised) && normalised != 0.) {
    grid = std::llround(std::ldexp(std::frexp(normalised, &exponent), hash_mantissa_bits));
  }
  // A mantissa that rounds up to 1 is the mantissa 1/2 of the next exponent.
  if (grid == 1 << hash_mantissa_bits || grid == -(1 << hash_mantissa_bits)) {
    grid /= 2;
    ++exponent;
  }
  return mix(mix(mix(col) ^ grid) ^ exponent);
}

// A singleton column is a live column with one live entry. With `near` set, the core of a row
// is its free entries outside singleton columns; without it, all its free entries.
// `st` is a state_t or a view of its arrays with the same names (filter_view_t,
// src/filter_tests.hpp), which a device kernel passes; the same for row_key.
template <typename state_like_t>
GPRS_HD inline bool in_core(const state_like_t& st, int32_t col, bool near)
{
  return !near || st.csc.size[col] > 1;
}

struct row_key_t {
  uint64_t hash  = 0;
  int32_t length = 0;
};

// What the entries [e_begin, e_end) of a row give its key: the number of core entries among
// them, and the first of them in column order as (column << 32) | (slot - first slot of the
// row), all bits set without one. The two parts of a partition of the row's entries add up to
// the row's: the lengths as a sum, the first entries as a minimum.
struct core_scan_t {
  int32_t length = 0;
  uint64_t first = ~(uint64_t)0;
};

template <typename state_like_t>
GPRS_HD inline core_scan_t scan_core(
  const state_like_t& st, int32_t row, int64_t e_begin, int64_t e_end, bool near)
{
  const auto& csr = st.csr;
  int64_t base    = csr.begin(row);
  core_scan_t scan;
  for (int64_t e = e_begin; e < e_end; ++e) {
    if (!csr.live(e)) { continue; }
    int32_t col = csr.index[e];
    if (!st.is_live(col) || !in_core(st, col, near)) { continue; }
    ++scan.length;
    uint64_t at = ((uint64_t)(uint32_t)col << 32) | (uint64_t)(e - base);
    if (at < scan.first) { scan.first = at; }
  }
  return scan;
}

// The value of the entry that a scan of the whole row found first; the row has a core entry.
template <typename state_like_t>
GPRS_HD inline double first_core_value(const state_like_t& st, int32_t row, uint64_t first)
{
  return st.csr.value[st.csr.begin(row) + (int64_t)(first & 0xffffffffu)];
}

// The part of the hash of the row that its entries [e_begin, e_end) give: a sum over the core
// entries among them, each normalised by first_value. The parts of a partition add up to the
// hash (in the arithmetic of uint64_t, where the order of a sum does not enter).
template <typename state_like_t>
GPRS_HD inline uint64_t core_hash(
  const state_like_t& st, int64_t e_begin, int64_t e_end, bool near, double first_value)
{
  const auto& csr = st.csr;
  uint64_t hash   = 0;
  for (int64_t e = e_begin; e < e_end; ++e) {
    if (!csr.live(e)) { continue; }
    int32_t col = csr.index[e];
    if (!st.is_live(col) || !in_core(st, col, near)) { continue; }
    hash += entry_hash(col, csr.value[e] / first_value);
  }
  return hash;
}

// Hash and number of the core entries. The hash is a sum over them, so the storage order does
// not enter; a multiple of the row has the same normalised coefficients: each is divided by
// the coefficient of the core entry with the smallest column.
template <typename state_like_t>
GPRS_HD inline row_key_t row_key(const state_like_t& st, int32_t row, bool near)
{
  const auto& csr  = st.csr;
  core_scan_t scan = scan_core(st, row, csr.begin(row), csr.end(row), near);
  row_key_t key;
  key.length = scan.length;
  if (scan.length == 0) { return key; }
  key.hash =
    core_hash(st, csr.begin(row), csr.end(row), near, first_core_value(st, row, scan.first));
  return key;
}

// With its order (hash, length, row) in filters.hpp.
using bucket_key_t = start_key_t;

inline bool same_bucket(const bucket_key_t& a, const bucket_key_t& b)
{
  return a.hash == b.hash && a.length == b.length;
}

// Keys up to which the comparison sort alone is used.
constexpr size_t comparison_sort_size = 64;

// Orders the keys by hash, free length, row. Stable counting passes on the leading bytes of
// the hash, the lowest of them first, order the keys by those bytes, as many bytes as tell n
// hashes that spread over their range apart; each run of equal leading bytes is then sorted by
// comparison. With hashes that share their leading bytes the comparison sort does all the
// work, so the cost is O(n log n) for any hashes and O(n) for spread ones.
inline void sort_keys(std::vector<bucket_key_t>& keys)
{
  constexpr int32_t byte_bits = 8, hash_bits = 64, max_passes = 4;
  constexpr size_t byte_values = 256;
  size_t n                     = keys.size();
  int32_t passes               = 0;
  if (n > comparison_sort_size) {
    for (size_t reach = 1; reach < n; reach *= byte_values) {
      ++passes;
    }
  }
  // A row index has 31 bits.
  gprs_assert(passes <= max_passes);
  int32_t low = hash_bits - byte_bits * passes;
  if (passes > 0) {
    std::array<std::array<size_t, byte_values>, max_passes> count{};
    for (const bucket_key_t& key : keys) {
      for (int32_t p = 0; p < passes; ++p) {
        ++count[p][(key.hash >> (low + byte_bits * p)) % byte_values];
      }
    }
    std::vector<bucket_key_t> other(n);
    for (int32_t p = 0; p < passes; ++p) {
      int32_t shift                         = low + byte_bits * p;
      std::array<size_t, byte_values>& next = count[p];
      if (next[(keys[0].hash >> shift) % byte_values] == n) { continue; }
      size_t sum = 0;
      for (size_t& slot : next) {
        size_t size = slot;
        slot        = sum;
        sum += size;
      }
      for (const bucket_key_t& key : keys) {
        other[next[(key.hash >> shift) % byte_values]++] = key;
      }
      keys.swap(other);
    }
  }
  uint64_t lead = 0;
  if (passes > 0) { lead = ~lead << low; }
  for (size_t begin = 0; begin < n;) {
    size_t end = begin + 1;
    while (end < n && ((keys[end].hash ^ keys[begin].hash) & lead) == 0) {
      ++end;
    }
    if (end - begin > 1) { std::sort(keys.begin() + begin, keys.begin() + end); }
    begin = end;
  }
}

}  // namespace parallel_key
}  // namespace gprs
