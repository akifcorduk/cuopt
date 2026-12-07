/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The start filters of the rule families (options_t::start_filters): which rows and columns of
// a freshly built state the first visit of a family can find something in. The engine then
// starts the list of the family from its filter instead of from every row or column, and the
// family applies with its own code.
//
// Every filter is a function of the state as the build leaves it (stores, sides, bounds, cost,
// types, activities with their counts of infinite terms, locks, sizes) and of the options, one
// row or one column at a time: a map over the rows or the columns that reads no list and no
// result of another row, so the order of the evaluation does not enter. The parallel rows add
// one sort of integer keys. This file and src/filters.cpp are the reference of a device kernel.
//
// A filter is conservative: it holds for every row or column in which the first visit of the
// family would change the state, and may hold for more. What it leaves out the family would
// have visited without a change. A row or column that is left out comes on the list as every
// other one does later: by the event of a change of what the family reads of it (state.hpp,
// row_event:: and col_event::).

#include <gprs/presolve.hpp>
#include <gprs/state.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace gprs {

namespace start_filter {

// (a) row_list::row_rules. O(1): the row has at most one free entry, or its activities make it
// infeasible or redundant, or one of them meets its side within the feasibility tolerance (the
// part of the forcing test that needs no entry, forcing_possible), or the row has two finite
// sides that are not equal, one of which its activities make redundant (options_t::
// implied_sides).
// Reads: row_alive, row_free_size, row_lower, row_upper, both activities (hi, lo, inf_count,
// max_term, updates), csr.size.
bool row_rules(const state_t& st, int32_t row);

// (b) row_list::propagation. One pass over the row: a readable side whose activity has at most
// one infinite term gives a candidate (src/implied.hpp) that tightens the bound of an integer
// column after rounding, or beats the bound of a continuous column by more than the step of the
// family. With one infinite term only the entry at inf_slot is read.
// Reads: the row_rules arrays, inf_slot, the entries of the row, col_lower, col_upper,
// col_type, col_status.
// A candidate of a continuous column that does not beat the bound is recorded by the family
// and not by a filtered start: such a record decides nothing (rules.hpp (b)).
bool propagation(const state_t& st, int32_t row);

// (c) row_list::tightening. One pass over the row: its free columns are all integer and the row
// is not yet what the family leaves (coefficients integral without a common divisor, sides
// integral), or it has one finite side, a finite activity on the other end, and an integer
// column whose coefficient is larger than the distance of the two.
// Reads: the entries of the row, col_type, col_status, col_lower, col_upper, the sides, both
// activities.
bool tightening(const state_t& st, int32_t row);

// (d) row_list::doubleton. O(1): an equation with two free entries.
// Reads: row_alive, row_free_size, row_lower, row_upper.
bool doubleton(const state_t& st, int32_t row);

// (g) row_list::simple_probing. O(1): the tests of a visit that need no entry (an equation
// with three or more free entries, a readable side, no infinite term, the balance of the two
// activities).
// Reads: row_alive, row_free_size, the sides, both activities; opt.probing_balance.
bool simple_probing(const state_t& st, const options_t& opt, int32_t row);

// (f) col_list::dual_fixing. O(1): the cost and the locks let the column move to a bound.
// Reads: col_status, cost, down_locks, up_locks.
bool dual_fixing(const state_t& st, int32_t col);

// (h) col_list::singleton_cols. O(1): a singleton column, whose row the family visits, or a
// column with the cost, the locks and the infinite bound of a forcing column.
// Reads: col_status, csc.size, cost, down_locks, up_locks, col_lower, col_upper.
bool singleton_cols(const state_t& st, int32_t col);

}  // namespace start_filter

// One key of the parallel rows (rules.hpp (e)): the hash and the number of the core entries of
// a row.
struct start_key_t {
  uint64_t hash;
  int32_t length;
  int32_t row;
};

// The order of the keys: by hash, core length, row. The rows of one bucket (equal hash and
// length) are then next to each other, in index order.
inline bool operator<(const start_key_t& a, const start_key_t& b)
{
  if (a.hash != b.hash) { return a.hash < b.hash; }
  if (a.length != b.length) { return a.length < b.length; }
  return a.row < b.row;
}

struct start_filters_t {
  // By row and by column: bit l is set when the row or column is on list l at the start
  // (row_list::, col_list::). A list without a filter holds what the build puts on it.
  std::vector<list_mask_t> row_lists;
  std::vector<list_mask_t> col_lists;

  // (e) The parallel rows. key_hash and key_length hold, by row, the key that the family gives
  // the row at its first reading, length 0 for a row without one (fewer than two core
  // entries); sorted_keys holds the keys in the order of the family's buckets (hash, length,
  // row). A row is on row_list::parallel_rows when another row has its hash and its length.
  // Reads: the entries of the row, col_status, csc.size (with near: the core is the free
  // entries outside singleton columns), row_alive, row_free_size.
  bool keys = false;
  bool near = false;
  std::vector<uint64_t> key_hash;
  std::vector<int32_t> key_length;
  std::vector<start_key_t> sorted_keys;

  // By family (rule::): it has a filter in this call, the seconds of its filter, and the rows
  // or columns on its start list. seconds_sort is the part of the parallel rows that sorts.
  // Filters of the state source (from_device) have no seconds by family and `listed` is set by
  // count_listed().
  std::array<uint8_t, rule::count> filtered = {};
  std::array<double, rule::count> seconds   = {};
  std::array<int64_t, rule::count> listed   = {};
  double seconds_sort                       = 0.;

  // The state source of the call computed them on the device, inside its state build
  // (options_t::filter_source): the seconds of its kernels and sorts, of the copies of the
  // masks and keys to the host with the making of these arrays, and the bytes of those copies.
  bool from_device         = false;
  double seconds_device    = 0.;
  double seconds_download  = 0.;
  int64_t bytes_downloaded = 0;
};

// Where two sets of start filters of one state differ: by family (rule::) the rows or columns
// whose bit of the family's list differs; the rows and columns with another difference in
// their lists; the rows whose key of the parallel rows differs; the positions of sorted_keys
// that differ, a difference of the two lengths included.
struct filter_differences_t {
  std::array<int64_t, rule::count> lists = {};
  int64_t other_lists                    = 0;
  int64_t keys                           = 0;
  int64_t sorted_keys                    = 0;

  bool none() const
  {
    int64_t sum = other_lists + keys + sorted_keys;
    for (int64_t n : lists) {
      sum += n;
    }
    return sum == 0;
  }
};

filter_differences_t compare_start_filters(const start_filters_t& a, const start_filters_t& b);

// The families that have a filter with these options, as start_filters_t::filtered.
std::array<uint8_t, rule::count> filtered_families(const options_t& opt);

// Sets filters.listed of the families that have a filter from the lists of the state, right
// after apply_start_filters(st, filters). O(1).
void count_listed(start_filters_t& filters, const state_t& st);

// The filters of every family that is switched on, on a freshly built state.
// O(nonzeros + rows * log(rows)).
start_filters_t start_filters(const state_t& st, const options_t& opt);

// Replaces the lists of a freshly built state by those of the filters. O(rows + columns).
// The keys of the parallel rows go to the family (parallel_rows_t::seed), which takes
// sorted_keys.
void apply_start_filters(state_t& st, const start_filters_t& filters);

}  // namespace gprs
