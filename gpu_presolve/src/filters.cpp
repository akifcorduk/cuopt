/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "filter_tests.hpp"
#include "parallel_key.hpp"

#include <gprs/assert.hpp>
#include <gprs/filters.hpp>
#include <gprs/rules.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace gprs {

// The tests are those of src/filter_tests.hpp on the view of the state: the functions that the
// device kernels call as well.
namespace start_filter {

bool row_rules(const state_t& st, int32_t row)
{
  return filter_test::row_rules(filter_view(st, options_t()), row);
}

bool propagation(const state_t& st, int32_t row)
{
  return filter_test::propagation(filter_view(st, options_t()), row);
}

bool tightening(const state_t& st, int32_t row)
{
  return filter_test::tightening(filter_view(st, options_t()), row);
}

bool doubleton(const state_t& st, int32_t row)
{
  return filter_test::doubleton(filter_view(st, options_t()), row);
}

bool simple_probing(const state_t& st, const options_t& opt, int32_t row)
{
  return filter_test::simple_probing(filter_view(st, opt), row);
}

bool dual_fixing(const state_t& st, int32_t col)
{
  return filter_test::dual_fixing(filter_view(st, options_t()), col);
}

bool singleton_cols(const state_t& st, int32_t col)
{
  return filter_test::singleton_cols(filter_view(st, options_t()), col);
}

}  // namespace start_filter

namespace {

using filter_clock_t = std::chrono::steady_clock;

inline double seconds_since(filter_clock_t::time_point start)
{
  return std::chrono::duration<double>(filter_clock_t::now() - start).count();
}

// One filter as a map over the indices: the bit of its list stays where the test holds.
template <typename test_t>
void map_filter(
  start_filters_t& f, std::vector<list_mask_t>& lists, int32_t rule, int32_t list, test_t test)
{
  filter_clock_t::time_point begin = filter_clock_t::now();
  list_mask_t bit                  = list_bit(list);
  int32_t n                        = lists.size();
  int64_t listed                   = 0;
  for (int32_t i = 0; i < n; ++i) {
    bool on = test(i);
    listed += on;
    if (!on) { lists[i] &= ~bit; }
  }
  f.filtered[rule] = 1;
  f.listed[rule]   = listed;
  f.seconds[rule]  = seconds_since(begin);
}

// The keys of the rows as parallel_rows_t::work_t::key_rows sets them at the first call, their
// order, and on the list every row that shares a bucket.
void parallel_rows_filter(start_filters_t& f, const filter_view_t& view)
{
  using namespace parallel_key;
  filter_clock_t::time_point begin = filter_clock_t::now();
  f.keys                           = true;
  f.near                           = view.near;
  f.key_hash.assign(view.nrows, 0);
  f.key_length.assign(view.nrows, 0);
  std::vector<start_key_t>& keys = f.sorted_keys;
  keys.clear();
  for (int32_t row = 0; row < view.nrows; ++row) {
    row_key_t key = filter_test::start_key(view, row);
    if (key.length == 0) { continue; }
    f.key_hash[row]   = key.hash;
    f.key_length[row] = key.length;
    keys.push_back(start_key_t{key.hash, key.length, row});
  }
  filter_clock_t::time_point sort_begin = filter_clock_t::now();
  sort_keys(keys);
  f.seconds_sort  = seconds_since(sort_begin);
  list_mask_t bit = list_bit(row_list::parallel_rows);
  for (list_mask_t& lists : f.row_lists) {
    lists &= ~bit;
  }
  int64_t listed = 0;
  for (size_t i = 1; i < keys.size(); ++i) {
    if (!same_bucket(keys[i - 1], keys[i])) { continue; }
    for (int32_t row : {keys[i - 1].row, keys[i].row}) {
      listed += !(f.row_lists[row] & bit);
      f.row_lists[row] |= bit;
    }
  }
  f.filtered[rule::parallel_rows] = 1;
  f.listed[rule::parallel_rows]   = listed;
  f.seconds[rule::parallel_rows]  = seconds_since(begin);
}

}  // namespace

std::array<uint8_t, rule::count> filtered_families(const options_t& opt)
{
  std::array<uint8_t, rule::count> filtered = {};
  uint32_t families                         = filter_families(opt);
  for (int32_t r = 0; r < rule::count; ++r) {
    filtered[r] = (families >> r) & 1;
  }
  return filtered;
}

start_filters_t start_filters(const state_t& st, const options_t& opt)
{
  start_filters_t f;
  f.row_lists.assign(st.nrows, row_event::construction);
  f.col_lists.assign(st.ncols, col_event::locks);
  const filter_view_t view = filter_view(st, opt);
  uint32_t families        = filter_families(opt);
  auto on                  = [families](int32_t rule) { return ((families >> rule) & 1) != 0; };
  if (on(rule::row_rules)) {
    map_filter(f, f.row_lists, rule::row_rules, row_list::row_rules, [&view](int32_t row) {
      return filter_test::row_rules(view, row);
    });
  }
  if (on(rule::propagation)) {
    map_filter(f, f.row_lists, rule::propagation, row_list::propagation, [&view](int32_t row) {
      return filter_test::propagation(view, row);
    });
  }
  if (on(rule::tightening)) {
    map_filter(f, f.row_lists, rule::tightening, row_list::tightening, [&view](int32_t row) {
      return filter_test::tightening(view, row);
    });
  }
  if (on(rule::doubleton)) {
    map_filter(f, f.row_lists, rule::doubleton, row_list::doubleton, [&view](int32_t row) {
      return filter_test::doubleton(view, row);
    });
  }
  if (on(rule::parallel_rows)) { parallel_rows_filter(f, view); }
  if (on(rule::simple_probing)) {
    map_filter(
      f, f.row_lists, rule::simple_probing, row_list::simple_probing, [&view](int32_t row) {
        return filter_test::simple_probing(view, row);
      });
  }
  if (on(rule::dual_fixing)) {
    map_filter(f, f.col_lists, rule::dual_fixing, col_list::dual_fixing, [&view](int32_t col) {
      return filter_test::dual_fixing(view, col);
    });
  }
  if (on(rule::singleton_cols)) {
    map_filter(
      f, f.col_lists, rule::singleton_cols, col_list::singleton_cols, [&view](int32_t col) {
        return filter_test::singleton_cols(view, col);
      });
  }
  return f;
}

filter_differences_t compare_start_filters(const start_filters_t& a, const start_filters_t& b)
{
  filter_differences_t d;
  // By list: the family whose filter it is, or -1.
  std::array<int32_t, row_list::count> row_family;
  std::array<int32_t, col_list::count> col_family;
  row_family.fill(-1);
  col_family.fill(-1);
  for (int32_t r : {rule::row_rules,
                    rule::propagation,
                    rule::tightening,
                    rule::doubleton,
                    rule::parallel_rows}) {
    row_family[r] = r;
  }
  row_family[row_list::simple_probing] = rule::simple_probing;
  col_family[col_list::dual_fixing]    = rule::dual_fixing;
  col_family[col_list::singleton_cols] = rule::singleton_cols;
  auto lists                           = [&d](const std::vector<list_mask_t>& x,
                    const std::vector<list_mask_t>& y,
                    const int32_t* family,
                    int32_t n_lists) {
    if (x.size() != y.size()) {
      d.other_lists += std::max(x.size(), y.size());
      return;
    }
    for (size_t i = 0; i < x.size(); ++i) {
      list_mask_t differ = x[i] ^ y[i];
      if (differ == 0) { continue; }
      bool other = (differ >> n_lists) != 0;
      for (int32_t l = 0; l < n_lists; ++l) {
        if (!((differ >> l) & 1)) { continue; }
        if (family[l] >= 0) {
          ++d.lists[family[l]];
        } else {
          other = true;
        }
      }
      d.other_lists += other;
    }
  };
  lists(a.row_lists, b.row_lists, row_family.data(), row_list::count);
  lists(a.col_lists, b.col_lists, col_family.data(), col_list::count);
  if (a.keys != b.keys || a.near != b.near || a.key_hash.size() != b.key_hash.size() ||
      a.key_length.size() != b.key_length.size()) {
    d.keys += std::max(a.key_hash.size(), b.key_hash.size()) + 1;
  } else {
    for (size_t i = 0; i < a.key_hash.size(); ++i) {
      d.keys += a.key_hash[i] != b.key_hash[i] || a.key_length[i] != b.key_length[i];
    }
  }
  size_t shared = std::min(a.sorted_keys.size(), b.sorted_keys.size());
  d.sorted_keys += std::max(a.sorted_keys.size(), b.sorted_keys.size()) - shared;
  for (size_t i = 0; i < shared; ++i) {
    const start_key_t& x = a.sorted_keys[i];
    const start_key_t& y = b.sorted_keys[i];
    d.sorted_keys += x.hash != y.hash || x.length != y.length || x.row != y.row;
  }
  return d;
}

void apply_start_filters(state_t& st, const start_filters_t& filters)
{
  gprs_assert(filters.row_lists.size() == (size_t)st.nrows &&
              filters.col_lists.size() == (size_t)st.ncols);
  st.row_frontier.init(row_list::count, filters.row_lists);
  st.col_frontier.init(col_list::count, filters.col_lists);
}

void count_listed(start_filters_t& filters, const state_t& st)
{
  const frontier_set_t& rows = st.row_frontier;
  const frontier_set_t& cols = st.col_frontier;
  for (int32_t r : {rule::row_rules,
                    rule::propagation,
                    rule::tightening,
                    rule::doubleton,
                    rule::parallel_rows}) {
    if (filters.filtered[r]) { filters.listed[r] = rows.list[r].size(); }
  }
  if (filters.filtered[rule::simple_probing]) {
    filters.listed[rule::simple_probing] = rows.list[row_list::simple_probing].size();
  }
  if (filters.filtered[rule::dual_fixing]) {
    filters.listed[rule::dual_fixing] = cols.list[col_list::dual_fixing].size();
  }
  if (filters.filtered[rule::singleton_cols]) {
    filters.listed[rule::singleton_cols] = cols.list[col_list::singleton_cols].size();
  }
}

}  // namespace gprs
