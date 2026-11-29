/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "harness.hpp"
#include "test_state_support.hpp"

#include <gprs/presolve.hpp>
#include <gprs/state_compare.hpp>

#include <cmath>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

using namespace gprs;

namespace {

// Rows, columns of both types and entries; every array of the 45 has elements.
model_t mixed_model(uint64_t seed, int32_t nrows = 23, int32_t ncols = 31)
{
  state_test::rng_t rng(seed);
  state_test::model_options_t o;
  o.nrows       = nrows;
  o.ncols       = ncols;
  o.density     = 0.3;
  o.long_rows   = 1;
  model_t model = state_test::random_model(rng, o);
  if (ncols > 1) {
    model.col_type[0] = 1;
    model.col_type[1] = 0;
  }
  return model;
}

// The lists of today's state: 45 arrays that a build fills, the two reserved ones, the mask and
// the 11 lists of the rows, the mask and the 5 lists of the columns.
constexpr int32_t resource_arrays = state_arrays + reserved_state_arrays;
constexpr int32_t listed_arrays   = resource_arrays + 1 + row_list::count + 1 + col_list::count;

struct names_t {
  std::vector<std::string> names;
  std::vector<size_t> sizes;
  std::vector<bool> on_resource;
  std::vector<bool> floating;

  template <typename T>
  void operator()(const char* name, const array_t<T>& array)
  {
    add(name, array.size(), true, std::is_floating_point<T>::value);
  }
  template <typename T>
  void operator()(const char* name, const std::vector<T>& array)
  {
    add(name, array.size(), false, std::is_floating_point<T>::value);
  }
  void add(const char* name, size_t size, bool resource, bool is_floating)
  {
    names.push_back(name);
    sizes.push_back(size);
    on_resource.push_back(resource);
    floating.push_back(is_floating);
  }
};

names_t names_of(const state_t& st)
{
  names_t names;
  for_each_state_array(st, names);
  return names;
}

bool is_mask(const std::string& name) { return name.find(".pending") != std::string::npos; }

// Another value of the same type that is no NaN.
void change(double& x) { x = x == 1.25 ? 2.25 : 1.25; }
template <typename T>
void change(T& x, bool down)
{
  using number_t = typename std::conditional<std::is_enum<T>::value,
                                             std::underlying_type<T>,
                                             std::enable_if<true, T>>::type::type;
  x              = (T)((number_t)x + (down ? -1 : 1));
}

// Changes one element of array `target` of the list and says which: the first element above
// zero goes down by one, so that a start or a used count that the hash walks stays inside its
// store; without such an element the first one goes up. -1 for an empty array.
struct change_element_t {
  int32_t target;
  int32_t index   = 0;
  int64_t changed = -1;

  template <typename A>
  void operator()(const char*, A& array)
  {
    if (index++ != target || array.empty()) { return; }
    alter(array, typename std::is_floating_point<typename A::value_type>::type());
  }

  template <typename A>
  void alter(A& array, std::true_type)
  {
    change(array[0]);
    changed = 0;
  }
  template <typename A>
  void alter(A& array, std::false_type)
  {
    using element_t = typename A::value_type;
    for (size_t k = 0; k < array.size(); ++k) {
      if (array[k] > element_t()) {
        change(array[k], true);
        changed = k;
        return;
      }
    }
    change(array[0], false);
    changed = 0;
  }
};

struct grow_t {
  int32_t target;
  int32_t index = 0;

  template <typename A>
  void operator()(const char*, A& array)
  {
    if (index++ == target) { array.push_back(typename A::value_type()); }
  }
};

struct plant_nan_t {
  int32_t target;
  int64_t element;
  int32_t index = 0;
  bool planted  = false;

  void operator()(const char*, array_t<double>& array)
  {
    if (index++ != target || array.empty()) { return; }
    array[element < (int64_t)array.size() ? element : 0] = std::nan("");
    planted                                              = true;
  }
  template <typename A>
  void operator()(const char*, A&)
  {
    ++index;
  }
};

struct first_array_t {
  const void* data = nullptr;
  template <typename A>
  void operator()(const char*, A& array)
  {
    if (data == nullptr) { data = array.data(); }
  }
};

int32_t count_text(const std::string& text, const std::string& part)
{
  int32_t count = 0;
  for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) {
    ++count;
  }
  return count;
}

}  // namespace

GPRS_TEST(state_compare_list_of_arrays)
{
  state_t st(mixed_model(1), tolerances_t());
  names_t names = names_of(st);
  GPRS_REQUIRE(names.names.size() == (size_t)listed_arrays);
  // The arrays on the memory resource come first, and every name is there once.
  std::set<std::string> unique(names.names.begin(), names.names.end());
  GPRS_CHECK_EQ(unique.size(), names.names.size());
  int32_t floating = 0;
  for (int32_t k = 0; k < listed_arrays; ++k) {
    GPRS_CHECK(names.on_resource[k] == (k < resource_arrays));
    floating += names.floating[k];
  }
  GPRS_CHECK_EQ(listed_arrays, 65);
  GPRS_CHECK_EQ(floating, 17);
  GPRS_CHECK(names.names[0] == "csr.start" && names.names[13] == "csc.twin");
  GPRS_CHECK(names.names[44] == "implied_upper_version");
  GPRS_CHECK(names.names[45] == "row_left" && names.names[46] == "row_err");
  GPRS_CHECK(names.names[47] == "row_frontier.pending" && is_mask(names.names[47]));
  GPRS_CHECK(names.names[48] == "row_frontier.list[0]");
  GPRS_CHECK(names.names[59] == "col_frontier.pending" && is_mask(names.names[59]));
  GPRS_CHECK(names.names[64] == "col_frontier.list[4]");
  // The visit of a state that may change reaches the arrays themselves.
  first_array_t first;
  for_each_state_array(st, first);
  GPRS_CHECK(first.data == st.csr.start.data());
}

GPRS_TEST(state_compare_two_builds_are_equal)
{
  tolerances_t tol;
  std::vector<model_t> models;
  for (uint64_t seed = 1; seed <= 8; ++seed) {
    models.push_back(mixed_model(seed, 5 + 7 * (int32_t)seed, 40 - 3 * (int32_t)seed));
  }
  models.push_back(mixed_model(9, 0, 0));
  models.push_back(mixed_model(10, 6, 0));
  models.push_back(mixed_model(11, 0, 6));
  model_t no_entry = mixed_model(12, 4, 5);
  no_entry.col_index.clear();
  no_entry.value.clear();
  no_entry.row_start.assign(5, 0);
  models.push_back(no_entry);
  for (const model_t& model : models) {
    GPRS_REQUIRE(well_formed(model));
    state_t a(model, tol);
    state_t b(model, tol, huge_page_host_memory());
    std::string report = "not empty";
    GPRS_CHECK(compare_states(a, b, report));
    GPRS_CHECK(report.empty());
    state_comparison_t result = compare_states(a, b);
    GPRS_CHECK(result.equal && result.differences.empty() && result.scalars.empty());
    GPRS_CHECK_EQ(result.arrays, listed_arrays);
    GPRS_CHECK_EQ(result.nan, 0);
    GPRS_CHECK(compare_states(a, a, report) && compare_states(b, a, report));
  }
  // Another model is another state.
  state_t a(models[0], tol), b(models[1], tol);
  std::string report;
  GPRS_CHECK(!compare_states(a, b, report));
  GPRS_CHECK(count_text(report, "nrows: 12 against 19") == 1);
  GPRS_CHECK(count_text(report, "row_lower: 12 elements against 19") == 1);
}

GPRS_TEST(state_compare_finds_one_changed_element)
{
  tolerances_t tol;
  for (uint64_t seed = 1; seed <= 3; ++seed) {
    model_t model = mixed_model(seed);
    state_t base(model, tol);
    names_t names      = names_of(base);
    uint64_t base_hash = state_hash(base);
    int32_t empty      = 0;
    for (int32_t target = 0; target < listed_arrays; ++target) {
      state_t other(base);
      change_element_t changer{target};
      for_each_state_array(other, changer);
      if (changer.changed < 0) {
        // Empty after a build: the two reserved arrays, five lists of the rows and one of the
        // columns.
        GPRS_CHECK(target >= state_arrays && names.sizes[target] == 0);
        ++empty;
        continue;
      }
      state_comparison_t result = compare_states(base, other);
      GPRS_CHECK(!result.equal && result.scalars.empty());
      GPRS_REQUIRE(result.differences.size() == 1);
      const array_difference_t& d = result.differences[0];
      GPRS_CHECK(d.name == names.names[target]);
      GPRS_CHECK_EQ(d.different, 1);
      GPRS_CHECK_EQ(d.first, changer.changed);
      GPRS_CHECK(d.length_a == d.length_b && d.length_a == (int64_t)names.sizes[target]);
      GPRS_CHECK(d.nan_a == 0 && d.nan_b == 0 && d.first_nan == -1);
      std::string report;
      GPRS_CHECK(!compare_states(other, base, report));
      std::string line = names.names[target] + ": 1 of " + std::to_string(names.sizes[target]) +
                         " elements differ, the first at " + std::to_string(changer.changed) + "\n";
      GPRS_CHECK(report == line);
      // The hash covers every array of a state right after its build but the two masks.
      if (is_mask(names.names[target])) {
        GPRS_CHECK_EQ(state_hash(other), base_hash);
      } else {
        GPRS_CHECK(state_hash(other) != base_hash);
      }
    }
    GPRS_CHECK_EQ(empty, 8);
  }
}

GPRS_TEST(state_compare_finds_a_changed_length)
{
  tolerances_t tol;
  model_t model = mixed_model(4);
  state_t base(model, tol);
  names_t names = names_of(base);
  for (int32_t target = 0; target < listed_arrays; ++target) {
    state_t other(base);
    for_each_state_array(other, grow_t{target});
    state_comparison_t result = compare_states(base, other);
    GPRS_CHECK(!result.equal && result.scalars.empty());
    GPRS_REQUIRE(result.differences.size() == 1);
    const array_difference_t& d = result.differences[0];
    GPRS_CHECK(d.name == names.names[target]);
    GPRS_CHECK_EQ(d.length_a, (int64_t)names.sizes[target]);
    GPRS_CHECK_EQ(d.length_b, (int64_t)names.sizes[target] + 1);
    GPRS_CHECK(d.different == 0 && d.first == -1);
    std::string report;
    GPRS_CHECK(!compare_states(base, other, report));
    std::string line = names.names[target] + ": " + std::to_string(names.sizes[target]) +
                       " elements against " + std::to_string(names.sizes[target] + 1) + "\n";
    GPRS_CHECK(report == line);
  }
}

GPRS_TEST(state_compare_reports_a_nan)
{
  tolerances_t tol;
  model_t model = mixed_model(5);
  state_t base(model, tol);
  names_t names    = names_of(base);
  int32_t floating = 0;
  for (int32_t target = 0; target < listed_arrays; ++target) {
    if (!names.floating[target] || names.sizes[target] == 0) { continue; }
    ++floating;
    // The same NaN in both states: no byte differs, and it is a failure all the same.
    state_t a(base), b(base);
    plant_nan_t first{target, 3}, second{target, 3};
    for_each_state_array(a, first);
    for_each_state_array(b, second);
    GPRS_REQUIRE(first.planted && second.planted);
    state_comparison_t result = compare_states(a, b);
    GPRS_CHECK(!result.equal);
    GPRS_CHECK_EQ(result.nan, 2);
    GPRS_REQUIRE(result.differences.size() == 1);
    GPRS_CHECK(result.differences[0].name == names.names[target]);
    GPRS_CHECK(result.differences[0].nan_a == 1 && result.differences[0].nan_b == 1);
    GPRS_CHECK(result.differences[0].different == 0 && result.differences[0].first_nan == 3);
    std::string report;
    GPRS_CHECK(!compare_states(a, b, report));
    GPRS_CHECK(report == names.names[target] +
                           ": 1 NaN in the first state and 1 in the second, the first at 3\n");
    // In one state only: a difference and a NaN.
    result = compare_states(base, b);
    GPRS_CHECK(!result.equal);
    GPRS_CHECK_EQ(result.nan, 1);
    GPRS_REQUIRE(result.differences.size() == 1);
    GPRS_CHECK(result.differences[0].nan_a == 0 && result.differences[0].nan_b == 1);
    GPRS_CHECK(result.differences[0].different == 1 && result.differences[0].first == 3);
    // Two in one array, at other places in the two states.
    plant_nan_t third{target, 1};
    for_each_state_array(b, third);
    result = compare_states(a, b);
    GPRS_CHECK_EQ(result.nan, 3);
    GPRS_REQUIRE(result.differences.size() == 1);
    GPRS_CHECK(result.differences[0].nan_a == 1 && result.differences[0].nan_b == 2);
    GPRS_CHECK(result.differences[0].different == 1 && result.differences[0].first == 1);
    GPRS_CHECK_EQ(result.differences[0].first_nan, 1);
  }
  GPRS_CHECK_EQ(floating, 15);
}

GPRS_TEST(state_compare_scalars)
{
  tolerances_t tol;
  model_t model = mixed_model(6);
  state_t base(model, tol);
  struct scalar_t {
    const char* name;
    void (*change)(state_t&);
  };
  scalar_t scalars[] = {
    {"nrows", [](state_t& s) { ++s.nrows; }},
    {"ncols", [](state_t& s) { ++s.ncols; }},
    {"tol.feasibility", [](state_t& s) { s.tol.feasibility *= 2; }},
    {"tol.dual", [](state_t& s) { s.tol.dual *= 2; }},
    {"tol.zero", [](state_t& s) { s.tol.zero *= 2; }},
    {"tol.integrality", [](state_t& s) { s.tol.integrality *= 2; }},
    {"tol.infinite_term", [](state_t& s) { s.tol.infinite_term *= 2; }},
    {"tol.activity_error_share", [](state_t& s) { s.tol.activity_error_share *= 2; }},
    {"tol.implied_bound_step", [](state_t& s) { s.tol.implied_bound_step *= 2; }},
    {"tol.side_error", [](state_t& s) { s.tol.side_error *= 2; }},
    {"tol.cancellation", [](state_t& s) { s.tol.cancellation *= 2; }},
    {"tol.integral_drift_share", [](state_t& s) { s.tol.integral_drift_share *= 2; }},
    {"objective_offset.hi", [](state_t& s) { s.objective_offset.hi += 1; }},
    {"objective_offset.lo", [](state_t& s) { s.objective_offset.lo = -0.; }},
    {"live_rows", [](state_t& s) { --s.live_rows; }},
    {"live_cols", [](state_t& s) { --s.live_cols; }},
    {"live_nnz", [](state_t& s) { --s.live_nnz; }},
    {"fixed_nnz", [](state_t& s) { ++s.fixed_nnz; }},
    {"bound_changes", [](state_t& s) { ++s.bound_changes; }},
    {"side_changes", [](state_t& s) { ++s.side_changes; }},
    {"coefficient_changes", [](state_t& s) { ++s.coefficient_changes; }},
    {"lane_scratch.size()", [](state_t& s) { s.lane_scratch.pop_back(); }},
  };
  for (const scalar_t& scalar : scalars) {
    state_t other(base);
    scalar.change(other);
    state_comparison_t result = compare_states(base, other);
    GPRS_CHECK(!result.equal && result.differences.empty());
    GPRS_REQUIRE(result.scalars.size() == 1);
    GPRS_CHECK(result.scalars[0].find(std::string(scalar.name) + ": ") == 0);
    std::string report;
    GPRS_CHECK(!compare_states(base, other, report));
    GPRS_CHECK(report == result.scalars[0] + "\n");
  }
  // A list more: the scalar says so, and the arrays that both states have are compared.
  state_t more(base);
  more.row_frontier.list.push_back({});
  state_comparison_t result = compare_states(base, more);
  GPRS_CHECK(!result.equal && result.differences.empty());
  GPRS_REQUIRE(result.scalars.size() == 1);
  GPRS_CHECK(result.scalars[0] == "row_frontier.list.size(): 11 against 12");
  GPRS_CHECK_EQ(result.arrays, listed_arrays);
  result = compare_states(more, base);
  GPRS_CHECK(!result.equal && result.arrays == listed_arrays);

  // No part of a state: the content of the lanes, the visit counter, the memory.
  state_t same(base);
  same.lane_scratch[0].hi = 7.;
  same.slot_visits += 5;
  std::string report;
  GPRS_CHECK(compare_states(base, same, report) && report.empty());
  GPRS_CHECK_EQ(state_hash(base), state_hash(same));
}

GPRS_TEST(state_compare_row_account_is_reserved)
{
  tolerances_t tol;
  model_t model = mixed_model(8);
  state_t base(model, tol, huge_page_host_memory());
  // The members exist, are empty and live where the state lives.
  GPRS_CHECK(base.row_left.empty() && base.row_err.empty());
  GPRS_CHECK(&base.row_left.memory() == base.memory && &base.row_err.memory() == base.memory);
  GPRS_CHECK(base.consistency_error().empty());
  uint64_t hash = state_hash(base);
  for (int32_t which = 0; which < 2; ++which) {
    state_t other(base);
    GPRS_CHECK(other.row_left.empty() && &other.row_left.memory() == base.memory);
    array_t<double>& array = which == 0 ? other.row_left : other.row_err;
    // The size check accepts no element and refuses any other length.
    array.resize(1);
    GPRS_CHECK(other.consistency_error() == "an array of the row account is not empty");
    array.resize(model.nrows);
    GPRS_CHECK(other.consistency_error() == "an array of the row account is not empty");
    // The comparison knows the two; no hash does before they are filled.
    state_comparison_t result = compare_states(base, other);
    GPRS_CHECK(!result.equal);
    GPRS_REQUIRE(result.differences.size() == 1);
    GPRS_CHECK(result.differences[0].name == (which == 0 ? "row_left" : "row_err"));
    GPRS_CHECK(result.differences[0].length_a == 0 &&
               result.differences[0].length_b == model.nrows);
    GPRS_CHECK_EQ(state_hash(other), hash);
    array.clear();
    GPRS_CHECK(other.consistency_error().empty());
    GPRS_CHECK(compare_states(base, other).equal);
  }
}

GPRS_TEST(state_compare_after_operations)
{
  // Two states that take the same operations stay equal, tombstones and moved lines included;
  // one operation more is found in the arrays it touches.
  tolerances_t tol;
  model_t model = mixed_model(7);
  state_t a(model, tol), b(model, tol);
  for (state_t* st : {&a, &b}) {
    st->delete_row(2);
    for (int32_t j = 0; j < st->ncols; ++j) {
      if (std::fabs(st->col_lower[j]) < 100. && st->is_live(j)) {
        st->fix_col(j, st->col_lower[j]);
        break;
      }
    }
    st->compact_sparse_lines();
  }
  std::string report;
  GPRS_CHECK(compare_states(a, b, report));
  GPRS_CHECK(report.empty());
  b.delete_row(5);
  GPRS_CHECK(!compare_states(a, b, report));
  GPRS_CHECK(count_text(report, "row_alive: 1 of 23 elements differ, the first at 5\n") == 1);
  GPRS_CHECK(count_text(report, "live_rows: 22 against 21\n") == 1);
  b.rebuild();
  a.delete_row(5);
  a.rebuild();
  GPRS_CHECK(compare_states(a, b, report));
}
