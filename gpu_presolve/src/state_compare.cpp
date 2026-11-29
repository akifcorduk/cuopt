/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/state_compare.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace gprs {

// The guard of the comparison. A member that is added to state_t changes its size, and this
// file then does not compile until someone has decided how the member is compared: an array
// gets a line in for_each_state_array (state_compare.hpp), anything else a line in the scalars
// of compare_states below, or a sentence there why it is not compared; then the size here is
// set. A member of tolerances_t or of frontier_set_t counts in the same way.
// The size is that of a platform with 8-byte pointers on which a std::vector is three of them.
static_assert(sizeof(void*) != 8 || sizeof(std::vector<int32_t>) != 24 || sizeof(state_t) == 1792,
              "state_t has changed: compare the new member in state_compare.hpp or "
              "state_compare.cpp, then set the size here");

namespace {

// An array of the list as bytes.
struct view_t {
  std::string name;
  const void* data;
  size_t size;
  size_t element;
  bool floating;
};

struct collect_t {
  std::vector<view_t>& views;

  template <typename A>
  void operator()(const char* name, const A& array)
  {
    using element_t = typename A::value_type;
    views.push_back({name,
                     array.data(),
                     array.size(),
                     sizeof(element_t),
                     std::is_floating_point<element_t>::value});
  }
};

// NaN of a floating-point array, and the first of them.
int64_t count_nan(const view_t& v, int64_t& first)
{
  if (!v.floating) { return 0; }
  static_assert(sizeof(double) == 8, "the floating-point arrays of a state hold doubles");
  int64_t count = 0;
  for (size_t k = 0; k < v.size; ++k) {
    double x;
    std::memcpy(&x, (const char*)v.data + k * v.element, sizeof(x));
    if (std::isnan(x)) {
      if (count == 0 && (first < 0 || (int64_t)k < first)) { first = k; }
      ++count;
    }
  }
  return count;
}

array_difference_t compare_arrays(const view_t& a, const view_t& b)
{
  array_difference_t d;
  d.name     = a.name;
  d.length_a = a.size;
  d.length_b = b.size;
  d.nan_a    = count_nan(a, d.first_nan);
  d.nan_b    = count_nan(b, d.first_nan);
  if (a.size != b.size || a.size == 0) { return d; }
  if (std::memcmp(a.data, b.data, a.size * a.element) == 0) { return d; }
  for (size_t k = 0; k < a.size; ++k) {
    const char* x = (const char*)a.data + k * a.element;
    const char* y = (const char*)b.data + k * a.element;
    if (std::memcmp(x, y, a.element) != 0) {
      if (d.first < 0) { d.first = k; }
      ++d.different;
    }
  }
  return d;
}

struct scalars_t {
  std::vector<std::string>& out;

  void integer(const char* name, int64_t a, int64_t b)
  {
    if (a == b) { return; }
    char text[160];
    std::snprintf(text, sizeof(text), "%s: %lld against %lld", name, (long long)a, (long long)b);
    out.push_back(text);
  }

  // By bits: the two zeros differ, and a NaN equals itself.
  void real(const char* name, double a, double b)
  {
    if (std::memcmp(&a, &b, sizeof(a)) == 0) { return; }
    char text[160];
    std::snprintf(text, sizeof(text), "%s: %.17g against %.17g", name, a, b);
    out.push_back(text);
  }
};

}  // namespace

state_comparison_t compare_states(const state_t& a, const state_t& b)
{
  state_comparison_t result;
  std::vector<view_t> views_a, views_b;
  for_each_state_array(a, collect_t{views_a});
  for_each_state_array(b, collect_t{views_b});
  // The two lists differ only when the states have other numbers of lists, which the scalars
  // report; an array is then compared with the array of its name.
  for (const view_t& va : views_a) {
    const view_t* vb = nullptr;
    size_t k         = &va - views_a.data();
    if (k < views_b.size() && views_b[k].name == va.name) {
      vb = &views_b[k];
    } else {
      for (const view_t& candidate : views_b) {
        if (candidate.name == va.name) { vb = &candidate; }
      }
    }
    if (vb == nullptr) { continue; }
    ++result.arrays;
    array_difference_t d = compare_arrays(va, *vb);
    result.nan += d.nan_a + d.nan_b;
    if (d.length_a != d.length_b || d.different > 0 || d.nan_a + d.nan_b > 0) {
      result.differences.push_back(d);
    }
  }

  scalars_t scalars{result.scalars};
  scalars.integer("nrows", a.nrows, b.nrows);
  scalars.integer("ncols", a.ncols, b.ncols);
  scalars.real("tol.feasibility", a.tol.feasibility, b.tol.feasibility);
  scalars.real("tol.dual", a.tol.dual, b.tol.dual);
  scalars.real("tol.zero", a.tol.zero, b.tol.zero);
  scalars.real("tol.integrality", a.tol.integrality, b.tol.integrality);
  scalars.real("tol.infinite_term", a.tol.infinite_term, b.tol.infinite_term);
  scalars.real("tol.activity_error_share", a.tol.activity_error_share, b.tol.activity_error_share);
  scalars.real("tol.implied_bound_step", a.tol.implied_bound_step, b.tol.implied_bound_step);
  scalars.real("tol.side_error", a.tol.side_error, b.tol.side_error);
  scalars.real("tol.cancellation", a.tol.cancellation, b.tol.cancellation);
  scalars.real("tol.integral_drift_share", a.tol.integral_drift_share, b.tol.integral_drift_share);
  scalars.real("objective_offset.hi", a.objective_offset.hi, b.objective_offset.hi);
  scalars.real("objective_offset.lo", a.objective_offset.lo, b.objective_offset.lo);
  scalars.integer("live_rows", a.live_rows, b.live_rows);
  scalars.integer("live_cols", a.live_cols, b.live_cols);
  scalars.integer("live_nnz", a.live_nnz, b.live_nnz);
  scalars.integer("fixed_nnz", a.fixed_nnz, b.fixed_nnz);
  scalars.integer("bound_changes", a.bound_changes, b.bound_changes);
  scalars.integer("side_changes", a.side_changes, b.side_changes);
  scalars.integer("coefficient_changes", a.coefficient_changes, b.coefficient_changes);
  scalars.integer(
    "row_frontier.list.size()", a.row_frontier.list.size(), b.row_frontier.list.size());
  scalars.integer(
    "col_frontier.list.size()", a.col_frontier.list.size(), b.col_frontier.list.size());
  scalars.integer("lane_scratch.size()", a.lane_scratch.size(), b.lane_scratch.size());
  // Not compared: slot_visits (a counter of the tests), the content of lane_scratch (scratch of
  // a fold) and memory (where the arrays live, not what they hold).

  result.equal = result.differences.empty() && result.scalars.empty();
  return result;
}

bool compare_states(const state_t& a, const state_t& b, std::string& report)
{
  state_comparison_t result = compare_states(a, b);
  report.clear();
  char text[320];
  for (const array_difference_t& d : result.differences) {
    if (d.length_a != d.length_b) {
      std::snprintf(text,
                    sizeof(text),
                    "%s: %lld elements against %lld\n",
                    d.name.c_str(),
                    (long long)d.length_a,
                    (long long)d.length_b);
      report += text;
    }
    if (d.different > 0) {
      std::snprintf(text,
                    sizeof(text),
                    "%s: %lld of %lld elements differ, the first at %lld\n",
                    d.name.c_str(),
                    (long long)d.different,
                    (long long)d.length_a,
                    (long long)d.first);
      report += text;
    }
    if (d.nan_a + d.nan_b > 0) {
      std::snprintf(text,
                    sizeof(text),
                    "%s: %lld NaN in the first state and %lld in the second, the first at %lld\n",
                    d.name.c_str(),
                    (long long)d.nan_a,
                    (long long)d.nan_b,
                    (long long)d.first_nan);
      report += text;
    }
  }
  for (const std::string& scalar : result.scalars) {
    report += scalar + "\n";
  }
  return result.equal;
}

}  // namespace gprs
