/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The host side of the comparison, shared by state_build_bench and state_build_test: the loop of
// the constructor of state_t on the model arrays, the bit comparison of the eight arrays that
// loop derives, and the bit comparison of every array a device build delivered with the arrays
// of a host state.

#pragma once

#include <gprs/device/state_build.hpp>
#include <gprs/state.hpp>

#include <cstring>
#include <vector>

namespace gprs {
namespace device {

// What the constructor of state_t derives from the matrix and the sides of the rows, in the
// layout of the state: csc.start, csc.size, csc.index, csc.value, csc.twin, csr.twin and the
// locks. As vectors: what the host loop below fills.
struct state_arrays_t {
  std::vector<int64_t> csc_start;
  std::vector<int32_t> csc_size;
  std::vector<int32_t> csc_index;
  std::vector<double> csc_value;
  std::vector<int64_t> csc_twin;
  std::vector<int64_t> csr_twin;
  std::vector<int32_t> down_locks;
  std::vector<int32_t> up_locks;
};

// The statements of the constructor of state_t that the device replaces, on the model arrays.
// They do not rely on the order inside a row, so this is also the reference for a model whose
// rows are not sorted.
inline void host_derived_arrays(const model_t& model, state_arrays_t& out)
{
  int32_t nrows = model.nrows, ncols = model.ncols;
  int64_t nnz = model.nnz();
  out.csr_twin.resize(nnz);

  out.csc_size.assign(ncols, 0);
  for (int64_t e = 0; e < nnz; ++e) {
    ++out.csc_size[model.col_index[e]];
  }
  out.csc_start.resize(ncols);
  int64_t next_start = 0;
  for (int32_t j = 0; j < ncols; ++j) {
    out.csc_start[j] = next_start;
    next_start += out.csc_size[j];
  }
  out.csc_index.resize(nnz);
  out.csc_value.resize(nnz);
  out.csc_twin.resize(nnz);

  out.down_locks.assign(ncols, 0);
  out.up_locks.assign(ncols, 0);
  std::vector<int64_t> fill(out.csc_start);
  for (int32_t i = 0; i < nrows; ++i) {
    int32_t lower_finite = model.row_lower[i] > -inf;
    int32_t upper_finite = model.row_upper[i] < inf;
    for (int64_t e = model.row_start[i]; e < model.row_start[i + 1]; ++e) {
      int32_t j        = model.col_index[e];
      double a         = model.value[e];
      int64_t p        = fill[j]++;
      out.csc_index[p] = i;
      out.csc_value[p] = a;
      out.csc_twin[p]  = e;
      out.csr_twin[e]  = p;
      bool positive    = a > 0;
      out.up_locks[j] += positive ? upper_finite : lower_finite;
      out.down_locks[j] += positive ? lower_finite : upper_finite;
    }
  }
}

// The elements of an array of the reference: an array of a state (array_t) or a vector. Valid
// while that array lives and is not resized.
template <typename T>
struct elements_t {
  const T* data;
  size_t size;
};

template <typename A>
elements_t<typename A::value_type> elements_of(const A& array)
{
  return {array.data(), array.size()};
}

struct reference_t {
  elements_t<int64_t> csc_start;
  elements_t<int32_t> csc_size;
  elements_t<int32_t> csc_index;
  elements_t<double> csc_value;
  elements_t<int64_t> csc_twin;
  elements_t<int64_t> csr_twin;
  elements_t<int32_t> down_locks;
  elements_t<int32_t> up_locks;
};

// Of a state_t or of a built_arrays_t: both name the eight arrays alike.
template <typename Arrays>
reference_t reference_of(const Arrays& st)
{
  return {elements_of(st.csc.start),
          elements_of(st.csc.size),
          elements_of(st.csc.index),
          elements_of(st.csc.value),
          elements_of(st.csc.twin),
          elements_of(st.csr.twin),
          elements_of(st.down_locks),
          elements_of(st.up_locks)};
}

inline reference_t reference_of(const state_arrays_t& a)
{
  return {elements_of(a.csc_start),
          elements_of(a.csc_size),
          elements_of(a.csc_index),
          elements_of(a.csc_value),
          elements_of(a.csc_twin),
          elements_of(a.csr_twin),
          elements_of(a.down_locks),
          elements_of(a.up_locks)};
}

// different is the number of elements whose bits differ, or -1 when the sizes differ. nans is
// the number of NaN elements of the array that was checked: no stored double of a state is one.
struct array_check_t {
  const char* name;
  int64_t different;
  int64_t first;
  int64_t nans = 0;
};

inline array_check_t check_bytes(const char* name,
                                 const void* got,
                                 size_t got_size,
                                 const void* want,
                                 size_t want_size,
                                 size_t element)
{
  array_check_t check{name, 0, -1};
  if (got_size != want_size) {
    check.different = -1;
    return check;
  }
  if (got_size == 0 || memcmp(got, want, got_size * element) == 0) { return check; }
  const char* a = (const char*)got;
  const char* b = (const char*)want;
  for (size_t k = 0; k < got_size; ++k) {
    if (memcmp(a + k * element, b + k * element, element) != 0) {
      if (check.first < 0) { check.first = k; }
      ++check.different;
    }
  }
  return check;
}

template <typename T>
array_check_t check_array(const char* name, const elements_t<T>& got, const elements_t<T>& want)
{
  return check_bytes(name, got.data, got.size, want.data, want.size, sizeof(T));
}

inline std::vector<array_check_t> check_arrays(const reference_t& got, const reference_t& want)
{
  return {check_array("csc_start", got.csc_start, want.csc_start),
          check_array("csc_size", got.csc_size, want.csc_size),
          check_array("csc_index", got.csc_index, want.csc_index),
          check_array("csc_value", got.csc_value, want.csc_value),
          check_array("csc_twin", got.csc_twin, want.csc_twin),
          check_array("csr_twin", got.csr_twin, want.csr_twin),
          check_array("down_locks", got.down_locks, want.down_locks),
          check_array("up_locks", got.up_locks, want.up_locks)};
}

inline bool all_equal(const std::vector<array_check_t>& checks)
{
  for (const array_check_t& check : checks) {
    if (check.different != 0 || check.nans != 0) { return false; }
  }
  return true;
}

inline int64_t count_nans(const array_t<double>& values)
{
  int64_t nans = 0;
  for (double value : values) {
    nans += value != value;
  }
  return nans;
}

template <typename T>
int64_t count_nans(const array_t<T>&)
{
  return 0;
}

// One array of a built_arrays_t or of a state_t, without its type.
struct array_view_t {
  const void* data = nullptr;
  size_t size      = 0;
  size_t element   = 0;
  int64_t nans     = 0;
};

// The 45 arrays of the layout table of a built_arrays_t or a state_t, in the order of the table.
template <typename Arrays>
std::vector<array_view_t> views_of(const Arrays& arrays)
{
  std::vector<array_view_t> views(image_state_arrays);
  for_each_built_array(arrays, [&views](image_array_t id, const auto& array) {
    array_view_t& view = views[(int)id - first_state_array];
    view.data          = array.data();
    view.size          = array.size();
    view.element       = sizeof(array[0]);
    view.nans          = count_nans(array);
  });
  return views;
}

// What a device build delivered against a host state right after its build: every array of a
// group of `groups` has the length and the bytes of the array of the state, and holds no NaN;
// every other array of `got` is empty (different is -1 otherwise). One check per array of the
// layout table, named as in the table.
inline std::vector<array_check_t> check_built(const built_arrays_t& got,
                                              const std::vector<array_view_t>& b,
                                              uint32_t groups)
{
  std::vector<array_view_t> a = views_of(got);
  std::vector<array_check_t> checks;
  for (int k = 0; k < image_state_arrays; ++k) {
    const array_layout_t& layout = image_layout[first_state_array + k];
    if (groups & layout.group) {
      array_check_t check =
        check_bytes(layout.name, a[k].data, a[k].size, b[k].data, b[k].size, a[k].element);
      check.nans = a[k].nans;
      checks.push_back(check);
    } else {
      checks.push_back(array_check_t{layout.name, a[k].size == 0 ? 0 : -1, -1});
    }
  }
  return checks;
}

inline std::vector<array_check_t> check_built(const built_arrays_t& got,
                                              const state_t& want,
                                              uint32_t groups)
{
  return check_built(got, views_of(want), groups);
}

}  // namespace device
}  // namespace gprs
