/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The test helper device_arrays.hpp on itself, and the three launch functions of
// src/kernels.hpp once each on one small MIP, the way a kernel test calls them. A launch
// function whose kernel is not written yet must leave its outputs untouched; one that is
// written must give the arrays of the host state.
// Returns 0 when everything is as expected.

#include "device_arrays.hpp"

#include <gprs/state.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace gprs::device;
using namespace gprs::device::test;

namespace {

int failures = 0;

void expect(bool ok, const char* what)
{
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  failures += !ok;
}

// Integer columns with fractional bounds, a continuous column without a lower bound, a fixed
// singleton column, a singleton column without an upper bound, an empty binary column; rows
// with three, two, no and three entries and each kind of sides.
gprs::model_t small_mip()
{
  gprs::model_t model;
  model.nrows     = 4;
  model.ncols     = 6;
  model.row_start = {0, 3, 5, 5, 8};
  model.col_index = {0, 1, 2, 1, 3, 0, 2, 4};
  model.value     = {2., -1., 3., 1., 1., -1., 0.5, 1.};
  model.row_lower = {-gprs::inf, 1., -1., 0.};
  model.row_upper = {4., 1., 1., gprs::inf};
  model.col_lower = {0.5, 0., -gprs::inf, 2., 0., 0.};
  model.col_upper = {2.5, 1., 4., 2., gprs::inf, 1.};
  model.cost      = {1., -1., 0., 2., 0., 0.};
  model.col_type  = {1, 1, 0, 0, 0, 1};
  return model;
}

void test_arrays()
{
  device_array_t<int32_t> a(5);
  expect(a.size() == 5 && a.data() != nullptr, "an array has its length and a device pointer");
  expect(a.poisoned(), "a new array is poisoned");
  expect(a.guard_intact(), "a new array has its guard");
  std::vector<int32_t> values = {1, 2, 3, 4, 5};
  a.upload(values.data(), values.size());
  expect(a.download() == values, "an upload comes back");
  expect(!a.poisoned(), "an uploaded array is not poisoned");
  expect(compare_array("a", a, values).equal(), "equal arrays compare equal");

  std::vector<int32_t> changed = {1, 2, 9, 4, 6};
  array_result_t result        = compare_array("a", a, changed);
  expect(!result.equal() && result.different == 2 && result.first == 2,
         "two changed elements are counted and the first is named");
  std::vector<int32_t> shorter = {1, 2, 3, 4};
  expect(compare_array("a", a, shorter).different == -1, "another length is reported");

  results_t results = {compare_array("a", a, values), compare_array("b", a, changed)};
  expect(!all_equal(results) && find_result(results, "b") == &results[1] &&
           find_result(results, "c") == nullptr,
         "a result is found by its name");

  device_array_t<int32_t> moved = std::move(a);
  expect(a.size() == 0 && a.data() == nullptr && moved.download() == values,
         "a move takes the block");
  GPRS_TEST_CUDA(cudaMemset((char*)moved.data() + moved.bytes(), 0, 1));
  result = compare_array("a", moved, values);
  expect(!moved.guard_intact() && !result.guard && !result.equal() && result.different == 0,
         "one byte written behind an array is reported");

  device_array_t<double> d(3);
  std::vector<double> same_bits = d.download();
  result                        = compare_array("d", d, same_bits);
  expect(result.different == 0 && result.nans == 3 && !result.equal(),
         "a NaN is reported although the bits are equal");

  device_array_t<int64_t> none(0);
  std::vector<int64_t> nothing;
  expect(none.data() == nullptr && none.poisoned() && none.guard_intact() &&
           compare_array("none", none, nothing).equal(),
         "an array of length 0 is a null pointer and equals an empty host array");
}

void test_model(const gprs::model_t& model, const gprs::state_t& st)
{
  device_model_t in(model);
  expect(in.nrows == model.nrows && in.ncols == model.ncols && in.nnz == model.nnz() &&
           in.row_start.size() == (size_t)model.nrows + 1 && in.col.size() == (size_t)in.nnz &&
           in.col_type.size() == (size_t)in.ncols,
         "the device model has the sizes of the model");
  results_t results;
  results.push_back(compare_array("row_start", in.row_start, model.row_start));
  results.push_back(compare_array("col", in.col, model.col_index));
  results.push_back(compare_array("value", in.value, model.value));
  results.push_back(compare_array("row_lower", in.row_lower, model.row_lower));
  results.push_back(compare_array("row_upper", in.row_upper, model.row_upper));
  results.push_back(compare_array("col_lower", in.col_lower, model.col_lower));
  results.push_back(compare_array("col_upper", in.col_upper, model.col_upper));
  results.push_back(compare_array("cost", in.cost, model.cost));
  results.push_back(compare_array("col_type", in.col_type, model.col_type));
  expect(print_differences("device model", results) == 0, "the device model holds the model");

  device_column_store_t columns(st);
  std::vector<int32_t> size_d  = columns.csc_size_d.download();
  std::vector<int64_t> start_d = columns.csc_start_d.download();
  bool ok = size_d.size() == (size_t)model.ncols + 1 && start_d.size() == (size_t)model.ncols + 1 &&
            size_d.back() == 0 && start_d.back() == model.nnz();
  for (int32_t j = 0; ok && j < model.ncols; ++j) {
    ok = size_d[j] == st.csc.size[j] && start_d[j] == st.csc.start[j];
  }
  expect(ok, "csc_size_d and csc_start_d have ncols + 1 elements, the last 0 and the nonzeros");
  expect(compare_array("csc.index", columns.csc_index, st.csc.index).equal(),
         "csc_index is the state's");
}

// What a launch function left behind: the host's arrays when its kernel is written, the poison
// when it is not.
void expect_outputs(const char* name, bool built, bool poisoned, const results_t& results)
{
  std::string what = name;
  if (built) {
    what += ": the outputs equal the host state";
    expect(print_differences(name, results) == 0, what.c_str());
  } else {
    what += ": not written yet, the outputs are untouched";
    expect(poisoned && !all_equal(results), what.c_str());
  }
}

void test_launches(const gprs::model_t& model, const gprs::state_t& st)
{
  stream_t stream;
  device_model_t in(model);
  device_column_store_t columns(st);
  build_variants_t variants;

  device_array_t<int32_t> singletons(model.nrows);
  launch_singletons(stream.get(),
                    in.nrows,
                    in.ncols,
                    columns.csc_size_d.data(),
                    columns.csc_start_d.data(),
                    columns.csc_index.data(),
                    singletons.data());
  stream.wait();
  results_t results = {compare_array("row_singletons", singletons, st.row_singletons)};
  expect_outputs("launch_singletons", singletons_kernel_built(), singletons.poisoned(), results);

  device_activity_t min_act(model.nrows), max_act(model.nrows);
  device_array_t<unsigned char> scratch(fold_scratch_bytes(in.nrows, variants));
  launch_fold(stream.get(),
              in.nrows,
              in.nnz,
              in.row_start.data(),
              in.col.data(),
              in.value.data(),
              in.col_lower.data(),
              in.col_upper.data(),
              st.tol,
              columns.csc_size_d.data(),
              min_act.out(),
              max_act.out(),
              nullptr,
              scratch.data(),
              scratch.bytes(),
              variants);
  stream.wait();
  results.clear();
  min_act.compare("min_act", st.min_act, results);
  max_act.compare("max_act", st.max_act, results);
  expect_outputs(
    "launch_fold", fold_kernel_built(), min_act.poisoned() && max_act.poisoned(), results);
  expect(scratch.guard_intact(), "launch_fold: nothing written behind the scratch");

  device_derived_t derived(model.nrows, model.ncols);
  launch_fills(stream.get(),
               in.nrows,
               in.ncols,
               in.row_start.data(),
               columns.csc_size_d.data(),
               derived.out());
  stream.wait();
  results.clear();
  derived.compare(st, results);
  expect_outputs("launch_fills", fills_kernel_built(), derived.poisoned(), results);
}

}  // namespace

int main()
{
  gprs::model_t model = small_mip();
  if (!gprs::well_formed(model)) {
    printf("FAIL the model of the test is not well formed\n");
    return 3;
  }
  gprs::state_t st(model, gprs::tolerances_t());
  test_arrays();
  test_model(model, st);
  test_launches(model, st);
  printf("device_arrays_test: %d failures\n", failures);
  return failures ? 3 : 0;
}
