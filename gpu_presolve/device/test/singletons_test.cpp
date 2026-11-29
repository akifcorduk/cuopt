/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The singleton counts of the rows on the device against the host (section 4.5 of the M2 spec),
// in both forms: singletons_t::column_map, which is launch_singletons(), and
// singletons_t::in_fold, which is launch_fold() with row_singletons. Every model three times,
// on poisoned device arrays; row_singletons must have the bytes of state_t(model, tol) every
// time. Returns 0 when everything is equal, 3 otherwise.

#include "kernel_checks.hpp"

#include <gprs/state.hpp>

#include <cstdio>
#include <string>
#include <vector>

using namespace gprs::device;
using namespace gprs::device::test;

namespace {

tally_t tally;
int models = 0;

void check_model(const char* name, const gprs::model_t& model, int repeats = 3)
{
  int failures_before = tally.failures;
  tally.expect(gprs::well_formed(model), std::string(name) + ": well_formed");
  ++models;
  gprs::state_t st(model, gprs::tolerances_t());
  stream_t stream;
  device_model_t in(model);
  device_column_store_t columns(st);
  device_array_t<int32_t> singletons(model.nrows);
  fold_run_t run(model.nrows);
  for (int repeat = 0; repeat < repeats; ++repeat) {
    std::string what = std::string(name) + ", run " + std::to_string(repeat + 1);
    launch_singletons_checked(stream, in, columns, singletons);
    ++tally.launches;
    tally.add(what + ", column_map",
              {compare_array("row_singletons", singletons, st.row_singletons)});
    for (const build_variants_t& variants : fold_variants()) {
      if (variants.singletons != singletons_t::in_fold) { continue; }
      run.launch(stream, in, columns, st.tol, variants);
      ++tally.launches;
      tally.add(what + ", " + variant_name(variants), run.compare(st, variants));
    }
  }
  results_t inputs = {compare_prefix("csc_size_d", columns.csc_size_d, st.csc.size),
                      compare_prefix("csc_start_d", columns.csc_start_d, st.csc.start),
                      compare_array("csc_index", columns.csc_index, st.csc.index)};
  tally.add(std::string(name) + ", the column store after the launches", inputs);
  int64_t counted = 0;
  for (int32_t i = 0; i < model.nrows; ++i) {
    counted += st.row_singletons[i];
  }
  printf("%s %s: %d rows, %d columns, %lld nonzeros, %lld singleton columns\n",
         tally.failures == failures_before ? "ok  " : "FAIL",
         name,
         model.nrows,
         model.ncols,
         (long long)model.nnz(),
         (long long)counted);
  fflush(stdout);
}

// fault_t::singleton_plus_one is planted by the build, which no kernel test runs: here the first
// row gets one more in the device array, and the comparison must report that array, that
// element, and nothing else.
void check_fault(const gprs::model_t& model)
{
  gprs::state_t st(model, gprs::tolerances_t());
  stream_t stream;
  device_model_t in(model);
  device_column_store_t columns(st);
  device_array_t<int32_t> singletons(model.nrows);
  launch_singletons_checked(stream, in, columns, singletons);
  int32_t one_more = st.row_singletons[0] + 1;
  GPRS_TEST_CUDA(
    cudaMemcpy(singletons.data(), &one_more, sizeof(one_more), cudaMemcpyHostToDevice));
  array_result_t result = compare_array("row_singletons", singletons, st.row_singletons);
  tally.expect(!result.equal() && result.different == 1 && result.first == 0 && result.guard,
               "one singleton column more in the first row is reported in row_singletons");
  printf("     a planted singleton in the first row: reported in row_singletons, element 0\n");
}

// Every column has one entry: row i has i % 5 of them.
gprs::model_t all_singletons_model(int32_t nrows)
{
  model_maker_t m(30);
  for (int32_t i = 0; i < nrows; ++i) {
    std::vector<int32_t> cols;
    std::vector<double> values;
    for (int32_t k = 0; k < i % 5; ++k) {
      cols.push_back(m.add_column(column_kind(i + k)));
      values.push_back(m.value());
    }
    m.add_row(cols, values);
  }
  return m.take();
}

}  // namespace

int main()
{
  if (!singletons_kernel_built() || !fold_kernel_built()) {
    printf("singletons_test: a kernel is not written, skipped\n");
    return 77;
  }

  std::vector<int32_t> expected;
  gprs::model_t made = singleton_model(expected);
  {
    gprs::state_t st(made, gprs::tolerances_t());
    tally.expect(
      st.row_singletons == expected,
      "singleton columns: the host counts the singleton columns the rows were made with");
  }
  check_model("singleton columns", made);
  check_fault(made);

  check_model("no rows, no columns", empty_model(0, 0));
  check_model("rows, no columns", empty_model(3, 0));
  check_model("columns, no rows", empty_model(0, 3));
  check_model("rows and columns, no entry", empty_model(5, 7));
  check_model("one entry", dense_model(1, 1, 31));
  check_model("one dense row of 1,000: every column a singleton", dense_model(1, 1000, 32));
  check_model("one dense column of 1,000", dense_model(1000, 1, 33));
  check_model("dense 37 x 41", dense_model(37, 41, 34));
  check_model("every column a singleton, 5,000 rows", all_singletons_model(5000));
  check_model("row lengths at the borders", lengths_model());
  check_model("400 heavy rows", heavy_model(35, 400, 6000));
  // Column counts at the borders of the blocks and of the pages of the element sizes.
  for (int32_t ncols : {255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097}) {
    std::string name = "mixed rows, " + std::to_string(ncols) + " columns";
    check_model(name.c_str(), mixed_model(300, ncols, 36 + ncols));
  }
  check_model("mixed rows, 524,288 columns", mixed_model(40000, 524288, 37));

  printf(
    "singletons_test: %d models, %lld launches, %lld arrays compared, %lld differ, "
    "%d failures\n",
    models,
    (long long)tally.launches,
    (long long)tally.arrays,
    (long long)tally.different,
    tally.failures);
  return tally.failures ? 3 : 0;
}
