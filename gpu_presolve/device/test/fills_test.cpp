/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// launch_fills() against the host (section 4.8 of the M2 spec): the fifteen constants and
// derived sizes of a state right after its build, bit for bit against state_t(model, tol), on
// poisoned device arrays, every model three times; and the nine copies of the input, which the
// build takes from its input blocks without a kernel. Returns 0 when everything is equal, 3
// otherwise.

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
  device_derived_t derived(model.nrows, model.ncols);
  for (int repeat = 0; repeat < repeats; ++repeat) {
    launch_fills_checked(stream, in, columns, derived);
    ++tally.launches;
    results_t results;
    derived.compare(st, results);
    tally.add(std::string(name) + ", run " + std::to_string(repeat + 1), results);
  }
  tally.add(std::string(name) + ", copies of the input", compare_input_copies(in, st));
  printf("%s %s: %d rows, %d columns, %lld nonzeros\n",
         tally.failures == failures_before ? "ok  " : "FAIL",
         name,
         model.nrows,
         model.ncols,
         (long long)model.nnz());
  fflush(stdout);
}

// fault_t::fill_wrong_constant is planted by the build, which no kernel test runs: here
// implied_lower gets 0 in the device array, and the comparison must report that array and no
// other.
void check_fault(const gprs::model_t& model)
{
  gprs::state_t st(model, gprs::tolerances_t());
  stream_t stream;
  device_model_t in(model);
  device_column_store_t columns(st);
  device_derived_t derived(model.nrows, model.ncols);
  launch_fills_checked(stream, in, columns, derived);
  GPRS_TEST_CUDA(cudaMemset(derived.implied_lower.data(), 0, derived.implied_lower.bytes()));
  results_t results;
  derived.compare(st, results);
  bool as_planted = true;
  for (const array_result_t& result : results) {
    as_planted = as_planted &&
                 (result.name == "implied_lower" ? result.different == model.ncols && result.guard
                                                 : result.equal());
  }
  tally.expect(as_planted, "implied_lower filled with 0 is reported in implied_lower only");
  printf("     implied_lower filled with 0: reported in implied_lower, in no other array\n");
}

}  // namespace

int main()
{
  if (!fills_kernel_built()) {
    printf("fills_test: the kernel is not written, skipped\n");
    return 77;
  }

  check_model("no rows, no columns", empty_model(0, 0));
  check_model("rows, no columns", empty_model(3, 0));
  check_model("columns, no rows", empty_model(0, 3));
  check_model("rows and columns, no entry", empty_model(5, 7));
  check_model("one entry", dense_model(1, 1, 40));
  check_model("one dense row of 1,000", dense_model(1, 1000, 41));
  check_model("one dense column of 1,000", dense_model(1000, 1, 42));
  check_model("dense 37 x 41", dense_model(37, 41, 43));
  check_model("row lengths at the borders", lengths_model());
  check_model("column kinds and bounds at the limits", bounds_model());
  std::vector<int32_t> expected;
  check_model("singleton columns", singleton_model(expected));
  // Row and column counts at the borders of the blocks and of the pages of the element sizes.
  for (int32_t n : {255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097}) {
    std::string name = "mixed rows, " + std::to_string(n) + " rows and columns";
    check_model(name.c_str(), mixed_model(n, n, 44 + n));
  }
  check_model("mixed rows, 524,288 rows, 2,097,152 columns", mixed_model(524288, 2097152, 45));
  check_fault(mixed_model(300, 513, 46));

  printf("fills_test: %d models, %lld launches, %lld arrays compared, %lld differ, %d failures\n",
         models,
         (long long)tally.launches,
         (long long)tally.arrays,
         (long long)tally.different,
         tally.failures);
  return tally.failures ? 3 : 0;
}
