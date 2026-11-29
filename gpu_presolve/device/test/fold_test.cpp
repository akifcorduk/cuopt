/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// launch_fold() against the host (section 4.6 of the M2 spec): the twelve activity arrays of
// hand-made models, bit for bit against state_t(model, tol), on poisoned device arrays.
//
//   fold_test                        every model with three limits of an infinite term, in the
//                                    eight variants of the fold, three launches each; a model
//                                    of heavy rows 100 times; the planted fault
//   fold_test --dumps [--repeat <n>] [--infinite-term <limit>] <dump> ...
//                                    instance dumps (gprs/io.hpp): the three kernels of M2
//                                    (singleton counts, fold, fills) against the host state
//   fold_test --big [<nonzeros>]     a model of at least <nonzeros> entries (default
//                                    2^31 + 2^20), so that slots need more than 31 bits and
//                                    their sums more than 32; about 15 bytes of device memory
//                                    per nonzero and little host memory
//
// Returns 0 when everything is equal, 3 otherwise.

#include "kernel_checks.hpp"

#include <gprs/state.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace gprs::device;
using namespace gprs::device::test;

namespace {

tally_t tally;
int models       = 0;
int64_t all_rows = 0;

void print_model(const char* name, const gprs::model_t& model, int failures_before)
{
  printf("%s %s: %d rows, %d columns, %lld nonzeros\n",
         tally.failures == failures_before ? "ok  " : "FAIL",
         name,
         model.nrows,
         model.ncols,
         (long long)model.nnz());
  fflush(stdout);
}

// The model with every limit of an infinite term, in every variant of the fold, `repeats`
// launches each: every launch must give the bytes of the host. in_contract false: a model that
// a release build takes although it is not well_formed.
void check_model(const char* name,
                 const gprs::model_t& model,
                 bool in_contract = true,
                 int repeats      = 3)
{
  int failures_before = tally.failures;
  if (in_contract) { tally.expect(gprs::well_formed(model), std::string(name) + ": well_formed"); }
  ++models;
  all_rows += model.nrows;
  stream_t stream;
  device_model_t in(model);
  fold_run_t run(model.nrows);
  for (double limit : test_limits()) {
    gprs::tolerances_t tol = tolerances_with(limit);
    gprs::state_t st(model, tol);
    device_column_store_t columns(st);
    for (const build_variants_t& variants : fold_variants()) {
      for (int repeat = 0; repeat < repeats; ++repeat) {
        run.launch(stream, in, columns, tol, variants);
        ++tally.launches;
        char what[256];
        snprintf(what,
                 sizeof(what),
                 "%s, infinite_term %g, %s, run %d",
                 name,
                 limit,
                 variant_name(variants).c_str(),
                 repeat + 1);
        tally.add(what, run.compare(st, variants));
      }
    }
    if (limit == test_limits().back()) {
      tally.add(std::string(name) + ", the inputs after the launches",
                compare_input_copies(in, st));
    }
  }
  print_model(name, model, failures_before);
}

// The counts of infinite terms that the model was made for, in the host state: the model does
// what its name says.
void check_infinite_counts(const gprs::model_t& model, const std::vector<int32_t> expected[2])
{
  gprs::state_t st(model, gprs::tolerances_t());
  bool as_made   = st.min_act.inf_count == expected[0] && st.max_act.inf_count == expected[1];
  int64_t above  = 0;
  int64_t widest = 0;
  for (int32_t i = 0; i < model.nrows; ++i) {
    above += st.min_act.inf_slot[i] > (int64_t)1 << 32;
    widest = std::max(widest, st.min_act.inf_slot[i]);
  }
  tally.expect(as_made,
               "infinite terms: the host counts the infinite terms the rows were made with");
  tally.expect(above >= 6, "infinite terms: slot sums above 2^32");
  printf("     infinite terms: %lld rows with a slot sum above 2^32, the largest %lld\n",
         (long long)above,
         (long long)widest);
}

// A limit that lets a sum overflow: the lanes hold a NaN, and the comparison reports it.
void check_overflow()
{
  model_maker_t m(7);
  m.add_column(-1e308, 1e308, 0);
  for (int32_t j = 1; j < 100; ++j) {
    m.add_column(-1e308, 1e308, (uint8_t)(j & 1));
  }
  std::vector<double> ones(100, 1.);
  m.add_row({0, 1}, {1., 1.});
  m.add_row({0, 1, 2}, {1., 1., 1.});
  m.add_row(m.random_columns(100), ones);
  gprs::model_t model = m.take();

  gprs::tolerances_t tol = tolerances_with(gprs::inf);
  gprs::state_t st(model, tol);
  stream_t stream;
  device_model_t in(model);
  device_column_store_t columns(st);
  fold_run_t run(model.nrows);
  for (const build_variants_t& variants : fold_variants()) {
    run.launch(stream, in, columns, tol, variants);
    ++tally.launches;
    results_t results         = run.compare(st, variants);
    const array_result_t* min = find_result(results, "min_act.lo");
    const array_result_t* max = find_result(results, "max_act.lo");
    tally.expect(!all_equal(results) && min->nans == model.nrows && max->nans == model.nrows,
                 "an overflowing sum is reported as a NaN, " + variant_name(variants));
  }
  printf(
    "     overflow: a limit of infinity gives NaN in lo of all %d rows, reported in every "
    "variant\n",
    model.nrows);
}

// fault_t::fold_merge_order must change hi and lo of both sides and nothing else.
void check_fault(const char* name, const gprs::model_t& model)
{
  gprs::tolerances_t tol;
  gprs::state_t st(model, tol);
  stream_t stream;
  device_model_t in(model);
  device_column_store_t columns(st);
  fold_run_t run(model.nrows);
  for (build_variants_t variants : fold_variants()) {
    variants.fault = fault_t::fold_merge_order;
    run.launch(stream, in, columns, tol, variants);
    ++tally.launches;
    results_t results = run.compare(st, variants);
    bool as_planted   = true;
    for (const array_result_t& result : results) {
      bool sums = result.name == "min_act.hi" || result.name == "min_act.lo" ||
                  result.name == "max_act.hi" || result.name == "max_act.lo";
      as_planted = as_planted && (sums ? result.different > 0 && result.nans == 0 && result.guard
                                       : result.equal());
    }
    tally.expect(as_planted,
                 std::string(name) + ", " + variant_name(variants) +
                   ": the fault is reported in hi and lo of both sides and in no other array");
    if (!as_planted) { print_differences(name, results); }
  }
  printf("     fault fold_merge_order on %s: seen in hi and lo of both sides only\n", name);
}

// Rows of 5 to 64 entries with full mantissas on columns with finite bounds.
gprs::model_t light_sums_model()
{
  model_maker_t m(8);
  for (int32_t j = 0; j < 500; ++j) {
    m.add_column(-1.5 - j % 7, 0.75 + j % 5, (uint8_t)(j % 3 == 0));
  }
  for (int32_t i = 0; i < 4000; ++i) {
    int32_t n = 5 + m.rng.below(60);
    std::vector<double> values(n);
    for (double& v : values) {
      v = m.plain_value();
    }
    m.add_row(m.random_columns(n), values);
  }
  return m.take();
}

// The same for rows of 65 to 2,000 entries.
gprs::model_t heavy_sums_model()
{
  model_maker_t m(9);
  for (int32_t j = 0; j < 2000; ++j) {
    m.add_column(-1.5 - j % 7, 0.75 + j % 5, (uint8_t)(j % 3 == 0));
  }
  for (int32_t i = 0; i < 300; ++i) {
    int32_t n = 65 + m.rng.below(1936);
    std::vector<double> values(n);
    for (double& v : values) {
      v = m.plain_value();
    }
    m.add_row(m.random_columns(n), values);
  }
  return m.take();
}

// One device array of `copies` blocks of block_rows rows against what expected(copy, row) gives.
template <typename T, typename expected_t>
array_result_t compare_copies(const std::string& name,
                              const device_array_t<T>& got,
                              int64_t copies,
                              int32_t block_rows,
                              expected_t&& expected)
{
  array_result_t result = guard_result(name, got);
  if (got.size() != (size_t)(copies * block_rows)) {
    result.different = -1;
    return result;
  }
  std::vector<T> host = got.download();
  result.nans         = count_nans(host);
  for (int64_t copy = 0; copy < copies; ++copy) {
    for (int32_t i = 0; i < block_rows; ++i) {
      T want      = expected(copy, i);
      int64_t row = copy * block_rows + i;
      if (memcmp(&host[row], &want, sizeof(T)) != 0) {
        if (result.first < 0) { result.first = row; }
        ++result.different;
      }
    }
  }
  return result;
}

// The fold on slots above 2^31. The model is a block of rows of 33 entries and some heavy rows,
// on columns of which five in sixteen have an infinite bound, repeated until it has min_nnz
// entries: copy k has the rows of the block at slots that are k times the entries of the block
// higher. So its activities are those of the block, which a small host state gives, except
// inf_slot, which is the block's plus the count of infinite terms times the shift of the copy;
// and no column has one entry. The device arrays are filled copy by copy from the block: the
// host never holds the model.
int big_test(int64_t min_nnz)
{
  model_maker_t m(50);
  m.add_columns(4096);
  for (int32_t i = 0; i < 30000; ++i) {
    m.add_random_row(33);
  }
  for (int32_t i = 0; i < 20; ++i) {
    m.add_random_row(65 + m.rng.below(3000));
  }
  gprs::model_t block = m.take();
  gprs::tolerances_t tol;
  gprs::state_t st(block, tol);

  int64_t block_nnz = block.nnz();
  int64_t copies    = std::max<int64_t>(2, (min_nnz + block_nnz - 1) / block_nnz);
  int64_t nnz       = copies * block_nnz;
  if (copies * block.nrows > INT32_MAX) {
    printf("FAIL --big: %lld rows do not fit\n", (long long)(copies * block.nrows));
    return 3;
  }
  int32_t nrows = (int32_t)(copies * block.nrows);
  printf("--big: %lld copies of a block of %d rows and %lld entries: %d rows, %lld nonzeros\n",
         (long long)copies,
         block.nrows,
         (long long)block_nnz,
         nrows,
         (long long)nnz);
  fflush(stdout);

  stream_t stream;
  device_array_t<int64_t> row_start;
  {
    std::vector<int64_t> start((size_t)nrows + 1);
    for (int64_t copy = 0; copy < copies; ++copy) {
      for (int32_t i = 0; i < block.nrows; ++i) {
        start[copy * block.nrows + i] = copy * block_nnz + block.row_start[i];
      }
    }
    start[nrows] = nnz;
    row_start    = uploaded(start);
  }
  device_array_t<int32_t> col(nnz);
  device_array_t<double> value(nnz);
  for (int64_t copy = 0; copy < copies; ++copy) {
    GPRS_TEST_CUDA(cudaMemcpy(col.data() + copy * block_nnz,
                              block.col_index.data(),
                              block_nnz * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
    GPRS_TEST_CUDA(cudaMemcpy(value.data() + copy * block_nnz,
                              block.value.data(),
                              block_nnz * sizeof(double),
                              cudaMemcpyHostToDevice));
  }
  device_array_t<double> col_lower = uploaded(block.col_lower);
  device_array_t<double> col_upper = uploaded(block.col_upper);
  std::vector<int32_t> size_d(block.ncols + 1, 0);
  for (int32_t j = 0; j < block.ncols; ++j) {
    size_d[j] = (int32_t)std::min<int64_t>(INT32_MAX, st.csc.size[j] * copies);
  }
  device_array_t<int32_t> csc_size_d = uploaded(size_d);

  // What the rows above slot 2^31 hold of infinite terms.
  int64_t first_high = (((int64_t)1 << 31) + block_nnz - 1) / block_nnz;
  int64_t high[2][3] = {{0, 0, 0}, {0, 0, 0}};
  for (int32_t i = 0; i < block.nrows; ++i) {
    int32_t counts[2] = {st.min_act.inf_count[i], st.max_act.inf_count[i]};
    for (int s = 0; s < 2; ++s) {
      if (counts[s] > 0 && copies > first_high) {
        high[s][std::min(counts[s], 3) - 1] += copies - first_high;
      }
    }
  }
  printf(
    "--big: rows that start above slot 2^31 with one, two and more infinite terms: minimum "
    "%lld, %lld, %lld; maximum %lld, %lld, %lld\n",
    (long long)high[0][0],
    (long long)high[0][1],
    (long long)high[0][2],
    (long long)high[1][0],
    (long long)high[1][1],
    (long long)high[1][2]);
  if (min_nnz > (int64_t)1 << 31) {
    bool reaches = high[0][0] > 0 && high[0][1] > 0 && high[0][2] > 0 && high[1][0] > 0 &&
                   high[1][1] > 0 && high[1][2] > 0;
    tally.expect(reaches, "--big: rows above slot 2^31 with one, two and more infinite terms");
  }

  fold_run_t run(nrows);
  const gprs::activity_t* want[2] = {&st.min_act, &st.max_act};
  const device_activity_t* got[2] = {&run.min_act, &run.max_act};
  const char* side_name[2]        = {"min_act", "max_act"};
  int32_t block_rows              = block.nrows;
  for (const build_variants_t& variants : fold_variants()) {
    double seconds = run.launch(stream,
                                nrows,
                                nnz,
                                row_start.data(),
                                col.data(),
                                value.data(),
                                col_lower.data(),
                                col_upper.data(),
                                csc_size_d.data(),
                                tol,
                                variants);
    ++tally.launches;
    results_t results;
    for (int s = 0; s < 2; ++s) {
      const gprs::activity_t& w = *want[s];
      std::string side          = side_name[s];
      results.push_back(compare_copies(
        side + ".hi", got[s]->hi, copies, block_rows, [&](int64_t, int32_t i) { return w.hi[i]; }));
      results.push_back(compare_copies(
        side + ".lo", got[s]->lo, copies, block_rows, [&](int64_t, int32_t i) { return w.lo[i]; }));
      results.push_back(compare_copies(
        side + ".inf_count", got[s]->inf_count, copies, block_rows, [&](int64_t, int32_t i) {
          return w.inf_count[i];
        }));
      results.push_back(compare_copies(
        side + ".inf_slot", got[s]->inf_slot, copies, block_rows, [&](int64_t copy, int32_t i) {
          return (int64_t)(w.inf_slot[i] + copy * block_nnz * w.inf_count[i]);
        }));
      results.push_back(compare_copies(
        side + ".max_term", got[s]->max_term, copies, block_rows, [&](int64_t, int32_t i) {
          return w.max_term[i];
        }));
      results.push_back(compare_copies(
        side + ".updates", got[s]->updates, copies, block_rows, [&](int64_t, int32_t i) {
          return w.updates[i];
        }));
    }
    if (variants.singletons == singletons_t::in_fold) {
      results.push_back(
        compare_copies("row_singletons", run.singletons, copies, block_rows, [](int64_t, int32_t) {
          return (int32_t)0;
        }));
    } else {
      results.push_back(untouched_result("row_singletons, not asked", run.singletons));
    }
    results.push_back(guard_result("fold scratch", run.scratch));
    bool equal = tally.add("--big, " + variant_name(variants), results);
    printf("%s --big, %s: %.3f s for the launch (%.2f ns per nonzero), %zu arrays compared\n",
           equal ? "ok  " : "FAIL",
           variant_name(variants).c_str(),
           seconds,
           1e9 * seconds / (double)nnz,
           results.size());
    fflush(stdout);
  }
  results_t inputs = {
    guard_result("row_start", row_start), guard_result("col", col), guard_result("value", value)};
  tally.add("--big, the guards of the inputs", inputs);
  size_t device_bytes = row_start.bytes() + col.bytes() + value.bytes() + run.scratch.bytes() +
                        (size_t)nrows * (2 * (3 * 8 + 4 + 8 + 4) + 4);
  printf(
    "--big: %lld launches, %lld arrays compared, %lld differ, %d failures; %.1f GB on the "
    "device\n",
    (long long)tally.launches,
    (long long)tally.arrays,
    (long long)tally.different,
    tally.failures,
    (double)device_bytes / 1e9);
  return tally.failures ? 3 : 0;
}

}  // namespace

int main(int argc, char** argv)
{
  std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "--dumps") { return check_dumps(argc, argv); }
  if (mode == "--big") {
    return big_test(argc > 2 ? std::atoll(argv[2]) : ((int64_t)1 << 31) + ((int64_t)1 << 20));
  }
  if (!fold_kernel_built()) {
    printf("fold_test: the fold kernel is not written, skipped\n");
    return 77;
  }

  check_model("no rows, no columns", empty_model(0, 0));
  check_model("rows, no columns", empty_model(3, 0));
  check_model("columns, no rows", empty_model(0, 3));
  check_model("rows and columns, no entry", empty_model(5, 7));
  check_model("5,000 empty rows", empty_model(5000, 3));
  check_model("one entry", dense_model(1, 1, 10));
  check_model("one dense row of 1,000", dense_model(1, 1000, 11));
  check_model("one dense column of 1,000", dense_model(1000, 1, 12));
  check_model("dense 37 x 41", dense_model(37, 41, 13));
  check_model("dense 20 x 300, heavy rows only", dense_model(20, 300, 14));
  check_model("row lengths at the borders", lengths_model());
  check_model("one row of 3,000,000 entries", long_row_model());

  std::vector<int32_t> expected[2];
  gprs::model_t infinite = infinite_model(expected);
  check_infinite_counts(infinite, expected);
  check_model("infinite terms: 0 to 100,000 per row and side", infinite);

  check_model("column kinds and bounds at the limits", bounds_model());
  check_model("cancelling sums and extreme magnitudes", cancel_model());
  std::vector<int32_t> singletons;
  check_model("singleton columns", singleton_model(singletons));
  check_model("400 heavy rows", heavy_model(15, 400, 6000));
  // The list of the rows by class counts in tiles of 1,024 rows and groups of 1,024 tiles.
  for (int32_t nrows : {1, 31, 32, 33, 1023, 1024, 1025, 2047, 2049, 33000}) {
    std::string name = "mixed rows, " + std::to_string(nrows);
    check_model(name.c_str(), mixed_model(nrows, 400, 16 + nrows));
  }
  check_model("mixed rows, 1,049,601 (more than one group of tiles)",
              mixed_model(1024 * 1024 + 1025, 5000, 17));

#if defined(GPRS_ASSERT) && GPRS_ASSERT
  printf(
    "     the models outside the contract are not folded in an assertion build: the host "
    "state asserts well_formed\n");
#else
  gprs::model_t reversed = mixed_model(3000, 400, 18);
  reverse_rows(reversed);
  check_model("outside the contract: rows in decreasing column order", reversed, false);
  gprs::model_t duplicates = mixed_model(3000, 400, 19);
  duplicate_entries(duplicates);
  check_model("outside the contract: duplicate entries", duplicates, false);
  gprs::model_t zeros = mixed_model(3000, 400, 20);
  explicit_zeros(zeros);
  check_model("outside the contract: explicit zeros", zeros, false);
#endif

  check_overflow();
  check_fault("rows of 5 to 64 entries", light_sums_model());
  check_fault("rows of 65 to 2,000 entries", heavy_sums_model());

  // A race in the block kernel gives a wrong count now and then: 100 launches per variant.
  check_model(
    "400 heavy rows, 100 launches of every variant", heavy_model(21, 400, 6000), true, 100);

  printf(
    "fold_test: %d models with %lld rows, %lld launches, %lld arrays compared, %lld differ, "
    "%d failures\n",
    models,
    (long long)all_rows,
    (long long)tally.launches,
    (long long)tally.arrays,
    (long long)tally.different,
    tally.failures);
  return tally.failures ? 3 : 0;
}
