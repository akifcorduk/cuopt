/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The two sides of the bit test (value_bits_test.cpp): the host loop and the engine's own fold
// (bits_host.cpp, compiled as the host engine is) and the device kernels (bits_device.cu).

#include "bits_fold.hpp"

#include <gprs/numerics.hpp>

#include <cstdint>
#include <string>

namespace gprs {
namespace bits {

// Rows for the fold, each entry in a column of its own: entry e of the matrix is in column e.
struct fold_rows_t {
  int32_t nrows            = 0;
  const int64_t* row_start = nullptr;  // nrows + 1
  const double* value      = nullptr;
  const double* col_lower  = nullptr;
  const double* col_upper  = nullptr;
  int64_t nnz() const { return row_start[nrows]; }
};

// --- host -------------------------------------------------------------------------------------

// How bits_host.cpp was compiled (GPRS_BITS_HOST of the build).
const char* host_variant();

// eval of bits_cases.hpp on n inputs of info(fn).n_in doubles; out gets n * info(fn).n_out words.
void host_eval(int fn, const tolerances_t& tol, const double* in, int64_t n, uint64_t* out);

// The engine's fold: a state_t built from the rows, its stored activities. Returns false when
// state_t::fold_row_activity gives other bits than the stored activities for a row.
bool host_fold_engine(const fold_rows_t& rows,
                      const tolerances_t& tol,
                      fold_out_t* min_out,
                      fold_out_t* max_out);

// fold_row_one_thread of bits_fold.hpp on the host.
void host_fold_function(const fold_rows_t& rows,
                        const tolerances_t& tol,
                        fold_out_t* min_out,
                        fold_out_t* max_out);

// The self-test of src/arithmetic_self_test.hpp and its result words.
uint32_t host_self_test(uint64_t* results);

// --- device -----------------------------------------------------------------------------------

// How bits_device.cu was compiled (GPRS_BITS_DEVICE of the build).
const char* device_variant();

// The GPU, the CUDA runtime and the compiler.
std::string device_description();

void device_eval(int fn, const tolerances_t& tol, const double* in, int64_t n, uint64_t* out);

// one_thread: fold_row_one_thread of bits_fold.hpp, one thread per row.
// thread_group: one block of max_activity_lanes threads per row, thread l sums lane l, the
// block merges by the tree of numerics.hpp.
enum class fold_form_t : int { one_thread = 0, thread_group = 1 };

void device_fold(fold_form_t form,
                 const fold_rows_t& rows,
                 const tolerances_t& tol,
                 fold_out_t* min_out,
                 fold_out_t* max_out);

uint32_t device_self_test(uint64_t* results);

}  // namespace bits
}  // namespace gprs
