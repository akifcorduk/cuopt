/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The launch functions of the kernels that M2 adds to the device state build. Internal to the
// device library; the tests of the kernels include it through test/device_arrays.hpp.
//
// Every launch function has one form: the stream (a cudaStream_t, passed as void* so that a test
// compiles as plain C++), device pointers with their lengths, its scratch as a pointer with a
// length, the variants it reads. It allocates nothing and frees nothing. Its kernels run on the
// stream; it returns without waiting for them unless its comment says that it reads something back.
// An array of length 0 may be a null pointer and is then never touched, and no kernel is launched
// on zero elements. No kernel writes an element behind the length given here.
// The arrays that are one element longer on the device than in the state:
//   csc_size_d   ncols + 1 elements, element ncols is 0
//   csc_start_d  ncols + 1 elements, element ncols is the number of nonzeros

#pragma once

#include <gprs/device/variants.hpp>
#include <gprs/filters.hpp>
#include <gprs/numerics.hpp>
#include <gprs/state.hpp>

#include <cstddef>
#include <cstdint>

namespace gprs {
namespace device {

// One side of the activities on the device: six arrays of nrows elements, with the content of
// the arrays of activity_t of the same names.
struct activity_out_t {
  double* hi;
  double* lo;
  int32_t* inf_count;
  int64_t* inf_slot;
  double* max_term;
  uint32_t* updates;
};

// False while the launch function of the group has the empty body it was created with: the
// build then leaves the group to the host, and a test of the kernel has nothing to compare. The
// source that holds the kernel defines it and returns true once its body is written.
bool singletons_kernel_built();
bool fold_kernel_built();
bool fills_kernel_built();
bool filters_kernel_built();

// singletons_t::column_map: zeroes row_singletons (nrows elements) and adds 1 for every column
// with csc_size_d == 1 at the row of its entry, csc_index[csc_start_d[column]].
void launch_singletons(void* stream,
                       int32_t nrows,
                       int32_t ncols,
                       const int32_t* csc_size_d,
                       const int64_t* csc_start_d,
                       const int32_t* csc_index,
                       int32_t* row_singletons);

// Both activities of every row in the lane order of the host, on the bounds as given.
// row_start has nrows + 1 elements; col and value have nnz; col_lower and col_upper one element
// per column. row_singletons is null unless variants.singletons is in_fold; then the fold
// writes every one of its nrows elements, and csc_size_d is read only then. Reads the seven
// class counts back once, which waits for the stream; the kernels that fold are launched after
// that and may still run when the function returns, so every array and the scratch live until
// the stream has run them. variants.fault == fold_merge_order merges
// the lanes one after the other. scratch_bytes is at least fold_scratch_bytes() of the same
// nrows and variants, and scratch is aligned for an int64_t; what the scratch holds before the
// call does not matter. fold_scratch_bytes() is 64 bytes plus 4 bytes per row plus 28 bytes per
// 1,024 rows and per 1,048,576 rows (each rounded up), the same for every variant, and 0 for a
// model without rows.
size_t fold_scratch_bytes(int32_t nrows, const build_variants_t& variants);
void launch_fold(void* stream,
                 int32_t nrows,
                 int64_t nnz,
                 const int64_t* row_start,
                 const int32_t* col,
                 const double* value,
                 const double* col_lower,
                 const double* col_upper,
                 tolerances_t tol,
                 const int32_t* csc_size_d,
                 activity_out_t min_out,
                 activity_out_t max_out,
                 int32_t* row_singletons,
                 void* scratch,
                 size_t scratch_bytes,
                 const build_variants_t& variants);

// The constants and the derived sizes of a state right after its build, named as the members
// of state_t. Per row: csr_size, csr_used, csr_capacity, row_free_size (all the number of
// entries of the row), row_alive (1), row_version (0). Per column: csc_used, csc_capacity (both
// csc_size_d), col_status (live), implied_lower (-inf), implied_upper (+inf), the two rows
// (-1), the two versions (0).
struct derived_out_t {
  int32_t* csr_size;
  int32_t* csr_used;
  int32_t* csr_capacity;
  int32_t* csc_used;
  int32_t* csc_capacity;
  uint8_t* row_alive;
  int32_t* row_free_size;
  uint32_t* row_version;
  col_status_t* col_status;
  double* implied_lower;
  double* implied_upper;
  int32_t* implied_lower_row;
  int32_t* implied_upper_row;
  uint32_t* implied_lower_version;
  uint32_t* implied_upper_version;
};

// Fills the 15 arrays of `out`. The copies of the input are copies of the build and need no
// kernel.
void launch_fills(void* stream,
                  int32_t nrows,
                  int32_t ncols,
                  const int64_t* row_start,
                  const int32_t* csc_size_d,
                  const derived_out_t& out);

// The start filters (gprs/filters.hpp) of a state right after its build.
// What the tests read of the options of a call: the tolerances, options_t::probing_balance,
// near_parallel_rows and implied_sides, and the families that have a filter (bit r: rule r).
struct filter_settings_t {
  tolerances_t tol;
  double probing_balance = 1.;
  bool near              = true;
  bool implied_sides     = true;
  uint32_t families      = 0;
};

// The device arrays of the tests. Read: the inputs of the model (row_start with nrows + 1
// elements), csc_size_d, both activities and the locks, as the build left them. Scratch that
// the launch fills with what a fresh state holds: row_size (the entries of a row: csr.used,
// csr.size and row_free_size), row_alive (1), col_status (live); and what the walks over the
// entries collect per row: row_flags and row_divisor (filter_test::entry_flags) and, for the
// keys, key_first (the first core entry). Written: row_lists and col_lists, one mask per row and
// per column, and with the family of the parallel rows key_hash and key_length per row (0 and 0 for
// a row without a key).
struct filter_arrays_t {
  const int64_t* row_start;
  const int32_t* col;
  const double* value;
  const double* row_lower;
  const double* row_upper;
  const double* col_lower;
  const double* col_upper;
  const double* cost;
  const uint8_t* col_type;
  const int32_t* csc_size_d;
  activity_out_t min_act;
  activity_out_t max_act;
  const int32_t* down_locks;
  const int32_t* up_locks;
  int32_t* row_size;
  uint8_t* row_alive;
  col_status_t* col_status;
  uint32_t* row_flags;
  uint64_t* row_divisor;
  uint64_t* key_first;
  list_mask_t* row_lists;
  list_mask_t* col_lists;
  uint64_t* key_hash;
  int32_t* key_length;
};

// The tests of the host (src/filter_tests.hpp of the host project) on the device arrays. What
// a test reads of the entries of a row is collected by walks over the entries, in which a
// thread owns 32 slots, so that a long row costs what its entries cost; then one thread per
// row and per column sets the lists. Only the factor of an integer row with a coefficient
// that is no integer (row tightening) is read entry by entry by the thread of its row. row_lists
// gets the lists of every row but for row_list::parallel_rows, whose bit is clear when the family
// has a filter (launch_sorted_keys sets it).
void launch_filter_tests(void* stream,
                         int32_t nrows,
                         int32_t ncols,
                         int64_t nnz,
                         const filter_settings_t& settings,
                         const filter_arrays_t& arrays);

// position[i] = i for the nrows rows.
void launch_row_positions(void* stream, int32_t nrows, uint32_t* position);

// gathered[k] = key_hash[order[k]].
void launch_gather_hash(
  void* stream, int32_t nrows, const uint32_t* order, const uint64_t* key_hash, uint64_t* gathered);

// From the rows in the order of their keys (hash, length, row; sorted_hash is the hash of
// sorted_row): sorted_keys[k] is the key at position k; the rows without a key come first, and
// *first_key is the position of the first key (nrows without one); a row whose bucket (equal
// hash and length) holds another row gets the bit of row_list::parallel_rows in row_lists.
void launch_sorted_keys(void* stream,
                        int32_t nrows,
                        const uint64_t* sorted_hash,
                        const uint32_t* sorted_row,
                        const int32_t* key_length,
                        start_key_t* sorted_keys,
                        int64_t* first_key,
                        list_mask_t* row_lists);

}  // namespace device
}  // namespace gprs
