/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The kernel variants and the test aids of the device state build. Every value of every variant
// gives the same bits; the engine uses the defaults. This header has no CUDA type and no other
// header of the device library, so that a kernel source, its test and the public headers can
// all include it. Of the host library it takes gprs/state.hpp, for the groups of built_group.

#pragma once

#include <gprs/state.hpp>

#include <cstdint>

namespace gprs {
namespace device {

// How the entries are brought into column order. The host has the entries of a column in
// increasing CSR position, which is increasing row order; radix_sort and scatter_sort give that
// order by construction, cusparse only as far as the library keeps doing what it does today.
enum class transpose_t : int {
  // cusparseCsr2cscEx2 with the entry positions as its values. 32-bit sizes. cusparse.h says
  // nothing about the order inside a column: it has been the order of a stable sort in every
  // run (also with unsorted rows and duplicate entries), which is observed, not promised. The
  // first build of a process pays about 20 ms for the handle and the kernels of the library.
  cusparse = 0,
  // cub::DeviceRadixSort of the entry positions by column, which is documented as stable.
  radix_sort = 1,
  // One integer cursor per column hands out the slots (order inside a column depends on thread
  // timing), then cub::DeviceSegmentedSort orders the positions inside each column. With a
  // CCCL before 3 the sort takes int sizes, so the nonzeros must fit an int.
  scatter_sort = 2
};

// The integer atomic of the lock kernel when a thread leaves a column: always, or only when its
// local sum is not zero.
enum class lock_adds_t : int { always = 0, when_nonzero = 1 };

// row_singletons by a map over the columns with one integer atomic per column of size 1, or
// counted by the fold, which visits every entry of a row anyway.
enum class singletons_t : int { column_map = 0, in_fold = 1 };

// Rows up to 64 entries: a group of `lanes` neighbouring threads of one warp per row, or one
// thread per row with its lanes in registers.
enum class light_rows_t : int { lane_groups = 0, one_thread = 1 };

// The counts of infinite terms in the block kernel of the rows above 64 entries: one integer
// atomic per thread and side when its own count is not zero, or through the tree of the block.
enum class fold_counts_t : int { atomic_when_nonzero = 0, tree = 1 };

// The device memory of one build: every array its own allocation of the CUDA runtime, or one
// allocation from which the build serves every array.
enum class device_blocks_t : uint8_t { per_array = 0, one_block = 1 };

// Who writes the constants, the derived sizes and the copies of the input in a device state
// build. automatic: the device on the managed path, the host on the pinned path. copies: the
// device delivers the copies of the input (a download from the blocks it holds anyway), the
// host writes the constants and the derived sizes.
enum class host_part_t : int { automatic = 0, host = 1, device = 2, copies = 3 };

// A wrong result on purpose, to see that a comparison with the host notices it, in the arrays
// the fault touches and in no other.
enum class fault_t : int {
  none = 0,
  // The first two entries of the first column that has two change places, with their twins: a
  // column-wise copy of the same matrix in another order.
  reverse_column = 1,
  // The first column with an up-lock has one less.
  drop_lock = 2,
  // The first row has one singleton column more: row_singletons only.
  singleton_plus_one = 3,
  // The lanes of a row are merged one after the other instead of by the tree: hi and lo of both
  // sides only. launch_fold() reads it.
  fold_merge_order = 4,
  // implied_lower is filled with 0 instead of -inf: that array only.
  fill_wrong_constant = 5
};

struct build_variants_t {
  transpose_t transpose         = transpose_t::radix_sort;
  lock_adds_t lock_adds         = lock_adds_t::always;
  singletons_t singletons       = singletons_t::column_map;
  light_rows_t light_rows       = light_rows_t::lane_groups;
  fold_counts_t fold_counts     = fold_counts_t::atomic_when_nonzero;
  device_blocks_t device_blocks = device_blocks_t::per_array;
  host_part_t host_part         = host_part_t::automatic;
  // Managed path: prefetch to the host after the build.
  bool managed_prefetch = false;
  // 64-bit positions in the two sorts even when the nonzeros fit 32 bits.
  bool wide_positions = false;
  // Test aid: the groups the device delivers, bits of built_group (gprs/state.hpp).
  uint32_t groups = built_group::all;
  // Fills the device outputs with 0xff before anything else, so that an element a variant does
  // not write cannot hold the right value from an earlier run. For checks; it costs time.
  bool poison   = false;
  fault_t fault = fault_t::none;
  // Test aid: the bound of every library call's temporary storage is one byte, so that a
  // library asks for more than its bound: the build returns false with fallback_t::size_plan
  // (an assertion in a build with assertions).
  bool small_library_bound = false;
};

}  // namespace device
}  // namespace gprs
