/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// The executor of steps_driver.hpp as a host loop: the threads of a kernel one after the
// other, on an image_t. It is not the host executor of the plan (that is the engine); it runs
// the device algorithm without a device, to test the functors of steps_core.hpp on a machine
// without CUDA. `interleave` plays the three phases of a group kernel (gather and merge of all
// groups, then finish of all, then post of all) instead of group after group; a kernel whose
// result depends on that order has a race.

#include "steps_driver.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

namespace gprs {
namespace dsteps {

struct host_exec_t {
  image_t* im         = nullptr;
  bool interleave     = false;
  int64_t small_lines = 0;  // a list of at most this many lines runs with one thread per line

  void reset_status() { std::memset(&im->status, 0, sizeof(step_status_t)); }
  void read_status(step_status_t& out) { out = im->status; }
  void part(int) {}

  void select_rows(uint32_t mask, int32_t* out)
  {
    int64_t n = 0;
    for (int32_t row : im->sched_rows) {
      if (im->row_mask[row] & mask) { out[n++] = row; }
    }
  }

  void select_cols(int32_t step, int32_t* out)
  {
    int64_t n = 0;
    for (int32_t col : im->sched_cols) {
      if (im->col_touch[col] == step) { out[n++] = col; }
    }
  }

  void scan_offsets(const int32_t* list, int64_t n, int64_t* out)
  {
    int64_t sum = 0;
    for (int64_t i = 0; i < n; ++i) {
      out[i] = sum;
      sum += im->row_alive[list[i]] ? 2 * (int64_t)im->csr_used[list[i]] : 0;
    }
    out[n] = sum;
  }

  void sort(const uint32_t* key, int64_t n, int, uint32_t* skey, uint32_t* perm)
  {
    std::iota(perm, perm + n, 0u);
    std::stable_sort(perm, perm + n, [key](uint32_t a, uint32_t b) { return key[a] < key[b]; });
    for (int64_t i = 0; i < n; ++i) {
      skey[i] = key[perm[i]];
    }
  }

  template <class F>
  void threads(const F& f, int64_t n)
  {
    for (int64_t i = 0; i < n; ++i) {
      f(i, &im->status);
    }
  }

  template <class F>
  void groups(const F& f, const int32_t* list, const int64_t* counts, int classes)
  {
    int64_t first = 0, all = 0;
    for (int c = 0; c < classes; ++c) {
      all += counts[c];
    }
    // One thread per line for a short list without a long line.
    bool long_line = false;
    for (int c = heavy_class; c < classes; ++c) {
      long_line = long_line || (c != serial_class && counts[c] > 0);
    }
    if (!F::lane_order && all <= small_lines && !long_line) {
      run_class(f, list, 0, all, 1);
      return;
    }
    for (int c = 0; c < classes; ++c) {
      int lanes = group_threads;
      if (c < heavy_class) {
        lanes = 1 << c;
      } else if (c == serial_class) {
        lanes = 1;
      } else if (c < serial_class && !F::has_reduce && !F::lane_order) {
        // A long line of a kernel without a reduction is split over blocks.
        lanes = long_split(c) * group_threads;
      }
      run_class(f, list, first, counts[c], lanes);
      first += counts[c];
    }
  }

  template <class F>
  void run_class(const F& f, const int32_t* list, int64_t first, int64_t count, int lanes)
  {
    using acc_t = typename F::acc_t;
    using res_t = typename F::res_t;
    std::vector<acc_t> acc((size_t)(interleave ? count : 1) * lanes);
    std::vector<res_t> res(interleave ? count : 1);
    auto gather = [&](int64_t g, acc_t* a) {
      int32_t line = list[first + g];
      int32_t n    = f.length(line);
      for (int l = 0; l < lanes; ++l) {
        f.init(a[l]);
        f.gather(line, first + g, l, lanes, n, a[l], &im->status);
      }
      for (int off = lanes >> 1; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) {
          F::merge(a[l], a[l + off]);
        }
      }
    };
    auto post = [&](int64_t g, const res_t& r) {
      int32_t line = list[first + g];
      int32_t n    = f.length(line);
      for (int l = 0; l < lanes; ++l) {
        f.post(line, first + g, l, lanes, n, r, &im->status);
      }
    };
    if (!interleave) {
      for (int64_t g = 0; g < count; ++g) {
        gather(g, acc.data());
        std::memset((void*)&res[0], 0, sizeof(res_t));
        f.finish(list[first + g], first + g, acc[0], res[0], &im->status);
        if (F::has_post) { post(g, res[0]); }
      }
      return;
    }
    for (int64_t g = 0; g < count; ++g) {
      gather(g, acc.data() + g * lanes);
    }
    for (int64_t g = 0; g < count; ++g) {
      std::memset((void*)&res[g], 0, sizeof(res_t));
      f.finish(list[first + g], first + g, acc[g * lanes], res[g], &im->status);
    }
    if (F::has_post) {
      for (int64_t g = 0; g < count; ++g) {
        post(g, res[g]);
      }
    }
  }

  template <class F>
  void fold_serial(const F& f, const int32_t* list, int64_t first, int64_t count)
  {
    using acc_t = typename F::acc_t;
    std::vector<acc_t> lane(max_activity_lanes);
    for (int64_t g = 0; g < count; ++g) {
      int32_t row   = list[first + g];
      int32_t lanes = f.serial_lanes(row);
      for (int l = 0; l < lanes; ++l) {
        f.init(lane[l]);
      }
      f.gather_serial(row, lane.data(), lanes);
      for (int off = lanes >> 1; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) {
          F::merge(lane[l], lane[l + off]);
        }
      }
      typename F::res_t res;
      f.finish(row, first + g, lane[0], res, &im->status);
    }
  }
};

}  // namespace dsteps
}  // namespace gprs
