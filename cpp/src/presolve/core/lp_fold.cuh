/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/lp_presolve.hpp>

#include <mip_heuristics/problem/problem.cuh>

#include <raft/util/cudart_utils.hpp>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>
#include <thrust/unique.h>

#include <thrust/functional.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>

namespace cuopt::mathematical_optimization::presolve_core {

// LP folding. Rows and columns are split into classes until every row of a class has the same
// sides and the same multiset of (column class, coefficient), and every column of a class has
// the same cost, the same bounds and the same multiset of (row class, coefficient). For such a
// partition the average of a feasible point over each column class is feasible with the same
// objective, so the LP has an optimal point that is constant on the column classes: one column
// per column class and one row per row class are enough.
//
// "The same" is meant within a tolerance. A model file prints its numbers with a fixed number
// of characters, so two numbers that are equal in the model can differ in their last digits
// (cont1: 0.0070710678 and -0.007071068), and one such pair is enough to tell all lines of a
// symmetric model apart. Sides, bounds and costs are therefore grouped with the tolerance, and
// the coefficients are replaced, for the comparison only, by one value per group of nearly
// equal values.
//
// The classes are found by colour refinement. A round is two passes over the nonzeros and two
// sorts of one key per row or column: every entry is hashed with the class of its column, the
// hashes are summed per row (a sum does not depend on the order of the entries), and the rows
// are numbered by (old class, sum).

namespace fold_detail {

__host__ __device__ inline uint64_t mix64(uint64_t x)
{
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

template <typename f_t>
__host__ __device__ inline uint64_t bits_of(f_t value)
{
  value = value + (f_t)0;  // -0 and +0 are one value
  if (sizeof(f_t) == 8) {
    uint64_t bits = 0;
    memcpy(&bits, &value, 8);
    return bits;
  }
  uint32_t bits = 0;
  memcpy(&bits, &value, 4);
  return bits;
}

__host__ __device__ inline uint64_t entry_hash(uint64_t colour, uint64_t bits, uint64_t seed)
{
  return mix64(mix64(bits + seed) + colour * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL);
}

__host__ __device__ inline uint64_t combine(uint64_t a, uint64_t b)
{
  return mix64(mix64(a + 0x9E3779B97F4A7C15ULL) + b);
}

constexpr uint64_t seed_refine = 0x243F6A8885A308D3ULL;
constexpr uint64_t seed_verify = 0x13198A2E03707344ULL;

// Numbers the lines by key: equal keys get one number. Returns the count of numbers.
template <typename i_t>
i_t rank_keys(const raft::handle_t* handle,
              rmm::device_uvector<uint64_t>& key,
              rmm::device_uvector<i_t>& perm,
              rmm::device_uvector<i_t>& rank,
              rmm::device_uvector<i_t>& colour,
              i_t count)
{
  auto policy = handle->get_thrust_policy();
  thrust::sequence(policy, perm.begin(), perm.begin() + count);
  thrust::sort_by_key(policy, key.begin(), key.begin() + count, perm.begin());
  const uint64_t* k = key.data();
  thrust::transform_inclusive_scan(
    policy,
    thrust::counting_iterator<i_t>(0),
    thrust::counting_iterator<i_t>(count),
    rank.begin(),
    [=] __device__(i_t t) -> i_t { return (i_t)(t > 0 && k[t] != k[t - 1]); },
    thrust::plus<i_t>());
  thrust::scatter(policy, rank.begin(), rank.begin() + count, perm.begin(), colour.begin());
  return rank.element(count - 1, handle->get_stream()) + 1;
}

// key[i] = hash of (own class of line i, multiset of (class of the other side, coefficient)).
template <typename i_t, typename f_t>
void signatures(const raft::handle_t* handle,
                i_t count,
                i_t nnz,
                const i_t* offsets,
                const i_t* indices,
                const f_t* values,
                const i_t* other_colour,
                const i_t* own_colour,
                uint64_t seed,
                rmm::device_uvector<uint64_t>& prefix,
                rmm::device_uvector<uint64_t>& key)
{
  auto policy  = handle->get_thrust_policy();
  uint64_t* hp = prefix.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), nnz, [=] __device__(i_t k) {
    hp[k + 1] = entry_hash((uint64_t)other_colour[indices[k]], bits_of(values[k]), seed);
  });
  thrust::inclusive_scan(policy, prefix.begin() + 1, prefix.begin() + 1 + nnz, prefix.begin() + 1);
  uint64_t* kp = key.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), count, [=] __device__(i_t i) {
    const uint64_t sum = hp[offsets[i + 1]] - hp[offsets[i]];
    kp[i]              = mix64(sum + mix64((uint64_t)own_colour[i] + seed));
  });
}

// Splits the classes by one number per line: the lines are ordered by (class, number) and a
// new class starts where the class changes or the number jumps by more than the tolerance
// times the line's scale. Returns the number of classes.
template <typename i_t>
i_t split_by_sums(const raft::handle_t* handle,
                  rmm::device_uvector<double>& sum,
                  const rmm::device_uvector<double>& size,
                  rmm::device_uvector<double>& sorted_sum,
                  rmm::device_uvector<i_t>& perm,
                  rmm::device_uvector<i_t>& rank,
                  rmm::device_uvector<i_t>& old_colour,
                  rmm::device_uvector<i_t>& colour,
                  i_t count,
                  double tolerance)
{
  auto policy = handle->get_thrust_policy();
  thrust::sequence(policy, perm.begin(), perm.begin() + count);
  thrust::copy(policy, sum.begin(), sum.begin() + count, sorted_sum.begin());
  thrust::sort_by_key(policy, sorted_sum.begin(), sorted_sum.begin() + count, perm.begin());
  thrust::gather(policy, perm.begin(), perm.begin() + count, colour.begin(), old_colour.begin());
  thrust::stable_sort_by_key(policy, old_colour.begin(), old_colour.begin() + count, perm.begin());
  const double* sp = sum.data();
  const double* zp = size.data();
  const i_t* pm    = perm.data();
  const i_t* oc    = old_colour.data();
  thrust::transform_inclusive_scan(
    policy,
    thrust::counting_iterator<i_t>(0),
    thrust::counting_iterator<i_t>(count),
    rank.begin(),
    [=] __device__(i_t t) -> i_t {
      if (t == 0) { return 0; }
      const i_t a        = pm[t - 1];
      const i_t b        = pm[t];
      const double scale = zp[a] > zp[b] ? zp[a] : zp[b];
      return (i_t)(oc[t] != oc[t - 1] || sp[b] - sp[a] > tolerance * scale);
    },
    thrust::plus<i_t>());
  thrust::scatter(policy, rank.begin(), rank.begin() + count, perm.begin(), colour.begin());
  return rank.element(count - 1, handle->get_stream()) + 1;
}

// Renumbers the classes by their first line, and returns that line and the size per class.
template <typename i_t>
void order_classes(const raft::handle_t* handle,
                   rmm::device_uvector<i_t>& colour,
                   i_t count,
                   i_t classes,
                   rmm::device_uvector<i_t>& first,
                   rmm::device_uvector<i_t>& size)
{
  auto policy = handle->get_thrust_policy();
  auto stream = handle->get_stream();
  rmm::device_uvector<i_t> lowest(classes, stream);
  rmm::device_uvector<i_t> flag(count, stream);
  rmm::device_uvector<i_t> number(count, stream);
  thrust::fill(policy, lowest.begin(), lowest.end(), count);
  thrust::fill(policy, flag.begin(), flag.end(), (i_t)0);
  i_t* col = colour.data();
  i_t* low = lowest.data();
  i_t* fl  = flag.data();
  i_t* num = number.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), count, [=] __device__(i_t i) {
    atomicMin(low + col[i], i);
  });
  thrust::for_each_n(
    policy, thrust::counting_iterator<i_t>(0), classes, [=] __device__(i_t c) { fl[low[c]] = 1; });
  thrust::exclusive_scan(policy, flag.begin(), flag.end(), number.begin());
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), count, [=] __device__(i_t i) {
    col[i] = num[low[col[i]]];
  });
  first.resize(classes, stream);
  size.resize(classes, stream);
  thrust::copy_if(policy,
                  thrust::counting_iterator<i_t>(0),
                  thrust::counting_iterator<i_t>(count),
                  flag.begin(),
                  first.begin(),
                  [] __device__(i_t f) { return f != 0; });
  thrust::fill(policy, size.begin(), size.end(), (i_t)0);
  i_t* sz = size.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), count, [=] __device__(i_t i) {
    atomicAdd(sz + col[i], 1);
  });
}

template <typename i_t>
i_t count_differing_from_first(const raft::handle_t* handle,
                               const rmm::device_uvector<uint64_t>& key,
                               const rmm::device_uvector<i_t>& colour,
                               const rmm::device_uvector<i_t>& first,
                               i_t count)
{
  const uint64_t* k = key.data();
  const i_t* col    = colour.data();
  const i_t* fst    = first.data();
  return thrust::transform_reduce(
    handle->get_thrust_policy(),
    thrust::counting_iterator<i_t>(0),
    thrust::counting_iterator<i_t>(count),
    [=] __device__(i_t i) -> i_t { return (i_t)(k[i] != k[fst[col[i]]]); },
    (i_t)0,
    thrust::plus<i_t>());
}

}  // namespace fold_detail

// Returns the folded problem, in the sense of the user's problem, when the LP folds by at
// least the wanted share. `problem` is the user's problem as problem_t holds it.
template <typename i_t, typename f_t>
std::optional<optimization_problem_t<i_t, f_t>> fold_lp(const optimization_problem_t<i_t, f_t>& op,
                                                        const mip::problem_t<i_t, f_t>& problem,
                                                        const options_t& options,
                                                        lp_fold_t<i_t>& fold)
{
  using namespace fold_detail;
  using f_t2        = typename type_2<f_t>::type;
  const auto start  = std::chrono::steady_clock::now();
  auto* handle      = op.get_handle_ptr();
  auto stream       = handle->get_stream();
  auto policy       = handle->get_thrust_policy();
  const i_t m       = problem.n_constraints;
  const i_t n       = problem.n_variables;
  const i_t nnz     = problem.nnz;
  fold.n_rows       = m;
  fold.n_cols       = n;
  const auto finish = [&]() {
    handle->sync_stream();
    fold.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  if (m == 0 || n == 0 || nnz == 0) { return std::nullopt; }

  const i_t* off     = problem.offsets.data();
  const i_t* col     = problem.variables.data();
  const f_t* val     = problem.coefficients.data();
  const i_t* roff    = problem.reverse_offsets.data();
  const i_t* rrow    = problem.reverse_constraints.data();
  const f_t* rval    = problem.reverse_coefficients.data();
  const f_t* lo      = problem.constraint_lower_bounds.data();
  const f_t* hi      = problem.constraint_upper_bounds.data();
  const f_t2* bounds = problem.variable_bounds.data();
  const f_t* cost    = problem.objective_coefficients.data();

  const i_t longest = std::max(m, n);
  rmm::device_uvector<i_t> row_colour(m, stream);
  rmm::device_uvector<i_t> col_colour(n, stream);
  rmm::device_uvector<i_t> perm(longest, stream);
  rmm::device_uvector<i_t> rank(longest, stream);
  rmm::device_uvector<uint64_t> key(longest, stream);
  rmm::device_uvector<uint64_t> prefix((size_t)nnz + 1, stream);
  thrust::fill_n(policy, prefix.begin(), 1, (uint64_t)0);
  rmm::device_uvector<double> sum(longest, stream);
  rmm::device_uvector<double> size_of_sum(longest, stream);
  rmm::device_uvector<double> sorted_sum(longest, stream);
  rmm::device_uvector<i_t> old_colour(longest, stream);
  const double tolerance = options.fold_tolerance;

  // The first classes: rows by their sides, columns by cost and bounds. Lines are first told
  // apart by which of these numbers are infinite, then by each finite number in turn, with
  // the same tolerance as the sums (absolute below one, relative above): data that is equal
  // up to the last printed digits stays together.
  const double inf    = std::numeric_limits<double>::infinity();
  uint64_t* kp        = key.data();
  double* sum_p       = sum.data();
  double* size_p      = size_of_sum.data();
  const auto by_value = [&](rmm::device_uvector<i_t>& colour, i_t count) {
    return split_by_sums(
      handle, sum, size_of_sum, sorted_sum, perm, rank, old_colour, colour, count, tolerance);
  };
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), m, [=] __device__(i_t i) {
    kp[i] = (uint64_t)(lo[i] > -inf) | ((uint64_t)(hi[i] < inf) << 1);
  });
  i_t row_classes = rank_keys(handle, key, perm, rank, row_colour, m);
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), m, [=] __device__(i_t i) {
    const double v = lo[i] > -inf ? (double)lo[i] : 0.0;
    sum_p[i]       = v;
    size_p[i]      = v < -1 ? -v : (v > 1 ? v : 1.0);
  });
  row_classes = by_value(row_colour, m);
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), m, [=] __device__(i_t i) {
    const double v = hi[i] < inf ? (double)hi[i] : 0.0;
    sum_p[i]       = v;
    size_p[i]      = v < -1 ? -v : (v > 1 ? v : 1.0);
  });
  row_classes = by_value(row_colour, m);

  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), n, [=] __device__(i_t j) {
    kp[j] = (uint64_t)(bounds[j].x > -inf) | ((uint64_t)(bounds[j].y < inf) << 1);
  });
  i_t col_classes = rank_keys(handle, key, perm, rank, col_colour, n);
  for (int part = 0; part < 3; ++part) {
    thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), n, [=] __device__(i_t j) {
      double v = (double)cost[j];
      if (part == 1) { v = bounds[j].x > -inf ? (double)bounds[j].x : 0.0; }
      if (part == 2) { v = bounds[j].y < inf ? (double)bounds[j].y : 0.0; }
      sum_p[j]  = v;
      size_p[j] = v < -1 ? -v : (v > 1 ? v : 1.0);
    });
    col_classes = by_value(col_colour, n);
  }

  // The coefficients as the comparison sees them: one value per group of nearly equal values.
  // The distinct values are sorted once; where no two of them are within the tolerance, the
  // coefficients stand for themselves.
  rmm::device_uvector<f_t> same_row(0, stream);
  rmm::device_uvector<f_t> same_col(0, stream);
  const f_t* cmp_val  = val;
  const f_t* cmp_rval = rval;
  if (tolerance > 0) {
    rmm::device_uvector<f_t> distinct(nnz, stream);
    thrust::copy(
      policy, problem.coefficients.begin(), problem.coefficients.begin() + nnz, distinct.begin());
    thrust::sort(policy, distinct.begin(), distinct.end());
    const i_t n_distinct =
      (i_t)(thrust::unique(policy, distinct.begin(), distinct.end()) - distinct.begin());
    rmm::device_uvector<i_t> head(n_distinct, stream);
    const f_t* dv = distinct.data();
    i_t* hd       = head.data();
    thrust::for_each_n(
      policy, thrust::counting_iterator<i_t>(0), n_distinct, [=] __device__(i_t t) {
        const double v     = (double)dv[t];
        const double scale = v < -1 ? -v : (v > 1 ? v : 1.0);
        hd[t] = t == 0 || (double)dv[t] - (double)dv[t - 1] > tolerance * scale ? t : 0;
      });
    const i_t groups =
      (i_t)thrust::count_if(policy,
                            thrust::counting_iterator<i_t>(0),
                            thrust::counting_iterator<i_t>(n_distinct),
                            [=] __device__(i_t t) { return t == 0 || hd[t] != 0; });
    if (groups < n_distinct) {
      thrust::inclusive_scan(
        policy, head.begin(), head.end(), head.begin(), thrust::maximum<i_t>());
      same_row.resize(nnz, stream);
      same_col.resize(nnz, stream);
      f_t* sr = same_row.data();
      f_t* sc = same_col.data();
      thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), nnz, [=] __device__(i_t k) {
        for (int side = 0; side < 2; ++side) {
          const f_t v = side == 0 ? val[k] : rval[k];
          i_t low     = 0;
          i_t high    = n_distinct;
          while (low < high) {
            const i_t mid = low + (high - low) / 2;
            if (dv[mid] < v) {
              low = mid + 1;
            } else {
              high = mid;
            }
          }
          (side == 0 ? sr : sc)[k] = dv[hd[low]];
        }
      });
      cmp_val  = same_row.data();
      cmp_rval = same_col.data();
    }
  }

  // The classes only split, so the fold is given up as soon as too many exist.
  const double limit = (1.0 - options.fold_min_reduction) * ((double)m + (double)n);
  bool stable        = false;
  while (fold.rounds < options.fold_max_rounds && (double)row_classes + col_classes <= limit) {
    ++fold.rounds;
    signatures(handle,
               m,
               nnz,
               off,
               col,
               cmp_val,
               col_colour.data(),
               row_colour.data(),
               seed_refine,
               prefix,
               key);
    const i_t rows_now = rank_keys(handle, key, perm, rank, row_colour, m);
    signatures(handle,
               n,
               nnz,
               roff,
               rrow,
               cmp_rval,
               row_colour.data(),
               col_colour.data(),
               seed_refine,
               prefix,
               key);
    const i_t cols_now = rank_keys(handle, key, perm, rank, col_colour, n);
    const bool same    = rows_now == row_classes && cols_now == col_classes;
    row_classes        = rows_now;
    col_classes        = cols_now;
    if (same) {
      stable = true;
      break;
    }
  }
  fold.row_classes_seen = row_classes;
  fold.col_classes_seen = col_classes;
  if (!stable || (double)row_classes + col_classes > limit) {
    finish();
    return std::nullopt;
  }

  rmm::device_uvector<i_t> row_first(0, stream);
  rmm::device_uvector<i_t> row_size(0, stream);
  rmm::device_uvector<i_t> col_first(0, stream);
  rmm::device_uvector<i_t> col_size(0, stream);
  order_classes(handle, row_colour, m, row_classes, row_first, row_size);
  order_classes(handle, col_colour, n, col_classes, col_first, col_size);
  const i_t* rc  = row_colour.data();
  const i_t* cc  = col_colour.data();
  const i_t* rf  = row_first.data();
  const i_t* cf  = col_first.data();
  const i_t* csz = col_size.data();

  // The check. Sides, bounds and costs are compared with the first line of the class. The
  // matrix part is hashed once more with another seed: a wrong class would need the same
  // collision in two independent 64-bit hashes.
  // A class is cut where neighbours in the order of a number differ, so its ends can be
  // further apart than one tolerance; a line that does not belong is further apart by orders.
  const double loose = 1000 * tolerance;
  const auto apart   = [loose] __device__(f_t a, f_t b) -> bool {
    if (a == b) { return false; }
    const double x     = (double)a;
    const double y     = (double)b;
    const double gap   = x > y ? x - y : y - x;
    const double mx    = x < 0 ? -x : x;
    const double my    = y < 0 ? -y : y;
    const double scale = mx > my ? (mx > 1 ? mx : 1.0) : (my > 1 ? my : 1.0);
    return !(gap <= loose * scale);
  };
  i_t wrong = thrust::transform_reduce(
    policy,
    thrust::counting_iterator<i_t>(0),
    thrust::counting_iterator<i_t>(m),
    [=] __device__(i_t i) -> i_t {
      const i_t f = rf[rc[i]];
      return (i_t)(apart(lo[i], lo[f]) || apart(hi[i], hi[f]));
    },
    (i_t)0,
    thrust::plus<i_t>());
  wrong += thrust::transform_reduce(
    policy,
    thrust::counting_iterator<i_t>(0),
    thrust::counting_iterator<i_t>(n),
    [=] __device__(i_t j) -> i_t {
      const i_t f = cf[cc[j]];
      return (i_t)(apart(cost[j], cost[f]) || apart(bounds[j].x, bounds[f].x) ||
                   apart(bounds[j].y, bounds[f].y));
    },
    (i_t)0,
    thrust::plus<i_t>());
  signatures(handle, m, nnz, off, col, cmp_val, cc, rc, seed_verify, prefix, key);
  wrong += count_differing_from_first(handle, key, row_colour, row_first, m);
  signatures(handle, n, nnz, roff, rrow, cmp_rval, rc, cc, seed_verify, prefix, key);
  wrong += count_differing_from_first(handle, key, col_colour, col_first, n);
  if (wrong != 0) {
    fold.check_failed = true;
    finish();
    return std::nullopt;
  }

  // The folded matrix: the first row of each row class, its entries summed per column class.
  rmm::device_uvector<i_t> begin((size_t)row_classes + 1, stream);
  i_t* bg = begin.data();
  thrust::for_each_n(
    policy, thrust::counting_iterator<i_t>(0), row_classes + 1, [=] __device__(i_t t) {
      bg[t] = t < row_classes ? off[rf[t] + 1] - off[rf[t]] : 0;
    });
  thrust::exclusive_scan(policy, begin.begin(), begin.end(), begin.begin());
  const i_t taken = begin.element(row_classes, stream);
  rmm::device_uvector<uint64_t> entry_key(taken, stream);
  rmm::device_uvector<f_t> entry_value(taken, stream);
  uint64_t* ek = entry_key.data();
  f_t* ev      = entry_value.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), row_classes, [=] __device__(i_t t) {
    const i_t row = rf[t];
    i_t at        = bg[t];
    for (i_t k = off[row]; k < off[row + 1]; ++k, ++at) {
      ek[at] = ((uint64_t)t << 32) | (uint64_t)(uint32_t)cc[col[k]];
      ev[at] = val[k];
    }
  });
  thrust::sort_by_key(policy, entry_key.begin(), entry_key.end(), entry_value.begin());
  rmm::device_uvector<uint64_t> sum_key(taken, stream);
  rmm::device_uvector<f_t> sum_value(taken, stream);
  const auto sums_end = thrust::reduce_by_key(policy,
                                              entry_key.begin(),
                                              entry_key.end(),
                                              entry_value.begin(),
                                              sum_key.begin(),
                                              sum_value.begin());
  const i_t summed    = (i_t)(sums_end.first - sum_key.begin());
  const auto nonzero  = [] __device__(f_t v) { return v != (f_t)0; };
  const auto kept_end = thrust::copy_if(policy,
                                        sum_key.begin(),
                                        sum_key.begin() + summed,
                                        sum_value.begin(),
                                        entry_key.begin(),
                                        nonzero);
  const i_t kept      = (i_t)(kept_end - entry_key.begin());
  thrust::copy_if(policy,
                  sum_value.begin(),
                  sum_value.begin() + summed,
                  sum_value.begin(),
                  entry_value.begin(),
                  nonzero);
  rmm::device_uvector<i_t> folded_offsets((size_t)row_classes + 1, stream);
  rmm::device_uvector<i_t> folded_indices(kept, stream);
  const auto row_key  = [] __device__(i_t t) -> uint64_t { return (uint64_t)t << 32; };
  const auto row_keys = thrust::make_transform_iterator(thrust::counting_iterator<i_t>(0), row_key);
  thrust::lower_bound(policy,
                      entry_key.begin(),
                      entry_key.begin() + kept,
                      row_keys,
                      row_keys + (row_classes + 1),
                      folded_offsets.begin());
  i_t* fi = folded_indices.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), kept, [=] __device__(i_t k) {
    fi[k] = (i_t)(ek[k] & 0xffffffffULL);
  });

  rmm::device_uvector<f_t> folded_lo(row_classes, stream);
  rmm::device_uvector<f_t> folded_hi(row_classes, stream);
  rmm::device_uvector<f_t> folded_lb(col_classes, stream);
  rmm::device_uvector<f_t> folded_ub(col_classes, stream);
  rmm::device_uvector<f_t> folded_cost(col_classes, stream);
  f_t* flo       = folded_lo.data();
  f_t* fhi       = folded_hi.data();
  f_t* flb       = folded_lb.data();
  f_t* fub       = folded_ub.data();
  f_t* fc        = folded_cost.data();
  const f_t sign = op.get_sense() ? (f_t)-1 : (f_t)1;
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), row_classes, [=] __device__(i_t t) {
    flo[t] = lo[rf[t]];
    fhi[t] = hi[rf[t]];
  });
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), col_classes, [=] __device__(i_t u) {
    const i_t j = cf[u];
    flb[u]      = bounds[j].x;
    fub[u]      = bounds[j].y;
    fc[u]       = sign * (f_t)csz[u] * cost[j];
  });

  optimization_problem_t<i_t, f_t> folded(handle);
  folded.set_maximize(op.get_sense());
  folded.set_objective_scaling_factor(op.get_objective_scaling_factor());
  folded.set_objective_offset(op.get_objective_offset());
  folded.set_csr_constraint_matrix(
    entry_value.data(), kept, folded_indices.data(), kept, folded_offsets.data(), row_classes + 1);
  folded.set_constraint_lower_bounds(folded_lo.data(), row_classes);
  folded.set_constraint_upper_bounds(folded_hi.data(), row_classes);
  folded.set_variable_lower_bounds(folded_lb.data(), col_classes);
  folded.set_variable_upper_bounds(folded_ub.data(), col_classes);
  folded.set_objective_coefficients(folded_cost.data(), col_classes);

  fold.row_class.resize(m);
  fold.col_class.resize(n);
  fold.row_class_size.resize(row_classes);
  fold.col_class_size.resize(col_classes);
  raft::copy(fold.row_class.data(), row_colour.data(), m, stream);
  raft::copy(fold.col_class.data(), col_colour.data(), n, stream);
  raft::copy(fold.row_class_size.data(), row_size.data(), row_classes, stream);
  raft::copy(fold.col_class_size.data(), col_size.data(), col_classes, stream);
  fold.applied       = true;
  fold.n_rows_folded = row_classes;
  fold.n_cols_folded = col_classes;
  fold.nnz_folded    = kept;
  finish();
  return folded;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
