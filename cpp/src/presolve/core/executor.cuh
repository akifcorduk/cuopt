/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#include <chrono>
#include <utility>
#include <vector>

#define PSC_HD __host__ __device__

namespace cuopt::mathematical_optimization::presolve_core {

// One algorithm, two executors. Every step of the presolve is a functor over an index range.
// The device executor runs it as a kernel over device vectors, the host executor as a loop over
// host vectors. A floating-point sum is always a loop inside a functor, never a library
// reduction, so both executors add in the same order and give the same bits.
struct device_exec_t {
  template <typename T>
  using vec                       = rmm::device_uvector<T>;
  static constexpr bool on_device = true;

  const raft::handle_t* handle;

  auto policy() const { return handle->get_thrust_policy(); }
  void sync() const { handle->sync_stream(); }

  template <typename T>
  vec<T> make(size_t n) const
  {
    return vec<T>(n, handle->get_stream());
  }
  template <typename T>
  void resize(vec<T>& v, size_t n) const
  {
    v.resize(n, handle->get_stream());
  }
  template <typename T>
  T at(const vec<T>& v, size_t i) const
  {
    return v.element(i, handle->get_stream());
  }
  template <typename T>
  std::vector<T> to_host(const vec<T>& v) const
  {
    std::vector<T> h(v.size());
    raft::copy(h.data(), v.data(), v.size(), handle->get_stream());
    handle->sync_stream();
    return h;
  }
  // The problem lives on the device: taking an array is a move, giving it back is a move.
  template <typename T>
  vec<T> take(rmm::device_uvector<T>& v) const
  {
    return std::move(v);
  }
  template <typename T>
  void give(vec<T>& v, rmm::device_uvector<T>& dst) const
  {
    dst = std::move(v);
  }
};

struct host_exec_t {
  template <typename T>
  using vec                       = std::vector<T>;
  static constexpr bool on_device = false;

  const raft::handle_t* handle;

  auto policy() const { return thrust::seq; }
  void sync() const {}

  template <typename T>
  vec<T> make(size_t n) const
  {
    return vec<T>(n);
  }
  template <typename T>
  void resize(vec<T>& v, size_t n) const
  {
    v.resize(n);
  }
  template <typename T>
  T at(const vec<T>& v, size_t i) const
  {
    return v[i];
  }
  template <typename T>
  std::vector<T> to_host(const vec<T>& v) const
  {
    return v;
  }
  template <typename T>
  vec<T> take(rmm::device_uvector<T>& v) const
  {
    std::vector<T> h(v.size());
    raft::copy(h.data(), v.data(), v.size(), handle->get_stream());
    handle->sync_stream();
    return h;
  }
  template <typename T>
  void give(vec<T>& v, rmm::device_uvector<T>& dst) const
  {
    dst.resize(v.size(), handle->get_stream());
    raft::copy(dst.data(), v.data(), v.size(), handle->get_stream());
    handle->sync_stream();
  }
};

// Seconds since the last lap, with the executor's work finished.
struct phase_timer_t {
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

  template <typename X>
  double lap(const X& x)
  {
    x.sync();
    const auto now       = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - start).count();
    start                = now;
    return seconds;
  }
};

template <typename X, typename i_t, typename F>
void for_each_index(const X& x, i_t n, F f)
{
  thrust::for_each_n(x.policy(), thrust::counting_iterator<i_t>(0), n, f);
}

template <typename X, typename i_t, typename P>
i_t count_index_if(const X& x, i_t n, P pred)
{
  return (i_t)thrust::count_if(
    x.policy(), thrust::counting_iterator<i_t>(0), thrust::counting_iterator<i_t>(n), pred);
}

// An integer sum over an index range. Integers add to the same value in any order.
template <typename X, typename i_t, typename F>
int64_t sum_index(const X& x, i_t n, F term)
{
  return thrust::transform_reduce(
    x.policy(),
    thrust::counting_iterator<i_t>(0),
    thrust::counting_iterator<i_t>(n),
    [term] PSC_HD(i_t i) -> int64_t { return (int64_t)term(i); },
    (int64_t)0,
    thrust::plus<int64_t>());
}

// The smallest index the predicate holds for, n if there is none.
template <typename X, typename i_t, typename P>
i_t first_index_if(const X& x, i_t n, P pred)
{
  return thrust::transform_reduce(
    x.policy(),
    thrust::counting_iterator<i_t>(0),
    thrust::counting_iterator<i_t>(n),
    [pred, n] PSC_HD(i_t i) -> i_t { return pred(i) ? i : n; },
    n,
    thrust::minimum<i_t>());
}

// Stable: the indices are written in increasing order. Returns their number.
template <typename X, typename i_t, typename P>
i_t copy_index_if(const X& x, i_t n, i_t* out, P pred)
{
  auto end = thrust::copy_if(
    x.policy(), thrust::counting_iterator<i_t>(0), thrust::counting_iterator<i_t>(n), out, pred);
  return (i_t)(end - out);
}

// v holds n lengths and one trailing zero. On return v[i] is the start of i and v[n], which is
// returned, the total.
template <typename X, typename i_t>
i_t lengths_to_starts(const X& x, typename X::template vec<i_t>& v)
{
  thrust::exclusive_scan(x.policy(), v.data(), v.data() + v.size(), v.data());
  return x.at(v, v.size() - 1);
}

// v[i] becomes the largest of v[0..i].
template <typename X, typename i_t>
void max_scan(const X& x, i_t* v, size_t n)
{
  thrust::inclusive_scan(x.policy(), v, v + n, v, thrust::maximum<i_t>());
}

template <typename X, typename K, typename V>
void stable_sort_by_key(const X& x, K* keys, size_t n, V* values)
{
  thrust::stable_sort_by_key(x.policy(), keys, keys + n, values);
}

// A floating-point sum over an index range with one order on both executors: blocks of a fixed
// size are added in index order, then the block sums are added in order on the host.
template <typename X, typename i_t, typename f_t, typename F>
f_t blocked_sum(const X& x, i_t n, F term)
{
  const i_t block    = 4096;
  const i_t n_blocks = (n + block - 1) / block;
  auto partial       = x.template make<f_t>(n_blocks);
  f_t* p             = partial.data();
  for_each_index(x, n_blocks, [=] PSC_HD(i_t b) {
    const i_t begin = b * block;
    const i_t end   = begin + block < n ? begin + block : n;
    f_t s           = 0;
    for (i_t i = begin; i < end; ++i) {
      s += term(i);
    }
    p[b] = s;
  });
  f_t total = 0;
  for (f_t s : x.to_host(partial)) {
    total += s;
  }
  return total;
}

// The ranges of a compressed matrix (rows, or columns) cut into pieces. A thread that walks one
// range entry by entry is fast for a short range and far too slow for one of a million entries,
// so a range of more than `limit` entries is walked as pieces of `limit` entries, one thread
// each. Short ranges, nearly all of them, are not listed here: they are walked whole.
template <typename X, typename i_t>
struct pieces_t {
  explicit pieces_t(const X& x)
    : long_range(x.template make<i_t>(0)), first(x.template make<i_t>(0))
  {
  }
  // The long ranges in increasing order, and the first piece of each (one more at the end).
  typename X::template vec<i_t> long_range;
  typename X::template vec<i_t> first;
  i_t n_long{0};
  i_t n_pieces{0};
  i_t limit{2048};
};

template <typename X, typename i_t>
pieces_t<X, i_t> cut_ranges(const X& x, i_t n, const i_t* start, i_t limit = 2048)
{
  pieces_t<X, i_t> p(x);
  p.limit  = limit;
  p.n_long = count_index_if(x, n, [=] PSC_HD(i_t r) { return start[r + 1] - start[r] > limit; });
  if (p.n_long == 0) { return p; }
  x.resize(p.long_range, p.n_long);
  x.resize(p.first, (size_t)p.n_long + 1);
  i_t* lr = p.long_range.data();
  i_t* fp = p.first.data();
  copy_index_if(x, n, lr, [=] PSC_HD(i_t r) { return start[r + 1] - start[r] > limit; });
  const i_t n_long = p.n_long;
  for_each_index(x, n_long + 1, [=] PSC_HD(i_t i) {
    fp[i] = i < n_long ? (start[lr[i] + 1] - start[lr[i]] + limit - 1) / limit : 0;
  });
  p.n_pieces = lengths_to_starts<X, i_t>(x, p.first);
  return p;
}

// The long range (its position in the list) that holds piece c.
template <typename i_t>
PSC_HD inline i_t range_of_piece(const i_t* first, i_t n_long, i_t c)
{
  i_t lo = 0;
  i_t hi = n_long;
  while (hi - lo > 1) {
    const i_t mid = lo + (hi - lo) / 2;
    if (first[mid] <= c) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// f(r, begin, end, piece) for every range: once with the whole range and piece = -1 when it is
// short, once per piece when it is long. Calls for one range may run at the same time.
template <typename X, typename i_t, typename F>
void for_each_piece(const X& x, const pieces_t<X, i_t>& p, i_t n, const i_t* start, F f)
{
  const i_t limit = p.limit;
  for_each_index(x, n, [=] PSC_HD(i_t r) {
    if (start[r + 1] - start[r] > limit) { return; }
    f(r, start[r], start[r + 1], (i_t)-1);
  });
  if (p.n_pieces == 0) { return; }
  const i_t* lr    = p.long_range.data();
  const i_t* fp    = p.first.data();
  const i_t n_long = p.n_long;
  for_each_index(x, p.n_pieces, [=] PSC_HD(i_t c) {
    const i_t i     = range_of_piece(fp, n_long, c);
    const i_t r     = lr[i];
    const i_t begin = start[r] + (c - fp[i]) * limit;
    const i_t end   = begin + limit < start[r + 1] ? begin + limit : start[r + 1];
    f(r, begin, end, c);
  });
}

// One result per range from its entries: step(acc, k) takes entry k in, join(acc, later) takes
// the result of a later piece in, done(r, acc) gets the result of the whole range. A short
// range is one walk in entry order, as a plain loop would do it; a long one is walked piece by
// piece and the pieces are joined in order, on both executors alike. skip(r) leaves a range
// out; it must not depend on anything done(r, ...) writes for another range.
template <typename X,
          typename i_t,
          typename Acc,
          typename Skip,
          typename Step,
          typename Join,
          typename Done>
void reduce_ranges(const X& x,
                   const pieces_t<X, i_t>& p,
                   i_t n,
                   const i_t* start,
                   Acc zero,
                   Skip skip,
                   Step step,
                   Join join,
                   Done done)
{
  const i_t limit = p.limit;
  for_each_index(x, n, [=] PSC_HD(i_t r) {
    if (start[r + 1] - start[r] > limit || skip(r)) { return; }
    Acc acc = zero;
    for (i_t k = start[r]; k < start[r + 1]; ++k) {
      step(acc, k);
    }
    done(r, acc);
  });
  if (p.n_pieces == 0) { return; }
  auto partial     = x.template make<Acc>(p.n_pieces);
  Acc* part        = partial.data();
  const i_t* lr    = p.long_range.data();
  const i_t* fp    = p.first.data();
  const i_t n_long = p.n_long;
  for_each_index(x, p.n_pieces, [=] PSC_HD(i_t c) {
    const i_t i = range_of_piece(fp, n_long, c);
    const i_t r = lr[i];
    if (skip(r)) { return; }
    const i_t begin = start[r] + (c - fp[i]) * limit;
    const i_t end   = begin + limit < start[r + 1] ? begin + limit : start[r + 1];
    Acc acc         = zero;
    for (i_t k = begin; k < end; ++k) {
      step(acc, k);
    }
    part[c] = acc;
  });
  for_each_index(x, n_long, [=] PSC_HD(i_t i) {
    const i_t r = lr[i];
    if (skip(r)) { return; }
    Acc acc = part[fp[i]];
    for (i_t c = fp[i] + 1; c < fp[i + 1]; ++c) {
      join(acc, part[c]);
    }
    done(r, acc);
  });
}

// reduce_ranges with a step that is told its range: step(acc, r, k).
template <typename X,
          typename i_t,
          typename Acc,
          typename Skip,
          typename Step,
          typename Join,
          typename Done>
void reduce_ranges_by_range(const X& x,
                            const pieces_t<X, i_t>& p,
                            i_t n,
                            const i_t* start,
                            Acc zero,
                            Skip skip,
                            Step step,
                            Join join,
                            Done done)
{
  const i_t limit = p.limit;
  for_each_index(x, n, [=] PSC_HD(i_t r) {
    if (start[r + 1] - start[r] > limit || skip(r)) { return; }
    Acc acc = zero;
    for (i_t k = start[r]; k < start[r + 1]; ++k) {
      step(acc, r, k);
    }
    done(r, acc);
  });
  if (p.n_pieces == 0) { return; }
  auto partial     = x.template make<Acc>(p.n_pieces);
  Acc* part        = partial.data();
  const i_t* lr    = p.long_range.data();
  const i_t* fp    = p.first.data();
  const i_t n_long = p.n_long;
  for_each_index(x, p.n_pieces, [=] PSC_HD(i_t c) {
    const i_t i = range_of_piece(fp, n_long, c);
    const i_t r = lr[i];
    if (skip(r)) { return; }
    const i_t begin = start[r] + (c - fp[i]) * limit;
    const i_t end   = begin + limit < start[r + 1] ? begin + limit : start[r + 1];
    Acc acc         = zero;
    for (i_t k = begin; k < end; ++k) {
      step(acc, r, k);
    }
    part[c] = acc;
  });
  for_each_index(x, n_long, [=] PSC_HD(i_t i) {
    const i_t r = lr[i];
    if (skip(r)) { return; }
    Acc acc = part[fp[i]];
    for (i_t c = fp[i] + 1; c < fp[i + 1]; ++c) {
      join(acc, part[c]);
    }
    done(r, acc);
  });
}

// For the pieces of the long ranges: how many entries that count(k) holds for lie in the
// earlier pieces of the same range. With it a piece knows where its output starts.
template <typename X, typename i_t, typename C>
typename X::template vec<i_t> piece_offsets(const X& x,
                                            const pieces_t<X, i_t>& p,
                                            const i_t* start,
                                            C count)
{
  auto offsets = x.template make<i_t>(p.n_pieces);
  if (p.n_pieces == 0) { return offsets; }
  i_t* off         = offsets.data();
  const i_t limit  = p.limit;
  const i_t* lr    = p.long_range.data();
  const i_t* fp    = p.first.data();
  const i_t n_long = p.n_long;
  for_each_index(x, p.n_pieces, [=] PSC_HD(i_t c) {
    const i_t i     = range_of_piece(fp, n_long, c);
    const i_t r     = lr[i];
    const i_t begin = start[r] + (c - fp[i]) * limit;
    const i_t end   = begin + limit < start[r + 1] ? begin + limit : start[r + 1];
    i_t found       = 0;
    for (i_t k = begin; k < end; ++k) {
      found += count(k);
    }
    off[c] = found;
  });
  for_each_index(x, n_long, [=] PSC_HD(i_t i) {
    i_t before = 0;
    for (i_t c = fp[i]; c < fp[i + 1]; ++c) {
      const i_t own = off[c];
      off[c]        = before;
      before += own;
    }
  });
  return offsets;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
