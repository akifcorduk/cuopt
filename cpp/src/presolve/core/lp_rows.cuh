/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <presolve/core/lp_fold.cuh>

#include <thrust/iterator/discard_iterator.h>

namespace cuopt::mathematical_optimization::presolve_core {

// Parallel rows. Row r is parallel to row k when r = ratio * k entry by entry. The sides of r,
// divided by the ratio, are then sides of k: k keeps the tightest pair and r leaves. Two
// inequalities that are one equation written twice become that equation.
//
// The rows are grouped by a hash of their columns and of their entries divided by the first
// entry. The first row of a group (lowest index) is its leader; the others are compared with
// it entry by entry.

namespace rows_detail {

template <typename i_t, typename f_t>
struct side_t {
  f_t lo;
  f_t hi;
  i_t lo_src;
  i_t hi_src;
};

// The tightest sides, the earlier row on a tie.
template <typename i_t, typename f_t>
struct tightest_t {
  __host__ __device__ side_t<i_t, f_t> operator()(const side_t<i_t, f_t>& a,
                                                  const side_t<i_t, f_t>& b) const
  {
    side_t<i_t, f_t> out = a;
    if (b.lo > a.lo) {
      out.lo     = b.lo;
      out.lo_src = b.lo_src;
    }
    if (b.hi < a.hi) {
      out.hi     = b.hi;
      out.hi_src = b.hi_src;
    }
    return out;
  }
};

}  // namespace rows_detail

// Returns the problem without the parallel rows, in the sense of the user's problem, when
// enough rows leave. `infeasible` is set when the sides of two parallel rows exclude each
// other.
template <typename i_t, typename f_t>
std::optional<optimization_problem_t<i_t, f_t>> merge_parallel_rows(
  const optimization_problem_t<i_t, f_t>& op,
  const mip::problem_t<i_t, f_t>& problem,
  const options_t& options,
  lp_rows_t<i_t, f_t>& out,
  bool& infeasible)
{
  using namespace fold_detail;
  using namespace rows_detail;
  using f_t2        = typename type_2<f_t>::type;
  const auto start  = std::chrono::steady_clock::now();
  auto* handle      = op.get_handle_ptr();
  auto stream       = handle->get_stream();
  auto policy       = handle->get_thrust_policy();
  const i_t m       = problem.n_constraints;
  const i_t n       = problem.n_variables;
  const i_t nnz     = problem.nnz;
  out.n_rows        = m;
  infeasible        = false;
  const auto finish = [&]() {
    handle->sync_stream();
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  if (m < 2 || nnz == 0) { return std::nullopt; }

  const i_t* off     = problem.offsets.data();
  const i_t* col     = problem.variables.data();
  const f_t* val     = problem.coefficients.data();
  const f_t* lo      = problem.constraint_lower_bounds.data();
  const f_t* hi      = problem.constraint_upper_bounds.data();
  const f_t2* bounds = problem.variable_bounds.data();
  const f_t* cost    = problem.objective_coefficients.data();
  const f_t inf      = std::numeric_limits<f_t>::infinity();
  const f_t tol      = (f_t)options.parallel_tolerance;
  const f_t feas_tol = (f_t)options.feasibility_tolerance;

  rmm::device_uvector<uint64_t> key(m, stream);
  rmm::device_uvector<i_t> perm(m, stream);
  rmm::device_uvector<i_t> rank(m, stream);
  rmm::device_uvector<i_t> group_of(m, stream);
  // The hash of a row is a sum over its entries, taken as a difference of prefix sums, so a
  // long row costs no more per entry than a short one. row_of gives each entry its row.
  uint64_t* kp = key.data();
  {
    rmm::device_uvector<i_t> row_of(nnz, stream);
    rmm::device_uvector<uint64_t> prefix((size_t)nnz + 1, stream);
    i_t* ro      = row_of.data();
    uint64_t* hp = prefix.data();
    thrust::fill(policy, row_of.begin(), row_of.end(), (i_t)0);
    thrust::fill_n(policy, prefix.begin(), 1, (uint64_t)0);
    thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), m, [=] __device__(i_t i) {
      if (off[i] < off[i + 1]) { ro[off[i]] = i; }
    });
    thrust::inclusive_scan(
      policy, row_of.begin(), row_of.end(), row_of.begin(), thrust::maximum<i_t>());
    thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), nnz, [=] __device__(i_t k) {
      const f_t first = val[off[ro[k]]];
      hp[k + 1] =
        entry_hash((uint64_t)col[k], bits_of<float>((float)(val[k] / first)), seed_refine);
    });
    thrust::inclusive_scan(policy, prefix.begin() + 1, prefix.end(), prefix.begin() + 1);
    thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), m, [=] __device__(i_t i) {
      const i_t begin = off[i];
      const i_t end   = off[i + 1];
      // An empty row is alone in its group.
      kp[i] = begin == end ? mix64((uint64_t)i + seed_verify)
                           : mix64(hp[end] - hp[begin] + mix64((uint64_t)(end - begin)));
    });
  }
  const i_t groups = rank_keys(handle, key, perm, rank, group_of, m);
  if (groups == m) {
    finish();
    return std::nullopt;
  }

  // The leader of a group is its first row in the sorted order, which is its lowest index.
  rmm::device_uvector<i_t> group_leader(groups, stream);
  rmm::device_uvector<i_t> leader(m, stream);
  rmm::device_uvector<i_t> parallel(m, stream);
  rmm::device_uvector<f_t> ratio(m, stream);
  i_t* gl       = group_leader.data();
  i_t* ld       = leader.data();
  i_t* par      = parallel.data();
  f_t* rt       = ratio.data();
  const i_t* pm = perm.data();
  const i_t* rk = rank.data();
  const i_t* go = group_of.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), m, [=] __device__(i_t t) {
    if (t == 0 || rk[t] != rk[t - 1]) { gl[rk[t]] = pm[t]; }
  });
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), m, [=] __device__(i_t r) {
    const i_t k = gl[go[r]];
    ld[r]       = k;
    rt[r]       = 1;
    par[r]      = 0;
    if (k == r) { return; }
    const i_t len = off[r + 1] - off[r];
    if (len == 0 || len != off[k + 1] - off[k]) { return; }
    const f_t first_r = val[off[r]];
    const f_t first_k = val[off[k]];
    for (i_t t = 0; t < len; ++t) {
      if (col[off[r] + t] != col[off[k] + t]) { return; }
      const f_t a     = val[off[r] + t] / first_r;
      const f_t b     = val[off[k] + t] / first_k;
      const f_t diff  = a > b ? a - b : b - a;
      const f_t scale = (b < 0 ? -b : b) > 1 ? (b < 0 ? -b : b) : 1;
      if (!(diff <= tol * scale)) { return; }
    }
    rt[r]  = first_r / first_k;
    par[r] = 1;
  });
  const i_t found = thrust::reduce(policy, parallel.begin(), parallel.end(), (i_t)0);
  out.found       = found;
  if ((double)found < options.parallel_min_reduction * (double)m || found == 0) {
    finish();
    return std::nullopt;
  }

  // The tightest sides per group, in the sorted order, where a group is one run.
  rmm::device_uvector<side_t<i_t, f_t>> merged(groups, stream);
  const auto side_at = [=] __device__(i_t t) -> side_t<i_t, f_t> {
    const i_t r = pm[t];
    if (ld[r] != r && !par[r]) { return side_t<i_t, f_t>{-inf, inf, r, r}; }
    const f_t q = rt[r];
    return q > 0 ? side_t<i_t, f_t>{lo[r] / q, hi[r] / q, r, r}
                 : side_t<i_t, f_t>{hi[r] / q, lo[r] / q, r, r};
  };
  thrust::reduce_by_key(policy,
                        rank.begin(),
                        rank.end(),
                        thrust::make_transform_iterator(thrust::counting_iterator<i_t>(0), side_at),
                        thrust::make_discard_iterator(),
                        merged.begin(),
                        thrust::equal_to<i_t>(),
                        tightest_t<i_t, f_t>());

  rmm::device_uvector<f_t> new_lo(m, stream);
  rmm::device_uvector<f_t> new_hi(m, stream);
  rmm::device_uvector<i_t> lo_src(m, stream);
  rmm::device_uvector<i_t> hi_src(m, stream);
  f_t* nlo                   = new_lo.data();
  f_t* nhi                   = new_hi.data();
  i_t* ls                    = lo_src.data();
  i_t* hs                    = hi_src.data();
  const side_t<i_t, f_t>* mg = merged.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), m, [=] __device__(i_t r) {
    nlo[r] = lo[r];
    nhi[r] = hi[r];
    ls[r]  = r;
    hs[r]  = r;
    if (ld[r] != r) { return; }
    const side_t<i_t, f_t> s = mg[go[r]];
    nlo[r]                   = s.lo;
    nhi[r]                   = s.hi;
    ls[r]                    = s.lo_src;
    hs[r]                    = s.hi_src;
    if (s.lo > s.hi) {
      const f_t a     = s.lo < 0 ? -s.lo : s.lo;
      const f_t scale = a > 1 ? a : 1;
      // Sides that cross by less than the tolerance are one value.
      if (s.lo - s.hi <= feas_tol * scale) { nhi[r] = s.lo; }
    }
  });
  const i_t crossed = thrust::transform_reduce(
    policy,
    thrust::counting_iterator<i_t>(0),
    thrust::counting_iterator<i_t>(m),
    [=] __device__(i_t r) -> i_t { return (i_t)(nlo[r] > nhi[r]); },
    (i_t)0,
    thrust::plus<i_t>());
  if (crossed != 0) {
    infeasible = true;
    finish();
    return std::nullopt;
  }

  // The problem without the parallel rows.
  const i_t kept = m - found;
  rmm::device_uvector<i_t> kept_row(kept, stream);
  thrust::copy_if(policy,
                  thrust::counting_iterator<i_t>(0),
                  thrust::counting_iterator<i_t>(m),
                  parallel.begin(),
                  kept_row.begin(),
                  [] __device__(i_t p) { return p == 0; });
  rmm::device_uvector<i_t> offsets((size_t)kept + 1, stream);
  const i_t* kr = kept_row.data();
  i_t* no       = offsets.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), kept + 1, [=] __device__(i_t t) {
    no[t] = t < kept ? off[kr[t] + 1] - off[kr[t]] : 0;
  });
  thrust::exclusive_scan(policy, offsets.begin(), offsets.end(), offsets.begin());
  const i_t nnz_kept = offsets.element(kept, stream);
  rmm::device_uvector<i_t> indices(nnz_kept, stream);
  rmm::device_uvector<f_t> values(nnz_kept, stream);
  rmm::device_uvector<f_t> side_lo(kept, stream);
  rmm::device_uvector<f_t> side_hi(kept, stream);
  i_t* ni = indices.data();
  f_t* nv = values.data();
  f_t* sl = side_lo.data();
  f_t* sh = side_hi.data();
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), kept, [=] __device__(i_t t) {
    const i_t r = kr[t];
    i_t at      = no[t];
    for (i_t k = off[r]; k < off[r + 1]; ++k, ++at) {
      ni[at] = col[k];
      nv[at] = val[k];
    }
    sl[t] = nlo[r];
    sh[t] = nhi[r];
  });
  rmm::device_uvector<f_t> lower(n, stream);
  rmm::device_uvector<f_t> upper(n, stream);
  rmm::device_uvector<f_t> user_cost(n, stream);
  f_t* lb        = lower.data();
  f_t* ub        = upper.data();
  f_t* uc        = user_cost.data();
  const f_t sign = op.get_sense() ? (f_t)-1 : (f_t)1;
  thrust::for_each_n(policy, thrust::counting_iterator<i_t>(0), n, [=] __device__(i_t j) {
    lb[j] = bounds[j].x;
    ub[j] = bounds[j].y;
    uc[j] = sign * cost[j];
  });

  optimization_problem_t<i_t, f_t> merged_op(handle);
  merged_op.set_maximize(op.get_sense());
  merged_op.set_objective_scaling_factor(op.get_objective_scaling_factor());
  merged_op.set_objective_offset(sign * problem.presolve_data.objective_offset);
  merged_op.set_csr_constraint_matrix(
    values.data(), nnz_kept, indices.data(), nnz_kept, offsets.data(), kept + 1);
  merged_op.set_constraint_lower_bounds(side_lo.data(), kept);
  merged_op.set_constraint_upper_bounds(side_hi.data(), kept);
  merged_op.set_variable_lower_bounds(lower.data(), n);
  merged_op.set_variable_upper_bounds(upper.data(), n);
  merged_op.set_objective_coefficients(user_cost.data(), n);

  out.kept.resize(kept);
  out.lo_src.resize(m);
  out.hi_src.resize(m);
  out.ratio.resize(m);
  raft::copy(out.kept.data(), kept_row.data(), kept, stream);
  raft::copy(out.lo_src.data(), lo_src.data(), m, stream);
  raft::copy(out.hi_src.data(), hi_src.data(), m, stream);
  raft::copy(out.ratio.data(), ratio.data(), m, stream);
  out.applied     = true;
  out.n_rows_kept = kept;
  finish();
  return merged_op;
}

}  // namespace cuopt::mathematical_optimization::presolve_core
