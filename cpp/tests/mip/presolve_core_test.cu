/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/mathematical_optimization/io/mps_data_model.hpp>
#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <mip_heuristics/problem/problem.cuh>
#include <presolve/core/lp_presolve.hpp>
#include <presolve/core/mip_presolve.hpp>
#include <presolve/core/presolve_core.hpp>
#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cuopt::mathematical_optimization::test {

namespace psc = cuopt::mathematical_optimization::presolve_core;

static const double inf = std::numeric_limits<double>::infinity();

struct small_model_t {
  std::vector<int> offsets;
  std::vector<int> indices;
  std::vector<double> values;
  std::vector<double> row_lo;
  std::vector<double> row_hi;
  std::vector<double> lb;
  std::vector<double> ub;
  std::vector<double> cost;
  std::vector<var_t> types;
};

static optimization_problem_t<int, double> make_problem(const raft::handle_t* handle,
                                                        const small_model_t& m)
{
  optimization_problem_t<int, double> op(handle);
  const int n_rows = (int)m.row_lo.size();
  const int n_cols = (int)m.lb.size();
  const int nnz    = (int)m.values.size();
  op.set_csr_constraint_matrix(
    m.values.data(), nnz, m.indices.data(), nnz, m.offsets.data(), n_rows + 1);
  op.set_constraint_lower_bounds(m.row_lo.data(), n_rows);
  op.set_constraint_upper_bounds(m.row_hi.data(), n_rows);
  op.set_variable_lower_bounds(m.lb.data(), n_cols);
  op.set_variable_upper_bounds(m.ub.data(), n_cols);
  op.set_objective_coefficients(m.cost.data(), n_cols);
  if (!m.types.empty()) { op.set_variable_types(m.types.data(), n_cols); }
  return op;
}

// Host copy of everything the presolve writes into a problem.
struct snapshot_t {
  int n_rows;
  int n_cols;
  int nnz;
  double offset;
  std::vector<int> offsets;
  std::vector<int> variables;
  std::vector<double> coefficients;
  std::vector<int> reverse_offsets;
  std::vector<int> reverse_constraints;
  std::vector<double> reverse_coefficients;
  std::vector<double2> bounds;
  std::vector<double> row_lo;
  std::vector<double> row_hi;
  std::vector<double> cost;
};

static snapshot_t take_snapshot(const mip::problem_t<int, double>& pb)
{
  auto stream = pb.handle_ptr->get_stream();
  snapshot_t s;
  s.n_rows               = pb.n_constraints;
  s.n_cols               = pb.n_variables;
  s.nnz                  = pb.nnz;
  s.offset               = pb.presolve_data.objective_offset;
  s.offsets              = cuopt::host_copy(pb.offsets, stream);
  s.variables            = cuopt::host_copy(pb.variables, stream);
  s.coefficients         = cuopt::host_copy(pb.coefficients, stream);
  s.reverse_offsets      = cuopt::host_copy(pb.reverse_offsets, stream);
  s.reverse_constraints  = cuopt::host_copy(pb.reverse_constraints, stream);
  s.reverse_coefficients = cuopt::host_copy(pb.reverse_coefficients, stream);
  s.bounds               = cuopt::host_copy(pb.variable_bounds, stream);
  s.row_lo               = cuopt::host_copy(pb.constraint_lower_bounds, stream);
  s.row_hi               = cuopt::host_copy(pb.constraint_upper_bounds, stream);
  s.cost                 = cuopt::host_copy(pb.objective_coefficients, stream);
  return s;
}

template <typename T>
static uint64_t hash_bytes(uint64_t h, const std::vector<T>& v)
{
  const unsigned char* p = (const unsigned char*)v.data();
  for (size_t i = 0; i < v.size() * sizeof(T); ++i) {
    h = (h ^ p[i]) * 1099511628211ull;
  }
  return h;
}

static uint64_t hash_of(const snapshot_t& s)
{
  uint64_t h = 1469598103934665603ull;
  h          = hash_bytes(h, std::vector<int>{s.n_rows, s.n_cols, s.nnz});
  h          = hash_bytes(h, std::vector<double>{s.offset});
  h          = hash_bytes(h, s.offsets);
  h          = hash_bytes(h, s.variables);
  h          = hash_bytes(h, s.coefficients);
  h          = hash_bytes(h, s.reverse_offsets);
  h          = hash_bytes(h, s.reverse_constraints);
  h          = hash_bytes(h, s.reverse_coefficients);
  h          = hash_bytes(h, s.bounds);
  h          = hash_bytes(h, s.row_lo);
  h          = hash_bytes(h, s.row_hi);
  h          = hash_bytes(h, s.cost);
  return h;
}

template <typename T>
static bool same_bytes(const std::vector<T>& a, const std::vector<T>& b)
{
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

static void expect_same_log(const psc::postsolve_t<int, double>& a,
                            const psc::postsolve_t<int, double>& b)
{
  EXPECT_TRUE(same_bytes(a.row_new_to_old, b.row_new_to_old));
  EXPECT_TRUE(same_bytes(a.col_new_to_old, b.col_new_to_old));
  EXPECT_TRUE(same_bytes(a.row, b.row));
  EXPECT_TRUE(same_bytes(a.row_kind, b.row_kind));
  EXPECT_TRUE(same_bytes(a.row_lo, b.row_lo));
  EXPECT_TRUE(same_bytes(a.row_hi, b.row_hi));
  EXPECT_TRUE(same_bytes(a.col, b.col));
  EXPECT_TRUE(same_bytes(a.col_value, b.col_value));
  EXPECT_TRUE(same_bytes(a.sub_row, b.sub_row));
  EXPECT_TRUE(same_bytes(a.sub_x, b.sub_x));
  EXPECT_TRUE(same_bytes(a.sub_y, b.sub_y));
  EXPECT_TRUE(same_bytes(a.sub_b, b.sub_b));
  EXPECT_TRUE(same_bytes(a.sub_x2, b.sub_x2));
  EXPECT_TRUE(same_bytes(a.sub_y2, b.sub_y2));
  EXPECT_TRUE(same_bytes(a.sub_cost2, b.sub_cost2));
  EXPECT_TRUE(same_bytes(a.mrg_j, b.mrg_j));
  EXPECT_TRUE(same_bytes(a.mrg_k, b.mrg_k));
  EXPECT_TRUE(same_bytes(a.mrg_z, b.mrg_z));
  EXPECT_TRUE(same_bytes(a.mrg_lambda, b.mrg_lambda));
  EXPECT_TRUE(same_bytes(a.col_cost, b.col_cost));
  EXPECT_TRUE(same_bytes(a.col_begin, b.col_begin));
  EXPECT_TRUE(same_bytes(a.sub_cost, b.sub_cost));
  EXPECT_TRUE(same_bytes(a.sub_begin, b.sub_begin));
  EXPECT_TRUE(same_bytes(a.sub_target_l, b.sub_target_l));
  EXPECT_TRUE(same_bytes(a.sub_from_u, b.sub_from_u));
  EXPECT_TRUE(same_bytes(a.row_from_l, b.row_from_l));
  EXPECT_TRUE(same_bytes(a.row_bound_u, b.row_bound_u));
  EXPECT_TRUE(same_bytes(a.row_arena_begin, b.row_arena_begin));
  EXPECT_TRUE(same_bytes(a.row_arena_end, b.row_arena_end));
  EXPECT_TRUE(same_bytes(a.slk_row, b.slk_row));
  EXPECT_TRUE(same_bytes(a.slk_col, b.slk_col));
  EXPECT_TRUE(same_bytes(a.slk_lo, b.slk_lo));
  EXPECT_TRUE(same_bytes(a.arena_row, b.arena_row));
  EXPECT_TRUE(same_bytes(a.arena_val, b.arena_val));
  EXPECT_TRUE(same_bytes(a.bnd_col, b.bnd_col));
  EXPECT_TRUE(same_bytes(a.bnd_src, b.bnd_src));
  EXPECT_TRUE(same_bytes(a.bnd_coef, b.bnd_coef));
  EXPECT_TRUE(same_bytes(a.bnd_upper, b.bnd_upper));
  EXPECT_TRUE(same_bytes(a.src_row, b.src_row));
  EXPECT_TRUE(same_bytes(a.src_begin, b.src_begin));
  EXPECT_TRUE(same_bytes(a.src_end, b.src_end));
  EXPECT_EQ(a.layers.size(), b.layers.size());
}

struct both_t {
  psc::result_t<int, double> device;
  psc::result_t<int, double> host;
  snapshot_t reduced;
};

// Runs the device and the host executor on two copies of the problem and expects the same bits.
static both_t run_both(const optimization_problem_t<int, double>& op, psc::options_t options = {})
{
  mip::problem_t<int, double> on_device(op);
  mip::problem_t<int, double> on_host(op);
  both_t out;
  options.executor = psc::executor_t::DEVICE;
  out.device       = psc::run(on_device, options);
  options.executor = psc::executor_t::HOST;
  out.host         = psc::run(on_host, options);
  out.reduced      = take_snapshot(on_device);
  EXPECT_EQ(hash_of(out.reduced), hash_of(take_snapshot(on_host)));
  EXPECT_EQ((int)out.device.status, (int)out.host.status);
  EXPECT_EQ(out.device.stats.rounds, out.host.stats.rounds);
  expect_same_log(out.device.postsolve, out.host.postsolve);
  return out;
}

// The tests of the other rules run without the merge of duplicate columns, which would also
// act on some of their small models.
static psc::options_t without_merges()
{
  psc::options_t options;
  options.duplicate_columns = false;
  options.dual_fixing       = false;
  options.slack_columns     = false;
  options.forcing_rows      = false;
  options.dominated_columns = false;
  return options;
}

TEST(presolve_core, singleton_row_becomes_a_bound)
{
  const raft::handle_t handle{};
  small_model_t m;
  // 2 x0 <= 6;  x0 + x1 <= 10;  x1 + x2 >= 1
  m.offsets = {0, 1, 3, 5};
  m.indices = {0, 0, 1, 1, 2};
  m.values  = {2, 1, 1, 1, 1};
  m.row_lo  = {-inf, -inf, 1};
  m.row_hi  = {6, 10, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 10};
  m.cost    = {1, 1, 1};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  EXPECT_EQ((int)out.device.status, (int)psc::status_t::OK);
  EXPECT_EQ(out.device.stats.rows_singleton, 1);
  EXPECT_EQ(out.device.stats.rows_redundant, 0);
  EXPECT_EQ(out.reduced.n_rows, 2);
  EXPECT_EQ(out.reduced.n_cols, 3);
  EXPECT_EQ(out.reduced.nnz, 4);
  EXPECT_EQ(out.reduced.bounds[0].x, 0.0);
  EXPECT_EQ(out.reduced.bounds[0].y, 3.0);
  EXPECT_EQ(out.device.postsolve.row_new_to_old, (std::vector<int>{1, 2}));
}

TEST(presolve_core, redundant_row_is_removed)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 + x1 <= 30;  x0 - x1 >= -5
  m.offsets = {0, 2, 4};
  m.indices = {0, 1, 0, 1};
  m.values  = {1, 1, 1, -1};
  m.row_lo  = {-inf, -5};
  m.row_hi  = {30, inf};
  m.lb      = {0, 0};
  m.ub      = {10, 10};
  m.cost    = {1, 1};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  EXPECT_EQ(out.device.stats.rows_redundant, 1);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.nnz, 2);
  EXPECT_EQ(out.reduced.row_lo[0], -5.0);
}

TEST(presolve_core, fixed_column_moves_into_the_sides)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 = 2;  x0 + x1 + x2 <= 5
  m.offsets = {0, 1, 4};
  m.indices = {0, 0, 1, 2};
  m.values  = {1, 1, 1, 1};
  m.row_lo  = {2, -inf};
  m.row_hi  = {2, 5};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 10};
  m.cost    = {3, 1, 1};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  EXPECT_EQ(out.device.stats.rows_singleton, 1);
  EXPECT_EQ(out.device.stats.cols_fixed, 1);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.nnz, 2);
  EXPECT_EQ(out.reduced.row_hi[0], 3.0);
  EXPECT_EQ(out.reduced.offset, 6.0);

  const auto full = out.device.postsolve.restore_primal({1.5, 0.5});
  EXPECT_EQ(full, (std::vector<double>{2.0, 1.5, 0.5}));
  EXPECT_EQ(out.device.postsolve.crush_primal(full), (std::vector<double>{1.5, 0.5}));
}

TEST(presolve_core, chain_resolves_over_rounds)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 = 1;  x0 + x1 = 3;  x1 + x2 + x3 <= 10
  m.offsets = {0, 1, 3, 6};
  m.indices = {0, 0, 1, 1, 2, 3};
  m.values  = {1, 1, 1, 1, 1, 1};
  m.row_lo  = {1, 3, -inf};
  m.row_hi  = {1, 3, 10};
  m.lb      = {0, 0, 0, 0};
  m.ub      = {10, 10, 10, 10};
  m.cost    = {1, 1, 1, 1};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  EXPECT_EQ(out.device.stats.rounds, 3);
  EXPECT_EQ(out.device.stats.cols_fixed, 2);
  EXPECT_EQ(out.device.postsolve.layers.size(), (size_t)4);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.row_hi[0], 8.0);
  EXPECT_EQ(out.reduced.offset, 3.0);
  EXPECT_EQ(out.device.postsolve.restore_primal({4.0, 0.0}),
            (std::vector<double>{1.0, 2.0, 4.0, 0.0}));
}

TEST(presolve_core, infeasible_row_is_reported)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 >= 5 with x0 in [0, 3];  x0 + x1 <= 4
  m.offsets = {0, 1, 3};
  m.indices = {0, 0, 1};
  m.values  = {1, 1, 1};
  m.row_lo  = {5, -inf};
  m.row_hi  = {inf, 4};
  m.lb      = {0, 0};
  m.ub      = {3, 3};
  m.cost    = {1, 1};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  EXPECT_EQ((int)out.device.status, (int)psc::status_t::INFEASIBLE);
  EXPECT_EQ(out.device.stats.infeasible_row, 0);
}

TEST(presolve_core, integer_bound_is_rounded)
{
  const raft::handle_t handle{};
  small_model_t m;
  // 2 x0 <= 5 with x0 integer;  x0 + x1 >= 1
  m.offsets = {0, 1, 3};
  m.indices = {0, 0, 1};
  m.values  = {2, 1, 1};
  m.row_lo  = {-inf, 1};
  m.row_hi  = {5, inf};
  m.lb      = {0, 0};
  m.ub      = {10, 1};
  m.cost    = {1, 1};
  m.types   = {var_t::INTEGER, var_t::CONTINUOUS};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  EXPECT_EQ(out.device.stats.rows_singleton, 1);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.bounds[0].y, 2.0);
}

TEST(presolve_core, free_column_is_not_fixed)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 free below, x1 free above, x2 free;  x0 + x1 + x2 = 1
  m.offsets = {0, 3};
  m.indices = {0, 1, 2};
  m.values  = {1, 1, 1};
  m.row_lo  = {1};
  m.row_hi  = {1};
  m.lb      = {-inf, 0, -inf};
  m.ub      = {5, inf, inf};
  m.cost    = {1, 1, 1};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  EXPECT_EQ(out.device.stats.cols_fixed, 0);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.n_cols, 3);
}

TEST(presolve_core, doubleton_equation_substitutes_a_column)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 + 2 x1 = 4;  x0 + x1 + x2 <= 8;  x1 - x2 >= -3
  m.offsets = {0, 2, 5, 7};
  m.indices = {0, 1, 0, 1, 2, 1, 2};
  m.values  = {1, 2, 1, 1, 1, 1, -1};
  m.row_lo  = {4, -inf, -3};
  m.row_hi  = {4, 8, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 10};
  m.cost    = {1, 2, 3};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  // x0 = 4 - 2 x1 leaves: x1 in [0, 2], cost of x1 becomes 0, the offset 4,
  // the second row -x1 + x2 <= 4.
  EXPECT_EQ(out.device.stats.substitutions, 1);
  EXPECT_EQ(out.device.stats.rebuilds, 1);
  EXPECT_EQ(out.reduced.n_rows, 2);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.nnz, 4);
  EXPECT_EQ(out.reduced.bounds[0].x, 0.0);
  EXPECT_EQ(out.reduced.bounds[0].y, 2.0);
  EXPECT_EQ(out.reduced.cost, (std::vector<double>{0.0, 3.0}));
  EXPECT_EQ(out.reduced.offset, 4.0);
  EXPECT_EQ(out.reduced.coefficients, (std::vector<double>{-1.0, 1.0, 1.0, -1.0}));
  EXPECT_EQ(out.reduced.row_hi[0], 4.0);
  EXPECT_EQ(out.reduced.row_lo[1], -3.0);
  EXPECT_EQ(out.device.postsolve.restore_primal({1.5, 2.0}), (std::vector<double>{1.0, 1.5, 2.0}));
}

TEST(presolve_core, doubleton_chain_ends_in_one_column)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 = x1;  x1 = x2;  x2 = x3;  x0 + x1 + x2 + x3 <= 20
  m.offsets = {0, 2, 4, 6, 10};
  m.indices = {0, 1, 1, 2, 2, 3, 0, 1, 2, 3};
  m.values  = {1, -1, 1, -1, 1, -1, 1, 1, 1, 1};
  m.row_lo  = {0, 0, 0, -inf};
  m.row_hi  = {0, 0, 0, 20};
  m.lb      = {0, 0, 0, 0};
  m.ub      = {10, 10, 10, 7};
  m.cost    = {1, 1, 1, 1};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  // One column is left, the last row is 4 z <= 20 and becomes its bound.
  EXPECT_EQ(out.device.stats.substitutions, 3);
  EXPECT_EQ(out.reduced.n_rows, 0);
  EXPECT_EQ(out.reduced.n_cols, 1);
  EXPECT_EQ(out.reduced.bounds[0].x, 0.0);
  EXPECT_EQ(out.reduced.bounds[0].y, 5.0);
  EXPECT_EQ(out.reduced.cost, (std::vector<double>{4.0}));
  EXPECT_EQ(out.device.postsolve.restore_primal({5.0}), (std::vector<double>{5.0, 5.0, 5.0, 5.0}));
}

TEST(presolve_core, integer_column_leaves_only_with_an_integer_ratio)
{
  const raft::handle_t handle{};
  small_model_t m;
  // 2 x0 + x1 = 5;  x0 + x1 + x2 <= 9;  x0 - x2 >= -4, all integer
  m.offsets = {0, 2, 5, 7};
  m.indices = {0, 1, 0, 1, 2, 0, 2};
  m.values  = {2, 1, 1, 1, 1, 1, -1};
  m.row_lo  = {5, -inf, -4};
  m.row_hi  = {5, 9, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 10};
  m.cost    = {1, 1, 1};
  m.types   = {var_t::INTEGER, var_t::INTEGER, var_t::INTEGER};
  auto out  = run_both(make_problem(&handle, m), without_merges());

  // Only x1 = 5 - 2 x0 keeps the column that leaves integer.
  EXPECT_EQ(out.device.stats.substitutions, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.device.postsolve.col_new_to_old, (std::vector<int>{0, 2}));
  EXPECT_EQ(out.device.postsolve.restore_primal({2.0, 0.0}), (std::vector<double>{2.0, 1.0, 0.0}));

  // 2 x0 + 3 x1 = 7 has no such column.
  m.values[1] = 3;
  m.row_lo[0] = 7;
  m.row_hi[0] = 7;
  auto none   = run_both(make_problem(&handle, m), without_merges());
  EXPECT_EQ(none.device.stats.substitutions, 0);
  EXPECT_EQ(none.reduced.n_cols, 3);
}

// The merge of duplicate columns without the rules that rest on the objective.
static psc::options_t merges_only()
{
  psc::options_t options;
  options.dual_fixing   = false;
  options.slack_columns = false;
  options.forcing_rows  = false;
  return options;
}

TEST(presolve_core, duplicate_columns_become_one_new_column)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 + 2 x1 + x2 <= 10;  3 x0 + 6 x1 - x2 >= -5: the column of x1 is twice the column of x0
  m.offsets = {0, 3, 6};
  m.indices = {0, 1, 2, 0, 1, 2};
  m.values  = {1, 2, 1, 3, 6, -1};
  m.row_lo  = {-inf, -5};
  m.row_hi  = {10, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {4, 3, 10};
  m.cost    = {1, 2, 1};
  auto out  = run_both(make_problem(&handle, m), merges_only());

  // z = x0 + 2 x1 in [0, 10] is added as column 3 and takes the entries and the cost of x0.
  EXPECT_EQ(out.device.stats.merges, 1);
  EXPECT_EQ(out.reduced.n_rows, 2);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.nnz, 4);
  EXPECT_EQ(out.device.postsolve.col_new_to_old, (std::vector<int>{2, 3}));
  EXPECT_EQ(out.reduced.coefficients, (std::vector<double>{1.0, 1.0, -1.0, 3.0}));
  EXPECT_EQ(out.reduced.bounds[1].x, 0.0);
  EXPECT_EQ(out.reduced.bounds[1].y, 10.0);
  EXPECT_EQ(out.reduced.cost, (std::vector<double>{1.0, 1.0}));
  EXPECT_EQ(out.device.postsolve.restore_primal({1.0, 7.0}), (std::vector<double>{4.0, 1.5, 1.0}));
  EXPECT_EQ(out.device.postsolve.crush_primal({4.0, 1.5, 1.0}), (std::vector<double>{1.0, 7.0}));

  // With another cost the columns are not duplicates.
  m.cost    = {1, 3, 1};
  auto none = run_both(make_problem(&handle, m), merges_only());
  EXPECT_EQ(none.device.stats.merges, 0);
  EXPECT_EQ(none.reduced.n_cols, 3);
}

TEST(presolve_core, integer_duplicates_merge_only_with_factor_one)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 + x1 + x2 <= 4;  x0 + x1 - x2 >= -3, x0 and x1 binary, x2 integer
  m.offsets = {0, 3, 6};
  m.indices = {0, 1, 2, 0, 1, 2};
  m.values  = {1, 1, 1, 1, 1, -1};
  m.row_lo  = {-inf, -3};
  m.row_hi  = {4, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {1, 1, 5};
  m.cost    = {2, 2, 1};
  m.types   = {var_t::INTEGER, var_t::INTEGER, var_t::INTEGER};
  auto out  = run_both(make_problem(&handle, m), merges_only());

  EXPECT_EQ(out.device.stats.merges, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.bounds[1].x, 0.0);
  EXPECT_EQ(out.reduced.bounds[1].y, 2.0);
  EXPECT_EQ(out.device.postsolve.restore_primal({1.0, 2.0}), (std::vector<double>{1.0, 1.0, 1.0}));

  // x1 with twice the entries and the cost: the merged column would have holes.
  m.values  = {1, 2, 1, 1, 2, -1};
  m.cost    = {2, 4, 1};
  auto none = run_both(make_problem(&handle, m), merges_only());
  EXPECT_EQ(none.device.stats.merges, 0);
  EXPECT_EQ(none.reduced.n_cols, 3);
}

// The dual postsolve on small LPs whose reduced solutions are known by hand.
static psc::options_t with_duals(bool merges)
{
  psc::options_t options;
  options.dual_postsolve    = true;
  options.duplicate_columns = merges;
  options.dual_fixing       = false;
  options.slack_columns     = false;
  options.forcing_rows      = false;
  options.dominated_columns = false;
  return options;
}

// The LP rules that rest on the objective, with the dual postsolve.
static psc::options_t lp_rules()
{
  psc::options_t options;
  options.dual_postsolve       = true;
  options.duplicate_columns    = false;
  options.forcing_rows         = false;
  options.costed_slack_columns = true;
  options.dominated_columns    = false;
  options.pair_merges          = false;
  return options;
}

TEST(presolve_core, forcing_row_fixes_its_columns)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min -x0 + 2 x1 + x2 + x3 + 1.5 x4;  x0 + x1 <= 0;  x0 + x2 >= 1;  x3 + x4 >= 2
  m.offsets            = {0, 2, 4, 6};
  m.indices            = {0, 1, 0, 2, 3, 4};
  m.values             = {1, 1, 1, 1, 1, 1};
  m.row_lo             = {-inf, 1, 2};
  m.row_hi             = {0, inf, inf};
  m.lb                 = {0, 0, 0, 0, 0};
  m.ub                 = {5, 5, 10, 10, 10};
  m.cost               = {-1, 2, 1, 1, 1.5};
  auto options         = lp_rules();
  options.forcing_rows = true;
  auto out             = run_both(make_problem(&handle, m), options);

  // The first row holds only with x0 = x1 = 0. Then the second row is x2 >= 1, and x2 goes to
  // that bound. The third row stays.
  EXPECT_EQ(out.device.stats.rows_forcing, 1);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.offset, 1.0);
  // Reduced: x3 = 2, x4 = 0, the row at its lower side with dual 1. In the original, x2 = 1 is
  // inside its bounds, so the second row has dual 1; x0 at its lower bound then needs the
  // first row's dual to be -2 at least.
  const auto r = out.device.postsolve.restore({2.0, 0.0}, {1.0}, {0.0, 0.5});
  EXPECT_EQ(r.x, (std::vector<double>{0.0, 0.0, 1.0, 2.0, 0.0}));
  EXPECT_EQ(r.y, (std::vector<double>{-2.0, 1.0, 1.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 4.0, 0.0, 0.0, 0.5}));
}

TEST(presolve_core, column_without_a_lock_is_fixed_by_the_objective)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min 2 x0 - x1 + 3 x2 + x3;  x0 + x1 + x2 <= 10;  x0 + x1 >= 2;  x3 has no entry
  m.offsets = {0, 3, 5};
  m.indices = {0, 1, 2, 0, 1};
  m.values  = {1, 1, 1, 1, 1};
  m.row_lo  = {-inf, 2};
  m.row_hi  = {10, inf};
  m.lb      = {1, 0, 0, 2};
  m.ub      = {8, 6, 5, 9};
  m.cost    = {2, -1, 3, 1};
  auto out  = run_both(make_problem(&handle, m), lp_rules());

  // x2 can only be stopped from going up and costs, x3 is in no row: both go to their lower
  // bound. x0 and x1 are held from both sides.
  EXPECT_EQ(out.device.stats.cols_dual_fixed, 2);
  EXPECT_EQ(out.reduced.n_rows, 2);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.offset, 2.0);
  // Reduced: x0 = 1 and x1 = 6 at their bounds, no row active.
  const auto r = out.device.postsolve.restore({1.0, 6.0}, {0.0, 0.0}, {2.0, -1.0});
  EXPECT_EQ(r.x, (std::vector<double>{1.0, 6.0, 0.0, 2.0}));
  EXPECT_EQ(r.y, (std::vector<double>{0.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{2.0, -1.0, 3.0, 1.0}));

  // A column that costs, is free below and that nothing stops from going down.
  m.lb[2]        = -inf;
  auto unbounded = run_both(make_problem(&handle, m), lp_rules());
  EXPECT_EQ((int)unbounded.device.status, (int)psc::status_t::UNBOUNDED_OR_INFEASIBLE);
}

TEST(presolve_core, slack_column_leaves_an_equation)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min x0 + 2 x1 + 0.5 s;  x0 + x1 + s = 6;  x0 - x1 >= -2;  s in [0, 4]
  m.offsets = {0, 3, 5};
  m.indices = {0, 1, 2, 0, 1};
  m.values  = {1, 1, 1, 1, -1};
  m.row_lo  = {6, -2};
  m.row_hi  = {6, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 4};
  m.cost    = {1, 2, 0.5};
  auto out  = run_both(make_problem(&handle, m), lp_rules());

  // s = 6 - x0 - x1 leaves: the row becomes 2 <= x0 + x1 <= 6, the cost 0.5 x0 + 1.5 x1 + 3.
  EXPECT_EQ(out.device.stats.slack_columns, 1);
  EXPECT_EQ(out.reduced.n_rows, 2);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.row_lo[0], 2.0);
  EXPECT_EQ(out.reduced.row_hi[0], 6.0);
  EXPECT_EQ(out.reduced.cost, (std::vector<double>{0.5, 1.5}));
  EXPECT_EQ(out.reduced.offset, 3.0);
  // Reduced: x0 = 2, x1 = 0 at its bound with reduced cost 1, the first row at its lower side
  // with dual 0.5.
  const auto r = out.device.postsolve.restore({2.0, 0.0}, {0.5, 0.0}, {0.0, 1.0});
  EXPECT_EQ(r.x, (std::vector<double>{2.0, 0.0, 4.0}));
  EXPECT_EQ(r.y, (std::vector<double>{1.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 1.0, -0.5}));
  EXPECT_EQ(out.device.postsolve.restore_primal({2.0, 0.0}), (std::vector<double>{2.0, 0.0, 4.0}));
}

TEST(presolve_core, free_slack_leaves_a_ranged_row)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min x0 + 2 x1;  3 <= x0 + x1 + s <= 5;  x0 - x1 >= -2;  s in [0, 2] without cost
  m.offsets = {0, 3, 5};
  m.indices = {0, 1, 2, 0, 1};
  m.values  = {1, 1, 1, 1, -1};
  m.row_lo  = {3, -2};
  m.row_hi  = {5, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 2};
  m.cost    = {1, 2, 0};
  auto out  = run_both(make_problem(&handle, m), lp_rules());

  EXPECT_EQ(out.device.stats.slack_columns, 1);
  EXPECT_EQ(out.reduced.row_lo[0], 1.0);
  EXPECT_EQ(out.reduced.row_hi[0], 5.0);
  // Reduced: x0 = 1, x1 = 0, the first row at its lower side with dual 1. The slack then sits
  // at its upper bound.
  const auto r = out.device.postsolve.restore({1.0, 0.0}, {1.0, 0.0}, {0.0, 1.0});
  EXPECT_EQ(r.x, (std::vector<double>{1.0, 0.0, 2.0}));
  EXPECT_EQ(r.y, (std::vector<double>{1.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 1.0, -1.0}));
}

TEST(presolve_core, free_column_with_a_cost_makes_its_row_an_equation)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min 5 x0 + 6 x1 + 3 t;  x0 + x1 + t >= 4;  -2 <= x0 - x1 <= 2;  t free
  m.offsets = {0, 3, 5};
  m.indices = {0, 1, 2, 0, 1};
  m.values  = {1, 1, 1, 1, -1};
  m.row_lo  = {4, -2};
  m.row_hi  = {inf, 2};
  m.lb      = {0, 0, -inf};
  m.ub      = {10, 10, inf};
  m.cost    = {5, 6, 3};
  auto out  = run_both(make_problem(&handle, m), lp_rules());

  // t costs and only the first row holds it up, so t = 4 - x0 - x1 and the row leaves: the
  // cost becomes 2 x0 + 3 x1 + 12.
  EXPECT_EQ(out.device.stats.slack_columns, 1);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.cost, (std::vector<double>{2.0, 3.0}));
  EXPECT_EQ(out.reduced.offset, 12.0);
  // Reduced: x0 = x1 = 0 at their lower bounds, the row not active.
  const auto r = out.device.postsolve.restore({0.0, 0.0}, {0.0}, {2.0, 3.0});
  EXPECT_EQ(r.x, (std::vector<double>{0.0, 0.0, 4.0}));
  EXPECT_EQ(r.y, (std::vector<double>{3.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{2.0, 3.0, 0.0}));
}

TEST(presolve_core, penalty_column_whose_bound_the_row_implies)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min 2 x0 + 3 x1 + 4 s;  x0 + x1 + s >= 12;  -2 <= x0 - x1 <= 2;  x0, x1 in [0, 5], s >= 0
  m.offsets = {0, 3, 5};
  m.indices = {0, 1, 2, 0, 1};
  m.values  = {1, 1, 1, 1, -1};
  m.row_lo  = {12, -2};
  m.row_hi  = {inf, 2};
  m.lb      = {0, 0, 0};
  m.ub      = {5, 5, inf};
  m.cost    = {2, 3, 4};
  auto out  = run_both(make_problem(&handle, m), lp_rules());

  // x0 + x1 <= 10, so s >= 2 whatever the others do: its bound s >= 0 never holds, and with
  // its cost s = 12 - x0 - x1. The row leaves, the cost becomes -2 x0 - x1 + 48.
  EXPECT_EQ(out.device.stats.slack_columns, 1);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.cost, (std::vector<double>{-2.0, -1.0}));
  EXPECT_EQ(out.reduced.offset, 48.0);
  // Reduced: x0 = x1 = 5 at their upper bounds, the row not active.
  const auto r = out.device.postsolve.restore({5.0, 5.0}, {0.0}, {-2.0, -1.0});
  EXPECT_EQ(r.x, (std::vector<double>{5.0, 5.0, 2.0}));
  EXPECT_EQ(r.y, (std::vector<double>{4.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{-2.0, -1.0, 0.0}));

  // With x0, x1 in [0, 7] the others can reach 14 > 12: the bound s >= 0 can hold, and the
  // column stays.
  m.ub      = {7, 7, inf};
  auto kept = run_both(make_problem(&handle, m), lp_rules());
  EXPECT_EQ(kept.device.stats.slack_columns, 0);
  EXPECT_EQ(kept.reduced.n_cols, 3);
}

TEST(presolve_core, free_column_without_a_cost_takes_its_rows_along)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min x0 + 2 x1;  x0 + x1 >= 4;  z - x0 >= 0;  z + x1 >= 3;  x0, x1 in [0, 10], z >= 0
  m.offsets = {0, 2, 4, 6};
  m.indices = {0, 1, 0, 2, 1, 2};
  m.values  = {1, 1, -1, 1, 1, 1};
  m.row_lo  = {4, 0, 3};
  m.row_hi  = {inf, inf, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, inf};
  m.cost    = {1, 2, 0};
  auto out  = run_both(make_problem(&handle, m), lp_rules());

  // z costs nothing and nothing stops it from growing, so its two rows hold for a large z.
  EXPECT_EQ(out.device.stats.rows_ray, 2);
  EXPECT_EQ(out.reduced.n_rows, 1);
  EXPECT_EQ(out.reduced.n_cols, 2);
  // Reduced: x0 = 4, x1 = 0, row dual 1. z = max(0, x0, 3 - x1) = 4.
  const auto r = out.device.postsolve.restore({4.0, 0.0}, {1.0}, {0.0, 1.0});
  EXPECT_EQ(r.x, (std::vector<double>{4.0, 0.0, 4.0}));
  EXPECT_EQ(r.y, (std::vector<double>{1.0, 0.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 1.0, 0.0}));
  EXPECT_EQ(out.device.postsolve.restore_primal({4.0, 0.0}), (std::vector<double>{4.0, 0.0, 4.0}));
}

TEST(presolve_core, column_that_costs_more_than_its_rows_pay)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min x0 + x1 + 3 x2;  x0 + x2 >= 1;  x1 + x2 >= 1;  x >= 0
  m.offsets                 = {0, 2, 4};
  m.indices                 = {0, 2, 1, 2};
  m.values                  = {1, 1, 1, 1};
  m.row_lo                  = {1, 1};
  m.row_hi                  = {inf, inf};
  m.lb                      = {0, 0, 0};
  m.ub                      = {inf, inf, inf};
  m.cost                    = {1, 1, 3};
  auto options              = lp_rules();
  options.dominated_columns = true;
  auto out                  = run_both(make_problem(&handle, m), options);

  // Each row can be covered for 1, by x0 or by x1, so x2 would have to cost less than 2 to
  // be worth anything: it stays at 0. The rows are then bounds, and the rest follows.
  EXPECT_EQ(out.device.stats.cols_dominated, 1);
  EXPECT_EQ(out.reduced.n_cols, 0);
  const auto r = out.device.postsolve.restore({}, {}, {});
  EXPECT_EQ(r.x, (std::vector<double>{1.0, 1.0, 0.0}));
  EXPECT_EQ(r.y, (std::vector<double>{1.0, 1.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 0.0, 1.0}));

  // At a cost of 1.5 it can pay for itself and stays.
  m.cost    = {1, 1, 1.5};
  auto kept = run_both(make_problem(&handle, m), options);
  EXPECT_EQ(kept.device.stats.cols_dominated, 0);
  EXPECT_EQ(kept.reduced.n_cols, 3);
}

TEST(presolve_core, equation_sets_two_pairs_of_columns_equal)
{
  const raft::handle_t handle{};
  small_model_t m;
  // Columns p1 q1 p2 q2 x. min p1 + q1 + 2 p2 + 2 q2 + x;
  // (p1 - q1) - (p2 - q2) = 0;  (p1 - q1) + x = 3;  (p2 - q2) - x >= -10;  x in [0, 1]
  m.offsets                 = {0, 4, 7, 10};
  m.indices                 = {0, 1, 2, 3, 0, 1, 4, 2, 3, 4};
  m.values                  = {1, -1, -1, 1, 1, -1, 1, 1, -1, -1};
  m.row_lo                  = {0, 3, -10};
  m.row_hi                  = {0, 3, inf};
  m.lb                      = {0, 0, 0, 0, 0};
  m.ub                      = {inf, inf, inf, inf, 1};
  m.cost                    = {1, 1, 2, 2, 1};
  auto options              = with_duals(false);
  options.pair_merges       = true;
  options.dual_fixing       = true;
  options.dominated_columns = false;
  auto out                  = run_both(make_problem(&handle, m), options);

  // Both pairs stand for the same difference, so p2 = p1 and q2 = q1: the second pair and
  // the first row leave, and the first pair costs 3 each.
  EXPECT_EQ(out.device.stats.pair_merges, 1);
  ASSERT_EQ(out.reduced.n_rows, 2);
  ASSERT_EQ(out.reduced.n_cols, 3);
  EXPECT_EQ(out.reduced.cost, (std::vector<double>{3.0, 3.0, 1.0}));
  // Reduced: p1 = 2, q1 = 0, x = 1 at its upper bound; the equation has dual 3.
  const auto r = out.device.postsolve.restore({2.0, 0.0, 1.0}, {3.0, 0.0}, {0.0, 6.0, -2.0});
  EXPECT_EQ(r.x, (std::vector<double>{2.0, 0.0, 2.0, 0.0, 1.0}));
  EXPECT_EQ(r.y, (std::vector<double>{-2.0, 3.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 2.0, 0.0, 4.0, -2.0}));
  EXPECT_EQ(out.device.postsolve.restore_primal({2.0, 0.0, 1.0}),
            (std::vector<double>{2.0, 0.0, 2.0, 0.0, 1.0}));
}

TEST(presolve_core, two_rows_hold_a_column_above_an_absolute_value)
{
  const raft::handle_t handle{};
  small_model_t m;
  // Columns t f x1 x2. min t - 2 x1 - 3 x2;
  // t - f >= 0;  t + f >= 0;  f - x1 - x2 = -1;  t >= 0, f free, x1 in [0, 2], x2 in [0, 1]
  m.offsets    = {0, 2, 4, 7};
  m.indices    = {0, 1, 0, 1, 1, 2, 3};
  m.values     = {1, -1, 1, 1, 1, -1, -1};
  m.row_lo     = {0, 0, -1};
  m.row_hi     = {inf, inf, -1};
  m.lb         = {0, -inf, 0, 0};
  m.ub         = {inf, inf, 2, 1};
  m.cost       = {1, 0, -2, -3};
  auto options = with_duals(false);
  auto out     = run_both(make_problem(&handle, m), options);

  // One of the two rows takes the place of f, then the other takes the place of t: both rows
  // leave, and the two columns hold t - f and t + f, neither below zero, at half the cost of t.
  EXPECT_EQ(out.device.stats.row_slacks, 2);
  ASSERT_EQ(out.reduced.n_rows, 1);
  ASSERT_EQ(out.reduced.n_cols, 4);
  ASSERT_EQ(out.reduced.nnz, 4);
  EXPECT_EQ(out.reduced.cost, (std::vector<double>{0.5, 0.5, -2.0, -3.0}));
  EXPECT_EQ(out.reduced.bounds[0].x, 0.0);
  EXPECT_EQ(out.reduced.bounds[0].y, inf);
  EXPECT_EQ(out.reduced.bounds[1].x, 0.0);
  EXPECT_EQ(out.reduced.bounds[1].y, inf);
  // The equation is now (t + f) / 2 - (t - f) / 2 - x1 - x2 = -1. Which of the two columns
  // holds t + f depends on the row that went first.
  double entry[4] = {0, 0, 0, 0};
  for (int k = 0; k < 4; ++k) {
    entry[out.reduced.variables[k]] = out.reduced.coefficients[k];
  }
  EXPECT_EQ(entry[0] + entry[1], 0.0);
  EXPECT_EQ(std::abs(entry[0]), 0.5);
  const int sum = entry[0] > 0 ? 0 : 1;
  // At the optimum x1 = 2, x2 = 1, f = t = 2: t + f = 4 and t - f = 0, the equation has the
  // dual 1, and the column of t - f has the reduced cost 1.
  std::vector<double> x_red = {0.0, 0.0, 2.0, 1.0};
  std::vector<double> d_red = {1.0, 1.0, -1.0, -2.0};
  x_red[sum]                = 4.0;
  d_red[sum]                = 0.0;
  const auto r              = out.device.postsolve.restore(x_red, {1.0}, d_red);
  EXPECT_EQ(r.x, (std::vector<double>{2.0, 2.0, 2.0, 1.0}));
  EXPECT_EQ(r.y, (std::vector<double>{1.0, 0.0, 1.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 0.0, -1.0, -2.0}));
  EXPECT_EQ(out.device.postsolve.restore_primal(x_red), (std::vector<double>{2.0, 2.0, 2.0, 1.0}));
  EXPECT_EQ(out.device.postsolve.crush_primal({2.0, 2.0, 2.0, 1.0}), x_red);

  // With an upper bound on t the rows do not give its bounds, so only f is written again.
  m.ub      = {5, inf, 2, 1};
  auto kept = run_both(make_problem(&handle, m), options);
  EXPECT_EQ(kept.device.stats.row_slacks, 1);
  EXPECT_EQ(kept.reduced.n_rows, 2);
}

TEST(presolve_core, an_equation_goes_before_a_row_that_would_become_a_column)
{
  const raft::handle_t handle{};
  small_model_t m;
  // 16 blocks of columns x y z: min x;  x - y = 0;  x + z >= 0;  y + z <= 5;  x and y free,
  // z in [0, 3]. In the first round the equation and the two other rows are findings on x or y
  // and conflict. The equation must win in every block: had a row taken the place of x or y
  // first, the equation would have three entries and its column would stay.
  const int blocks = 16;
  std::vector<double> x_opt;
  m.offsets.push_back(0);
  for (int b = 0; b < blocks; ++b) {
    const int x = 3 * b;
    m.indices.insert(m.indices.end(), {x, x + 1, x, x + 2, x + 1, x + 2});
    m.values.insert(m.values.end(), {1, -1, 1, 1, 1, 1});
    for (int r = 0; r < 3; ++r) {
      m.offsets.push_back(m.offsets.back() + 2);
    }
    m.row_lo.insert(m.row_lo.end(), {0, 0, -inf});
    m.row_hi.insert(m.row_hi.end(), {0, inf, 5});
    m.lb.insert(m.lb.end(), {-inf, -inf, 0});
    m.ub.insert(m.ub.end(), {inf, inf, 3});
    m.cost.insert(m.cost.end(), {1, 0, 0});
    x_opt.insert(x_opt.end(), {-3.0, -3.0, 3.0});
  }
  auto out          = run_both(make_problem(&handle, m), with_duals(false));
  const auto& stats = out.device.stats;
  EXPECT_EQ(stats.substitutions - stats.pair_merges - stats.row_slacks, blocks);
  const auto x_red = out.device.postsolve.crush_primal(x_opt);
  EXPECT_EQ((int)x_red.size(), out.reduced.n_cols);
  EXPECT_EQ(out.device.postsolve.restore_primal(x_red), x_opt);
}

TEST(presolve_core, lp_path_moves_positive_lower_bounds_to_zero)
{
  const raft::handle_t handle{};
  auto stream = handle.get_stream();
  small_model_t m;
  // min x0 + x1 + x2;  x0 + 2 x1 + x2 in [1, 20];  x0 - x1 + 3 x2 in [0, 12];
  // x0 in [2, 10], x1 in [-3, 4], x2 in [0, 5]. The rules are off, so only the bounds move.
  m.offsets = {0, 3, 6};
  m.indices = {0, 1, 2, 0, 1, 2};
  m.values  = {1, 2, 1, 1, -1, 3};
  m.row_lo  = {1, 0};
  m.row_hi  = {20, 12};
  m.lb      = {2, -3, 0};
  m.ub      = {10, 4, 5};
  m.cost    = {1, 1, 1};
  psc::options_t options;
  options.lp_fold             = false;
  options.parallel_rows       = false;
  options.dual_fixing         = false;
  options.slack_columns       = false;
  options.ray_columns         = false;
  options.forcing_rows        = false;
  options.dominated_columns   = false;
  options.duplicate_columns   = false;
  options.pair_merges         = false;
  options.doubleton_equations = false;
  const auto op               = make_problem(&handle, m);
  const auto pre              = psc::presolve_lp(op, options);
  ASSERT_EQ((int)pre.status, (int)psc::status_t::OK);
  ASSERT_EQ(pre.reduced->get_n_variables(), 3);
  ASSERT_EQ(pre.reduced->get_n_constraints(), 2);

  // x0 starts at its lower bound 2 and is moved there; x1 has zero inside its bounds and stays.
  EXPECT_EQ(pre.n_shifted, 1);
  EXPECT_EQ(cuopt::host_copy(pre.reduced->get_variable_lower_bounds(), stream),
            (std::vector<double>{0.0, -3.0, 0.0}));
  EXPECT_EQ(cuopt::host_copy(pre.reduced->get_variable_upper_bounds(), stream),
            (std::vector<double>{8.0, 4.0, 5.0}));
  EXPECT_EQ(cuopt::host_copy(pre.reduced->get_constraint_lower_bounds(), stream),
            (std::vector<double>{-1.0, -2.0}));
  EXPECT_EQ(cuopt::host_copy(pre.reduced->get_constraint_upper_bounds(), stream),
            (std::vector<double>{18.0, 10.0}));
  EXPECT_EQ(pre.reduced->get_objective_offset(), 2.0);

  const std::vector<double> x_red = {1.0, 0.5, 0.25};
  const std::vector<double> y_red = {0.0, 0.0};
  const std::vector<double> d_red = {1.0, 1.0, 1.0};
  rmm::device_uvector<double> px(3, stream);
  rmm::device_uvector<double> py(2, stream);
  rmm::device_uvector<double> pd(3, stream);
  raft::copy(px.data(), x_red.data(), 3, stream);
  raft::copy(py.data(), y_red.data(), 2, stream);
  raft::copy(pd.data(), d_red.data(), 3, stream);
  psc::undo_lp(pre, px, py, pd, stream);
  EXPECT_EQ(cuopt::host_copy(px, stream), (std::vector<double>{3.0, 0.5, 0.25}));
  EXPECT_EQ(cuopt::host_copy(py, stream), y_red);
  EXPECT_EQ(cuopt::host_copy(pd, stream), d_red);
}

TEST(presolve_core, long_rows_are_walked_in_pieces)
{
  const raft::handle_t handle{};
  small_model_t m;
  // 6000 columns in [0, 1], cost 1 + j % 3. Two rows over all of them, long enough to be cut:
  // sum x_j <= 7000 (never binds), sum (1 + j % 7) x_j >= 3. Then x_0 = 1 and x_1 - x_2 = 0.
  const int n = 6000;
  m.offsets   = {0, n, 2 * n, 2 * n + 1, 2 * n + 3};
  for (int row = 0; row < 2; ++row) {
    for (int j = 0; j < n; ++j) {
      m.indices.push_back(j);
      m.values.push_back(row == 0 ? 1.0 : 1.0 + j % 7);
    }
  }
  m.indices.insert(m.indices.end(), {0, 1, 2});
  m.values.insert(m.values.end(), {1.0, 1.0, -1.0});
  m.row_lo = {-inf, 3, 1, 0};
  m.row_hi = {7000, inf, 1, 0};
  m.lb.assign(n, 0.0);
  m.ub.assign(n, 1.0);
  for (int j = 0; j < n; ++j) {
    m.cost.push_back(1.0 + j % 3);
  }
  auto out = run_both(make_problem(&handle, m), with_duals(false));

  // The first row leaves, x_0 goes with its value, and one of x_1, x_2 is written in the
  // other: one row of 5998 entries stays, on both executors with the same bits.
  EXPECT_EQ(out.device.stats.rows_redundant, 1);
  EXPECT_EQ(out.device.stats.rows_singleton, 1);
  EXPECT_EQ(out.device.stats.substitutions, 1);
  ASSERT_EQ(out.reduced.n_rows, 1);
  ASSERT_EQ(out.reduced.n_cols, n - 2);
  ASSERT_EQ(out.reduced.nnz, n - 2);
  EXPECT_EQ(out.reduced.row_lo[0], 2.0);
  double entries = 0;
  for (double a : out.reduced.coefficients) {
    entries += a;
  }
  double expected = 0;
  for (int j = 1; j < n; ++j) {
    expected += 1.0 + j % 7;
  }
  EXPECT_EQ(entries, expected);
  for (int k = 0; k + 1 < out.reduced.nnz; ++k) {
    EXPECT_LT(out.reduced.variables[k], out.reduced.variables[k + 1]);
  }
  const auto full = out.device.postsolve.restore_primal(std::vector<double>(n - 2, 0.5));
  EXPECT_EQ(full[0], 1.0);
  EXPECT_EQ(full[1], 0.5);
  EXPECT_EQ(full[2], 0.5);
  EXPECT_EQ(full[n - 1], 0.5);
}

TEST(presolve_core, row_gives_its_columns_a_bound)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min -x0 - 2 x1;  x0 + x1 <= 4;  x0 + 3 x1 <= 20;  x0, x1 >= 0
  m.offsets                 = {0, 2, 4};
  m.indices                 = {0, 1, 0, 1};
  m.values                  = {1, 1, 1, 3};
  m.row_lo                  = {-inf, -inf};
  m.row_hi                  = {4, 20};
  m.lb                      = {0, 0};
  m.ub                      = {inf, inf};
  m.cost                    = {-1, -2};
  auto options              = with_duals(false);
  options.bound_propagation = true;
  auto out                  = run_both(make_problem(&handle, m), options);

  // The first row stops both columns at 4. With these bounds the second row reaches 16 at
  // most and leaves.
  EXPECT_EQ(out.device.stats.bounds_tightened, 2);
  EXPECT_EQ(out.device.stats.propagation_sweeps, 1);
  EXPECT_EQ(out.device.stats.rows_redundant, 1);
  ASSERT_EQ(out.reduced.n_rows, 1);
  ASSERT_EQ(out.reduced.n_cols, 2);
  EXPECT_EQ(out.reduced.bounds[0].x, 0.0);
  EXPECT_EQ(out.reduced.bounds[1].x, 0.0);
  EXPECT_NEAR(out.reduced.bounds[0].y, 4.0, 1e-12);
  EXPECT_NEAR(out.reduced.bounds[1].y, 4.0, 1e-12);
  EXPECT_GE(out.reduced.bounds[0].y, 4.0);
  EXPECT_GE(out.reduced.bounds[1].y, 4.0);
  // Reduced: x1 = 4 at its new upper bound with reduced cost -1, x0 = 0, row dual -1. The
  // bound is the first row, so the row takes the reduced cost and x0, which the row counted
  // at its lower bound, gets a reduced cost that points there.
  const auto r = out.device.postsolve.restore({0.0, 4.0}, {-1.0}, {0.0, -1.0});
  EXPECT_EQ(r.x, (std::vector<double>{0.0, 4.0}));
  EXPECT_EQ(r.y, (std::vector<double>{-2.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{1.0, 0.0}));
  // A reduced cost that points at the other bound stays with the column.
  const auto q = out.device.postsolve.restore({0.0, 4.0}, {-2.0}, {1.0, 0.0});
  EXPECT_EQ(q.y, (std::vector<double>{-2.0, 0.0}));
  EXPECT_EQ(q.d, (std::vector<double>{1.0, 0.0}));

  // Without the rule nothing changes.
  options.bound_propagation = false;
  auto none                 = run_both(make_problem(&handle, m), options);
  EXPECT_EQ(none.device.stats.bounds_tightened, 0);
  EXPECT_EQ(none.reduced.n_rows, 2);
}

TEST(presolve_core, dual_of_a_singleton_row)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min 2 x0 + x1;  x0 >= 2;  x0 + x1 >= 5
  m.offsets = {0, 1, 3};
  m.indices = {0, 0, 1};
  m.values  = {1, 1, 1};
  m.row_lo  = {2, 5};
  m.row_hi  = {inf, inf};
  m.lb      = {0, 0};
  m.ub      = {10, 10};
  m.cost    = {2, 1};
  auto out  = run_both(make_problem(&handle, m), with_duals(false));
  ASSERT_EQ(out.reduced.n_rows, 1);
  ASSERT_EQ(out.reduced.n_cols, 2);

  // Reduced: x0 = 2 at its new lower bound with reduced cost 1, x1 = 3, row dual 1.
  // The bound is the removed row, so the row takes the reduced cost.
  const auto r = out.device.postsolve.restore({2.0, 3.0}, {1.0}, {1.0, 0.0});
  EXPECT_EQ(r.x, (std::vector<double>{2.0, 3.0}));
  EXPECT_EQ(r.y, (std::vector<double>{1.0, 1.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 0.0}));
}

TEST(presolve_core, dual_of_a_fixed_column)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min 3 x0 + x1 + 2 x2;  x0 = 2;  x0 + x1 + x2 >= 6
  m.offsets = {0, 1, 4};
  m.indices = {0, 0, 1, 2};
  m.values  = {1, 1, 1, 1};
  m.row_lo  = {2, 6};
  m.row_hi  = {2, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 10};
  m.cost    = {3, 1, 2};
  auto out  = run_both(make_problem(&handle, m), with_duals(false));
  ASSERT_EQ(out.reduced.n_rows, 1);
  ASSERT_EQ(out.reduced.n_cols, 2);

  // Reduced: x1 = 4, x2 = 0 with reduced cost 1, row dual 1. The fixed column comes back
  // with reduced cost 3 - 1 = 2, which its equation then takes.
  const auto r = out.device.postsolve.restore({4.0, 0.0}, {1.0}, {0.0, 1.0});
  EXPECT_EQ(r.x, (std::vector<double>{2.0, 4.0, 0.0}));
  EXPECT_EQ(r.y, (std::vector<double>{2.0, 1.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 0.0, 1.0}));
}

TEST(presolve_core, dual_of_a_substitution)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min x0 + 2 x1 + 3 x2;  x0 + 2 x1 = 4;  x0 + x1 + x2 <= 8;  x1 - x2 >= -3
  m.offsets = {0, 2, 5, 7};
  m.indices = {0, 1, 0, 1, 2, 1, 2};
  m.values  = {1, 2, 1, 1, 1, 1, -1};
  m.row_lo  = {4, -inf, -3};
  m.row_hi  = {4, 8, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 10};
  m.cost    = {1, 2, 3};
  auto out  = run_both(make_problem(&handle, m), with_duals(false));
  ASSERT_EQ(out.device.stats.substitutions, 1);
  ASSERT_EQ(out.reduced.n_cols, 2);

  // Reduced: min 3 x2 with x1 = 1 inside its bounds, x2 = 0, no row active.
  // x0 gets reduced cost 0 and the equation the dual 1.
  const auto r = out.device.postsolve.restore({1.0, 0.0}, {0.0, 0.0}, {0.0, 3.0});
  EXPECT_EQ(r.x, (std::vector<double>{2.0, 1.0, 0.0}));
  EXPECT_EQ(r.y, (std::vector<double>{1.0, 0.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{0.0, 0.0, 3.0}));

  // With cost 0.5 on x1 the reduced cost of x1 is -1.5 and x1 sits at 2, the bound that
  // x0 >= 0 gave it. The reduced cost belongs to x0, which is at its own bound.
  m.cost       = {1, 0.5, 3};
  auto at_b    = run_both(make_problem(&handle, m), with_duals(false));
  const auto q = at_b.device.postsolve.restore({2.0, 0.0}, {0.0, 0.0}, {-1.5, 3.0});
  EXPECT_EQ(q.x, (std::vector<double>{0.0, 2.0, 0.0}));
  EXPECT_EQ(q.y, (std::vector<double>{0.25, 0.0, 0.0}));
  EXPECT_EQ(q.d, (std::vector<double>{0.75, 0.0, 3.0}));
}

TEST(presolve_core, dual_of_a_merged_column)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min x0 + 2 x1 + x2;  x0 + 2 x1 + x2 <= 10;  3 x0 + 6 x1 - x2 >= -5
  m.offsets = {0, 3, 6};
  m.indices = {0, 1, 2, 0, 1, 2};
  m.values  = {1, 2, 1, 3, 6, -1};
  m.row_lo  = {-inf, -5};
  m.row_hi  = {10, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {4, 3, 10};
  m.cost    = {1, 2, 1};
  auto out  = run_both(make_problem(&handle, m), with_duals(true));
  ASSERT_EQ(out.device.stats.merges, 1);

  // Reduced: x2 = 0 and z = 0, both at their lower bound with reduced cost 1, no row active.
  const auto r = out.device.postsolve.restore({0.0, 0.0}, {0.0, 0.0}, {1.0, 1.0});
  EXPECT_EQ(r.x, (std::vector<double>{0.0, 0.0, 0.0}));
  EXPECT_EQ(r.y, (std::vector<double>{0.0, 0.0}));
  EXPECT_EQ(r.d, (std::vector<double>{1.0, 2.0, 1.0}));
}

// How far a primal and dual point is from the optimality conditions of a minimisation
// problem with d = c - A^T y: the largest miss of that identity, and the complementarity gap,
// which is the sum over rows and columns of dual value times distance from the side or bound
// the sign of the dual points at. A dual that points at an infinite side counts in full.
struct dual_miss_t {
  double identity = 0;
  double gap      = 0;
};

static dual_miss_t dual_miss(const snapshot_t& s,
                             const std::vector<double>& x,
                             const std::vector<double>& y,
                             const std::vector<double>& d)
{
  dual_miss_t miss;
  std::vector<double> aty(s.n_cols, 0.0);
  for (int r = 0; r < s.n_rows; ++r) {
    double activity = 0;
    for (int k = s.offsets[r]; k < s.offsets[r + 1]; ++k) {
      activity += s.coefficients[k] * x[s.variables[k]];
      aty[s.variables[k]] += s.coefficients[k] * y[r];
    }
    const double side = y[r] > 0 ? s.row_lo[r] : s.row_hi[r];
    if (y[r] != 0) {
      miss.gap += std::isfinite(side) ? std::abs(y[r] * (activity - side)) : std::abs(y[r]);
    }
  }
  for (int j = 0; j < s.n_cols; ++j) {
    miss.identity      = std::max(miss.identity, std::abs(s.cost[j] - aty[j] - d[j]));
    const double bound = d[j] > 0 ? s.bounds[j].x : s.bounds[j].y;
    if (d[j] != 0) {
      miss.gap += std::isfinite(bound) ? std::abs(d[j] * (x[j] - bound)) : std::abs(d[j]);
    }
  }
  return miss;
}

static double seconds_since(std::chrono::steady_clock::time_point start)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The reduced problem as a minimisation problem of its own, without the objective offset.
static optimization_problem_t<int, double> to_lp(const raft::handle_t* handle, const snapshot_t& s)
{
  std::vector<double> lb(s.n_cols);
  std::vector<double> ub(s.n_cols);
  for (int j = 0; j < s.n_cols; ++j) {
    lb[j] = s.bounds[j].x;
    ub[j] = s.bounds[j].y;
  }
  optimization_problem_t<int, double> op(handle);
  op.set_csr_constraint_matrix(
    s.coefficients.data(), s.nnz, s.variables.data(), s.nnz, s.offsets.data(), s.n_rows + 1);
  op.set_constraint_lower_bounds(s.row_lo.data(), s.n_rows);
  op.set_constraint_upper_bounds(s.row_hi.data(), s.n_rows);
  op.set_variable_lower_bounds(lb.data(), s.n_cols);
  op.set_variable_upper_bounds(ub.data(), s.n_cols);
  op.set_objective_coefficients(s.cost.data(), s.n_cols);
  return op;
}

// The largest amount by which x misses a row side or a bound, relative to max(1, |side|).
static double max_violation(const snapshot_t& s, const std::vector<double>& x)
{
  double worst = 0;
  for (int r = 0; r < s.n_rows; ++r) {
    double activity = 0;
    for (int k = s.offsets[r]; k < s.offsets[r + 1]; ++k) {
      activity += s.coefficients[k] * x[s.variables[k]];
    }
    if (activity < s.row_lo[r]) {
      worst = std::max(worst, (s.row_lo[r] - activity) / std::max(1.0, std::abs(s.row_lo[r])));
    }
    if (activity > s.row_hi[r]) {
      worst = std::max(worst, (activity - s.row_hi[r]) / std::max(1.0, std::abs(s.row_hi[r])));
    }
  }
  for (int j = 0; j < s.n_cols; ++j) {
    const double lb = s.bounds[j].x;
    const double ub = s.bounds[j].y;
    if (x[j] < lb) { worst = std::max(worst, (lb - x[j]) / std::max(1.0, std::abs(lb))); }
    if (x[j] > ub) { worst = std::max(worst, (x[j] - ub) / std::max(1.0, std::abs(ub))); }
  }
  return worst;
}

// The largest absolute amounts by which x misses a row side and a bound.
struct abs_violation_t {
  double row   = 0;
  double bound = 0;
};

static abs_violation_t abs_violation(const snapshot_t& s, const std::vector<double>& x)
{
  abs_violation_t worst;
  for (int r = 0; r < s.n_rows; ++r) {
    double activity = 0;
    for (int k = s.offsets[r]; k < s.offsets[r + 1]; ++k) {
      activity += s.coefficients[k] * x[s.variables[k]];
    }
    worst.row = std::max(worst.row, std::max(s.row_lo[r] - activity, activity - s.row_hi[r]));
  }
  for (int j = 0; j < s.n_cols; ++j) {
    worst.bound = std::max(worst.bound, std::max(s.bounds[j].x - x[j], x[j] - s.bounds[j].y));
  }
  return worst;
}

static double objective_of(const snapshot_t& s, const std::vector<double>& x)
{
  double value = s.offset;
  for (int j = 0; j < s.n_cols; ++j) {
    value += s.cost[j] * x[j];
  }
  return value;
}

// Stored points of the original problem: a header of 16 bytes, then per point 8 bytes and one
// double per column.
static std::vector<std::vector<double>> read_points(const std::string& file, int n_cols)
{
  std::vector<std::vector<double>> points;
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  if (!in.good()) { return points; }
  const std::streamoff size   = in.tellg();
  const std::streamoff record = 8 + (std::streamoff)n_cols * (std::streamoff)sizeof(double);
  if (size < 16 || (size - 16) % record != 0) { return points; }
  for (std::streamoff i = 0; i < (size - 16) / record; ++i) {
    std::vector<double> x(n_cols);
    in.seekg(16 + i * record + 8);
    in.read((char*)x.data(), (std::streamsize)n_cols * (std::streamsize)sizeof(double));
    if (in.good()) { points.push_back(std::move(x)); }
  }
  return points;
}

// Model sweep, off unless PRESOLVE_CORE_MODEL_LIST names a file with one MPS path per line.
// PRESOLVE_CORE_RELAX=1 runs the models as LPs. PRESOLVE_CORE_HOST=0 skips the host executor.
// PRESOLVE_CORE_SOLUTION_DIR=<dir> looks for <dir>/<model>.gprssol, known points of the model:
// each must stay feasible in the reduced problem and come back unchanged from the postsolve.
// PRESOLVE_CORE_CHECK_LP=<seconds>, with the models as LPs, solves each LP with and without the
// presolve under that time limit and expects the same objective. The solution of the reduced LP
// is restored to the original problem, where it must have the same objective and must not miss
// a row side or a bound by more than it does in the reduced problem. Two different objectives
// count against the presolve only when both points miss no side or bound of their own problem
// by more than 1e-3; otherwise the line says lp_equal=solver. The solver's stopping rule is
// relative to the norm of all sides, so it can report an optimum for a point that is far from
// feasible (brazil3 without any reduction).
TEST(presolve_core, model_sweep)
{
  const char* list_path = std::getenv("PRESOLVE_CORE_MODEL_LIST");
  if (list_path == nullptr) { GTEST_SKIP() << "PRESOLVE_CORE_MODEL_LIST is not set"; }
  const char* relax_env = std::getenv("PRESOLVE_CORE_RELAX");
  const char* host_env  = std::getenv("PRESOLVE_CORE_HOST");
  const char* lp_env    = std::getenv("PRESOLVE_CORE_CHECK_LP");
  const bool relax      = relax_env != nullptr && std::string(relax_env) == "1";
  const bool with_host  = host_env == nullptr || std::string(host_env) != "0";
  const double lp_limit = relax && lp_env != nullptr ? std::atof(lp_env) : 0.0;
  const char* point_dir = relax ? nullptr : std::getenv("PRESOLVE_CORE_SOLUTION_DIR");
  // PRESOLVE_CORE_RULES=<letters> keeps only the named rules: s singleton rows, r redundant
  // rows, f fixed columns, d doubleton equations, m merged duplicate columns, x columns
  // fixed by the objective, k slack columns.
  const char* rules_env = std::getenv("PRESOLVE_CORE_RULES");
  psc::options_t base_options;
  if (rules_env != nullptr) {
    const std::string rules(rules_env);
    base_options.singleton_rows      = rules.find('s') != std::string::npos;
    base_options.redundant_rows      = rules.find('r') != std::string::npos;
    base_options.fixed_columns       = rules.find('f') != std::string::npos;
    base_options.doubleton_equations = rules.find('d') != std::string::npos;
    base_options.duplicate_columns   = rules.find('m') != std::string::npos;
    base_options.dual_fixing         = rules.find('x') != std::string::npos;
    base_options.slack_columns       = rules.find('k') != std::string::npos;
    base_options.forcing_rows        = rules.find('g') != std::string::npos;
    // For the LP path: F fold, P parallel rows, c slack columns with a cost in an equation,
    // i columns whose bound the row implies.
    base_options.lp_fold              = rules.find('F') != std::string::npos;
    base_options.parallel_rows        = rules.find('P') != std::string::npos;
    base_options.costed_slack_columns = rules.find('c') != std::string::npos;
    base_options.implied_free_columns = rules.find('i') != std::string::npos;
  }
  // PRESOLVE_CORE_REBUILD_THRESHOLD=<share> sets the share of the matrix at which pending
  // changes are applied: 0 rebuilds in every round that has some, a large value only when a
  // round changes nothing else.
  const char* threshold_env = std::getenv("PRESOLVE_CORE_REBUILD_THRESHOLD");
  if (threshold_env != nullptr) { base_options.rebuild_threshold = std::atof(threshold_env); }
  // PRESOLVE_CORE_SWEEPS=<n> turns on the rule that takes bounds from the rows, with n sweeps.
  const char* sweeps_env = std::getenv("PRESOLVE_CORE_SWEEPS");
  if (sweeps_env != nullptr) {
    base_options.propagation_sweeps = std::atoi(sweeps_env);
    base_options.bound_propagation  = base_options.propagation_sweeps > 0;
  }
  // PRESOLVE_CORE_CHECK_DUAL=1, with the LP check: the row duals and reduced costs of the
  // reduced LP are restored and measured against the optimality conditions of the original.
  const char* dual_env  = std::getenv("PRESOLVE_CORE_CHECK_DUAL");
  const bool check_dual = lp_limit > 0 && dual_env != nullptr && std::string(dual_env) == "1";
  // PRESOLVE_CORE_DUAL=1 keeps the dual information without running the check, to time it.
  const char* keep_env        = std::getenv("PRESOLVE_CORE_DUAL");
  base_options.dual_postsolve = check_dual || (keep_env != nullptr && std::string(keep_env) == "1");

  // PRESOLVE_CORE_LP_PATH=1, with the LP check: the LP presolve as the solve path calls it
  // (fold, parallel rows, rules) runs on the model, the reduced LP is solved, the solution is
  // undone and measured on the original problem.
  const char* path_env = std::getenv("PRESOLVE_CORE_LP_PATH");
  const bool lp_path   = lp_limit > 0 && path_env != nullptr && std::string(path_env) == "1";
  // PRESOLVE_CORE_PATH_ONLY=1, with the LP path: the two solves of the core's own check are
  // left out, so a large model is solved once.
  const char* only_env = std::getenv("PRESOLVE_CORE_PATH_ONLY");
  const bool path_only = lp_path && only_env != nullptr && std::string(only_env) == "1";

  std::ifstream list(list_path);
  ASSERT_TRUE(list.good()) << list_path;
  std::string path;
  bool warm = false;
  while (std::getline(list, path)) {
    if (path.empty()) { continue; }
    try {
      const raft::handle_t handle{};
      auto model = io::read_mps<int, double>(path, false);
      auto op    = mps_data_model_to_optimization_problem(&handle, model);
      if (relax) { op.set_problem_category(problem_category_t::LP); }

      if (!warm) {
        mip::problem_t<int, double> first(op);
        psc::run(first);
        warm = true;
      }

      std::optional<mip::problem_t<int, double>> device_problem;
      device_problem.emplace(op);
      const int rows   = device_problem->n_constraints;
      const int cols   = device_problem->n_variables;
      const int nnz    = device_problem->nnz;
      const auto slash = path.find_last_of('/');
      const auto name  = path.substr(slash == std::string::npos ? 0 : slash + 1);
      std::vector<std::vector<double>> known;
      if (point_dir != nullptr) {
        known = read_points(
          std::string(point_dir) + "/" + name.substr(0, name.find_last_of('.')) + ".gprssol", cols);
      }
      snapshot_t original;
      if (lp_limit > 0 || !known.empty()) { original = take_snapshot(*device_problem); }
      // Forcing rows and bounds from rows that set off a cascade without end are given up, as
      // in the LP path: the rules run again on the problem as it was.
      psc::options_t device_options = base_options;
      auto start                    = std::chrono::steady_clock::now();
      auto device                   = psc::run(*device_problem, device_options);
      while (device.status == psc::status_t::OK &&
             (device.stats.forcing_cascade || device.stats.propagation_cascade)) {
        if (device.stats.propagation_cascade) {
          device_options.bound_propagation = false;
        } else {
          device_options.forcing_rows = false;
        }
        device_problem.emplace(op);
        device = psc::run(*device_problem, device_options);
      }
      mip::problem_t<int, double>& on_device = *device_problem;
      handle.sync_stream();
      const double t_device = seconds_since(start);
      const auto reduced    = take_snapshot(on_device);
      const uint64_t h_dev  = hash_of(reduced);

      double t_host    = -1;
      const char* same = "skipped";
      if (with_host) {
        std::optional<mip::problem_t<int, double>> host_problem;
        host_problem.emplace(op);
        psc::options_t options = base_options;
        options.executor       = psc::executor_t::HOST;
        start                  = std::chrono::steady_clock::now();
        auto host              = psc::run(*host_problem, options);
        while (host.status == psc::status_t::OK &&
               (host.stats.forcing_cascade || host.stats.propagation_cascade)) {
          if (host.stats.propagation_cascade) {
            options.bound_propagation = false;
          } else {
            options.forcing_rows = false;
          }
          host_problem.emplace(op);
          host = psc::run(*host_problem, options);
        }
        mip::problem_t<int, double>& on_host = *host_problem;
        handle.sync_stream();
        t_host           = seconds_since(start);
        const bool equal = hash_of(take_snapshot(on_host)) == h_dev &&
                           host.status == device.status && host.stats.rounds == device.stats.rounds;
        EXPECT_TRUE(equal) << path;
        same = equal ? "yes" : "NO";
      }

      double lp_orig      = 0;
      double lp_reduced   = 0;
      double viol_orig    = 0;
      double viol_reduced = 0;
      double viol_ref     = 0;
      int status_orig     = -1;
      int status_reduced  = -1;
      const char* lp_ok   = "skipped";
      const char* dual_ok = "skipped";
      dual_miss_t dual_orig;
      dual_miss_t dual_reduced;
      double dual_sign    = 0;
      const char* post_ok = "skipped";
      // The objective of the solver's point for the original problem, in the form of the
      // snapshots, for the LP path to compare with.
      bool have_reference = false;
      double reference    = 0;
      if (lp_limit > 0 && !path_only && device.status == psc::status_t::OK && reduced.nnz > 0) {
        pdlp_solver_settings_t<int, double> settings;
        settings.presolver      = presolver_t::None;
        settings.time_limit     = lp_limit;
        settings.log_to_console = false;
        // PRESOLVE_CORE_LP_TOLERANCE=<t> tightens the solver's optimality tolerance.
        const char* tol_env = std::getenv("PRESOLVE_CORE_LP_TOLERANCE");
        if (tol_env != nullptr) { settings.set_optimality_tolerance(std::atof(tol_env)); }
        auto reduced_op  = to_lp(&handle, reduced);
        auto sol_orig    = solve_lp(op, settings);
        auto sol_reduced = solve_lp(reduced_op, settings);
        lp_orig          = sol_orig.get_objective_value();
        status_orig      = (int)sol_orig.get_termination_status();
        status_reduced   = (int)sol_reduced.get_termination_status();
        lp_reduced = on_device.get_user_obj_from_solver_obj(sol_reduced.get_objective_value());
        const bool solved_orig =
          sol_orig.get_termination_status() == pdlp_termination_status_t::Optimal;
        const bool solved_reduced =
          sol_reduced.get_termination_status() == pdlp_termination_status_t::Optimal;
        std::vector<double> x_reduced;
        if (solved_orig) {
          const auto x_orig = cuopt::host_copy(sol_orig.get_primal_solution(), handle.get_stream());
          viol_ref          = max_violation(original, x_orig);
          reference         = objective_of(original, x_orig);
          have_reference    = true;
        }
        if (solved_reduced) {
          x_reduced    = cuopt::host_copy(sol_reduced.get_primal_solution(), handle.get_stream());
          viol_reduced = max_violation(reduced, x_reduced);
        }
        if (solved_orig && solved_reduced) {
          const double scale = std::max(1.0, std::max(std::abs(lp_orig), std::abs(lp_reduced)));
          bool close         = std::abs(lp_orig - lp_reduced) <= 1e-3 * scale;
          bool carried       = false;
          const bool points  = viol_ref <= 1e-3 && viol_reduced <= 1e-3;
          // The solver's default accuracy can leave the two objectives further apart than
          // that. Both problems are then solved again with dual simplex, which is exact; a
          // pair it does not solve in the time limit stays open and is reported as "solver".
          bool settled = true;
          if (!close && points) {
            auto exact         = settings;
            exact.method       = method_t::DualSimplex;
            auto exact_orig    = solve_lp(op, exact);
            auto exact_reduced = solve_lp(reduced_op, exact);
            settled = exact_orig.get_termination_status() == pdlp_termination_status_t::Optimal &&
                      exact_reduced.get_termination_status() == pdlp_termination_status_t::Optimal;
            if (settled) {
              lp_orig = exact_orig.get_objective_value();
              lp_reduced =
                on_device.get_user_obj_from_solver_obj(exact_reduced.get_objective_value());
              close = std::abs(lp_orig - lp_reduced) <=
                      1e-6 * std::max(1.0, std::max(std::abs(lp_orig), std::abs(lp_reduced)));
              if (!close) {
                // A test that does not rest on the solver: the optimum of the original, carried
                // into the reduced problem. When it is feasible there and better than what the
                // solver returned for the reduced problem, the reduced problem has not lost
                // it, and the solver stopped short on the reduced problem.
                const auto x_exact =
                  cuopt::host_copy(exact_orig.get_primal_solution(), handle.get_stream());
                const auto x_exact_reduced =
                  cuopt::host_copy(exact_reduced.get_primal_solution(), handle.get_stream());
                const auto carried_point  = device.postsolve.crush_primal(x_exact);
                const double viol_exact   = max_violation(original, x_exact);
                const double viol_carried = max_violation(reduced, carried_point);
                const double obj_carried  = objective_of(reduced, carried_point);
                const double obj_solver   = objective_of(reduced, x_exact_reduced);
                carried = viol_carried <= 1e-6 + 10 * viol_exact && obj_carried < obj_solver;
                printf(
                  "PSC_CARRY model=%s viol_exact=%.3g viol_carried=%.3g obj_carried=%.9g "
                  "obj_solver=%.9g carried=%s\n",
                  name.c_str(),
                  viol_exact,
                  viol_carried,
                  obj_carried,
                  obj_solver,
                  carried ? "yes" : "no");
              }
            }
          }
          EXPECT_TRUE(close || carried || !points || !settled)
            << path << " " << lp_orig << " " << lp_reduced;
          lp_ok = close ? "yes" : (carried ? "carried" : (points && settled ? "NO" : "solver"));
        } else {
          lp_ok = "unsolved";
        }
        if (solved_reduced) {
          const auto x_full     = device.postsolve.restore_primal(x_reduced);
          viol_orig             = max_violation(original, x_full);
          const double obj_full = objective_of(original, x_full);
          const double obj_red  = objective_of(reduced, x_reduced);
          // The comparison is in absolute amounts: a substitution moves a constant into the
          // sides of its rows, so the same miss is a different share of the side before and
          // after. A miss of a bound of the target grows by the factor of the substitution.
          // Crushing the restored point gives the reduced point back, up to the rounding of
          // a merged column that is added again.
          const auto again    = device.postsolve.crush_primal(x_full);
          double crushed_back = 0;
          for (size_t i = 0; i < again.size(); ++i) {
            crushed_back =
              std::max(crushed_back,
                       std::abs(again[i] - x_reduced[i]) / std::max(1.0, std::abs(x_reduced[i])));
          }
          const auto miss_red  = abs_violation(reduced, x_reduced);
          const auto miss_orig = abs_violation(original, x_full);
          const double limit =
            1.001 * miss_red.row + base_options.max_substitution_factor * miss_red.bound + 1e-6;
          const bool restored =
            miss_orig.row <= limit && miss_orig.bound <= limit &&
            std::abs(obj_full - obj_red) <= 1e-7 * std::max(1.0, std::abs(obj_full)) &&
            crushed_back <= 1e-9;
          EXPECT_TRUE(restored) << path << " " << miss_orig.row << " " << miss_orig.bound << " "
                                << miss_red.row << " " << miss_red.bound << " " << obj_full << " "
                                << obj_red;
          post_ok = restored ? "yes" : "NO";
          if (check_dual) {
            auto y_reduced = cuopt::host_copy(sol_reduced.get_dual_solution(), handle.get_stream());
            const auto d_reduced =
              cuopt::host_copy(sol_reduced.get_reduced_cost(), handle.get_stream());
            // The solver's sign for row duals is read off its own point: the sign under
            // which d = c - A^T y holds on the reduced problem.
            auto flipped = y_reduced;
            for (auto& value : flipped) {
              value = -value;
            }
            const auto as_is   = dual_miss(reduced, x_reduced, y_reduced, d_reduced);
            const auto negated = dual_miss(reduced, x_reduced, flipped, d_reduced);
            dual_sign          = as_is.identity <= negated.identity ? 1 : -1;
            if (dual_sign < 0) { y_reduced = flipped; }
            dual_reduced       = dual_sign > 0 ? as_is : negated;
            const auto full    = device.postsolve.restore(x_reduced, y_reduced, d_reduced);
            dual_orig          = dual_miss(original, full.x, full.y, full.d);
            const double scale = std::max(1.0, std::abs(obj_full));
            const bool fine    = dual_orig.identity <= 10 * dual_reduced.identity + 1e-6 &&
                              dual_orig.gap <= 10 * dual_reduced.gap + 1e-6 * scale;
            EXPECT_TRUE(fine) << path << " " << dual_orig.identity << " " << dual_reduced.identity
                              << " " << dual_orig.gap << " " << dual_reduced.gap;
            dual_ok = fine ? "yes" : "NO";
          }
        }
      }

      if (lp_path) {
        pdlp_solver_settings_t<int, double> settings;
        settings.presolver      = presolver_t::None;
        settings.time_limit     = lp_limit;
        settings.log_to_console = false;
        const char* tol_env     = std::getenv("PRESOLVE_CORE_LP_TOLERANCE");
        if (tol_env != nullptr) { settings.set_optimality_tolerance(std::atof(tol_env)); }
        auto pre            = psc::presolve_lp(op, base_options);
        const char* path_ok = "skipped";
        int red_rows        = 0;
        int red_cols        = 0;
        int red_nnz         = 0;
        double obj_full     = 0;
        double obj_red      = 0;
        // How far the path's objective is from the one found without any presolve, relative;
        // -1 when one of the two solves gave no point. Reported, not judged: the solver's
        // default accuracy leaves some pairs apart.
        double obj_apart = -1;
        abs_violation_t miss_red;
        abs_violation_t miss_orig;
        dual_miss_t path_dual_red;
        dual_miss_t path_dual_orig;
        if (pre.status == psc::status_t::OK && pre.reduced->get_nnz() > 0) {
          red_rows = pre.reduced->get_n_constraints();
          red_cols = pre.reduced->get_n_variables();
          red_nnz  = pre.reduced->get_nnz();
          mip::problem_t<int, double> reduced_problem(*pre.reduced);
          const auto reduced_lp = take_snapshot(reduced_problem);
          auto sol              = solve_lp(*pre.reduced, settings);
          if (sol.get_termination_status() == pdlp_termination_status_t::Optimal) {
            auto stream = handle.get_stream();
            rmm::device_uvector<double> px(sol.get_primal_solution(), stream);
            rmm::device_uvector<double> py(sol.get_dual_solution(), stream);
            rmm::device_uvector<double> pd(sol.get_reduced_cost(), stream);
            auto x_red     = cuopt::host_copy(px, stream);
            auto y_red     = cuopt::host_copy(py, stream);
            auto d_red     = cuopt::host_copy(pd, stream);
            const int left = psc::undo_lp(pre, px, py, pd, stream);
            auto x_full    = cuopt::host_copy(px, stream);
            auto y_full    = cuopt::host_copy(py, stream);
            auto d_full    = cuopt::host_copy(pd, stream);
            // The snapshots are minimisations; the solver's duals are those of the user's
            // sense. The solver's sign for row duals is read off its own point.
            const double sense = op.get_sense() ? -1.0 : 1.0;
            for (auto* v : {&y_red, &d_red, &y_full, &d_full}) {
              for (auto& value : *v) {
                value *= sense;
              }
            }
            auto flipped = y_red;
            for (auto& value : flipped) {
              value = -value;
            }
            const auto as_is   = dual_miss(reduced_lp, x_red, y_red, d_red);
            const auto negated = dual_miss(reduced_lp, x_red, flipped, d_red);
            // The other sign is taken only when it is clearly the better one: with duals
            // near zero both signs fit, and the undone duals are not near zero.
            const bool other_sign = negated.identity < 0.5 * as_is.identity;
            if (other_sign) {
              y_red = flipped;
              for (auto& value : y_full) {
                value = -value;
              }
            }
            double y_max = 0;
            double d_max = 0;
            for (const auto value : y_full) {
              y_max = std::max(y_max, std::abs(value));
            }
            for (const auto value : d_full) {
              d_max = std::max(d_max, std::abs(value));
            }
            printf("PSC_LPPATH_DUALS model=%s y_max=%.3g d_max=%.3g forcing=%ld forcing_left=%d\n",
                   name.c_str(),
                   y_max,
                   d_max,
                   (long)pre.stats.rows_forcing,
                   left);
            path_dual_red      = other_sign ? negated : as_is;
            path_dual_orig     = dual_miss(original, x_full, y_full, d_full);
            miss_red           = abs_violation(reduced_lp, x_red);
            miss_orig          = abs_violation(original, x_full);
            obj_full           = objective_of(original, x_full);
            obj_red            = objective_of(reduced_lp, x_red);
            const double scale = std::max(1.0, std::abs(obj_full));
            if (have_reference) {
              obj_apart = std::abs(obj_full - reference) / std::max(1.0, std::abs(reference));
            }
            // A column that the postsolve computes from its row takes the row's miss as a
            // miss of its bound.
            const bool fine = miss_orig.row <= 10 * miss_red.row + 1e-6 &&
                              miss_orig.bound <= 10 * (miss_red.bound + miss_red.row) + 1e-6 &&
                              std::abs(obj_full - obj_red) <= 1e-6 * scale &&
                              path_dual_orig.identity <= 10 * path_dual_red.identity + 1e-6 &&
                              path_dual_orig.gap <= 10 * path_dual_red.gap + 1e-6 * scale;
            EXPECT_TRUE(fine) << path << " lp path";
            path_ok = fine ? "yes" : "NO";
          } else {
            path_ok = "unsolved";
          }
        }
        printf(
          "PSC_LPPATH model=%s status=%d fold=%d fold_rounds=%d fold_rows=%d fold_cols=%d "
          "parallel=%d parallel_found=%d red_rows=%d red_cols=%d red_nnz=%d t_call=%.6f "
          "t_setup=%.6f t_fold=%.6f t_parallel=%.6f t_rules=%.6f t_output=%.6f obj=%.9g "
          "obj_reduced=%.9g row_miss=%.3g/%.3g bound_miss=%.3g/%.3g dual_identity=%.3g/%.3g "
          "dual_gap=%.3g/%.3g tightened=%lld sweeps=%d rounds=%d after_sweep=%d obj_apart=%.3g "
          "path_ok=%s\n",
          name.c_str(),
          (int)pre.status,
          (int)pre.fold.applied,
          pre.fold.rounds,
          pre.fold.applied ? pre.fold.n_rows_folded : rows,
          pre.fold.applied ? pre.fold.n_cols_folded : cols,
          (int)pre.rows.applied,
          pre.rows.found,
          red_rows,
          red_cols,
          red_nnz,
          pre.seconds,
          pre.seconds_setup,
          pre.fold.seconds,
          pre.rows.seconds,
          pre.stats.t_total,
          pre.seconds_output,
          obj_full,
          obj_red,
          miss_orig.row,
          miss_red.row,
          miss_orig.bound,
          miss_red.bound,
          path_dual_orig.identity,
          path_dual_red.identity,
          path_dual_orig.gap,
          path_dual_red.gap,
          (long long)pre.stats.bounds_tightened,
          pre.stats.propagation_sweeps,
          pre.stats.rounds,
          pre.stats.rounds_after_sweep,
          obj_apart,
          path_ok);
        fflush(stdout);
      }

      // The known points of the original problem, pushed through the reduction and back.
      double known_viol         = 0;
      double known_viol_reduced = 0;
      int known_fit             = 0;
      int known_kept            = 0;
      if (device.status == psc::status_t::OK) {
        for (const auto& point : known) {
          const double viol = max_violation(original, point);
          if (viol > 1e-6) { continue; }
          ++known_fit;
          const auto crushed        = device.postsolve.crush_primal(point);
          const auto back           = device.postsolve.restore_primal(crushed);
          const double viol_reduced = max_violation(reduced, crushed);
          // A substituted column comes back from its equation, so the restored point can
          // differ from the stored one by the point's own error in that equation.
          const double viol_back = max_violation(original, back);
          const double obj_full  = objective_of(original, point);
          const double obj_red   = objective_of(reduced, crushed);
          const bool kept =
            viol_reduced <= viol + 1e-6 && viol_back <= viol + 1e-5 &&
            std::abs(obj_full - obj_red) <= 1e-6 * std::max(1.0, std::abs(obj_full));
          EXPECT_TRUE(kept) << path << " " << viol_reduced << " " << viol_back << " " << obj_full
                            << " " << obj_red;
          known_kept += kept;
          known_viol         = std::max(known_viol, viol);
          known_viol_reduced = std::max(known_viol_reduced, viol_reduced);
        }
      }
      const char* known_ok =
        known.empty() ? "none"
                      : (known_fit == 0 ? "unfit" : (known_kept == known_fit ? "yes" : "NO"));

      const auto& st = device.stats;
      printf(
        "PSC_SWEEP model=%s status=%d rows=%d cols=%d nnz=%d red_rows=%d red_cols=%d red_nnz=%d "
        "rounds=%d singleton=%ld redundant=%ld fixed=%ld bounds=%ld subst=%ld subst_found=%ld "
        "merges=%ld dualfix=%ld slack=%ld forcing=%ld rebuilds=%d "
        "t_device=%.6f t_accept=%.6f t_rebuild=%.6f t_load=%.6f "
        "t_detect=%.6f t_commit=%.6f t_store=%.6f t_store_compact=%.6f t_store_transpose=%.6f "
        "t_store_log=%.6f t_store_refresh=%.6f t_host=%.6f host_equal=%s hash=%016lx "
        "lp_orig=%.9g lp_reduced=%.9g lp_equal=%s viol_orig=%.3g viol_reduced=%.3g "
        "postsolve_ok=%s lp_status=%d/%d viol_ref=%.3g known=%s known_points=%d known_fit=%d "
        "known_kept=%d known_viol=%.3g known_viol_reduced=%.3g dual_ok=%s dual_sign=%.0f "
        "dual_identity=%.3g/%.3g dual_gap=%.3g/%.3g arena=%zu\n",
        name.c_str(),
        (int)device.status,
        rows,
        cols,
        nnz,
        reduced.n_rows,
        reduced.n_cols,
        reduced.nnz,
        st.rounds,
        (long)st.rows_singleton,
        (long)st.rows_redundant,
        (long)st.cols_fixed,
        (long)st.bound_changes,
        (long)st.substitutions,
        (long)st.substitution_findings,
        (long)st.merges,
        (long)st.cols_dual_fixed,
        (long)st.slack_columns,
        (long)st.rows_forcing,
        st.rebuilds,
        t_device,
        st.t_accept,
        st.t_rebuild,
        st.t_load,
        st.t_detect,
        st.t_commit,
        st.t_store,
        st.t_store_compact,
        st.t_store_transpose,
        st.t_store_log,
        st.t_store_refresh,
        t_host,
        same,
        (unsigned long)h_dev,
        lp_orig,
        lp_reduced,
        lp_ok,
        viol_orig,
        viol_reduced,
        post_ok,
        status_orig,
        status_reduced,
        viol_ref,
        known_ok,
        (int)known.size(),
        known_fit,
        known_kept,
        known_viol,
        known_viol_reduced,
        dual_ok,
        dual_sign,
        dual_orig.identity,
        dual_reduced.identity,
        dual_orig.gap,
        dual_reduced.gap,
        device.postsolve.arena_row.size());
      fflush(stdout);
    } catch (const std::exception& e) {
      ADD_FAILURE() << path << ": " << e.what();
      printf("PSC_SWEEP_ERROR model=%s what=%s\n", path.c_str(), e.what());
      fflush(stdout);
    }
  }
}

// Only coefficient tightening, so that the entries it leaves can be read off.
static psc::options_t tightening_only()
{
  psc::options_t options         = without_merges();
  options.singleton_rows         = false;
  options.redundant_rows         = false;
  options.fixed_columns          = false;
  options.doubleton_equations    = false;
  options.pair_merges            = false;
  options.bound_propagation      = false;
  options.coefficient_tightening = true;
  return options;
}

TEST(presolve_core, entry_of_an_integer_column_is_tightened)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0, x2 in {0, 1}, x1 in [0, 2] continuous.
  //  5 x0 + x1 <= 6    can be missed by 1:  x0 + x1 <= 2
  //  x1 - 5 x2 <= 1    can be missed by 1:  x1 - x2 <= 1
  // -5 x0 - x1 >= -6   the first row times -1:  -x0 - x1 >= -2
  m.offsets = {0, 2, 4, 6};
  m.indices = {0, 1, 1, 2, 0, 1};
  m.values  = {5, 1, 1, -5, -5, -1};
  m.row_lo  = {-inf, -inf, -6};
  m.row_hi  = {6, 1, inf};
  m.lb      = {0, 0, 0};
  m.ub      = {1, 2, 1};
  m.cost    = {-1, -1, -1};
  m.types   = {var_t::INTEGER, var_t::CONTINUOUS, var_t::INTEGER};
  auto out  = run_both(make_problem(&handle, m), tightening_only());

  EXPECT_EQ((int)out.device.status, (int)psc::status_t::OK);
  EXPECT_EQ(out.device.stats.coefficients_tightened, 3);
  EXPECT_EQ(out.device.stats.rows_tightened, 3);
  ASSERT_EQ(out.reduced.n_rows, 3);
  ASSERT_EQ(out.reduced.n_cols, 3);
  ASSERT_EQ(out.reduced.nnz, 6);
  EXPECT_EQ(out.reduced.coefficients, (std::vector<double>{1, 1, 1, -1, -1, -1}));
  EXPECT_EQ(out.reduced.row_hi[0], 2.0);
  EXPECT_EQ(out.reduced.row_hi[1], 1.0);
  EXPECT_EQ(out.reduced.row_lo[2], -2.0);
  // The column view holds the same entries: x0 in rows 0 and 2, x1 in all three, x2 in row 1.
  EXPECT_EQ(out.reduced.reverse_coefficients, (std::vector<double>{1, -1, 1, 1, -1, -1}));

  // A continuous column keeps its entry.
  m.types   = {var_t::CONTINUOUS, var_t::CONTINUOUS, var_t::CONTINUOUS};
  auto none = run_both(make_problem(&handle, m), tightening_only());
  EXPECT_EQ(none.device.stats.coefficients_tightened, 0);
  EXPECT_EQ(none.reduced.coefficients, (std::vector<double>{5, 1, 1, -5, -5, -1}));
}

// Only the rule for dominated duplicates.
static psc::options_t dominated_duplicates_only()
{
  psc::options_t options       = without_merges();
  options.doubleton_equations  = false;
  options.pair_merges          = false;
  options.bound_propagation    = false;
  options.dominated_duplicates = true;
  return options;
}

TEST(presolve_core, cheapest_of_equal_columns_takes_over)
{
  const raft::handle_t handle{};
  small_model_t m;
  // x0 + x1 + x2 + x3 = 1;  x0 + x1 + x2 + x4 = 1, all binary. x0, x1 and x2 are the same
  // column, x1 is the cheapest and the rows keep it at or below 1: x0 and x2 stay at 0.
  m.offsets = {0, 4, 8};
  m.indices = {0, 1, 2, 3, 0, 1, 2, 4};
  m.values  = {1, 1, 1, 1, 1, 1, 1, 1};
  m.row_lo  = {1, 1};
  m.row_hi  = {1, 1};
  m.lb      = {0, 0, 0, 0, 0};
  m.ub      = {1, 1, 1, 1, 1};
  m.cost    = {3, 2, 5, 1, 1};
  m.types   = {var_t::INTEGER, var_t::INTEGER, var_t::INTEGER, var_t::INTEGER, var_t::INTEGER};
  auto out  = run_both(make_problem(&handle, m), dominated_duplicates_only());

  EXPECT_EQ((int)out.device.status, (int)psc::status_t::OK);
  EXPECT_EQ(out.device.stats.cols_dominated_duplicates, 2);
  EXPECT_EQ(out.reduced.n_rows, 2);
  ASSERT_EQ(out.reduced.n_cols, 3);
  EXPECT_EQ(out.reduced.nnz, 4);
  EXPECT_EQ(out.device.postsolve.col_new_to_old, (std::vector<int>{1, 3, 4}));
  EXPECT_EQ(out.device.postsolve.restore_primal({1.0, 0.0, 0.0}),
            (std::vector<double>{0.0, 1.0, 0.0, 0.0, 0.0}));

  // Rows that leave the cheapest column room above its bound: nothing is fixed.
  m.row_lo  = {-inf, -inf};
  m.row_hi  = {3, 3};
  auto none = run_both(make_problem(&handle, m), dominated_duplicates_only());
  EXPECT_EQ(none.device.stats.cols_dominated_duplicates, 0);
  EXPECT_EQ(none.reduced.n_cols, 5);
}

TEST(presolve_core, mip_path_gives_a_reduced_mip_and_maps_points)
{
  const raft::handle_t handle{};
  small_model_t m;
  // min x0 + 2 x1 + 3 x2, integers in [0, 10];  x0 + x1 >= 2;  2 x2 <= 6;  x1 + x2 <= 8
  m.offsets = {0, 2, 3, 5};
  m.indices = {0, 1, 2, 1, 2};
  m.values  = {1, 1, 2, 1, 1};
  m.row_lo  = {2, -inf, -inf};
  m.row_hi  = {inf, 6, 8};
  m.lb      = {0, 0, 0};
  m.ub      = {10, 10, 10};
  m.cost    = {1, 2, 3};
  m.types   = {var_t::INTEGER, var_t::INTEGER, var_t::INTEGER};
  auto op   = make_problem(&handle, m);
  op.set_problem_category(problem_category_t::MIP);

  // Every feasible point is kept: the singleton row leaves, the three columns stay.
  auto kept = psc::presolve_mip(op, psc::mip_options(false), true);
  ASSERT_EQ((int)kept.status, (int)psc::status_t::OK);
  ASSERT_TRUE(kept.applied);
  ASSERT_TRUE(kept.reduced.has_value());
  EXPECT_EQ(kept.n_cols_reduced, 3);
  EXPECT_EQ(kept.n_rows_reduced, 2);
  EXPECT_EQ(kept.n_integers_reduced, 3);
  EXPECT_EQ(kept.reduced->get_n_integers(), 3);
  EXPECT_EQ(kept.reduced_to_original, (std::vector<int>{0, 1, 2}));
  EXPECT_EQ(kept.original_to_reduced, (std::vector<int>{0, 1, 2}));
  EXPECT_EQ(kept.user.lower.size(), 3u);
  EXPECT_EQ(kept.user.row_lo.size(), 3u);
  const std::vector<double> point{1, 1, 3};
  EXPECT_EQ(kept.crush_primal(point), point);
  EXPECT_EQ(kept.restore_primal(point), point);
  const auto upper = kept.reduced->get_variable_upper_bounds_host();
  ASSERT_EQ(upper.size(), 3u);
  EXPECT_EQ(upper[2], 3.0);

  // With dual reductions x2 costs and nothing asks for it: it stays at 0 and leaves.
  auto dual = psc::presolve_mip(op, psc::mip_options(true));
  ASSERT_EQ((int)dual.status, (int)psc::status_t::OK);
  ASSERT_TRUE(dual.applied);
  EXPECT_LT(dual.n_cols_reduced, 3);
  EXPECT_EQ(dual.original_to_reduced[2], -1);
  std::vector<double> reduced_point((size_t)dual.n_cols_reduced, 0.0);
  for (int j = 0; j < 2; ++j) {
    if (dual.original_to_reduced[j] >= 0) { reduced_point[dual.original_to_reduced[j]] = 1.0; }
  }
  const auto back = dual.restore_primal(reduced_point);
  ASSERT_EQ(back.size(), 3u);
  EXPECT_EQ(back[2], 0.0);
}

// The MIP presolve as the solve path calls it, on the models of PRESOLVE_CORE_MODEL_LIST; off
// unless PRESOLVE_CORE_MIP_PATH=1. With PRESOLVE_CORE_SOLUTION_DIR every known point of a model
// is mapped into the reduced problem and back: it must miss no side, bound or integer of the
// reduced problem by more than it misses in the user's problem, and come back with the same
// objective. That holds for the rules that keep every feasible point, so the check runs without
// dual reductions; PRESOLVE_CORE_MIP_DUAL=1 runs the rules of the default solve path instead and
// only reports.
TEST(presolve_core, mip_path_sweep)
{
  const char* list_path = std::getenv("PRESOLVE_CORE_MODEL_LIST");
  const char* mip_env   = std::getenv("PRESOLVE_CORE_MIP_PATH");
  if (list_path == nullptr || mip_env == nullptr || std::string(mip_env) != "1") {
    GTEST_SKIP() << "PRESOLVE_CORE_MIP_PATH is not set";
  }
  const char* dual_env  = std::getenv("PRESOLVE_CORE_MIP_DUAL");
  const bool dual       = dual_env != nullptr && std::string(dual_env) == "1";
  const char* point_dir = std::getenv("PRESOLVE_CORE_SOLUTION_DIR");
  const char* tight_env = std::getenv("PRESOLVE_CORE_MIP_TIGHTEN");
  const char* sweep_env = std::getenv("PRESOLVE_CORE_SWEEPS");
  const char* rows_env  = std::getenv("PRESOLVE_CORE_MIP_PARALLEL_ROWS");
  const char* dups_env  = std::getenv("PRESOLVE_CORE_MIP_DOMINATED_DUPLICATES");

  std::ifstream list(list_path);
  ASSERT_TRUE(list.good()) << list_path;
  std::string path;
  bool warm = false;
  while (std::getline(list, path)) {
    if (path.empty()) { continue; }
    try {
      const raft::handle_t handle{};
      auto stream  = handle.get_stream();
      auto model   = io::read_mps<int, double>(path, false);
      auto op      = mps_data_model_to_optimization_problem(&handle, model);
      auto options = psc::mip_options(dual);
      if (tight_env != nullptr) { options.coefficient_tightening = std::string(tight_env) == "1"; }
      if (rows_env != nullptr) { options.parallel_rows = std::string(rows_env) == "1"; }
      if (dups_env != nullptr) { options.dominated_duplicates = std::string(dups_env) == "1"; }
      if (sweep_env != nullptr) {
        options.propagation_sweeps = std::atoi(sweep_env);
        options.bound_propagation  = options.propagation_sweeps > 0;
      }
      if (!warm) {
        psc::presolve_mip(op, options);
        warm = true;
      }
      const auto slash = path.find_last_of('/');
      const auto name  = path.substr(slash == std::string::npos ? 0 : slash + 1);

      const auto start = std::chrono::steady_clock::now();
      auto out         = psc::presolve_mip(op, options);
      handle.sync_stream();
      const double seconds = seconds_since(start);

      int points        = 0;
      int fit           = 0;
      int kept          = 0;
      int restored      = 0;
      double worst_row  = 0;
      double worst_int  = 0;
      double worst_obj  = 0;
      double worst_back = 0;
      if (out.status == psc::status_t::OK && out.applied && point_dir != nullptr) {
        mip::problem_t<int, double> user_problem(op);
        const auto original = take_snapshot(user_problem);
        const auto known    = read_points(
          std::string(point_dir) + "/" + name.substr(0, name.find_last_of('.')) + ".gprssol",
          original.n_cols);
        points = (int)known.size();
        if (points > 0 && out.n_cols_reduced > 0) {
          mip::problem_t<int, double> reduced_problem(*out.reduced);
          const auto reduced = take_snapshot(reduced_problem);
          const auto types   = cuopt::host_copy(reduced_problem.variable_types, stream);
          for (const auto& x : known) {
            const auto miss = abs_violation(original, x);
            // A stored point that misses its own problem says nothing about the presolve.
            if (miss.row > 1e-6 || miss.bound > 1e-6) { continue; }
            ++fit;
            const double objective = objective_of(original, x);
            const auto crushed     = out.crush_primal(x);
            const auto in_reduced  = abs_violation(reduced, crushed);
            double off_integer     = 0;
            for (size_t j = 0; j < crushed.size() && j < types.size(); ++j) {
              if (types[j] != var_t::INTEGER) { continue; }
              off_integer = std::max(off_integer, std::abs(crushed[j] - std::round(crushed[j])));
            }
            const double scale    = std::max(1.0, std::abs(objective));
            const double obj_miss = std::abs(objective_of(reduced, crushed) - objective) / scale;
            worst_row             = std::max(worst_row, std::max(in_reduced.row, in_reduced.bound));
            worst_int             = std::max(worst_int, off_integer);
            worst_obj             = std::max(worst_obj, obj_miss);
            const bool holds      = in_reduced.row <= 1e-5 && in_reduced.bound <= 1e-6 &&
                               off_integer <= 1e-5 && obj_miss <= 1e-6;
            if (holds) { ++kept; }
            const auto back       = out.restore_primal(crushed);
            const auto back_miss  = abs_violation(original, back);
            const double back_obj = std::abs(objective_of(original, back) - objective) / scale;
            worst_back            = std::max(worst_back, std::max(back_miss.row, back_miss.bound));
            if (back_miss.row <= 1e-5 && back_miss.bound <= 1e-6 && back_obj <= 1e-6) {
              ++restored;
            }
          }
          if (!dual) {
            EXPECT_EQ(kept, fit) << path;
            EXPECT_EQ(restored, fit) << path;
          }
        }
      }

      const auto& st = out.stats;
      printf(
        "PSC_MIP model=%s status=%d applied=%d dual=%d rows=%d cols=%d nnz=%d red_rows=%d "
        "red_cols=%d red_nnz=%d red_int=%d rounds=%d redundant=%lld singleton=%lld forcing=%lld "
        "par_rows=%d par_rows_after=%d fixed=%lld dual_fixed=%lld dominated=%lld dom_dup=%lld "
        "slack=%lld "
        "subst=%lld merges=%lld row_slacks=%lld bounds=%lld sweeps=%d coef=%lld coef_rows=%lld "
        "rebuilds=%d t_call=%.6f t_total=%.6f t_setup=%.6f t_rules=%.6f t_output=%.6f points=%d "
        "fit=%d kept=%d restored=%d worst_row=%.3g worst_int=%.3g worst_obj=%.3g worst_back=%.3g\n",
        name.c_str(),
        (int)out.status,
        (int)out.applied,
        (int)dual,
        out.n_rows_user,
        out.n_cols_user,
        out.nnz_user,
        out.n_rows_reduced,
        out.n_cols_reduced,
        out.nnz_reduced,
        out.n_integers_reduced,
        st.rounds,
        (long long)st.rows_redundant,
        (long long)st.rows_singleton,
        (long long)st.rows_forcing,
        (int)(out.rows.applied ? out.rows.found : 0),
        (int)(out.rows_after.applied ? out.rows_after.found : 0),
        (long long)st.cols_fixed,
        (long long)st.cols_dual_fixed,
        (long long)st.cols_dominated,
        (long long)st.cols_dominated_duplicates,
        (long long)st.slack_columns,
        (long long)st.substitutions,
        (long long)st.merges,
        (long long)st.row_slacks,
        (long long)st.bounds_tightened,
        st.propagation_sweeps,
        (long long)st.coefficients_tightened,
        (long long)st.rows_tightened,
        st.rebuilds,
        seconds,
        out.seconds,
        out.seconds_setup,
        st.t_total,
        out.seconds_output,
        points,
        fit,
        kept,
        restored,
        worst_row,
        worst_int,
        worst_obj,
        worst_back);
      fflush(stdout);
    } catch (const std::exception& e) {
      ADD_FAILURE() << path << ": " << e.what();
      printf("PSC_MIP_ERROR model=%s what=%s\n", path.c_str(), e.what());
      fflush(stdout);
    }
  }
}

}  // namespace cuopt::mathematical_optimization::test
