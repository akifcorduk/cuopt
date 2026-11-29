/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The models that the critics of the repair design built, as unit tests.
//
// Written by tools/numeric/unit_tests.py from the model files of tools/numeric/models and its
// table of tests: change the table and write the file again (README.md there).
// Each test states the exact outcome of its model, computed by tools/numeric/exact.py (branch
// and bound over an exact simplex method, in rationals on the doubles of the model), and
// checks it with the exact solver of the tests (test_numeric_support.hpp). "Today" is the
// engine of the milestone that wrote this file last, at its default options (M1 and M3
// merged: the switches singleton_rounding, column_crossing and rest_error in their new
// positions; implied_band at the tolerance share, where its default is held until M2 is
// merged, and at rounding in the tests whose options say so). A pending test names the
// milestone of the repair that makes it pass
// and the id of its entry in the catalogue of numerical defects
// (design_summaries/gpu_mip_presolve/numeric_defects/CATALOGUE.md, design/REPAIR_DESIGN.md).

#include "harness.hpp"
#include "test_numeric_support.hpp"

using namespace gprs;

namespace {

// S1_gain_then_int_root. validity critique, first batch (m_a.py) (1e4 c >= 20000.004; c - p
// = 0; p integer root)
model_t model_S1_gain_then_int_root()
{
  return numeric::make_model({{0., 10., 1, 1.}, {0., 10., 0, 0.}},
                             {{20000.004, inf, {{1, 10000.}}}, {0., 0., {{0, -1.}, {1, 1.}}}});
}

// S1c_gain_then_int_root_scale. validity critique, first batch (m_a.py) (1e4 c >= 20000.004;
// c - 0.5 p = 0; p integer root (scale 0.5))
model_t model_S1c_gain_then_int_root_scale()
{
  return numeric::make_model({{0., 20., 1, 1.}, {0., 10., 0, 0.}},
                             {{20000.004, inf, {{1, 10000.}}}, {0., 0., {{0, -0.5}, {1, 1.}}}});
}

// S1r_redundant_gain_then_int_root. validity critique, minimal forms of campaign models
// (m_f.py) (x2 + 1e4 x0 >= 20000 - 1.2e-6 (redundant for x0 >= 2); -1000 x1 + 2 x0 =
// 3.9999996, x1 integer)
model_t model_S1r_redundant_gain_then_int_root()
{
  return numeric::make_model(
    {{2., 1002., 0, 0.}, {0., 1., 1, 0.}, {0., 1., 0, 0.}},
    {{19999.9999988, inf, {{0, 10000.}, {2, 1.}}}, {3.9999996, 3.9999996, {{0, 2.}, {1, -1000.}}}});
}

// S1r2_redundant_gain2. validity critique, minimal forms of campaign models (m_f.py) (2 x1 +
// 2 x0 - 0.001 x2 <= 2004.0000004 (redundant), x1 - 3 p = 1000.0000009 - ... gain 2)
model_t model_S1r2_redundant_gain2()
{
  return numeric::make_model(
    {{0., 2., 1, -1.}, {0., 1000., 0, 0.}, {0., 10., 1, 0.}},
    {{2000333.3333336334, 2000333.3333336334, {{0, 1000000.}, {1, 0.3333333333333333}, {2, 1.}}},
     {-inf, 2004.0000004, {{0, 2.}, {1, 2.}, {2, -0.001}}}});
}

// S4_gain_then_transfer_rounding. validity critique, first batch (m_a.py) (1e6 c >=
// 2000000.4; c - p = 33300000.0; min p)
model_t model_S4_gain_then_transfer_rounding()
{
  return numeric::make_model(
    {{-1000000000., 1000000000., 0, 1.}, {0., 10., 0, 0.}},
    {{2000000.4, inf, {{1, 1000000.}}}, {33300000., 33300000., {{0, -1.}, {1, 1.}}}});
}

// UB1_band_times_alias_scale. validity critique, minimal forms of campaign models (m_f.py)
// (1000 p + 1e-4 c = 6e-7 (c = 6e-3 - 1e7 p), c in [-1, 0]; p + w + v = 1e-7, w, v in [0,
// 5e-8])
model_t model_UB1_band_times_alias_scale()
{
  return numeric::make_model(
    {{0., 1000., 0, 0.}, {-1., 0., 0, 0.}, {0., 5e-08, 0, -1.}, {0., 5e-08, 0, -1.}},
    {{6e-07, 6e-07, {{0, 1000.}, {1, 0.0001}}}, {1e-07, 1e-07, {{0, 1.}, {2, 1.}, {3, 1.}}}});
}

// BCH6_band_chain_of_six. validity critique, second batch (m_b.py) (x_k + x_{k+1} + v_k =
// 10, k = 1..6; each bound of x_k is 1.9e-7 inside the implied one)
model_t model_BCH6_band_chain_of_six()
{
  return numeric::make_model({{-inf, 3.99999886, 0, 0.},
                              {6.00000095, inf, 0, 0.},
                              {-inf, 2.99999924, 0, 0.},
                              {7.00000057, inf, 0, 0.},
                              {-inf, 1.99999962, 0, 0.},
                              {8.00000019, inf, 0, 0.},
                              {0., 1., 0, -1.},
                              {0., 1., 0, 1.},
                              {0., 1., 0, -1.},
                              {0., 1., 0, 1.},
                              {0., 1., 0, -1.},
                              {0., 1., 0, 1.},
                              {0., 1., 0, -1.}},
                             {{10., 10., {{0, 1.}, {1, 1.}, {7, 1.}}},
                              {10., 10., {{1, 1.}, {2, 1.}, {8, 1.}}},
                              {10., 10., {{2, 1.}, {3, 1.}, {9, 1.}}},
                              {10., 10., {{3, 1.}, {4, 1.}, {10, 1.}}},
                              {10., 10., {{4, 1.}, {5, 1.}, {11, 1.}}},
                              {10., 10., {{5, 1.}, {6, 1.}, {12, 1.}}}});
}

// XL1_band_after_singleton. validity critique, second batch (m_b.py) (design-ledger L1)
model_t model_XL1_band_after_singleton()
{
  return numeric::make_model(
    {{0., 0.99999985, 0, -1.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{-inf, 9999.9985, {{0, 10000.}}}, {1., 1., {{0, 1.}, {1, 0.5}, {2, 0.5}}}});
}

// XU_band_bound. validity critique, second batch (m_b.py) (design-units: band_bound.txt)
model_t model_XU_band_bound()
{
  return numeric::make_model(
    {{0., 10., 0, 1.}, {1., 3., 0, 0.}, {0.99999985, 3., 0, 0.}},
    {{20000., inf, {{0, 10000.}}}, {0., 0., {{0, 1.}, {1, -1.}, {2, -1.}}}});
}

// XL3_tightening_side_and_drift. validity critique, second batch (m_b.py) (inventory X2 /
// ledger L3)
model_t model_XL3_tightening_side_and_drift()
{
  return numeric::make_model(
    {{0., 100., 1, 1.}, {0., 100., 1, 1.}},
    {{100.00000095, inf, {{0, 0.9999999991}, {1, 2.}}}, {-inf, 150., {{0, 1.}, {1, 2.}}}});
}

// P1_X3. validity critique, first batch (m_a.py) (0.001 x + y <= -5e-7, x integer)
model_t model_P1_X3()
{
  return numeric::make_model({{0., 5., 1, 1.}, {0., 1., 0, 1.}},
                             {{-inf, -5e-07, {{0, 0.001}, {1, 1.}}}});
}

// LD1_drop_7units_reach1e9. validity critique, first batch (m_a.py) (c - p = 0; -p + (1 +
// 7*2^-52) c + z <= 5; p, c in [0, 1e9])
model_t model_LD1_drop_7units_reach1e9()
{
  return numeric::make_model(
    {{0., 1000000000., 0, -1.}, {0., 1000000000., 0, 0.}, {0., 10., 0, -1.}},
    {{0., 0., {{0, -1.}, {1, 1.}}}, {-inf, 5., {{0, -1.}, {1, 1.0000000000000016}, {2, 1.}}}});
}

// LD2_three_drops_reach1e8. validity critique, first batch (m_a.py) (three pairs, 7, 14 and
// 28 units, ranges 1e8)
model_t model_LD2_three_drops_reach1e8()
{
  return numeric::make_model({{0., 100000000., 0, -1.},
                              {0., 100000000., 0, 0.},
                              {0., 100000000., 0, -1.},
                              {0., 100000000., 0, 0.},
                              {0., 100000000., 0, -1.},
                              {0., 100000000., 0, 0.},
                              {0., 10., 0, -1.}},
                             {{0., 0., {{0, -1.}, {1, 1.}}},
                              {0., 0., {{2, -1.}, {3, 1.}}},
                              {0., 0., {{4, -1.}, {5, 1.}}},
                              {-inf,
                               5.,
                               {{0, -1.},
                                {1, 1.0000000000000016},
                                {2, -1.},
                                {3, 1.000000000000003},
                                {4, -1.},
                                {5, 1.0000000000000062},
                                {6, 1.}}}});
}

// VD1_small_row_bound_then_cross. validity critique, first batch (m_a.py) (1e-3 x >= 1e-3; x
// <= 0.9995 (row); x = 0.9995 is 5e-7 off)
model_t model_VD1_small_row_bound_then_cross()
{
  return numeric::make_model({{0., 10., 0, 1.}},
                             {{0.001, inf, {{0, 0.001}}}, {-inf, 0.9995, {{0, 1.}}}});
}

// VS1_three_rows_spread. validity critique, verdicts (m_g.py) (x = 1.0000006; y = 0.9999994;
// x - y = 0 (x = 1.0000002, y = 0.9999998: rows off by 4e-7, 4e-7, 4e-7))
model_t model_VS1_three_rows_spread()
{
  return numeric::make_model({{0., 10., 0, 1.}, {0., 10., 0, 1.}},
                             {{1.0000006, 1.0000006, {{0, 1.}}},
                              {0.9999994, 0.9999994, {{1, 1.}}},
                              {0., 0., {{0, 1.}, {1, -1.}}}});
}

// T4_start_cross_int_alias_over. validity critique, start step and integer alias (m_h.py)
// (1000 x - 1000 y in [1000+1.5e-6, 1000+9e-7] (x = y + 1 is 1.5e-6 off; relaxed
// infeasible))
model_t model_T4_start_cross_int_alias_over()
{
  return numeric::make_model({{0., 10., 1, 1.}, {0., 10., 1, 0.}},
                             {{1000.0000015, 1000.0000009, {{0, 1000.}, {1, -1000.}}}});
}

// ZONE_24_2600. synthesis, reruns of critique claims (m_s.py) (x0 int [-1,0], x1 int [0,5],
// x2 int [0,1]; 11000.0000009 <= 1e4 x2 + 1e4 x1 - 1000 x0; 1e-4 x2 <= 0)
model_t model_ZONE_24_2600()
{
  return numeric::make_model(
    {{-1., 0., 1, 0.}, {0., 5., 1, 0.}, {0., 1., 1, 0.}},
    {{11000.0000009, inf, {{0, -1000.}, {1, 10000.}, {2, 10000.}}}, {-inf, 0., {{2, 0.0001}}}});
}

// subtree_chain. GPU critique (critique-gpu-and-way/models/subtree_chain.txt) (a - 1e4 r =
// 0; r - c = 0; 1e4 c - d = 0; c in [5e-7, 1], r in [-1, 0]: a tolerance inside an alias
// tree, times the rows below)
model_t model_subtree_chain()
{
  return numeric::make_model(
    {{-100000., 100000., 0, 0.}, {-1., 0., 0, 0.}, {5e-07, 1., 0, 0.}, {-10000., 10000., 0, 0.}},
    {{0., 0., {{0, 1.}, {1, -10000.}}},
     {0., 0., {{1, 1.}, {2, -1.}}},
     {0., 0., {{2, 10000.}, {3, -1.}}}});
}

}  // namespace

// S1_gain_then_int_root [S1], options: the defaults.
// Exact: optimal 3; relaxed by 1e-6: optimal 2.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 2; over 1 postsolved
// points row 0.004, bound 0.
// Fails today: reduced model optimal 2, exact optimal 3; a postsolved point is off: row
// 0.004, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_S1_gain_then_int_root, "M2", "S1")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_S1_gain_then_int_root(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// S1c_gain_then_int_root_scale [S1c], options: the defaults.
// Exact: optimal 5; relaxed by 1e-6: optimal 4.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 4; over 1 postsolved
// points row 0.004, bound 0.
// Fails today: reduced model optimal 4, exact optimal 5; a postsolved point is off: row
// 0.004, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_S1c_gain_then_int_root_scale, "M2", "S1c")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_S1c_gain_then_int_root_scale(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "5", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "5", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// S1r_redundant_gain_then_int_root [S1r], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0.002, bound 2e-07.
// Fails today: a postsolved point is off: row 0.0019988, bound 2e-07, integer 0.
GPRS_PENDING_TEST(numeric_S1r_redundant_gain_then_int_root, "M2", "S1r")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_S1r_redundant_gain_then_int_root(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// S1r2_redundant_gain2 [S1r2], options: the defaults.
// Exact: optimal -2; relaxed by 1e-6: optimal -2.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2; over 1 postsolved
// points row 1.4e-06, bound 9e-07.
// Fails today: a postsolved point is off: row 1.40024645e-06, bound 9.00123268e-07, integer
// 0.
GPRS_PENDING_TEST(numeric_S1r2_redundant_gain2, "M2", "S1r2")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_S1r2_redundant_gain2(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// S4_gain_then_transfer_rounding [S4], options: the defaults.
// Exact: optimal -33299997.999999601 = -71511201183431845006541/2147483648000000; relaxed by
// 1e-6: optimal -33299998.0000006.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -33299997.999999601;
// over 1 postsolved points row 0.00139, bound 0.
// Fails today: a postsolved point is off: row 0.00139393797, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_S4_transfer_rounding, "M2", "S4")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_S4_gain_then_transfer_rounding(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-71511201183431845006541/2147483648000000", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// UB1_band_times_alias_scale [UB1], options: flags --implied-band rounding.
// Exact: optimal -9.939999999999999e-08 = -469403228397242713/4722366482869645213696000;
// relaxed by 1e-6: optimal -1.1004001e-06.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -9.9999999999999995e-08; over 1 postsolved points row 6e-10, bound 0.
GPRS_TEST(numeric_UB1_band_times_alias_scale)
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_UB1_band_times_alias_scale(), options);
  numeric::expect_exact(j,
                        numeric::outcome_t::optimal,
                        "-469403228397242713/4722366482869645213696000",
                        GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// UB1_band_times_alias_scale [UB1], options: the defaults.
// Exact: optimal -9.939999999999999e-08 = -469403228397242713/4722366482869645213696000;
// relaxed by 1e-6: optimal -1.1004001e-06.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -9.9999999999999995e-08; over 1 postsolved points row 1.83e-23, bound 0.006.
// Fails today: a postsolved point is off: row 1.83419903e-23, bound 0.006, integer 0.
GPRS_PENDING_TEST(numeric_UB1_band_times_alias_scale_default, "M3", "UB1")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_UB1_band_times_alias_scale(), options);
  numeric::expect_exact(j,
                        numeric::outcome_t::optimal,
                        "-469403228397242713/4722366482869645213696000",
                        GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// BCH6_band_chain_of_six [BCH6], options: flags --implied-band rounding.
// Exact: optimal -3.9999988599999998 = -2251799171922301/562949953421312; relaxed by 1e-6:
// optimal -4.0000058599999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -4; over 1 postsolved
// points row 1.9e-07, bound 0.
GPRS_TEST(numeric_BCH6_band_chain_of_six)
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_BCH6_band_chain_of_six(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-2251799171922301/562949953421312", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// BCH6_band_chain_of_six [BCH6], options: the defaults.
// Exact: optimal -3.9999988599999998 = -2251799171922301/562949953421312; relaxed by 1e-6:
// optimal -4.0000058599999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -4; over 1 postsolved
// points row 0, bound 1.14e-06.
// Fails today: a postsolved point is off: row 0, bound 1.14e-06, integer 0.
GPRS_PENDING_TEST(numeric_BCH6_band_chain_of_six_default, "M3", "BCH6")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_BCH6_band_chain_of_six(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-2251799171922301/562949953421312", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// XL1_band_after_singleton [XL1], options: flags --implied-band rounding.
// Exact: optimal -0.5 = -1/2; relaxed by 1e-6: optimal -0.99999985009999992.
// Today: status reduced, reduced model 1 rows 3 cols: optimal -0.5; over 7 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_XL1_band_after_singleton)
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_XL1_band_after_singleton(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1/2", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1/2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// XL1_band_after_singleton [XL1], options: the defaults.
// Exact: optimal -0.5 = -1/2; relaxed by 1e-6: optimal -0.99999985009999992.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1; over 1 postsolved
// points row 0.0015, bound 1.5e-07.
// Fails today: reduced model optimal -1, exact optimal -0.5; a postsolved point is off: row
// 0.0015, bound 1.5e-07, integer 0.
GPRS_PENDING_TEST(numeric_XL1_band_after_singleton_default, "M3", "XL1")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_XL1_band_after_singleton(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1/2", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1/2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// XU_band_bound [XU], options: flags --implied-band rounding.
// Exact: optimal 2; relaxed by 1e-6: optimal 1.9999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 2; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_band_bound)
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_XU_band_bound(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "2", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// XU_band_bound [XU], options: the defaults.
// Exact: optimal 2; relaxed by 1e-6: optimal 1.9999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1.99999985; over 1
// postsolved points row 0.0015, bound 0.
// Fails today: reduced model optimal 1.99999985, exact optimal 2; a postsolved point is off:
// row 0.0015, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_band_bound_default, "M3", "band_bound")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_XU_band_bound(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "2", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// XL3_tightening_side_and_drift [XL3], options: the defaults.
// Exact: optimal 51; relaxed by 1e-6: optimal 50.
// Today: status reduced, reduced model 1 rows 2 cols: optimal 50; over 5 postsolved points
// row 1.04e-06, bound 0.
// Fails today: reduced model optimal 50, exact optimal 51; a postsolved point is off: row
// 1.04e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_X2_tightening_shared, "M4", "X2")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_XL3_tightening_side_and_drift(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "51", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "51", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// P1_X3 [P1], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal -9.9999999999999995e-07.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_X3_propagation_crossing)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_P1_X3(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// LD1_drop_7units_reach1e9 [LD1], options: the defaults.
// Exact: optimal -1000000004.9999985 = -8796093066188451439165/8796093022208; relaxed by
// 1e-6: optimal -1000000005.0000014.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1000000005; over 1
// postsolved points row 1.55e-06, bound 0.
// Fails today: a postsolved point is off: row 1.55431223e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_LD1, "M2", "LD1")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_LD1_drop_7units_reach1e9(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-8796093066188451439165/8796093022208", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-8796093066188451439165/8796093022208", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// LD2_three_drops_reach1e8 [LD2], options: the defaults.
// Exact: optimal -300000004.99999893 = -5277655901285711081455/17592186044416; relaxed by
// 1e-6: optimal -300000005.0000059.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -300000005; over 1
// postsolved points row 1.09e-06, bound 0.
// Fails today: a postsolved point is off: row 1.08801856e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_LD2, "M2", "LD2")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_LD2_three_drops_reach1e8(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-5277655901285711081455/17592186044416", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-5277655901285711081455/17592186044416", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// VD1_small_row_bound_then_cross [VD1], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 0.999.
// Today: status infeasible.
// Fails today: status infeasible.
GPRS_PENDING_TEST(numeric_VD1, "M5", "VD1")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_VD1_small_row_bound_then_cross(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// VS1_three_rows_spread [VS1], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 1.9999981999999998.
// Today: status infeasible.
// Fails today: status infeasible.
GPRS_PENDING_TEST(numeric_VS1, "M5", "VS1")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_VS1_three_rows_spread(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// T4_start_cross_int_alias_over [T4], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: infeasible.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1; over 1 postsolved
// points row 1.5e-06, bound 0.
// Fails today: status reduced_to_empty, reduced model optimal 1.
GPRS_PENDING_TEST(numeric_T4_start_cross_int_alias_over, "M4", "T4")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_T4_start_cross_int_alias_over(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_infeasible(j, GPRS_NUMERIC_AT);
}

// ZONE_24_2600 [ZONE], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_zone_24_2600)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_ZONE_24_2600(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_default)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: flags --primal-only.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_primal)
{
  options_t options;
  options.primal_only = true;
  numeric::judged_t j = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: off row_rules.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0.005, bound 0.
// Fails today: the structure check is not silent.
GPRS_PENDING_TEST(numeric_subtree_chain_off_row_rules, "M2", "chain")
{
  options_t options;
  options.enabled[rule::row_rules] = false;
  numeric::judged_t j              = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: off propagation.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_off_propagation)
{
  options_t options;
  options.enabled[rule::propagation] = false;
  numeric::judged_t j                = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: off tightening.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_off_tightening)
{
  options_t options;
  options.enabled[rule::tightening] = false;
  numeric::judged_t j               = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: off doubleton.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_off_doubleton)
{
  options_t options;
  options.enabled[rule::doubleton] = false;
  numeric::judged_t j              = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: off parallel_rows.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_off_parallel_rows)
{
  options_t options;
  options.enabled[rule::parallel_rows] = false;
  numeric::judged_t j                  = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: off dual_fixing.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_off_dual_fixing)
{
  options_t options;
  options.enabled[rule::dual_fixing] = false;
  numeric::judged_t j                = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: off simple_probing.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_off_simple_probing)
{
  options_t options;
  options.enabled[rule::simple_probing] = false;
  numeric::judged_t j                   = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: off singleton_cols.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_subtree_chain_off_singleton_cols)
{
  options_t options;
  options.enabled[rule::singleton_cols] = false;
  numeric::judged_t j                   = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}

// subtree_chain [chain], options: only doubleton.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0.005, bound 0.
// Fails today: the structure check is not silent.
GPRS_PENDING_TEST(numeric_subtree_chain_dbl, "M2", "chain")
{
  options_t options;
  options.enabled[rule::row_rules]      = false;
  options.enabled[rule::propagation]    = false;
  options.enabled[rule::tightening]     = false;
  options.enabled[rule::parallel_rows]  = false;
  options.enabled[rule::dual_fixing]    = false;
  options.enabled[rule::simple_probing] = false;
  options.enabled[rule::singleton_cols] = false;
  options.enabled[rule::dual_cols]      = false;
  options.enabled[rule::parallel_cols]  = false;
  numeric::judged_t j                   = numeric::judge(model_subtree_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_structure(j, GPRS_NUMERIC_AT);
}
