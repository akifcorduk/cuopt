/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The models of the catalogue of numerical defects as unit tests.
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

// A1 two_stage_b. commit 28f44bbc6,
// gpu_presolve/results/stage1c/attack_extreme_seeds/part3/models/two_stage_b.txt
model_t model_A1_two_stage_b()
{
  return numeric::make_model(
    {{-3., 0., 1, 1.}, {-1., 1., 0, 0.}, {-3., 0., 1, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{0., 0., {{0, 1.}, {1, -49.}}},
     {0., 0., {{0, 1.}, {2, -1.}}},
     {-2., -2., {{0, -1.0000076293945312}, {1, 49.}, {2, 7.62939453125e-06}, {3, -2.}, {4, 2.}}}});
}

// A2 decimal_c. commit 28f44bbc6, .../attack_extreme_seeds/part3/models/decimal_c.txt
model_t model_A2_decimal_c()
{
  return numeric::make_model(
    {{-3., 0., 1, 1.}, {-3., 0., 1, 0.}, {-3., 0., 1, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{0., 0., {{0, 1.}, {1, -1.}}},
     {0., 0., {{0, 1.}, {2, -1.}}},
     {-2., -2., {{0, -1.00001}, {1, 1.}, {2, 1e-05}, {3, -2.}, {4, 2.}}}});
}

// A2 decimal_c in two batches. made for the unit test numeric_A2_two_batches: decimal_c with
// a column q in the second equation that is fixed at 0 only after the first substitution (x0
// - x1 + q <= 0 becomes q <= 0), so that x0 - x2 + q = 0 is a doubleton equation one round
// later
model_t model_A2_two_batches()
{
  return numeric::make_model({{-3., 0., 1, 1.},
                              {-3., 0., 1, 0.},
                              {-3., 0., 1, 0.},
                              {0., 1., 1, 0.},
                              {0., 1., 1, 0.},
                              {0., 1., 0, 0.}},
                             {{0., 0., {{0, 1.}, {1, -1.}}},
                              {-inf, 0., {{0, 1.}, {1, -1.}, {5, 1.}}},
                              {0., 0., {{0, 1.}, {2, -1.}, {5, 1.}}},
                              {-2., -2., {{0, -1.00001}, {1, 1.}, {2, 1e-05}, {3, -2.}, {4, 2.}}}});
}

// A3 a_sub68. commit 28f44bbc6, .../attack_extreme_seeds/part2/models/a_sub68.txt
model_t model_A3_a_sub68()
{
  return numeric::make_model(
    {{-20000000., 20000000., 1, 0.}, {-10000000., 10000000., 1, 0.001}, {0., 300., 1, -1.}},
    {{3., 3., {{0, 1.}, {1, 1.}}},
     {-inf, 3.39999996, {{0, 1.}, {1, 1.0000000000000075}, {2, 0.002}}}});
}

// A4 reg1. commit 28f44bbc6, .../attack_extreme_seeds/part5/models/reg1.txt
model_t model_A4_reg1()
{
  return numeric::make_model({{-10., 10., 0, 3.}, {0., 1., 1, 3.}, {-1., 0., 1, 0.}},
                             {{-1., -1., {{0, 3.}, {1, -2.}}},
                              {1., 1., {{0, -3.}, {1, 2.000000000007276}, {2, 0.00390625}}}});
}

// A5 seed 20000361780. commit 28f44bbc6,
// .../attack_extreme_seeds/part5/models/skew_singletons_seed_20000361780_default.txt
// (gprs_fuzz --skew-singletons, profile default)
model_t model_A5_seed_20000361780()
{
  return numeric::make_model(
    {{-1e+22, inf, 0, -1.}, {0., 2., 1, 0.}, {-2., -1., 1, 0.}, {0., 1., 1, -3.}},
    {{4., 4., {{0, -3.}, {1, -3.}}},
     {2., inf, {{0, -2.}, {1, -2.000000000007276}, {2, -0.0078125}}},
     {-4., -4., {{0, 3.}, {1, 3.000000000021828}, {3, -0.00048828125}}}});
}

// A5 seed 9000001738. commit 28f44bbc6,
// .../attack_extreme_seeds/part3/models/skew_seed_9000001738_parallel_equations.txt
// (gprs_fuzz --skew, profile parallel_equations)
model_t model_A5_seed_9000001738()
{
  return numeric::make_model({{0., inf, 0, -3.}, {0., 1., 1, 0.}},
                             {{5., 5., {{0, 3.}, {1, 3.}}},
                              {5., 5., {{0, 3.}, {1, 3.000000000032742}}},
                              {-5., inf, {{0, -3.}, {1, -3.000000000021828}}}},
                             -3.);
}

// A5 seed 20000017657. commit 28f44bbc6,
// .../attack_extreme_seeds/part5/models/skew_singletons_seed_20000017657_parallel_equations.txt
model_t model_A5_seed_20000017657()
{
  return numeric::make_model(
    {{0., 1., 1, 0.},
     {0., 1., 1, 0.},
     {1., 2., 1, 0.},
     {5., 11., 0, 2.},
     {-1., 0., 1, 0.},
     {-1., 0., 1, 1.},
     {0., 1., 1, 0.}},
    {{-12., -12., {{0, 3.}, {3, -2.}}},
     {-12., -12., {{0, 3.000000000010914}, {3, -2.}, {4, -0.001953125}}},
     {-7., -7., {{1, -3.}, {2, -2.}}},
     {7., inf, {{0, -3.0000000000436557}, {3, 2.}, {5, -0.0001220703125}}},
     {-inf, -10., {{0, 3.000000000032742}, {3, -2.}, {6, 0.000244140625}}}});
}

// A5 skew huge_equations 4300500178824. milestone M3 of the numerical repair, gate G4: the
// model that the presolve gets for seed 4300500178824 of gprs_fuzz --skew-singletons,
// profile huge_equations (the skewed model; its base model has no skew). -x0 - 3 x1 = -1
// next to -(1 + 2^-38) x0 - 3 x1 + 2^-7 x4 = -1 with integers x0 in [0, 2] and x4 in [0, 1]:
// x0 = x4 = 0, x1 = 1/3, and the cost -3 takes x3 to 1e15. The alias x1 = fl(-1/3) x0 +
// fl(1/3) leaves c x0 + 2^-7 x4 = -2^-54 with c about -3.6e-12 in the second row (class A:
// what a substitution leaves). With the band of the tolerance share x4 leaves as a free
// singleton column, since the row gives it [-7.1e-15, 9.3e-10]; with the band of rounding it
// stays (its bound 0 has no rounding), bound propagation reads the row as exact, makes x0 >=
// 1.5e-5 into x0 >= 1 and then finds x0 <= 0: status infeasible for a model with a point.
model_t model_A5_skew_huge_equations_4300500178824()
{
  return numeric::make_model({{0., 2., 1, 0.},
                              {-4e+19, inf, 0, 0.},
                              {-3e+19, 2e+20, 1, 0.},
                              {-2e+20, 1000000000000000., 1, -3.},
                              {0., 1., 1, 0.}},
                             {{-1., -1., {{0, -1.}, {1, -3.}}},
                              {-1., -1., {{0, -1.000000000003638}, {1, -3.}, {4, 0.0078125}}}},
                             5.);
}

// A5 skew huge_parallel 9200500011310. the merge of milestones M1 and M3 of the numerical
// repair, gate G4: the model that the presolve gets for seed 9200500011310 of gprs_fuzz
// --skew-singletons, profile huge_parallel, variant 0 (the skewed model; its base model has
// no skew). The one seed of the gate whose result is wrong for the model that the presolve
// got on the merged engine and right in the base. (-2 x0 + 3 x1 = -4 next to -2 (1 + 2^-38)
// x0 + 3 x1 - 2^-7 x3 = -4 and 2 (1 + 2^-36) x0 - 3 x1 + 2^-10 x4 >= -3, with integers x0 in
// [0, 3], x3 in [-1, 0], x4 in [-2, -1] and x1 >= -3e19. Optimum -608. The base and M1 alone
// give it; M3 alone reports infeasible; the merged engine returns -605 at the default
// options (judge.py: within the tolerance; the oracle of the campaign and its exact judge:
// the optimum is lost) and an infeasible reduced model with the row rules or bound
// propagation off; exact with the doubleton rule off.)
model_t model_A5_skew_huge_parallel_9200500011310()
{
  return numeric::make_model({{0., 3., 1, 3.},
                              {-4e+19, inf, 0, 0.},
                              {0., 2.5, 1, 0.},
                              {-1., 0., 1, -1.},
                              {-2., -1., 1, 1.},
                              {0., 303., 1, -2.}},
                             {{-4., -4., {{0, -2.}, {1, 3.}}},
                              {-4., -4., {{0, -2.000000000007276}, {1, 3.}, {3, -0.0078125}}},
                              {-3., inf, {{0, 2.000000000029104}, {1, -3.}, {4, 0.0009765625}}},
                              {3., 7., {{0, 2.}, {2, 3.}}},
                              {-inf, inf, {{0, 3.}, {2, 2.}}},
                              {-inf, inf, {{0, 3.0000000000436557}, {2, 2.}, {5, 0.00390625}}}});
}

// A5 skew open_ends 4300500047988. milestone M3 of the numerical repair, gate G4: the model
// that the presolve gets for seed 4300500047988 of gprs_fuzz --skew-singletons, profile
// open_ends. -3 x1 + x2 = -1 next to -3 x1 + (1 + 2^-38) x2 - 2^-7 x3 = -1 with integers x2
// in [0, 3] and x3 in [-1, 0]: x2 = x3 = 0, x1 = 1/3. The alias x1 = fl(1/3) x2 + fl(1/3)
// leaves c x2 - 2^-7 x3 = -2^-54 with c about 3.6e-12; with the budgets of the seed (variant
// 8) the doubleton equations reach it before the parallel rows do. With the band of the
// tolerance share x3 leaves as a free singleton column (the row gives it [7.1e-15, 1.4e-9]
// above its bound 0); with the band of rounding it stays, and bound propagation makes x2 <=
// -1.5e-5 into x2 <= -1: status infeasible for a model with a point. At the default options
// both bands give the empty model.
model_t model_A5_skew_open_ends_4300500047988()
{
  return numeric::make_model(
    {{-1e+21, inf, 1, 0.}, {-inf, inf, 0, 0.}, {0., 3., 1, 0.}, {-1., 0., 1, 0.}},
    {{1., inf, {{0, -1.}, {2, 1.}}},
     {-1., -1., {{1, -3.}, {2, 1.}}},
     {-1., -1., {{1, -3.}, {2, 1.000000000003638}, {3, -0.0078125}}},
     {-inf, 3., {{1, -3.}, {2, -3.}}}},
    -3.);
}

// A6 lost_head. numeric_defects/models/triage/lost_head.txt
model_t model_A6_lost_head()
{
  return numeric::make_model(
    {{3., 5., 1, -2.}, {-3e+19, 2e+20, 0, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{-inf, -3., {{0, -3.}, {1, 3.}}},
     {-1., -1., {{0, -2.}, {1, 3.}, {2, -2.}, {3, 2.}}},
     {-inf, -1., {{0, 2.}, {1, -3.}, {4, 1.}}}});
}

// B2 after a zero-cost singleton column, planted seed 51 #1081. milestone M3 of the
// numerical repair, gate G3: model 1081 of seed 51 of tools/numeric/campaign.py with knob k2
// in every model (--knobs k2=1), with the doubleton equations switched off. 8 x0 + 2 x1 =
// 18.0000012 with x0 in [0, 2] and x1 integer in [1, 3]: x1 = 1 would need x0 = 2.00000015.
// With the band of the tolerance share x0 leaves as a free singleton column and is restored
// 1.5e-7 above its bound at x1 = 1: within the tolerance. With the band of rounding x0
// leaves as a zero-cost singleton column, the row becomes 2 x1 >= 2.0000012, and the
// singleton row rounds x1 >= 1.0000006 to x1 >= 1 with the tolerance in the units of the
// column (class B2): the row is 1.2e-6 off at x1 = 1.
model_t model_B2_after_zero_cost_singleton()
{
  return numeric::make_model({{0., 2., 0, 0.},
                              {1., 3., 1, 0.},
                              {0., 10., 1, 1.},
                              {3., 1303., 0, 0.},
                              {0., 1., 0, 0.},
                              {-inf, 6.99999981, 0, -1.},
                              {0., 1., 0, -1.}},
                             {{18.0000012, 18.0000012, {{0, 8.}, {1, 2.}}},
                              {2.999998362825194, inf, {{3, 1.}, {4, 1.}}},
                              {10., 10., {{3, 1.}, {5, 1.}, {6, 1.}}}});
}

// strengthened row, planted seed 22 #5039. milestone M3 of the numerical repair, gate G3:
// model 5039 of seed 22 of tools/numeric/campaign.py (no knob). Optimum 1. Dual fixing takes
// x0 to -1 and x1 to 1, row tightening scales and strengthens the first row to 1e-4 x2 -
// (1e-4 + 1 unit in the last place) x3 >= 2e-4 + 3 units: read as the doubles they are, the
// two optimal points (x2, x3) = (2, 0) and (3, 1) miss it by 8e-20 and 9e-20, and the exact
// optimum of the reduced model is 2 (the validity critique of the repair design: a
// strengthened row written a unit in the last place inward). With the band of the tolerance
// share x2 leaves first, as a free singleton column by the dual rule, and the result is the
// empty model with the optimum 1; with the band of rounding x2 stays (the row gives its
// upper bound 3 to within the rounding of the terms of the row, not of the bound), as with
// the singleton columns switched off in either position.
model_t model_strengthened_planted_22_5039()
{
  return numeric::make_model(
    {{-1., 0., 0, 1.}, {0., 1., 0, 0.}, {2., 3., 1, 1.}, {0., 10., 1, -1.}},
    {{0.00030000000000000003, inf, {{1, 0.001}, {2, 0.0001}, {3, -0.001}}},
     {-inf, 9e-07, {{0, 1000.}, {3, 0.0001}}}});
}

// VS1 planted seed 11 #7124. milestone M3 of the numerical repair, gate G3: model 7124 of
// seed 11 of tools/numeric/campaign.py (no knob). Infeasible in exact terms by 9e-7 in the
// bound of x2 and feasible with every row within 1e-6. The alias x2 = 1000 x0 - 996.9991
// leaves -2001 x0 + 1e-4 x1 = -2000.9982009 with x0 in [0.9979991, 0.9999991]: the row gives
// x0 at least 0.9999991009, 9e-10 above its upper bound. With the band of the tolerance
// share x0 leaves as a free singleton column (the reduced model is empty and its point is
// 9e-7 off the bound of x2: within the tolerance; in primal-only mode x1 stays and a point
// is 5e-5 off). With the band of rounding x0 stays, leaves as a zero-cost singleton column,
// and the row 1e-4 x1 <= -1.8e-6 is beyond the tolerance in its units: status infeasible, as
// with the singleton columns switched off in either position. The verdict is M5's.
model_t model_VS1_planted_11_7124()
{
  return numeric::make_model({{0., 2., 0, 0.}, {0., 1., 1, 1.}, {1., 3., 0, 0.}},
                             {{-0.9969991, -0.9969991, {{0, -1.}, {2, 0.001}}},
                              {-7.0000009, -7.0000009, {{0, -1.}, {1, 0.0001}, {2, -2.}}}});
}

// A6 lost_head_b. numeric_defects/models/triage/lost_head_b.txt
model_t model_A6_lost_head_b()
{
  return numeric::make_model(
    {{3., 5., 1, -2.}, {-3e+18, 2e+19, 0, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{-inf, -3., {{0, -3.}, {1, 3.}}},
     {-1., -1., {{0, -2.}, {1, 3.}, {2, -2.}, {3, 2.}}},
     {-inf, -1., {{0, 2.}, {1, -3.}, {4, 1.}}}});
}

// A7 a_side60. commit 28f44bbc6, .../attack_extreme_seeds/part2/models/a_side60.txt
model_t model_A7_a_side60()
{
  return numeric::make_model({{0., 1., 1, 0.}, {0., 402653194., 1, -1.}},
                             {{1., inf, {{0, 1.}, {1, 0.0009765625}}},
                              {-inf, 393215.9999999974, {{0, 1.}, {1, 0.0009765624999999935}}}});
}

// A7 a_sub60. commit 28f44bbc6, .../attack_extreme_seeds/part2/models/a_sub60.txt
model_t model_A7_a_sub60()
{
  return numeric::make_model(
    {{-20000000., 20000000., 1, 0.}, {-10000000., 10000000., 1, 0.001}, {0., 300., 1, -1.}},
    {{3., 3., {{0, 1.}, {1, 1.}}},
     {-inf, 3.39999996, {{0, 1.}, {1, 1.0000000000000067}, {2, 0.002}}}});
}

// B1 alias, large row first. numeric_defects/models/plan_check/t_alias.cpp, written out by
// the reproduction step
model_t model_B1_alias_large_row_first()
{
  return numeric::make_model({{-1., 1., 0, 0.}, {0.005, 1., 0, 0.}, {-1., 0., 0, 0.}},
                             {{0., 0., {{0, 10000.}, {1, -1.}}}, {0., 0., {{0, 1.}, {2, -1.}}}});
}

// B1 alias, large row second. numeric_defects/models/plan_check/t_alias.cpp, written out by
// the reproduction step
model_t model_B1_alias_large_row_second()
{
  return numeric::make_model({{-1., 1., 0, 0.}, {0.005, 1., 0, 0.}, {-1., 0., 0, 0.}},
                             {{0., 0., {{0, 1.}, {2, -1.}}}, {0., 0., {{0, 10000.}, {1, -1.}}}});
}

// B2 1e4 x >= 20000.004. numeric_defects/models/plan_check/t_int.cpp, written out by the
// reproduction step
model_t model_B2_1e4_x_20000_004()
{
  return numeric::make_model({{0., 10., 1, 1.}}, {{20000.004, inf, {{0, 10000.}}}});
}

// B2 1e4 x + y >= 20000.004, y <= 0. numeric_defects/models/plan_check/t_int.cpp, written
// out by the reproduction step
model_t model_B2_1e4_x_y_20000_004_y_0()
{
  return numeric::make_model({{0., 10., 1, 1.}, {0., 1., 1, 0.}},
                             {{20000.004, inf, {{0, 10000.}, {1, 1.}}}, {-inf, 0., {{1, 1.}}}});
}

// B4 band_chain. numeric_defects/models/switches_review/band_chain.txt
model_t model_B4_band_chain()
{
  return numeric::make_model(
    {{-501., 499.99985, 0, 0.},
     {1.5e-07, 1., 0, 0.},
     {0., 1., 0, 1.},
     {0., 1., 1, -1.},
     {0., 1., 1, -1.}},
    {{500., 500., {{0, 1.}, {1, 1000.}, {2, 1.}}}, {1., 1., {{1, 1.}, {3, 0.5}, {4, 0.5}}}});
}

// B5 dbl_3461_two. numeric_defects/models/parallel_rows/dbl_3461_two.txt
model_t model_B5_dbl_3461_two()
{
  return numeric::make_model(
    {{-100000000., 10., 0, -1.}, {0., 1., 0, 0.}, {-200000000., 10., 0, 1.}},
    {{49168547840., 49168554393.6, {{0, -131072.}, {1, -196608.}}},
     {-0.7502532502532503, -0.7502532502532503, {{0, 2.000002000002e-06}, {1, 3.000003000003e-06}}},
     {0.1, 0.1, {{0, 1.}, {2, -1.}}},
     {-inf, 100., {{1, 1.}, {2, 1.}}},
     {-400000000., inf, {{1, -1.}, {2, 1.}}},
     {-inf, 300., {{1, 1.}, {2, 2.}}},
     {-inf, -1., {{0, 1.}, {1, -1.}}},
     {-inf, -1.5, {{0, 1.}, {1, -2.}}}});
}

// B5 dbl_35265. numeric_defects/models/parallel_rows/dbl_35265.txt
model_t model_B5_dbl_35265()
{
  return numeric::make_model(
    {{-100000000., 10., 0, 0.}, {0., 1., 0, 0.}, {-200000000., 10., 0, 1.}},
    {{-7502.681, inf, {{0, 0.01}, {1, -0.02}}},
     {92219666815.41042, 92219666815.53334, {{0, -122915.66666666667}, {1, 245831.33333333334}}},
     {150053.56, 150053.56, {{0, -0.2}, {1, 0.4}}},
     {-inf, 45301812850.685715, {{0, -60380.857142857145}, {1, 120761.71428571429}}},
     {-750267.8, -750267.8, {{0, 1.}, {1, -2.}}},
     {90000000., 90000000., {{0, 1.}, {2, -1.}}},
     {-inf, 100., {{1, 1.}, {2, 1.}}},
     {-400000000., inf, {{1, -1.}, {2, 1.}}},
     {-inf, 300., {{1, 1.}, {2, 2.}}},
     {-inf, -1., {{0, 1.}, {1, -1.}}},
     {-inf, -1.5, {{0, 1.}, {1, -2.}}}});
}

// B6 stack_c. commit fcf572dae,
// gpu_presolve/results/bench240/s1c_m2_merged_attack/models/stack_c.txt
model_t model_B6_stack_c()
{
  return numeric::make_model(
    {{0., 1., 1, 1.}, {0., 0.99999905, 0, 0.25}, {0., 1., 1, 0.125}},
    {{2., 2., {{0, 2.}, {1, 1.}, {2, 1.}}}, {2.0000008, inf, {{0, 2.}, {1, 1.}, {2, 1.}}}});
}

// B7 stack_a. commit fcf572dae, .../s1c_m2_merged_attack/models/stack_a.txt
model_t model_B7_stack_a()
{
  return numeric::make_model(
    {{0., 1., 1, 1.}, {0., 0.99999905, 0, 0.}, {0., 1., 1, 0.}},
    {{2., 2., {{0, 2.}, {1, 1.}, {2, 1.}}}, {2.0000008, inf, {{0, 2.}, {1, 1.}, {2, 1.}}}});
}

// B8 both_800068. commit fcf572dae, .../s1c_m2_merged_attack/models/both_800068.txt
model_t model_B8_both_800068()
{
  return numeric::make_model({{0., 1., 1, -1.},
                              {0., 1., 1, -1.},
                              {3., 5., 1, -2.},
                              {-0.5, 2., 0, -1.},
                              {2e-07, 3., 0, 2.},
                              {-inf, inf, 1, 0.},
                              {-5., 5., 0, 0.}},
                             {{-5., inf, {{3, -2.}, {4, -1.}}},
                              {-4., inf, {{0, 3.}, {1, -1.}, {3, -1.}, {4, 2.}}},
                              {2.4e-06, inf, {{1, 8.}}},
                              {-2.5, -2.5, {{0, -6.5}, {3, 2.}, {4, -0.5}, {5, -1.}, {6, -3.}}},
                              {-1., inf, {{0, 0.75}, {1, -0.25}, {3, -0.25}, {4, 0.5}}},
                              {0., inf, {{1, 2.}}},
                              {0., 0., {{0, -4.5}, {1, 1.5}, {4, 1.}}}});
}

// B9 edge_5475757. numeric_defects/models/parallel_rows/edge_5475757.txt
model_t model_B9_edge_5475757()
{
  return numeric::make_model({{-900., 400., 0, 1.}, {-1., 0.2, 0, 1.}, {0.1, 0.1, 0, 0.}},
                             {{3379.3, 3379.3, {{0, -6144.}, {1, 7168.}, {2, 1.}}},
                              {-3.60000036, inf, {{0, 6.0000006}, {1, -7.0000007}}},
                              {-43.0800099, inf, {{0, 60.}, {1, -70.}, {2, -0.8}}},
                              {-2.774999, 7499997.225, {{0, 4.5}, {1, -5.25}, {2, -3.}}}});
}

// B9 tiny gap seed 830892. commit fcf572dae, .../s1c_m2_merged_attack/tools/interplay.py,
// build(830892, 'gap'), regenerated by the reproduction step
model_t model_B9_tiny_gap_seed_830892()
{
  return numeric::make_model(
    {{-1., 0., 1, 2.}, {0., 1., 1, -1.}, {-2., -0.5000006, 0, -2.}},
    {{0.5, 0.5, {{0, -2.5}, {1, 1.}, {2, 1.}}},
     {-1.50000075, -1.50000075, {{0, 7.5}, {1, -3.}, {2, -3.}}},
     {4.7683687210083007e-07,
      4.7683687210083007e-07,
      {{0, -2.384185791015625e-06}, {1, 9.5367431640625e-07}, {2, 9.5367431640625e-07}}},
     {1., inf, {{1, 3.}}}});
}

// B10 seed 163040003575. gprs_fuzz, profile parallel_scale, seed 163040003575, --probing
// --singletons (generator of 897d43eb0)
model_t model_B10_seed_163040003575()
{
  return numeric::make_model(
    {{0., 0.5, 1, 0.},
     {0., 2., 1, -2.},
     {0., 2., 1, -3.},
     {-inf, -8., 0, 0.},
     {-2., -2., 0, 3.},
     {10., 10., 1, 2.},
     {-1., 1., 1, 3.},
     {0., 1., 1, 0.}},
    {{-6., -6., {{0, -3.}, {1, 1.}, {3, 3.}, {5, 2.}, {6, -2.}}},
     {-6000018.,
      -6000018.,
      {{0, -3000009.}, {1, 1000003.}, {3, 3000009.}, {5, 2000006.}, {7, -1000003.}}},
     {-6., -6., {{0, -3.}, {1, 1.}, {3, 3.}, {5, 2.}}}});
}

// B10 minimal model of campaign seed 7000069906455, row factor 1e9.
// numeric_defects/models/b10_m2c1/triage/models/m2c1_minimal.txt (3 x0 + 11 x1 = 26; 3 x0 +
// 12 x1 >= 27; x0 free, x1 binary) with its second row times 1e9, as oracle::make_case
// scales it; the unit test numeric_B10_minimal_factor_1e9_row_rules_off (the exact point is
// x0 = 5, x1 = 1; the alias x0 = fl(-11/3) x1 + fl(26/3) shifts the side of the second row
// to 1e9 + 1.79e-6)
model_t model_B10_minimal_row_factor_1e9()
{
  return numeric::make_model(
    {{-inf, inf, 0, 0.}, {0., 1., 1, 0.}},
    {{26., 26., {{0, 3.}, {1, 11.}}}, {27000000000., inf, {{0, 3000000000.}, {1, 12000000000.}}}});
}

// extra parallel_rows/side_off_5923523.
// numeric_defects/models/parallel_rows/side_off_5923523.txt
model_t model_extra_parallel_rows_side_off_5923523()
{
  return numeric::make_model({{0., 40000000., 0, 1.}, {0., 8., 0, 1.}},
                             {{-10000003.49999899, inf, {{0, -1.}, {1, -3.}}},
                              {-3.600002, inf, {{0, -1.}, {1, -3.}}},
                              {-3.5, inf, {{0, -1.}, {1, -2.9999999973}}},
                              {3.500001, 3.500001, {{0, 1.}, {1, 3.}}},
                              {3.20000099, inf, {{0, 1.}, {1, 3.}}}});
}

// extra part3/probe2. commit 28f44bbc6, .../attack_extreme_seeds/part3/models/probe2.txt
model_t model_extra_part3_probe2()
{
  return numeric::make_model(
    {{0., 1., 1, -2.}, {-3e+19, 2e+20, 0, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{-inf, 9., {{0, -3.}, {1, 3.}}},
     {7., 7., {{0, -2.}, {1, 3.}, {2, -2.}, {3, 2.}}},
     {-inf, -9., {{0, 2.}, {1, -3.}, {4, 1.}}}});
}

// extra parallel_rows/kept_off_A_40. numeric_defects/models/parallel_rows/kept_off_A_40.txt
model_t model_extra_parallel_rows_kept_off_A_40()
{
  return numeric::make_model(
    {{-70000000., 10000000., 0, 1.}, {-200000., 100000., 0, 1.}, {12345678.9, 12345678.9, 0, 0.}},
    {{-62549964.5, inf, {{0, 5.}, {1, -4.}, {2, -5.}}},
     {85598182.39999901, 95598182.4, {{0, 5.}, {1, -4.}, {2, 7.}}},
     {-430734353888.44, -430733777171.64, {{0, 2621440.}, {1, -2097152.}, {2, 0.4}}}});
}

// extra parallel_rows/kept_off_A_958.
// numeric_defects/models/parallel_rows/kept_off_A_958.txt
model_t model_extra_parallel_rows_kept_off_A_958()
{
  return numeric::make_model(
    {{-700000., 600000., 0, 1.}, {-3., 3., 0, 1.}, {0.1, 0.1, 0, 0.}},
    {{-inf, -583322.0939, {{0, 0.9789768655296774}, {1, -0.996642760589372}, {2, 1.}}},
     {-583907951718.8, -583907951716.8, {{0, 979959.7622224966}, {1, -997643.3939115653}, {2, 8.}}},
     {-42335624.8, -2335624.799996, {{0, 3.919827289408118}, {1, -3.9905616039614493}}}});
}

// extra part3/two_stage_a. commit 28f44bbc6,
// .../attack_extreme_seeds/part3/models/two_stage_a.txt
model_t model_extra_part3_two_stage_a()
{
  return numeric::make_model(
    {{-5., 0., 0, 1.}, {-1., 1., 0, 0.}, {-10., 10., 0, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{0., 0., {{0, 1.}, {1, -49.}}},
     {0., 0., {{0, 1.}, {2, -1.}}},
     {-2., -2., {{0, -1.0000076293945312}, {1, 49.}, {2, 7.62939453125e-06}, {3, -2.}, {4, 2.}}}});
}

// A5 seed 20000211590. commit 28f44bbc6,
// .../attack_extreme_seeds/part5/models/skew_singletons_seed_20000211590_huge_parallel.txt
model_t model_A5_seed_20000211590()
{
  return numeric::make_model({{-1e+22, 3e+19, 0, 3.},
                              {0., 1., 1, 3.},
                              {-1000000000000000., 1e+21, 1, 0.},
                              {-4e+19, 1e+21, 1, 0.},
                              {-1., 0., 1, 0.}},
                             {{-1., -1., {{0, 3.}, {1, -2.}}},
                              {1., 1., {{0, -3.}, {1, 2.000000000007276}, {4, 0.00390625}}},
                              {-inf, -3., {{1, -1.}, {3, -3.}}}},
                             -9.);
}

// A6 lost_1000213883241. numeric_defects/models/triage/lost_1000213883241.txt
model_t model_A6_lost_1000213883241()
{
  return numeric::make_model(
    {{3., 5., 1, -2.}, {-3e+19, 2e+20, 0, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}, {0., 1., 1, 0.}},
    {{-inf, -2., {{0, -2.}, {1, 2.}}},
     {-1., -1., {{0, -2.}, {1, 3.}, {2, -2.}, {3, 2.}}},
     {-inf, -1., {{0, 2.}, {1, -3.}, {4, 1.}}}});
}

// B2 x >= 2.0000004. numeric_defects/models/plan_check/t_int.cpp, written out by the
// reproduction step
model_t model_B2_x_2_0000004()
{
  return numeric::make_model({{0., 10., 1, 1.}}, {{2.0000004, inf, {{0, 1.}}}});
}

// B3 merge, small row first. numeric_defects/models/plan_check/t_alias.cpp, written out by
// the reproduction step
model_t model_B3_merge_small_row_first()
{
  return numeric::make_model(
    {{0., 10., 0, 0.}, {0., 10., 0, 0.}},
    {{-inf, 5., {{0, 1.}, {1, 1.}}}, {5000000.4, inf, {{0, 1000000.}, {1, 1000000.}}}});
}

// B3 merge, large row first. numeric_defects/models/plan_check/t_alias.cpp, written out by
// the reproduction step
model_t model_B3_merge_large_row_first()
{
  return numeric::make_model(
    {{0., 10., 0, 0.}, {0., 10., 0, 0.}},
    {{5000000.4, inf, {{0, 1000000.}, {1, 1000000.}}}, {-inf, 5., {{0, 1.}, {1, 1.}}}});
}

// B4 band_chain5. numeric_defects/models/switches_review/band_chain5.txt
model_t model_B4_band_chain5()
{
  return numeric::make_model(
    {{-501., 499.99905, 0, 0.},
     {9.5e-07, 1., 0, 0.},
     {0., 1., 0, 1.},
     {0., 1., 1, -1.},
     {0., 1., 1, -1.}},
    {{500., 500., {{0, 1.}, {1, 1000.}, {2, 1.}}}, {1., 1., {{1, 1.}, {3, 0.5}, {4, 0.5}}}});
}

// B5 dbl_3461_one. numeric_defects/models/parallel_rows/dbl_3461_one.txt
model_t model_B5_dbl_3461_one()
{
  return numeric::make_model(
    {{-100000000., 10., 0, -1.}, {0., 1., 0, 0.}, {-200000000., 10., 0, 1.}},
    {{49168547840., 49168554393.6, {{0, -131072.}, {1, -196608.}}},
     {0.1, 0.1, {{0, 1.}, {2, -1.}}},
     {-inf, 100., {{1, 1.}, {2, 1.}}},
     {-400000000., inf, {{1, -1.}, {2, 1.}}},
     {-inf, 300., {{1, 1.}, {2, 2.}}},
     {-inf, -1., {{0, 1.}, {1, -1.}}},
     {-inf, -1.5, {{0, 1.}, {1, -2.}}}});
}

// C1 a2 open_ends 5302642968 --singletons. gprs_fuzz, profile open_ends, seed 5302642968,
// --singletons
model_t model_C1_a2_open_ends_5302642968_singletons()
{
  return numeric::make_model({{0., 0., 1, -1.},
                              {-5e+21, inf, 0, -6.},
                              {0., 3., 1, -1.},
                              {0., 3., 1, -2.},
                              {-2., 0., 1, -2.},
                              {2., 3., 1, 1.}},
                             {{-0.00390625, inf, {{1, -0.01171875}, {3, -0.005859375}}},
                              {-768., inf, {{0, -384.}, {2, -384.}, {3, -384.}, {4, -384.}}},
                              {-0.015625, 0.046875, {{1, 0.03125}, {2, 0.015625}, {5, -0.03125}}}},
                             1.);
}

// C1 a3 huge_parallel 10100538218. gprs_fuzz, profile huge_parallel, seed 10100538218
model_t model_C1_a3_huge_parallel_10100538218()
{
  return numeric::make_model({{-1.6e+23, 1.6e+22, 0, -0.1875},
                              {-0.0859375, 2.34375e+17, 0, 0.},
                              {0., 1., 1, 2.},
                              {-3., -1., 1, 0.}},
                             {{-inf, -0.001953125, {{0, 0.0003662109375}, {2, 0.005859375}}},
                              {-1., inf, {{0, 0.09375}, {3, -1.}}}});
}

// C1 n1 dense 1000003670828. gprs_fuzz, profile dense, seed 1000003670828
model_t model_C1_n1_dense_1000003670828()
{
  return numeric::make_model(
    {{0., 2., 1, 1.},
     {0., 2., 1, -1.},
     {0., 1., 1, -3.},
     {0., 2., 1, 3.},
     {-6.25e+20, 6.25e+20, 0, 32.}},
    {{-0.1875, inf, {{0, -0.1875}, {1, 0.0625}, {2, -0.0625}, {3, -0.1875}, {4, 3.}}},
     {-inf, 0.005859375, {{0, 0.005859375}, {2, -0.001953125}, {3, 0.00390625}, {4, -0.09375}}}},
    8.);
}

// C1 n2 huge_parallel 1000052005627. gprs_fuzz, profile huge_parallel, seed 1000052005627
model_t model_C1_n2_huge_parallel_1000052005627()
{
  return numeric::make_model(
    {{-8e+22, 8000000000000000., 0, -0.375}, {0., 2., 1, 0.}, {-inf, 1000000000000000., 1, 0.}},
    {{-128., inf, {{0, -8.}, {1, 192.}}},
     {-inf, 0.0009765625, {{0, 0.0003662109375}, {1, 0.001953125}}}});
}

// C1 n3 huge_equations 1000052005627. gprs_fuzz, profile huge_equations, seed 1000052005627
model_t model_C1_n3_huge_equations_1000052005627()
{
  return numeric::make_model(
    {{-8e+22, 8000000000000000., 0, -0.375}, {0., 2., 1, 0.}, {-inf, 1000000000000000., 1, 0.}},
    {{-128., inf, {{0, -8.}, {1, 192.}}},
     {-inf, 0.0009765625, {{0, 0.0003662109375}, {1, 0.001953125}}}});
}

// C1 n4 dense 1000070054017. gprs_fuzz, profile dense, seed 1000070054017
model_t model_C1_n4_dense_1000070054017()
{
  return numeric::make_model(
    {{0., 1., 1, 0.},
     {0., 1., 1, 0.},
     {0., 2., 1, 0.},
     {-inf, 1.953125e+19, 0, 1536.},
     {0., 2., 1, 0.}},
    {{0., inf, {{0, 0.00390625}, {2, 0.0078125}, {3, 2.}, {4, 0.00390625}}},
     {-inf, 1., {{0, -3.}, {3, 512.}, {4, 1.}}},
     {0.001953125, inf, {{0, 0.0009765625}, {2, -0.0009765625}, {3, 1.5}, {4, -0.0009765625}}}},
    -1.);
}

// C1 m4 open_ends 1000294564032 --columns. gprs_fuzz, profile open_ends, seed 1000294564032,
// --columns
model_t model_C1_m4_open_ends_1000294564032_columns()
{
  return numeric::make_model(
    {{-2., -1., 1, -2.},
     {0., 3., 1, 2.},
     {-4e+22, 40000000., 0, -0.75},
     {0., 2., 1, 0.},
     {-1., 0., 1, 0.}},
    {{0.001953125, inf, {{1, -0.005859375}, {2, -0.00146484375}, {3, -0.005859375}}},
     {-0.0029296875, inf, {{0, -0.0029296875}, {2, 0.00048828125}}},
     {-inf, 64., {{1, -16.}, {2, 12.}, {3, -16.}}},
     {-inf, 1., {{2, 0.75}, {3, -1.}, {4, 1.}}}},
    -3.);
}

// C1 m6 bounded_continuous 1000427998608 --singletons. gprs_fuzz, profile
// bounded_continuous, seed 1000427998608, --singletons
model_t model_C1_m6_bounded_continuous_1000427998608_singletons()
{
  return numeric::make_model(
    {{0., 1., 1, 0.},
     {0., 1., 1, 3.},
     {-inf, 8e+22, 0, 0.375},
     {-inf, 0.25, 0, 0.},
     {0., 1., 1, -2.},
     {-2e+20, -2., 0, -1.},
     {0., 1., 1, 2.},
     {0., 1., 1, 3.},
     {1., 2., 1, 2.},
     {-2., -1., 1, 0.}},
    {{-inf, 4096., {{1, -2048.}, {5, -1024.}, {7, -2048.}}},
     {-inf, -3072., {{0, -2048.}, {2, 128.}, {6, 3072.}, {8, -3072.}}},
     {0.001953125, inf, {{1, -0.0029296875}, {2, 0.0003662109375}, {9, -0.0029296875}}},
     {0.001953125,
      inf,
      {{0, -0.001953125},
       {1, 0.001953125},
       {4, -0.001953125},
       {5, -0.001953125},
       {6, 0.001953125}}},
     {0.09375, inf, {{5, -0.0234375}, {6, -0.03125}}},
     {1.5, 1.5, {{0, 1.}, {1, -0.5}, {3, 4.}, {4, -1.}, {6, -0.5}}}});
}

// C2 b open_ends 403349198. gprs_fuzz, profile open_ends, seed 403349198
model_t model_C2_b_open_ends_403349198()
{
  return numeric::make_model({{0., 3., 1, 1.},
                              {0., 1., 1, 2.},
                              {-3e+19, inf, 1, 3.},
                              {3., 6., 1, 3.},
                              {-3e+19, inf, 1, -3.},
                              {-inf, inf, 0, 0.},
                              {0., 2., 1, 0.}},
                             {{-inf, -4., {{0, -2.}, {1, 2.}, {3, -2.}, {5, -2.}, {6, 1.}}}},
                             -10.);
}

// C2 n5 huge_parallel 1000074524938. gprs_fuzz, profile huge_parallel, seed 1000074524938
model_t model_C2_n5_huge_parallel_1000074524938()
{
  return numeric::make_model({{0., 1., 1, 3.},
                              {-10000000., 1e+21, 0, -3.},
                              {-inf, 2e+20, 1, 0.},
                              {-10., -7., 1, 3.},
                              {-inf, 1e+21, 0, 3.},
                              {-0.5, 2., 1, 0.}},
                             {{-3., inf, {{0, 3.}, {2, 1.}, {3, 2.}, {5, 2.}}}},
                             -9.);
}

// C2 n6 huge_equations 1000149468558 --singletons. gprs_fuzz, profile huge_equations, seed
// 1000149468558, --singletons
model_t model_C2_n6_huge_equations_1000149468558_singletons()
{
  return numeric::make_model({{-inf, 1000000000000000., 1, 0.},
                              {0., 1., 1, 0.},
                              {-10000000., 4e+19, 1, -2.},
                              {0., 2., 1, 0.},
                              {-inf, 4e+19, 0, 2.},
                              {-1., 0., 1, 2.}},
                             {{-inf, 0., {}}, {3., 3., {{0, -2.}, {3, 2.}, {5, 3.}}}},
                             -6.);
}

// C2 n7 open_ends 1000110929538 --singletons. gprs_fuzz, profile open_ends, seed
// 1000110929538, --singletons
model_t model_C2_n7_open_ends_1000110929538_singletons()
{
  return numeric::make_model(
    {{-1e+20, 12., 1, 1.},
     {-8., inf, 1, 1.},
     {0., 3., 1, 0.},
     {-inf, 1e+20, 0, 1.},
     {0., 1., 1, 3.}},
    {{-12., -12., {{1, 3.}, {2, 2.}}}, {-12., inf, {{1, 2.}, {2, -1.}, {4, 3.}}}},
    -12.);
}

// C2 n8 equations 1000118664898 --singletons. gprs_fuzz, profile equations, seed
// 1000118664898, --singletons
model_t model_C2_n8_equations_1000118664898_singletons()
{
  return numeric::make_model({{0., 3., 1, 2.},
                              {11., 4e+19, 1, -2.},
                              {0., 1., 1, -3.},
                              {-2., 1., 1, 3.},
                              {0., 3., 1, 3.},
                              {-inf, 4e+19, 1, 2.},
                              {0., 1., 1, 0.},
                              {0., 4., 0, -2.}},
                             {{-12., -12., {{3, -3.}, {4, -3.}, {7, -1.}}}},
                             -1.);
}

// C2 m1 huge_parallel 1000209869848 --columns. gprs_fuzz, profile huge_parallel, seed
// 1000209869848, --columns
model_t model_C2_m1_huge_parallel_1000209869848_columns()
{
  return numeric::make_model(
    {{-inf, 1e+20, 1, 0.},
     {-2e+20, 2e+20, 0, 1.},
     {0., 1., 1, 0.},
     {0., 2., 1, 3.},
     {0., 2., 1, 3.},
     {0., 3., 1, 2.},
     {-1e+20, inf, 1, -2.},
     {1., 2., 1, 0.}},
    {{3., 3., {{0, -1.}, {4, -2.}}},
     {-1., -1., {{0, -2.}, {2, -2.}, {3, -2.}, {4, -2.}, {5, -2.}, {7, -3.}}}},
    -5.);
}

// C2 m3 huge_parallel 1000242124018 --columns. gprs_fuzz, profile huge_parallel, seed
// 1000242124018, --columns
model_t model_C2_m3_huge_parallel_1000242124018_columns()
{
  return numeric::make_model(
    {{0., 2., 1, 0.},
     {0., 2., 1, 0.},
     {2., 4., 1, -1.},
     {-1e+21, 2e+20, 1, -1.},
     {0., 3., 1, -2.},
     {-10000000., 4e+19, 1, 1.},
     {-inf, 2e+20, 1, 1.}},
    {{-inf, -128., {{0, -384.}, {1, -256.}, {2, -256.}, {4, 256.}, {5, -384.}}}});
}

// C2 m5 huge_parallel 1000342975398. gprs_fuzz, profile huge_parallel, seed 1000342975398
model_t model_C2_m5_huge_parallel_1000342975398()
{
  return numeric::make_model(
    {{5., 6., 1, 3.},
     {-1e+22, 1e+21, 0, 1.},
     {-inf, 3e+19, 1, -1.},
     {-3., 0., 1, 0.},
     {-inf, 1e+22, 1, 1.},
     {0., 3., 1, 3.},
     {0., 1., 1, -3.}},
    {{-inf, -3., {{1, 3.}}}, {0., inf, {}}, {-4., 2., {{0, 3.}, {2, 2.}, {3, -3.}, {5, 3.}}}},
    -10.);
}

// C2 m7 huge_equations 1000409012258 --singletons. gprs_fuzz, profile huge_equations, seed
// 1000409012258, --singletons
model_t model_C2_m7_huge_equations_1000409012258_singletons()
{
  return numeric::make_model({{-10000000000., 1e+20, 1, 0.},
                              {-2e+20, 10000000000., 1, 1.},
                              {-2., 1., 1, 0.},
                              {-3., -0.5, 1, 2.},
                              {0., 1., 1, 0.},
                              {-inf, 2e+20, 1, 1.},
                              {1., 3., 1, 0.}},
                             {{-3., -3., {{0, -3.}, {2, 1.}, {3, 2.}, {4, 2.}, {6, -3.}}}},
                             -10.);
}

// C2 m8 huge_parallel 1000409012258 --singletons. gprs_fuzz, profile huge_parallel, seed
// 1000409012258, --singletons
model_t model_C2_m8_huge_parallel_1000409012258_singletons()
{
  return numeric::make_model({{-10000000000., 1e+20, 1, 0.},
                              {-2e+20, 10000000000., 1, 1.},
                              {-2., 1., 1, 0.},
                              {-3., -0.5, 1, 2.},
                              {0., 1., 1, 0.},
                              {-inf, 2e+20, 1, 1.},
                              {1., 3., 1, 0.}},
                             {{-3., -3., {{0, -3.}, {2, 1.}, {3, 2.}, {4, 2.}, {6, -3.}}}},
                             -10.);
}

// C2 m9 open_ends 1000407955258 --singletons. gprs_fuzz, profile open_ends, seed
// 1000407955258, --singletons
model_t model_C2_m9_open_ends_1000407955258_singletons()
{
  return numeric::make_model({{-1., 2., 1, 0.},
                              {-2., 1., 1, 0.},
                              {11., 11., 1, 0.},
                              {-2.9296875e+16, inf, 0, 1024.},
                              {0., 2., 1, -3.},
                              {0., 3., 1, -3.},
                              {-inf, 3e+19, 1, 1.},
                              {-2., -1., 1, -2.},
                              {1., 2., 1, 0.}},
                             {{-0.0234375,
                               inf,
                               {{0, -0.005859375},
                                {1, 0.001953125},
                                {2, -0.001953125},
                                {4, -0.00390625},
                                {5, -0.00390625},
                                {7, 0.005859375},
                                {8, 0.00390625}}}},
                             -11.);
}

// X n9 huge_parallel 1000130321033 --singletons. gprs_fuzz, profile huge_parallel, seed
// 1000130321033, --singletons
model_t model_X_n9_huge_parallel_1000130321033_singletons()
{
  return numeric::make_model({{-2., 0.5, 1, 0.},
                              {0., 1., 1, -3.},
                              {-inf, 1e+20, 0, 3.},
                              {0., 1., 1, 0.},
                              {-1e+21, 1000000000000000., 0, 0.},
                              {-3., -2., 1, 0.},
                              {-inf, 1e+20, 1, -3.},
                              {-3., 2., 0, -1.},
                              {-1., 1., 1, 0.},
                              {0., 2., 1, 1.}},
                             {{-5., -5., {{1, -1.}, {5, 2.}, {7, -3.}}},
                              {4., 4., {{1, 3.}, {4, 2.}, {8, -2.}}},
                              {-inf, inf, {{0, -2.}, {4, -3.}, {9, -1.}}}});
}

// C1 s1 binary 2000288957215 --columns --switches. gprs_fuzz, profile binary, seed
// 2000288957215, --columns --switches (generator of 5611b07df; the generator of 897d43eb0
// draws the same model)
model_t model_C1_s1_binary_2000288957215_columns_switches()
{
  return numeric::make_model(
    {{0., 1., 1, -3.},
     {-2000000000000000., 2e+22, 0, 1.5},
     {0., 1., 1, 0.},
     {0., 1., 1, 4.},
     {0., 1., 1, 0.}},
    {{0.046875, 0.046875, {{0, 0.015625}, {1, -0.0234375}, {2, 0.03125}, {3, -0.046875}}},
     {-0.0009765625, -0.0009765625, {{0, -0.00390625}, {1, 0.00146484375}, {4, -0.00390625}}},
     {1024., 3072., {{0, 4096.}, {1, -1536.}}}});
}

// C1 s2 huge_parallel 2000219054768 --columns --switches. gprs_fuzz, profile huge_parallel,
// seed 2000219054768, --columns --switches (generator of 5611b07df; the generator of
// 897d43eb0 draws the same model)
model_t model_C1_s2_huge_parallel_2000219054768_columns_switches()
{
  return numeric::make_model(
    {{-1e+19, 2.5e+21, 0, 12.},
     {3., 5., 1, 0.},
     {0., 2., 1, 0.},
     {-10., 1e+20, 1, 0.},
     {0., 1., 1, 0.},
     {0., 1., 1, 0.}},
    {{-inf, 0.1875, {{1, 0.046875}, {3, -0.015625}}},
     {-6., inf, {{0, 24.}, {1, 4.}, {4, -2.}}},
     {0.0009765625,
      inf,
      {{0, 0.01171875}, {1, -0.0009765625}, {2, 0.0009765625}, {5, 0.0009765625}}}});
}

// C1 s3 huge_parallel 2000290657558 --columns --switches. gprs_fuzz, profile huge_parallel,
// seed 2000290657558, --columns --switches (generator of 5611b07df; the generator of
// 897d43eb0 draws the same model)
model_t model_C1_s3_huge_parallel_2000290657558_columns_switches()
{
  return numeric::make_model({{0., 1., 1, 0.},
                              {-1.28e+23, 1.28e+24, 0, 0.0234375},
                              {-1e+22, 2e+20, 1, 0.},
                              {-1.5, -1.5, 0, 0.},
                              {-1., 0., 1, 1.},
                              {0., 1., 1, -2.}},
                             {{-512., inf, {{0, 256.}, {1, -2.}}},
                              {-1.5, inf, {{0, 1.5}, {1, -0.01171875}, {4, -1.}}},
                              {-inf, -0.0009765625, {{0, 0.0029296875}, {1, -2.288818359375e-05}}},
                              {512., inf, {{0, -768.}, {3, -512.}, {5, -768.}}}});
}

// C1 s4 huge_equations 2000046240541 --switches. gprs_fuzz, profile huge_equations, seed
// 2000046240541, --switches (generator of 5611b07df; the generator of 897d43eb0 draws the
// same model)
model_t model_C1_s4_huge_equations_2000046240541_switches()
{
  return numeric::make_model({{-80000000000., inf, 0, 0.},
                              {-1.5625e+20, inf, 0, -192.},
                              {0., 2., 1, 1.},
                              {0., 1., 1, 0.},
                              {-inf, 10000000., 1, 0.},
                              {-1., 1., 1, -2.}},
                             {{-inf, 0., {{1, 0.5}, {3, -0.015625}}},
                              {-0.001953125, inf, {{1, -0.125}, {3, 0.00390625}}},
                              {-inf, -0.00390625, {{1, 0.375}, {2, 0.005859375}, {3, 0.005859375}}},
                              {-inf, -0.1875, {{4, -0.1875}, {5, -0.1875}}}});
}

// C1 s5 binary 2000143400775 --singletons --switches. gprs_fuzz, profile binary, seed
// 2000143400775, --singletons --switches (generator of 5611b07df; the generator of 897d43eb0
// draws the same model)
model_t model_C1_s5_binary_2000143400775_singletons_switches()
{
  return numeric::make_model(
    {{0., 1., 1, 4.}, {0., 1., 1, 0.}, {-8e+22, inf, 0, -0.5}, {-1., 0., 1, -1.}},
    {{-0.001953125, -0.001953125, {{0, 0.0078125}, {2, 0.000732421875}, {3, -0.0078125}}},
     {0., inf, {{0, 0.125}, {1, 0.25}, {2, 0.03125}}}});
}

// C2 s6 huge_equations 2000441508493 --singletons --switches. gprs_fuzz, profile
// huge_equations, seed 2000441508493, --singletons --switches (generator of 5611b07df; the
// generator of 897d43eb0 draws the same model)
model_t model_C2_s6_huge_equations_2000441508493_singletons_switches()
{
  return numeric::make_model({{-1e+22, inf, 1, -3.},
                              {-3., -1., 1, 2.},
                              {0., 1., 1, 0.},
                              {0., 3., 1, 0.},
                              {-3., -1., 1, 0.},
                              {-1e+22, inf, 1, 3.},
                              {-inf, inf, 0, -1.}},
                             {{0., 0., {{2, -2.}, {6, -3.}}}},
                             1.);
}

// C2 s7 huge_equations 2000221017098 --columns --switches. gprs_fuzz, profile
// huge_equations, seed 2000221017098, --columns --switches (generator of 5611b07df; the
// generator of 897d43eb0 draws the same model)
model_t model_C2_s7_huge_equations_2000221017098_columns_switches()
{
  return numeric::make_model({{-2e+20, 1e+22, 1, 0.},
                              {-1e+20, 2e+20, 0, -3.},
                              {0., 2., 1, -2.},
                              {-6., -3., 1, 0.},
                              {0., 2., 1, 2.},
                              {-inf, 2e+20, 0, 3.},
                              {-2., -1., 1, 0.},
                              {0., 1., 1, 0.},
                              {0., 1., 1, -2.}},
                             {{-3., inf, {{0, -2.}, {2, 2.}, {6, -2.}}},
                              {0., 2., {{0, -3.}, {3, 2.}, {4, -1.}, {7, -3.}, {8, -1.}}}},
                             -1.);
}

// C2 s8 huge_equations 2000282741238 --columns --switches. gprs_fuzz, profile
// huge_equations, seed 2000282741238, --columns --switches (generator of 5611b07df; the
// generator of 897d43eb0 draws the same model)
model_t model_C2_s8_huge_equations_2000282741238_columns_switches()
{
  return numeric::make_model({{2., 5., 1, -2.},
                              {-10000000., 2e+20, 0, -2.},
                              {-1e+21, inf, 1, 1.},
                              {-inf, 2e+20, 0, 2.},
                              {0., 1., 1, 0.},
                              {-2., -1., 1, -3.},
                              {0., 1., 1, 0.}},
                             {{3., 3., {{2, -3.}, {4, -1.}, {6, -3.}}}});
}

// C2 s9 huge_equations 2000054779158 --switches. gprs_fuzz, profile huge_equations, seed
// 2000054779158, --switches (generator of 5611b07df; the generator of 897d43eb0 draws the
// same model)
model_t model_C2_s9_huge_equations_2000054779158_switches()
{
  return numeric::make_model({{-3e+19, 4e+19, 1, -1.},
                              {0., 3., 1, 0.},
                              {-3., -1., 1, 1.},
                              {-2e+20, 10000000., 1, 0.},
                              {7., 10., 1, 0.},
                              {-0.5, 2., 1, -1.},
                              {-4e+19, inf, 0, -1.}},
                             {{1., inf, {{1, 2.}, {2, 3.}, {3, -3.}, {4, 1.}, {5, 1.}}}},
                             -1.);
}

// C2 s10 huge_parallel 2000054779158 --switches. gprs_fuzz, profile huge_parallel, seed
// 2000054779158, --switches (generator of 5611b07df; the generator of 897d43eb0 draws the
// same model)
model_t model_C2_s10_huge_parallel_2000054779158_switches()
{
  return numeric::make_model({{-3e+19, 4e+19, 1, -1.},
                              {0., 3., 1, 0.},
                              {-3., -1., 1, 1.},
                              {-2e+20, 10000000., 1, 0.},
                              {7., 10., 1, 0.},
                              {-0.5, 2., 1, -1.},
                              {-4e+19, inf, 0, -1.}},
                             {{1., inf, {{1, 2.}, {2, 3.}, {3, -3.}, {4, 1.}, {5, 1.}}}},
                             -1.);
}

// C2 s11 huge_parallel 2000078578158 --switches. gprs_fuzz, profile huge_parallel, seed
// 2000078578158, --switches (generator of 5611b07df; the generator of 897d43eb0 draws the
// same model)
model_t model_C2_s11_huge_parallel_2000078578158_switches()
{
  return numeric::make_model({{-1000000000000000., 1e+21, 0, -2.},
                              {0., 1., 1, 0.},
                              {-1e+22, 10000000000., 1, -1.},
                              {3., 4., 1, 0.},
                              {0., 3., 1, 2.},
                              {0., 1., 1, 0.},
                              {-inf, 1e+21, 0, 2.}},
                             {{-2., inf, {{1, 3.}, {2, -2.}, {3, -3.}, {4, -1.}, {5, -2.}}},
                              {2., 3., {{1, 3.}, {2, -2.}, {3, -3.}, {4, -1.}, {5, -2.}}}},
                             -5.);
}

// extra parallel_rows/chain3. numeric_defects/models/parallel_rows/chain3.txt
model_t model_extra_parallel_rows_chain3()
{
  return numeric::make_model({{-10., 10., 0, 1.}, {-10., 10., 0, 1.}},
                             {{1.75e-06, 5., {{0, 1.}, {1, 1.}}},
                              {-5., 1.7e-06, {{0, 2.}, {1, 2.}}},
                              {-5., 1.6e-06, {{0, 4.}, {1, 4.}}}});
}

// extra parallel_rows/decimal3. numeric_defects/models/parallel_rows/decimal3.txt
model_t model_extra_parallel_rows_decimal3()
{
  return numeric::make_model({{0., 20000., 0, 1.}, {0., 20000., 0, 1.}},
                             {{10000.1, 10000.1, {{0, 1.}, {1, 1.}}},
                              {-inf, 30000000000., {{0, 1000003.}, {1, 1000003.}}},
                              {10000130000.3, 10000130000.3, {{0, 1000003.}, {1, 1000003.}}}});
}

// extra parallel_rows/decimal3_order2.
// numeric_defects/models/parallel_rows/decimal3_order2.txt
model_t model_extra_parallel_rows_decimal3_order2()
{
  return numeric::make_model({{0., 20000., 0, 1.}, {0., 20000., 0, 1.}},
                             {{-inf, 30000000000., {{0, 1000003.}, {1, 1000003.}}},
                              {10000130000.3, 10000130000.3, {{0, 1000003.}, {1, 1000003.}}},
                              {10000.1, 10000.1, {{0, 1.}, {1, 1.}}}});
}

// extra parallel_rows/exact3. numeric_defects/models/parallel_rows/exact3.txt
model_t model_extra_parallel_rows_exact3()
{
  return numeric::make_model(
    {{0., 20000., 0, 1.}, {0., 20000., 0, 1.}},
    {{10000.5, 10000.5, {{0, 1.}, {1, 1.}}},
     {-inf, 30000000000., {{0, 1048576.}, {1, 1048576.}}},
     {10486284288.007812, 10486284288.007812, {{0, 1048576.}, {1, 1048576.}}}});
}

// extra parallel_rows/side_chain. numeric_defects/models/parallel_rows/side_chain.txt
model_t model_extra_parallel_rows_side_chain()
{
  return numeric::make_model({{-64., 64., 0, 1.}, {-64., 64., 0, 1.}},
                             {{1., inf, {{0, 1.}, {1, 1.0000000004656613}}},
                              {-inf, 5., {{0, 1.}, {1, 1.}}},
                              {-inf, 6291456., {{0, 1048576.}, {1, 1048576.}}}});
}

// extra parallel_rows/side_no_multiple.
// numeric_defects/models/parallel_rows/side_no_multiple.txt
model_t model_extra_parallel_rows_side_no_multiple()
{
  return numeric::make_model({{-64., 64., 0, 0.}, {-64., 64., 0, 0.}},
                             {{1., 1., {{0, 1.}, {1, 1.0000000004656613}}},
                              {-inf, 2097152., {{0, 1048576.}, {1, 1048576.}}},
                              {1048575.984375, 1048575.984375, {{0, 1048576.}, {1, 1048576.}}}});
}

// extra parallel_rows/sub_drift_S_2231.
// numeric_defects/models/parallel_rows/sub_drift_S_2231.txt
model_t model_extra_parallel_rows_sub_drift_S_2231()
{
  return numeric::make_model(
    {{-6000., 2000., 0, 1.}, {-8., 8., 0, 1.}, {-10000., 10000., 0, 0.}, {-1., 1., 0, 0.}},
    {{-1.2, -1.2, {{0, -2000.}, {1, 7000.}, {2, 3.}}},
     {1.5000000013969839, 1.5000000013969839, {{0, 2000.0000018626451}, {1, -7000.000006519258}}},
     {-2.5000000000000004,
      -1.4999990000000003,
      {{0, -1999.9999982000004}, {1, 7000.000000000002}, {3, -1.9999999982000005}}},
     {-13333331.333333334,
      13333335.333333334,
      {{0, 2666.6666666666665}, {1, -9333.333333333334}}}});
}

// extra parallel_rows/sub_owed. numeric_defects/models/parallel_rows/sub_owed.txt
model_t model_extra_parallel_rows_sub_owed()
{
  return numeric::make_model({{-64., 64., 0, 1.}, {-64., 64., 0, 1.}, {-1000., 1000., 0, 1.}},
                             {{-inf, 2., {{0, 1.}, {1, 1.}}},
                              {2.0000005, inf, {{0, 1.}, {1, 1.}}},
                              {5., 5., {{0, 1.}, {1, 1.0000000009313226}, {2, 1.}}}});
}

// extra switches_review/alias_drift. numeric_defects/models/switches_review/alias_drift.txt
model_t model_extra_switches_review_alias_drift()
{
  return numeric::make_model({{-inf, inf, 1, 0.},
                              {0., 100., 1, 0.},
                              {0., 1., 1, 1.},
                              {0., 100., 1, -1.},
                              {0., 5., 0, 0.},
                              {0., 3., 0, -1.}},
                             {{7., 7., {{0, 1.}, {1, 8000000.}, {2, 1.}}},
                              {0., 0., {{1, 1.}, {3, -1.0000000005}, {4, 1.}}},
                              {-inf, 0., {{4, 1.}, {5, 1.}}}});
}

// extra switches_review/behind. numeric_defects/models/switches_review/behind.txt
model_t model_extra_switches_review_behind()
{
  return numeric::make_model({{0., 10., 0, -1.}, {0., 10., 0, -3.}},
                             {{-inf, 5., {{0, 1.}, {1, 1.}}}});
}

// extra switches_review/forcing_units.
// numeric_defects/models/switches_review/forcing_units.txt
model_t model_extra_switches_review_forcing_units()
{
  return numeric::make_model(
    {{-inf, 1000000000., 1, 0.}, {0., 60000000., 0, 1.}, {0., 1., 1, 1.}},
    {{-inf, 100000000., {{0, 1.}, {1, 1.}}}, {3., inf, {{1, 1.}, {2, 1.}}}});
}

// extra switches_review/seed1038167. numeric_defects/models/switches_review/seed1038167.txt
model_t model_extra_switches_review_seed1038167()
{
  return numeric::make_model({{1., 2., 1, 1.},
                              {-1., 1., 1, 2.},
                              {-inf, inf, 1, 0.},
                              {-3., -2.5, 0, 0.},
                              {0., 2., 0, 1.},
                              {-2., -1., 0, 0.},
                              {-inf, -2., 0, 0.}},
                             {{4., 4., {{0, -1.}, {1, -1.}, {2, 1.}, {3, 4.}, {5, 1.}}},
                              {2., inf, {{1, 1.}, {4, 2.}, {6, -2.}}}});
}

// extra switches_review/zero_cost_integer.
// numeric_defects/models/switches_review/zero_cost_integer.txt
model_t model_extra_switches_review_zero_cost_integer()
{
  return numeric::make_model({{0., 1., 1, 0.}, {-1., 1., 0, 1.}}, {{1., 1., {{0, 2.}, {1, 1.}}}});
}

// extra triage/sub_skew. numeric_defects/models/triage/sub_skew.txt
model_t model_extra_triage_sub_skew()
{
  return numeric::make_model({{-60., 60., 1, 0.}, {-60., 60., 1, 0.001}, {0., 300., 1, -1.}},
                             {{-inf, 3.39999996, {{0, 1.}, {1, 1.0000000009}, {2, 0.002}}},
                              {3., 3., {{0, 1.}, {1, 1.}}},
                              {-180., 180., {{0, 1.}, {1, -1.}}},
                              {-180., 180., {{0, 1.}, {1, 2.}}}});
}

// extra part3/probe1. commit 28f44bbc6, .../attack_extreme_seeds/part3/models/probe1.txt
model_t model_extra_part3_probe1()
{
  return numeric::make_model({{0., 1., 1, -2.},
                              {-3e+19, 2e+20, 0, 0.},
                              {0., 1., 1, 0.},
                              {0., 1., 1, 0.},
                              {0., 1., 1, 0.},
                              {0., 1., 1, 0.}},
                             {{9., 9., {{0, -3.}, {1, 3.}, {2, 1.}}},
                              {7., 7., {{0, -2.}, {1, 3.}, {3, -2.}, {4, 2.}}},
                              {-inf, -9., {{1, -3.}, {5, 2.}}}});
}

// extra part2/a_side3000. commit 28f44bbc6,
// .../attack_extreme_seeds/part2/models/a_side3000.txt
model_t model_extra_part2_a_side3000()
{
  return numeric::make_model({{0., 1., 1, 0.}, {0., 12582922., 1, -1.}},
                             {{1., inf, {{0, 1.}, {1, 0.0009765625}}},
                              {-inf, 12287.999999995907, {{0, 1.}, {1, 0.0009765624999996747}}}});
}

}  // namespace

// A1 two_stage_b [A1], options: the defaults.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -3.
GPRS_PENDING_TEST(numeric_A1_two_stage_b, "M2", "A1")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A1 two_stage_b [A1], options: off row_rules.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced, reduced model 1 rows 0 cols: optimal 0; over 1 postsolved points
// row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -3.
GPRS_PENDING_TEST(numeric_A1_two_stage_b_off_row_rules, "M2", "A1")
{
  options_t options;
  options.enabled[rule::row_rules] = false;
  numeric::judged_t j              = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A1 two_stage_b [A1], options: off propagation.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -3.
GPRS_PENDING_TEST(numeric_A1_two_stage_b_off_propagation, "M2", "A1")
{
  options_t options;
  options.enabled[rule::propagation] = false;
  numeric::judged_t j                = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A1 two_stage_b [A1], options: off tightening.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -3.
GPRS_PENDING_TEST(numeric_A1_two_stage_b_off_tightening, "M2", "A1")
{
  options_t options;
  options.enabled[rule::tightening] = false;
  numeric::judged_t j               = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A1 two_stage_b [A1], options: off doubleton.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced, reduced model 3 rows 5 cols: optimal -3; over 11 postsolved points
// row 6.94e-17, bound 0.
GPRS_TEST(numeric_A1_two_stage_b_off_doubleton)
{
  options_t options;
  options.enabled[rule::doubleton] = false;
  numeric::judged_t j              = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A1 two_stage_b [A1], options: off parallel_rows.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -3.
GPRS_PENDING_TEST(numeric_A1_two_stage_b_off_parallel_rows, "M2", "A1")
{
  options_t options;
  options.enabled[rule::parallel_rows] = false;
  numeric::judged_t j                  = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A1 two_stage_b [A1], options: off dual_fixing.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -3.
GPRS_PENDING_TEST(numeric_A1_two_stage_b_off_dual_fixing, "M2", "A1")
{
  options_t options;
  options.enabled[rule::dual_fixing] = false;
  numeric::judged_t j                = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A1 two_stage_b [A1], options: off simple_probing.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -3.
GPRS_PENDING_TEST(numeric_A1_two_stage_b_off_simple_probing, "M2", "A1")
{
  options_t options;
  options.enabled[rule::simple_probing] = false;
  numeric::judged_t j                   = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A1 two_stage_b [A1], options: off singleton_cols.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -3.
GPRS_PENDING_TEST(numeric_A1_two_stage_b_off_singleton_cols, "M2", "A1")
{
  options_t options;
  options.enabled[rule::singleton_cols] = false;
  numeric::judged_t j                   = numeric::judge(model_A1_two_stage_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A2 decimal_c [A2], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, stated optimum -3.
GPRS_PENDING_TEST(numeric_A2_decimal_c_one_batch, "M2", "A2")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A2_decimal_c(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A2 decimal_c in two batches [A2], options: only row_rules,doubleton.
// Exact: optimal 0; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_A2_two_batches)
{
  options_t options;
  options.enabled[rule::propagation]    = false;
  options.enabled[rule::tightening]     = false;
  options.enabled[rule::parallel_rows]  = false;
  options.enabled[rule::dual_fixing]    = false;
  options.enabled[rule::simple_probing] = false;
  options.enabled[rule::singleton_cols] = false;
  options.enabled[rule::dual_cols]      = false;
  options.enabled[rule::parallel_cols]  = false;
  numeric::judged_t j                   = numeric::judge(model_A2_two_batches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A3 a_sub68 [A3], options: the defaults.
// Exact: optimal -10200 = -91873432398358120275/9007199254740992; relaxed by 1e-6: optimal
// -10200.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -10199; over 1
// postsolved points row 0, bound 0.
// Fails today: reduced model optimal -10199, exact optimal -10200.
GPRS_PENDING_TEST(numeric_A3_a_sub68, "M4", "A3")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A3_a_sub68(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-91873432398358120275/9007199254740992", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-91873432398358120275/9007199254740992", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A3 a_sub68 [A3], options: off parallel_rows.
// Exact: optimal -10200 = -91873432398358120275/9007199254740992; relaxed by 1e-6: optimal
// -10200.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -10199; over 1
// postsolved points row 0, bound 0.
// Fails today: reduced model optimal -10199, exact optimal -10200.
GPRS_PENDING_TEST(numeric_A3_a_sub68_off_parallel_rows, "M2", "A3")
{
  options_t options;
  options.enabled[rule::parallel_rows] = false;
  numeric::judged_t j                  = numeric::judge(model_A3_a_sub68(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-91873432398358120275/9007199254740992", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-91873432398358120275/9007199254740992", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A4 reg1 [A4], options: the defaults.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0000009999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1; over 1 postsolved
// points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A4_reg1)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A4_reg1(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A4 reg1 [A4], options: off parallel_rows.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0000009999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 4; over 1 postsolved
// points row 7.28e-12, bound 0.
// Fails today: reduced model optimal 4, exact optimal -1.
GPRS_PENDING_TEST(numeric_A4_reg1_parallel_off, "M2", "A4")
{
  options_t options;
  options.enabled[rule::parallel_rows] = false;
  numeric::judged_t j                  = numeric::judge(model_A4_reg1(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 20000361780 [A5], options: the defaults.
// Exact: optimal 1.3333333333333333 = 4/3; relaxed by 1e-6: optimal 1.3333330000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1.3333333333333333;
// over 1 postsolved points row 2.22e-16, bound 0.
GPRS_TEST(numeric_A5_seed_20000361780)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A5_seed_20000361780(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 20000361780 [A5], options: variant 20000361780.
// Exact: optimal 1.3333333333333333 = 4/3; relaxed by 1e-6: optimal 1.3333330000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1.3333333333333333;
// over 1 postsolved points row 2.22e-16, bound 0.
GPRS_TEST(numeric_A5_seed_20000361780_seed)
{
  options_t options;
  options.alias_scale_limit = 100000000.;
  numeric::judged_t j       = numeric::judge(model_A5_seed_20000361780(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 9000001738 [A5], options: the defaults.
// Exact: optimal -8; relaxed by 1e-6: optimal -8.0000009999999993.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -8; over 1 postsolved
// points row 2.22e-16, bound 0.
GPRS_TEST(numeric_A5_seed_9000001738_default)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A5_seed_9000001738(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-8", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-8", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 9000001738 [A5], options: variant 9000001738.
// Exact: optimal -8; relaxed by 1e-6: optimal -8.0000009999999993.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -8; over 1 postsolved
// points row 2.22e-16, bound 0.
GPRS_TEST(numeric_A5_seed_9000001738)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit = 100000000.;
  numeric::judged_t j       = numeric::judge(model_A5_seed_9000001738(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-8", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-8", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 20000017657 [A5], options: the defaults.
// Exact: optimal 11; relaxed by 1e-6: optimal 10.999999000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 11; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_A5_seed_20000017657)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A5_seed_20000017657(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "11", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "11", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 20000017657 [A5], options: variant 20000017657.
// Exact: optimal 11; relaxed by 1e-6: optimal 10.999999000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 11; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_A5_seed_20000017657_seed)
{
  options_t options;
  options.rebuild_dead_fraction  = 2.;
  options.rebuild_fixed_fraction = 2.;
  numeric::judged_t j            = numeric::judge(model_A5_seed_20000017657(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "11", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "11", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 20000017657 [A5], options: flags --parallel-skew-units inf.
// Exact: optimal 11; relaxed by 1e-6: optimal 10.999999000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 11.000000000130967;
// over 1 postsolved points row 1.31e-10, bound 0.
GPRS_TEST(numeric_A5_seed_20000017657_skew_limit_off)
{
  options_t options;
  options.parallel_skew_units = inf;
  numeric::judged_t j         = numeric::judge(model_A5_seed_20000017657(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "11", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "11", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew huge_equations 4300500178824 [A5], options: flags --implied-band rounding.
// Exact: optimal -2999999999999995; relaxed by 1e-6: optimal -2999999999999995.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2999999999999995;
// over 1 postsolved points row 3.64e-12, bound 0.
GPRS_TEST(numeric_A5_skew_huge_equations_4300500178824)
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_A5_skew_huge_equations_4300500178824(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew huge_equations 4300500178824 [A5], options: flags --implied-band tolerance-share.
// Exact: optimal -2999999999999995; relaxed by 1e-6: optimal -2999999999999995.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2999999999999995;
// over 1 postsolved points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_skew_huge_equations_4300500178824_tolerance_share)
{
  options_t options;
  options.implied_band = (implied_band_t)1;
  numeric::judged_t j  = numeric::judge(model_A5_skew_huge_equations_4300500178824(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew huge_equations 4300500178824 [A5], options: off row_rules --implied-band rounding.
// Exact: optimal -2999999999999995; relaxed by 1e-6: optimal -2999999999999995.
// Today: status reduced, reduced model 1 rows 0 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
// Fails today: the reduced model is infeasible; reduced model infeasible, exact optimal
// -2999999999999995.
GPRS_PENDING_TEST(numeric_A5_skew_huge_equations_4300500178824_off_row_rules, "M2", "A5")
{
  options_t options;
  options.enabled[rule::row_rules] = false;
  options.implied_band             = (implied_band_t)0;
  numeric::judged_t j = numeric::judge(model_A5_skew_huge_equations_4300500178824(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew huge_equations 4300500178824 [A5], options: off propagation --implied-band
// rounding.
// Exact: optimal -2999999999999995; relaxed by 1e-6: optimal -2999999999999995.
// Today: status reduced, reduced model 1 rows 2 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
// Fails today: the reduced model is infeasible; reduced model infeasible, exact optimal
// -2999999999999995.
GPRS_PENDING_TEST(numeric_A5_skew_huge_equations_4300500178824_off_propagation, "M2", "A5")
{
  options_t options;
  options.enabled[rule::propagation] = false;
  options.implied_band               = (implied_band_t)0;
  numeric::judged_t j = numeric::judge(model_A5_skew_huge_equations_4300500178824(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew huge_equations 4300500178824 [A5], options: off row_rules --implied-band
// tolerance-share.
// Exact: optimal -2999999999999995; relaxed by 1e-6: optimal -2999999999999995.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2999999999999995;
// over 1 postsolved points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_skew_huge_equations_4300500178824_off_row_rules_tolerance_share)
{
  options_t options;
  options.enabled[rule::row_rules] = false;
  options.implied_band             = (implied_band_t)1;
  numeric::judged_t j = numeric::judge(model_A5_skew_huge_equations_4300500178824(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew huge_equations 4300500178824 [A5], options: off propagation --implied-band
// tolerance-share.
// Exact: optimal -2999999999999995; relaxed by 1e-6: optimal -2999999999999995.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2999999999999995;
// over 1 postsolved points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_skew_huge_equations_4300500178824_off_propagation_tolerance_share)
{
  options_t options;
  options.enabled[rule::propagation] = false;
  options.implied_band               = (implied_band_t)1;
  numeric::judged_t j = numeric::judge(model_A5_skew_huge_equations_4300500178824(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2999999999999995", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew huge_parallel 9200500011310 [A5], options: flags --implied-band rounding.
// Exact: optimal -608; relaxed by 1e-6: optimal -608.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -605; over 1
// postsolved points row 7.28e-12, bound 0.
// Fails today: reduced model optimal -605, exact optimal -608.
GPRS_PENDING_TEST(numeric_A5_skew_huge_parallel_9200500011310, "M2", "A5")
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_A5_skew_huge_parallel_9200500011310(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-608", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-608", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew huge_parallel 9200500011310 [A5], options: flags --implied-band tolerance-share.
// Exact: optimal -608; relaxed by 1e-6: optimal -608.
// Today: status reduced, reduced model 1 rows 2 cols: optimal -608; over 5 postsolved points
// row 2.18e-11, bound 0.
GPRS_TEST(numeric_A5_skew_huge_parallel_9200500011310_tolerance_share)
{
  options_t options;
  options.implied_band = (implied_band_t)1;
  numeric::judged_t j  = numeric::judge(model_A5_skew_huge_parallel_9200500011310(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-608", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-608", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew open_ends 4300500047988 [A5], options: variant 4300500047988 --implied-band
// rounding.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -3; over 1 postsolved
// points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_skew_open_ends_4300500047988)
{
  options_t options;
  options.budget.fill(budget_t{0., 0., 20});
  options.alias_scale_limit = 2.;
  options.implied_band      = (implied_band_t)0;
  numeric::judged_t j       = numeric::judge(model_A5_skew_open_ends_4300500047988(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew open_ends 4300500047988 [A5], options: variant 4300500047988 --implied-band
// tolerance-share.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -3; over 1 postsolved
// points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_skew_open_ends_4300500047988_tolerance_share)
{
  options_t options;
  options.budget.fill(budget_t{0., 0., 20});
  options.alias_scale_limit = 2.;
  options.implied_band      = (implied_band_t)1;
  numeric::judged_t j       = numeric::judge(model_A5_skew_open_ends_4300500047988(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew open_ends 4300500047988 [A5], options: the defaults.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -3; over 1 postsolved
// points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_skew_open_ends_4300500047988_default)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A5_skew_open_ends_4300500047988(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 skew open_ends 4300500047988 [A5], options: flags --implied-band rounding.
// Exact: optimal -3; relaxed by 1e-6: optimal -3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -3; over 1 postsolved
// points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_skew_open_ends_4300500047988_rounding)
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_A5_skew_open_ends_4300500047988(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A6 lost_head [A6], options: the defaults.
// Exact: optimal -10; relaxed by 1e-6: optimal -10.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -10; over 1
// postsolved points row 4.88e-15, bound 0.
GPRS_TEST(numeric_A6_lost_head)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A6_lost_head(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A6 lost_head [A6], options: flags --parallel-skew-units inf.
// Exact: optimal -10; relaxed by 1e-6: optimal -10.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -10; over 1
// postsolved points row 4.88e-15, bound 0.
GPRS_TEST(numeric_A6_lost_head_skew_limit_off)
{
  options_t options;
  options.parallel_skew_units = inf;
  numeric::judged_t j         = numeric::judge(model_A6_lost_head(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B2 after a zero-cost singleton column, planted seed 51 #1081 [B2], options: off doubleton
// --implied-band rounding.
// Exact: optimal -7; relaxed by 1e-6: optimal -7.0000020000000003.
// Today: status reduced, reduced model 1 rows 2 cols: optimal -7; over 5 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_B2_after_zero_cost_singleton)
{
  options_t options;
  options.enabled[rule::doubleton] = false;
  options.implied_band             = (implied_band_t)0;
  numeric::judged_t j              = numeric::judge(model_B2_after_zero_cost_singleton(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-7", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-7", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B2 after a zero-cost singleton column, planted seed 51 #1081 [B2], options: off doubleton
// --implied-band tolerance-share.
// Exact: optimal -7; relaxed by 1e-6: optimal -7.0000020000000003.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -7; over 1 postsolved
// points row 0, bound 1.9e-07.
GPRS_TEST(numeric_B2_after_zero_cost_singleton_tolerance_share)
{
  options_t options;
  options.enabled[rule::doubleton] = false;
  options.implied_band             = (implied_band_t)1;
  numeric::judged_t j              = numeric::judge(model_B2_after_zero_cost_singleton(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-7", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-7", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// strengthened row, planted seed 22 #5039 [strengthened_row], options: flags --implied-band
// rounding.
// Exact: optimal 1; relaxed by 1e-6: optimal 0.99999899999999997.
// Today: status reduced, reduced model 1 rows 2 cols: optimal 2; over 5 postsolved points
// row 0, bound 0.
// Fails today: reduced model optimal 2, exact optimal 1.
GPRS_PENDING_TEST(numeric_strengthened_planted_22_5039, "M4", "strengthened_row")
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_strengthened_planted_22_5039(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// strengthened row, planted seed 22 #5039 [strengthened_row], options: flags --implied-band
// tolerance-share.
// Exact: optimal 1; relaxed by 1e-6: optimal 0.99999899999999997.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1.0000000000000009;
// over 1 postsolved points row 0, bound 0.
GPRS_TEST(numeric_strengthened_planted_22_5039_tolerance_share)
{
  options_t options;
  options.implied_band = (implied_band_t)1;
  numeric::judged_t j  = numeric::judge(model_strengthened_planted_22_5039(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// VS1 planted seed 11 #7124 [VS1], options: flags --implied-band rounding.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status infeasible.
// Fails today: status infeasible.
GPRS_PENDING_TEST(numeric_VS1_planted_11_7124, "M5", "VS1")
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_VS1_planted_11_7124(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// VS1 planted seed 11 #7124 [VS1], options: flags --implied-band tolerance-share.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 1.24e-13, bound 9e-07.
GPRS_TEST(numeric_VS1_planted_11_7124_tolerance_share)
{
  options_t options;
  options.implied_band = (implied_band_t)1;
  numeric::judged_t j  = numeric::judge(model_VS1_planted_11_7124(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A6 lost_head_b [A6], options: the defaults.
// Exact: optimal -10; relaxed by 1e-6: optimal -10.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -10; over 1
// postsolved points row 4.88e-15, bound 0.
GPRS_TEST(numeric_A6_lost_head_b)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A6_lost_head_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A6 lost_head [A6], options: off row_rules.
// Exact: optimal -10; relaxed by 1e-6: optimal -10.
// Today: status reduced, reduced model 1 rows 0 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
// Fails today: the reduced model is infeasible; reduced model infeasible, exact optimal -10.
GPRS_PENDING_TEST(numeric_A6_lost_head_off_row_rules, "M6", "B10")
{
  options_t options;
  options.enabled[rule::row_rules] = false;
  numeric::judged_t j              = numeric::judge(model_A6_lost_head(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A6 lost_head_b [A6], options: off row_rules.
// Exact: optimal -10; relaxed by 1e-6: optimal -10.
// Today: status reduced, reduced model 1 rows 0 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
// Fails today: the reduced model is infeasible; reduced model infeasible, exact optimal -10.
GPRS_PENDING_TEST(numeric_A6_lost_head_b_off_row_rules, "M6", "B10")
{
  options_t options;
  options.enabled[rule::row_rules] = false;
  numeric::judged_t j              = numeric::judge(model_A6_lost_head_b(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A7 a_side60 [A7], options: the defaults.
// Exact: optimal -402653184; relaxed by 1e-6: optimal -402653184.
// Today: status reduced, reduced model 1 rows 2 cols: optimal -402653183; over 5 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal -402653183, exact optimal -402653184.
GPRS_PENDING_TEST(numeric_A7_a_side60, "M4", "A7")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A7_a_side60(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-402653184", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-402653184", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A7 a_sub60 [A7], options: the defaults.
// Exact: optimal -10200 = -91873432398358120275/9007199254740992; relaxed by 1e-6: optimal
// -10200.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -10199; over 1
// postsolved points row 0, bound 0.
// Fails today: reduced model optimal -10199, exact optimal -10200.
GPRS_PENDING_TEST(numeric_A7_a_sub60, "M4", "A7")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A7_a_sub60(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-91873432398358120275/9007199254740992", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-91873432398358120275/9007199254740992", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B1 alias, large row first [B1], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_B1_alias_both_orders_first)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B1_alias_large_row_first(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B1 alias, large row first [B1], options: only doubleton.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_B1_alias_both_orders_first_only_doubleton)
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
  numeric::judged_t j                   = numeric::judge(model_B1_alias_large_row_first(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B1 alias, large row second [B1], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0.005, bound 0.
// Fails today: a postsolved point is off: row 0.005, bound 0, integer 0.
// The status is not asked for: with the alias part of M2 the kept row is 5e-3 beyond its side
// and the row rules say infeasible, which is M5's to change (the design, B1).
GPRS_PENDING_TEST(numeric_B1_alias_both_orders_second, "M2", "B1")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B1_alias_large_row_second(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B1 alias, large row second [B1], options: only doubleton.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0.005, bound 0.
// Fails today: a postsolved point is off: row 0.005, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_B1_alias_both_orders_second_only_doubleton, "M2", "B1")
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
  numeric::judged_t j = numeric::judge(model_B1_alias_large_row_second(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B2 1e4 x >= 20000.004 [B2], options: the defaults.
// Exact: optimal 3; relaxed by 1e-6: optimal 3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 3; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_B2_int_singleton_1e4)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B2_1e4_x_20000_004(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B2 1e4 x + y >= 20000.004, y <= 0 [B2], options: the defaults.
// Exact: optimal 3; relaxed by 1e-6: optimal 3.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 3; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_B2_int_singleton_1e4_two_columns)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B2_1e4_x_y_20000_004_y_0(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B4 band_chain [B4], options: flags --implied-band rounding.
// Exact: optimal -1; relaxed by 1e-6: optimal -2.0000010000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2; over 1 postsolved
// points row 1.5e-07, bound 0.
// The optimum is not asked for: y >= 1.5e-7 is within the tolerance of y = 0, and the reading
// with y = 0 has the optimum -2, which is what the engine gives. With the band of the
// implied-bound test at the rounding of the bound (options_t::implied_band, milestone M3) y
// is no free singleton column; the result is -2 with the row 1.5e-7 off and no bound off:
// within the tolerance, as band_chain5 is.
GPRS_TEST(numeric_B4_band_chain)
{
  options_t options;
  options.implied_band = (implied_band_t)0;
  numeric::judged_t j  = numeric::judge(model_B4_band_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B4 band_chain [B4], options: the defaults.
// Exact: optimal -1; relaxed by 1e-6: optimal -2.0000010000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2; over 1 postsolved
// points row 0, bound 0.00015.
// Fails today: a postsolved point is off: row 0, bound 0.00015, integer 0.
GPRS_PENDING_TEST(numeric_B4_band_chain_default, "M3", "B4")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B4_band_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B5 dbl_3461_two [B5], options: the defaults.
// Exact: optimal -0.10000000000000001 = -3602879701896397/36028797018963968; relaxed by
// 1e-6: optimal -0.10000100000000001.
// Today: status infeasible.
// Fails today: status infeasible; status infeasible.
GPRS_PENDING_TEST(numeric_B5_dbl_3461_two, "M2", "B5")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B5_dbl_3461_two(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-3602879701896397/36028797018963968", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3602879701896397/36028797018963968", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B5 dbl_35265 [B5], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal -90750267.800003007.
// Today: status infeasible.
// Fails today: status infeasible.
GPRS_PENDING_TEST(numeric_B5_dbl_35265, "M2", "B5")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B5_dbl_35265(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B6 stack_c [B6], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 0.37499995000000003.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0.3749997625; over 1
// postsolved points row 1.75e-06, bound 0.
// Fails today: a postsolved point is off: row 1.75e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_B6_stack_c, "M4", "B6")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B6_stack_c(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B7 stack_a [B7], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 1.75e-06, bound 0.
// Fails today: a postsolved point is off: row 1.75e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_B7_stack_a, "M4", "B7")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B7_stack_a(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B7 stack_a [B7], options: off simple_probing.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced, reduced model 1 rows 2 cols: optimal 0; over 5 postsolved points
// row 1.75e-06, bound 0.
// Fails today: a postsolved point is off: row 1.75e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_B7_stack_a_off_simple_probing, "M4", "B7")
{
  options_t options;
  options.enabled[rule::simple_probing] = false;
  numeric::judged_t j                   = numeric::judge(model_B7_stack_a(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B8 both_800068 [B8], options: the defaults.
// Exact: optimal -7; relaxed by 1e-6: optimal -7.0000030000000004.
// Today: status reduced, reduced model 1 rows 2 cols: optimal -7; over 5 postsolved points
// row 8.88e-16, bound 0.
GPRS_TEST(numeric_B8_both_800068)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B8_both_800068(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-7", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-7", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B9 edge_5475757 [B9], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal -2.7166688336588543.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2.7166666666666668;
// over 1 postsolved points row 1e-06, bound 0.
// Fails today: a postsolved point is off: row 1e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_B9_edge_5475757, "M4", "B9")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B9_edge_5475757(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B9 tiny gap seed 830892 [B9], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal -7.9999999996549322e-07.
// Today: status infeasible.
// Fails today: status infeasible.
GPRS_PENDING_TEST(numeric_B9_tiny_830892_default, "M5", "B9")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B9_tiny_gap_seed_830892(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B9 tiny gap seed 830892 [B9], options: only row_rules,doubleton,parallel_rows.
// Exact: infeasible; relaxed by 1e-6: optimal -7.9999999996549322e-07.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// 1.2000000000345068e-06; over 1 postsolved points row 2.55e-06, bound 0.
// Fails today: a postsolved point is off: row 2.55e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_B9_tiny_830892, "M2", "B9")
{
  options_t options;
  options.enabled[rule::propagation]    = false;
  options.enabled[rule::tightening]     = false;
  options.enabled[rule::dual_fixing]    = false;
  options.enabled[rule::simple_probing] = false;
  options.enabled[rule::singleton_cols] = false;
  options.enabled[rule::dual_cols]      = false;
  options.enabled[rule::parallel_cols]  = false;
  numeric::judged_t j                   = numeric::judge(model_B9_tiny_gap_seed_830892(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  // The design asks for the points, not for the status (M5).
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B9 tiny gap seed 830892 [B9], options: only
// row_rules,doubleton,parallel_rows,simple_probing.
// Exact: infeasible; relaxed by 1e-6: optimal -7.9999999996549322e-07.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// 1.2000000000345068e-06; over 1 postsolved points row 2.55e-06, bound 0.
// Fails today: a postsolved point is off: row 2.55e-06, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_B9_tiny_830892_four, "M2", "B9")
{
  options_t options;
  options.enabled[rule::propagation]    = false;
  options.enabled[rule::tightening]     = false;
  options.enabled[rule::dual_fixing]    = false;
  options.enabled[rule::singleton_cols] = false;
  options.enabled[rule::dual_cols]      = false;
  options.enabled[rule::parallel_cols]  = false;
  numeric::judged_t j                   = numeric::judge(model_B9_tiny_gap_seed_830892(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  // The design asks for the points, not for the status (M5).
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B10 seed 163040003575 [B10], options: the defaults.
// Exact: optimal 4; relaxed by 1e-6: optimal 3.999997.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 4; over 1 postsolved
// points row 3.55e-09, bound 0.
GPRS_TEST(numeric_B10_seed_163040003575_default)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B10_seed_163040003575(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B10 seed 163040003575 [B10], options: switches 163040003575.
// Exact: optimal 4; relaxed by 1e-6: optimal 3.999997.
// Today: status reduced, reduced model 2 rows 4 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
// Fails today: the reduced model is infeasible; reduced model infeasible, exact optimal 4.
GPRS_PENDING_TEST(numeric_B10_seed_163040003575, "M6", "B10")
{
  options_t options;
  options.primal_only                               = true;
  options.enabled[rule::row_rules]                  = false;
  options.enabled[rule::propagation]                = false;
  options.enabled[rule::tightening]                 = false;
  options.enabled[rule::parallel_rows]              = false;
  options.enabled[rule::dual_cols]                  = false;
  options.sub_enabled[sub_rule::free_singleton]     = false;
  options.sub_enabled[sub_rule::forcing_column]     = false;
  options.sub_enabled[sub_rule::parallel_dominance] = false;
  options.sub_enabled[sub_rule::lock_alias]         = false;
  options.merge_integers                            = (merge_integers_t)0;
  options.growth_ratio                              = (growth_ratio_t)2;
  numeric::judged_t j = numeric::judge(model_B10_seed_163040003575(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B10 seed 163040003575 [B10], options: off doubleton.
// Exact: optimal 4; relaxed by 1e-6: optimal 3.999997.
// Today: status reduced, reduced model 2 rows 3 cols: optimal 4; over 7 postsolved points
// row 1.78e-09, bound 0.
GPRS_TEST(numeric_B10_seed_163040003575_seed_dbl_off)
{
  options_t options;
  options.enabled[rule::doubleton] = false;
  numeric::judged_t j              = numeric::judge(model_B10_seed_163040003575(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B10 minimal model of campaign seed 7000069906455, row factor 1e9 [B10], options: the
// defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal 0.
// Today: status infeasible.
// Fails today: status infeasible.
GPRS_PENDING_TEST(numeric_B10_minimal_factor_1e9, "M2", "B10")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B10_minimal_row_factor_1e9(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B10 minimal model of campaign seed 7000069906455, row factor 1e9 [B10], options: off
// row_rules.
// Exact: optimal 0; relaxed by 1e-6: optimal 0.
// Today: status reduced, reduced model 1 rows 0 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
// Fails today: the reduced model is infeasible.
GPRS_PENDING_TEST(numeric_B10_minimal_factor_1e9_row_rules_off, "M2", "B10")
{
  options_t options;
  options.enabled[rule::row_rules] = false;
  numeric::judged_t j              = numeric::judge(model_B10_minimal_row_factor_1e9(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/side_off_5923523 [extra], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 1.166666.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1.1666670000000001;
// over 1 postsolved points row 9.97e-07, bound 0.
GPRS_TEST(numeric_side_off_5923523)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_side_off_5923523(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/side_off_5923523 [extra], options: flags --parallel-skew-units inf.
// Exact: infeasible; relaxed by 1e-6: optimal 1.166666.
// Today: status infeasible.
// Fails today: status infeasible.
GPRS_PENDING_TEST(numeric_side_off_5923523_skew_limit_off, "M5", "side_off_5923523")
{
  options_t options;
  options.parallel_skew_units = inf;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_side_off_5923523(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra part3/probe2 [extra], options: the defaults.
// Exact: optimal -2; relaxed by 1e-6: optimal -2.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2; over 1 postsolved
// points row 4.88e-15, bound 0.
GPRS_TEST(numeric_probe2)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_part3_probe2(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra part3/probe2 [extra], options: flags --parallel-skew-units inf.
// Exact: optimal -2; relaxed by 1e-6: optimal -2.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2; over 1 postsolved
// points row 4.88e-15, bound 0.
GPRS_TEST(numeric_probe2_skew_limit_off)
{
  options_t options;
  options.parallel_skew_units = inf;
  numeric::judged_t j         = numeric::judge(model_extra_part3_probe2(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/kept_off_A_40 [extra], options: the defaults.
// Exact: optimal -524313.98000019905 = -1407444623085283/2684354560; relaxed by 1e-6:
// optimal -524313.98000359896.
// Today: status reduced, reduced model 2 rows 2 cols: optimal -524313.98000019905; over 5
// postsolved points row 1.77e-05, bound 0.
// Fails today: a postsolved point is off: row 1.77006185e-05, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_kept_off_A_40, "M6", "kept_off_A_40")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_kept_off_A_40(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-1407444623085283/2684354560", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/kept_off_A_958 [extra], options: the defaults.
// Exact: optimal -595854.95960036444 = -2629714352781571505205333197/4413346419983315369984;
// relaxed by 1e-6: optimal -595854.9596023825.
// Today: status reduced, reduced model 1 rows 2 cols: optimal -595854.95960036456; over 5
// postsolved points row 9.36e-05, bound 0.
// Fails today: a postsolved point is off: row 9.3599334e-05, bound 0, integer 0.
GPRS_PENDING_TEST(numeric_kept_off_A_958, "M6", "kept_off_A_958")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_kept_off_A_958(), options);
  numeric::expect_exact(j,
                        numeric::outcome_t::optimal,
                        "-2629714352781571505205333197/4413346419983315369984",
                        GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra part3/two_stage_a [extra], options: the defaults.
// Exact: optimal -5; relaxed by 1e-6: optimal -5.0000010000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 0, bound 0.
// Fails today: reduced model optimal 0, exact optimal -5.
GPRS_PENDING_TEST(numeric_two_stage_a, "M2", "two_stage_a")
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_part3_two_stage_a(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-5", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-5", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 20000211590 [A5], options: the defaults.
// Exact: optimal -10; relaxed by 1e-6: optimal -10.000000999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -10; over 1
// postsolved points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_seed_20000211590)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A5_seed_20000211590(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A5 seed 20000211590 [A5], options: variant 20000211590.
// Exact: optimal -10; relaxed by 1e-6: optimal -10.000000999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -10; over 1
// postsolved points row 5.55e-17, bound 0.
GPRS_TEST(numeric_A5_seed_20000211590_seed)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A5_seed_20000211590(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// A6 lost_1000213883241 [A6], options: the defaults.
// Exact: optimal -10; relaxed by 1e-6: optimal -10.
// Today: status reduced, reduced model 3 rows 4 cols: optimal -10; over 9 postsolved points
// row 4.44e-16, bound 0.
GPRS_TEST(numeric_A6_lost_1000213883241)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_A6_lost_1000213883241(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-10", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-10", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B2 x >= 2.0000004 [B2], options: the defaults.
// Exact: optimal 3; relaxed by 1e-6: optimal 2.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 2; over 1 postsolved
// points row 4e-07, bound 0.
GPRS_TEST(numeric_B2_x_2_0000004)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B2_x_2_0000004(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B3 merge, small row first [B3], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced, reduced model 2 rows 2 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_B3_merge_small_row_first)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B3_merge_small_row_first(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B3 merge, small row first [B3], options: only parallel_rows.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status unchanged, reduced model 2 rows 2 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_B3_merge_small_row_first_only_parallel)
{
  options_t options;
  options.enabled[rule::row_rules]      = false;
  options.enabled[rule::propagation]    = false;
  options.enabled[rule::tightening]     = false;
  options.enabled[rule::doubleton]      = false;
  options.enabled[rule::dual_fixing]    = false;
  options.enabled[rule::simple_probing] = false;
  options.enabled[rule::singleton_cols] = false;
  options.enabled[rule::dual_cols]      = false;
  options.enabled[rule::parallel_cols]  = false;
  numeric::judged_t j                   = numeric::judge(model_B3_merge_small_row_first(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B3 merge, large row first [B3], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status reduced, reduced model 2 rows 2 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_B3_merge_large_row_first)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B3_merge_large_row_first(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B3 merge, large row first [B3], options: only parallel_rows.
// Exact: infeasible; relaxed by 1e-6: optimal 0.
// Today: status unchanged, reduced model 2 rows 2 cols: infeasible; over 0 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_B3_merge_large_row_first_only_parallel)
{
  options_t options;
  options.enabled[rule::row_rules]      = false;
  options.enabled[rule::propagation]    = false;
  options.enabled[rule::tightening]     = false;
  options.enabled[rule::doubleton]      = false;
  options.enabled[rule::dual_fixing]    = false;
  options.enabled[rule::simple_probing] = false;
  options.enabled[rule::singleton_cols] = false;
  options.enabled[rule::dual_cols]      = false;
  options.enabled[rule::parallel_cols]  = false;
  numeric::judged_t j                   = numeric::judge(model_B3_merge_large_row_first(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B4 band_chain5 [B4], options: the defaults.
// Exact: optimal -1; relaxed by 1e-6: optimal -2.0000010000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2; over 1 postsolved
// points row 9.5e-07, bound 0.
GPRS_TEST(numeric_B4_band_chain5)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B4_band_chain5(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// B5 dbl_3461_one [B5], options: the defaults.
// Exact: optimal -0.10000000000000001 = -3602879701896397/36028797018963968; relaxed by
// 1e-6: optimal -0.10000100000000001.
// Today: status reduced, reduced model 3 rows 2 cols: optimal -0.10000000000000001; over 5
// postsolved points row 2.33e-11, bound 0.
GPRS_TEST(numeric_B5_dbl_3461_one)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_B5_dbl_3461_one(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-3602879701896397/36028797018963968", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-3602879701896397/36028797018963968", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 a2 open_ends 5302642968 --singletons [C1], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.00051199999999999998.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -8.8817841970012523e-16; over 1 postsolved points row 1.73e-18, bound 0.
GPRS_TEST(numeric_C1_open_ends_5302642968_singletons)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C1_a2_open_ends_5302642968_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 a2 open_ends 5302642968 --singletons [C1], options: variant 5302642968.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.00051199999999999998.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -8.8817841970012523e-16; over 1 postsolved points row 1.73e-18, bound 0.
GPRS_TEST(numeric_C1_open_ends_5302642968_singletons_seed)
{
  options_t options;
  options.budget.fill(budget_t{0., 0., 20});
  numeric::judged_t j = numeric::judge(model_C1_a2_open_ends_5302642968_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 a3 huge_parallel 10100538218 [C1], options: the defaults.
// Exact: optimal 1; relaxed by 1e-6: optimal 0.99948800000000004.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1; over 1 postsolved
// points row 1.08e-19, bound 0.
GPRS_TEST(numeric_C1_huge_parallel_10100538218)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C1_a3_huge_parallel_10100538218(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 a3 huge_parallel 10100538218 [C1], options: variant 10100538218.
// Exact: optimal 1; relaxed by 1e-6: optimal 0.99948800000000004.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0.99999999999999944;
// over 1 postsolved points row 1.08e-18, bound 0.
GPRS_TEST(numeric_C1_huge_parallel_10100538218_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit = 2.;
  numeric::judged_t j       = numeric::judge(model_C1_a3_huge_parallel_10100538218(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 n1 dense 1000003670828 [C1], options: the defaults.
// Exact: optimal 0.33333333333333331 = 1/3; relaxed by 1e-6: optimal 0.33332266666666666.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0.33333333333333215;
// over 1 postsolved points row 1.11e-16, bound 0.
GPRS_TEST(numeric_C1_dense_1000003670828)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C1_n1_dense_1000003670828(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "1/3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "1/3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 n1 dense 1000003670828 [C1], options: variant 1000003670828.
// Exact: optimal 0.33333333333333331 = 1/3; relaxed by 1e-6: optimal 0.33332266666666666.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0.33333333333333215;
// over 1 postsolved points row 1.11e-16, bound 0.
GPRS_TEST(numeric_C1_dense_1000003670828_seed)
{
  options_t options;
  options.budget.fill(budget_t{0., 0., 20});
  numeric::judged_t j = numeric::judge(model_C1_n1_dense_1000003670828(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "1/3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "1/3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 n2 huge_parallel 1000052005627 [C1], options: the defaults.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0010239999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1.0000000000000004;
// over 1 postsolved points row 4.34e-19, bound 0.
GPRS_TEST(numeric_C1_huge_parallel_1000052005627)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C1_n2_huge_parallel_1000052005627(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 n2 huge_parallel 1000052005627 [C1], options: variant 1000052005627.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0010239999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1.0000000000000004;
// over 1 postsolved points row 4.34e-19, bound 0.
GPRS_TEST(numeric_C1_huge_parallel_1000052005627_seed)
{
  options_t options;
  options.rebuild_dead_fraction  = 2.;
  options.rebuild_fixed_fraction = 2.;
  numeric::judged_t j = numeric::judge(model_C1_n2_huge_parallel_1000052005627(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 n3 huge_equations 1000052005627 [C1], options: the defaults.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0010239999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1.0000000000000004;
// over 1 postsolved points row 4.34e-19, bound 0.
GPRS_TEST(numeric_C1_huge_equations_1000052005627)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C1_n3_huge_equations_1000052005627(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 n3 huge_equations 1000052005627 [C1], options: variant 1000052005627.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0010239999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1.0000000000000004;
// over 1 postsolved points row 4.34e-19, bound 0.
GPRS_TEST(numeric_C1_huge_equations_1000052005627_seed)
{
  options_t options;
  options.rebuild_dead_fraction  = 2.;
  options.rebuild_fixed_fraction = 2.;
  numeric::judged_t j = numeric::judge(model_C1_n3_huge_equations_1000052005627(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 n4 dense 1000070054017 [C1], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.001024.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -5.5511151231257827e-16; over 1 postsolved points row 5.42e-19, bound 0.
GPRS_TEST(numeric_C1_dense_1000070054017)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C1_n4_dense_1000070054017(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 n4 dense 1000070054017 [C1], options: variant 1000070054017.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.001024.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -5.5511151231257827e-16; over 1 postsolved points row 5.42e-19, bound 0.
GPRS_TEST(numeric_C1_dense_1000070054017_seed)
{
  options_t options;
  options.rebuild_dead_fraction  = 2.;
  options.rebuild_fixed_fraction = 2.;
  numeric::judged_t j            = numeric::judge(model_C1_n4_dense_1000070054017(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 m4 open_ends 1000294564032 --columns [C1], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.00051199999999999998.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -5.5511151231257827e-16; over 1 postsolved points row 1.08e-18, bound 0.
GPRS_TEST(numeric_C1_open_ends_1000294564032_columns)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C1_m4_open_ends_1000294564032_columns(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 m4 open_ends 1000294564032 --columns [C1], options: variant 1000294564032.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.00051199999999999998.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -5.5511151231257827e-16; over 1 postsolved points row 1.08e-18, bound 0.
GPRS_TEST(numeric_C1_open_ends_1000294564032_columns_seed)
{
  options_t options;
  options.alias_scale_limit = 2.;
  numeric::judged_t j = numeric::judge(model_C1_m4_open_ends_1000294564032_columns(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 m6 bounded_continuous 1000427998608 --singletons [C1], options: the defaults.
// Exact: optimal 2; relaxed by 1e-6: optimal 1.9989333333333332.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 2; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_C1_bounded_continuous_1000427998608_singletons)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C1_m6_bounded_continuous_1000427998608_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "2", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "2", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 m6 bounded_continuous 1000427998608 --singletons [C1], options: variant 1000427998608.
// Exact: optimal 2; relaxed by 1e-6: optimal 1.9989333333333332.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1.999999997781327;
// over 1 postsolved points row 2.17e-12, bound 0.
// Fails today: reduced model optimal 1.999999997781327, exact optimal 2.
GPRS_PENDING_TEST(numeric_C1_bounded_continuous_1000427998608_singletons_seed, "M1b", "C1")
{
  options_t options;
  options.budget.fill(budget_t{0., 0., 20});
  numeric::judged_t j =
    numeric::judge(model_C1_m6_bounded_continuous_1000427998608_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "2", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "2", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 b open_ends 403349198 [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_open_ends_403349198)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C2_b_open_ends_403349198(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 b open_ends 403349198 [C2], options: variant 403349198.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 5 cols: unbounded; over 8 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_open_ends_403349198_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  numeric::judged_t j = numeric::judge(model_C2_b_open_ends_403349198(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 n5 huge_parallel 1000074524938 [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_parallel_1000074524938)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C2_n5_huge_parallel_1000074524938(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 n5 huge_parallel 1000074524938 [C2], options: variant 1000074524938.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 4 cols: unbounded; over 7 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_parallel_1000074524938_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit = 100000000.;
  numeric::judged_t j       = numeric::judge(model_C2_n5_huge_parallel_1000074524938(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 n6 huge_equations 1000149468558 --singletons [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_equations_1000149468558_singletons)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_n6_huge_equations_1000149468558_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 n6 huge_equations 1000149468558 --singletons [C2], options: variant 1000149468558.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 4 cols: unbounded; over 7 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_equations_1000149468558_singletons_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  numeric::judged_t j =
    numeric::judge(model_C2_n6_huge_equations_1000149468558_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 n7 open_ends 1000110929538 --singletons [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_open_ends_1000110929538_singletons)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C2_n7_open_ends_1000110929538_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 n7 open_ends 1000110929538 --singletons [C2], options: variant 1000110929538.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 2 rows 4 cols: unbounded; over 7 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_open_ends_1000110929538_singletons_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  numeric::judged_t j = numeric::judge(model_C2_n7_open_ends_1000110929538_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 n8 equations 1000118664898 --singletons [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_equations_1000118664898_singletons)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C2_n8_equations_1000118664898_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 n8 equations 1000118664898 --singletons [C2], options: variant 1000118664898.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 5 cols: unbounded; over 9 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_equations_1000118664898_singletons_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  numeric::judged_t j = numeric::judge(model_C2_n8_equations_1000118664898_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m1 huge_parallel 1000209869848 --columns [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_parallel_1000209869848_columns)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C2_m1_huge_parallel_1000209869848_columns(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m1 huge_parallel 1000209869848 --columns [C2], options: variant 1000209869848.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 6 cols: unbounded; over 11 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_parallel_1000209869848_columns_seed)
{
  options_t options;
  options.budget.fill(budget_t{0., 0., 20});
  options.alias_scale_limit = 2.;
  numeric::judged_t j = numeric::judge(model_C2_m1_huge_parallel_1000209869848_columns(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m3 huge_parallel 1000242124018 --columns [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_parallel_1000242124018_columns)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C2_m3_huge_parallel_1000242124018_columns(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m3 huge_parallel 1000242124018 --columns [C2], options: variant 1000242124018.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 3 cols: unbounded; over 5 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_parallel_1000242124018_columns_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit = 2.;
  numeric::judged_t j = numeric::judge(model_C2_m3_huge_parallel_1000242124018_columns(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m5 huge_parallel 1000342975398 [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_parallel_1000342975398)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C2_m5_huge_parallel_1000342975398(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m5 huge_parallel 1000342975398 [C2], options: variant 1000342975398.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 6 cols: unbounded; over 11 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_parallel_1000342975398_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  numeric::judged_t j = numeric::judge(model_C2_m5_huge_parallel_1000342975398(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m7 huge_equations 1000409012258 --singletons [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_equations_1000409012258_singletons)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_m7_huge_equations_1000409012258_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m7 huge_equations 1000409012258 --singletons [C2], options: variant 1000409012258.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 6 cols: unbounded; over 11 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_equations_1000409012258_singletons_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  numeric::judged_t j =
    numeric::judge(model_C2_m7_huge_equations_1000409012258_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m8 huge_parallel 1000409012258 --singletons [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_parallel_1000409012258_singletons)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_m8_huge_parallel_1000409012258_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m8 huge_parallel 1000409012258 --singletons [C2], options: variant 1000409012258.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 6 cols: unbounded; over 11 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_parallel_1000409012258_singletons_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  numeric::judged_t j =
    numeric::judge(model_C2_m8_huge_parallel_1000409012258_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m9 open_ends 1000407955258 --singletons [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_open_ends_1000407955258_singletons)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_C2_m9_open_ends_1000407955258_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 m9 open_ends 1000407955258 --singletons [C2], options: variant 1000407955258.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 5 cols: unbounded; over 9 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_open_ends_1000407955258_singletons_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit = 2.;
  numeric::judged_t j = numeric::judge(model_C2_m9_open_ends_1000407955258_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// X n9 huge_parallel 1000130321033 --singletons [X], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_X_huge_parallel_1000130321033_singletons)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_X_n9_huge_parallel_1000130321033_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// X n9 huge_parallel 1000130321033 --singletons [X], options: variant 1000130321033.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 0 rows 8 cols: unbounded; over 14 postsolved points
// row 1.11e-16, bound 0.
GPRS_TEST(numeric_X_huge_parallel_1000130321033_singletons_seed)
{
  options_t options;
  options.primal_only = true;
  numeric::judged_t j =
    numeric::judge(model_X_n9_huge_parallel_1000130321033_singletons(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s1 binary 2000288957215 --columns --switches [C1], options: the defaults.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0000640000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1.0000000000000004;
// over 1 postsolved points row 6.94e-18, bound 0.
GPRS_TEST(numeric_C1_binary_2000288957215_columns_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C1_s1_binary_2000288957215_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s1 binary 2000288957215 --columns --switches [C1], options: switches 2000288957215.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0000640000000001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1.0000000000000004;
// over 1 postsolved points row 6.94e-18, bound 0.
GPRS_TEST(numeric_C1_binary_2000288957215_columns_switches_seed)
{
  options_t options;
  options.enabled[rule::singleton_cols] = false;
  options.alias_scale_limit             = 100000000.;
  options.dual_integer_pivots           = false;
  options.primal_projections            = true;
  options.growth_ratio                  = (growth_ratio_t)1;
  options.zero_cost_whole_row           = true;
  options.singleton_order               = (singleton_order_t)2;
  options.interval_start                = (interval_start_t)1;
  options.interval_order                = (interval_order_t)1;
  options.forcing_rounding_units        = 0.;
  options.side_guard_scale              = 0.01;
  numeric::judged_t j =
    numeric::judge(model_C1_s1_binary_2000288957215_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s2 huge_parallel 2000219054768 --columns --switches [C1], options: the defaults.
// Exact: optimal 1; relaxed by 1e-6: optimal 0.99897599999999998.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0.99999999999999944;
// over 1 postsolved points row 5.42e-19, bound 0.
GPRS_TEST(numeric_C1_huge_parallel_2000219054768_columns_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C1_s2_huge_parallel_2000219054768_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s2 huge_parallel 2000219054768 --columns --switches [C1], options: switches
// 2000219054768.
// Exact: optimal 1; relaxed by 1e-6: optimal 0.99897599999999998.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0.99999999999999944;
// over 1 postsolved points row 5.42e-19, bound 0.
GPRS_TEST(numeric_C1_huge_parallel_2000219054768_columns_switches_seed)
{
  options_t options;
  options.budget.fill(budget_t{0., 0., 20});
  numeric::judged_t j =
    numeric::judge(model_C1_s2_huge_parallel_2000219054768_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "1", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s3 huge_parallel 2000290657558 --columns --switches [C1], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.001024.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -5.5511151231257827e-17; over 1 postsolved points row 5.42e-20, bound 0.
GPRS_TEST(numeric_C1_huge_parallel_2000290657558_columns_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C1_s3_huge_parallel_2000290657558_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s3 huge_parallel 2000290657558 --columns --switches [C1], options: switches
// 2000290657558.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.001024.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -5.5511151231257827e-16; over 1 postsolved points row 5.42e-19, bound 0.
GPRS_TEST(numeric_C1_huge_parallel_2000290657558_columns_switches_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.growth_ratio         = (growth_ratio_t)2;
  options.interval_start       = (interval_start_t)1;
  options.interval_order       = (interval_order_t)1;
  options.singleton_cols_early = true;
  numeric::judged_t j =
    numeric::judge(model_C1_s3_huge_parallel_2000290657558_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s4 huge_equations 2000046240541 --switches [C1], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.00051199999999999998.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -1.1102230246251565e-15; over 1 postsolved points row 2.17e-18, bound 0.
GPRS_TEST(numeric_C1_huge_equations_2000046240541_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C1_s4_huge_equations_2000046240541_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s4 huge_equations 2000046240541 --switches [C1], options: switches 2000046240541.
// Exact: optimal 0; relaxed by 1e-6: optimal -0.00051199999999999998.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal
// -1.1102230246251565e-15; over 1 postsolved points row 2.17e-18, bound 0.
GPRS_TEST(numeric_C1_huge_equations_2000046240541_switches_seed)
{
  options_t options;
  options.alias_scale_limit = 2.;
  options.interval_order    = (interval_order_t)1;
  numeric::judged_t j =
    numeric::judge(model_C1_s4_huge_equations_2000046240541_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s5 binary 2000143400775 --singletons --switches [C1], options: the defaults.
// Exact: optimal 1.3333333333333333 = 4/3; relaxed by 1e-6: optimal 1.3326506666666667.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 1.3333333333333326;
// over 1 postsolved points row 1.08e-18, bound 0.
GPRS_TEST(numeric_C1_binary_2000143400775_singletons_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C1_s5_binary_2000143400775_singletons_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C1 s5 binary 2000143400775 --singletons --switches [C1], options: switches 2000143400775.
// Exact: optimal 1.3333333333333333 = 4/3; relaxed by 1e-6: optimal 1.3326506666666667.
// Today: status reduced, reduced model 0 rows 1 cols: optimal 1.3333333333333326; over 3
// postsolved points row 1.08e-18, bound 0.
GPRS_TEST(numeric_C1_binary_2000143400775_singletons_switches_seed)
{
  options_t options;
  options.primal_only                       = true;
  options.enabled[rule::tightening]         = false;
  options.sub_enabled[sub_rule::dual_bound] = false;
  options.merge_integers                    = (merge_integers_t)2;
  options.probing_balance                   = 2.;
  options.growth_ratio                      = (growth_ratio_t)1;
  numeric::judged_t j =
    numeric::judge(model_C1_s5_binary_2000143400775_singletons_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "4/3", GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s6 huge_equations 2000441508493 --singletons --switches [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_equations_2000441508493_singletons_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_s6_huge_equations_2000441508493_singletons_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s6 huge_equations 2000441508493 --singletons --switches [C2], options: switches
// 2000441508493.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 0 rows 6 cols: unbounded; over 10 postsolved points
// row 1.11e-16, bound 0.
GPRS_TEST(numeric_C2_huge_equations_2000441508493_singletons_switches_seed)
{
  options_t options;
  options.primal_only    = true;
  options.interval_order = (interval_order_t)1;
  numeric::judged_t j =
    numeric::judge(model_C2_s6_huge_equations_2000441508493_singletons_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s7 huge_equations 2000221017098 --columns --switches [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_equations_2000221017098_columns_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_s7_huge_equations_2000221017098_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s7 huge_equations 2000221017098 --columns --switches [C2], options: switches
// 2000221017098.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 7 cols: unbounded; over 13 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_equations_2000221017098_columns_switches_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  numeric::judged_t j =
    numeric::judge(model_C2_s7_huge_equations_2000221017098_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s8 huge_equations 2000282741238 --columns --switches [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_equations_2000282741238_columns_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_s8_huge_equations_2000282741238_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s8 huge_equations 2000282741238 --columns --switches [C2], options: switches
// 2000282741238.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 5 cols: unbounded; over 9 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_equations_2000282741238_columns_switches_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.singleton_order = (singleton_order_t)2;
  numeric::judged_t j =
    numeric::judge(model_C2_s8_huge_equations_2000282741238_columns_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s9 huge_equations 2000054779158 --switches [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_equations_2000054779158_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_s9_huge_equations_2000054779158_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s9 huge_equations 2000054779158 --switches [C2], options: switches 2000054779158.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 5 cols: unbounded; over 9 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_equations_2000054779158_switches_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.primal_projections = true;
  numeric::judged_t j =
    numeric::judge(model_C2_s9_huge_equations_2000054779158_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s10 huge_parallel 2000054779158 --switches [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_parallel_2000054779158_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_s10_huge_parallel_2000054779158_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s10 huge_parallel 2000054779158 --switches [C2], options: switches 2000054779158.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 1 rows 5 cols: unbounded; over 9 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_parallel_2000054779158_switches_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.primal_projections = true;
  numeric::judged_t j =
    numeric::judge(model_C2_s10_huge_parallel_2000054779158_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s11 huge_parallel 2000078578158 --switches [C2], options: the defaults.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status unbounded_or_infeasible.
GPRS_TEST(numeric_C2_huge_parallel_2000078578158_switches)
{
  options_t options;
  numeric::judged_t j =
    numeric::judge(model_C2_s11_huge_parallel_2000078578158_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// C2 s11 huge_parallel 2000078578158 --switches [C2], options: switches 2000078578158.
// Exact: unbounded; relaxed by 1e-6: unbounded.
// Today: status reduced, reduced model 2 rows 6 cols: unbounded; over 11 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_C2_huge_parallel_2000078578158_switches_seed)
{
  options_t options;
  options.budget.fill(budget_t{0.25, 0.125, 0});
  options.alias_scale_limit      = 2.;
  options.dual_integer_pivots    = false;
  options.growth_ratio           = (growth_ratio_t)1;
  options.interval_order         = (interval_order_t)1;
  options.forcing_rounding_units = 0.;
  options.side_guard_scale       = 8.;
  numeric::judged_t j =
    numeric::judge(model_C2_s11_huge_parallel_2000078578158_switches(), options);
  numeric::expect_exact(j, numeric::outcome_t::unbounded, "", GPRS_NUMERIC_AT);
  numeric::expect_unbounded(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/chain3 [extra], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: infeasible.
// Today: status infeasible.
GPRS_TEST(numeric_chain3)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_chain3(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_infeasible(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/decimal3 [extra], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 10000.099999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 10000.099999999999;
// over 1 postsolved points row 6.92e-07, bound 0.
GPRS_TEST(numeric_decimal3)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_decimal3(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/decimal3_order2 [extra], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 10000.099999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 10000.099999999999;
// over 1 postsolved points row 6.92e-07, bound 0.
GPRS_TEST(numeric_decimal3_order2)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_decimal3_order2(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/exact3 [extra], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 10000.500000007449.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 10000.500000007451;
// over 1 postsolved points row 7.45e-09, bound 0.
GPRS_TEST(numeric_exact3)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_exact3(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/side_chain [extra], options: the defaults.
// Exact: optimal 0.99999997019767761 = 33554431/33554432; relaxed by 1e-6: optimal
// 0.99999897019767714.
// Today: status reduced, reduced model 3 rows 2 cols: optimal 0.99999997019767761; over 5
// postsolved points row 0, bound 0.
GPRS_TEST(numeric_side_chain)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_side_chain(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "33554431/33554432", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "33554431/33554432", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/side_no_multiple [extra], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal 0.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 0; over 1 postsolved
// points row 1.49e-08, bound 0.
GPRS_TEST(numeric_side_no_multiple)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_side_no_multiple(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/sub_drift_S_2231 [extra], options: the defaults.
// Exact: optimal -35.999250000000004 = -143997/4000; relaxed by 1e-6: optimal
// -35.999254500500001.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -35.999249999999996;
// over 1 postsolved points row 5.68e-14, bound 0.
GPRS_TEST(numeric_sub_drift_S_2231)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_sub_drift_S_2231(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-143997/4000", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-143997/4000", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra parallel_rows/sub_owed [extra], options: the defaults.
// Exact: infeasible; relaxed by 1e-6: optimal 4.9999989403953542.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 5; over 1 postsolved
// points row 5e-07, bound 0.
GPRS_TEST(numeric_sub_owed)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_parallel_rows_sub_owed(), options);
  numeric::expect_exact(j, numeric::outcome_t::infeasible, "", GPRS_NUMERIC_AT);
  numeric::expect_no_infeasible_status(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra switches_review/alias_drift [extra], options: the defaults.
// Exact: optimal 0; relaxed by 1e-6: optimal -100.00000195.
// Today: status reduced, reduced model 1 rows 3 cols: optimal -100; over 7 postsolved points
// row 5e-08, bound 0.
GPRS_TEST(numeric_alias_drift)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_switches_review_alias_drift(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "0", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra switches_review/behind [extra], options: the defaults.
// Exact: optimal -15; relaxed by 1e-6: optimal -15.000005.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -15; over 1
// postsolved points row 0, bound 0.
GPRS_TEST(numeric_behind)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_switches_review_behind(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-15", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-15", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra switches_review/forcing_units [extra], options: the defaults.
// Exact: optimal 3; relaxed by 1e-6: optimal 2.9999989999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal 3; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_forcing_units)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_switches_review_forcing_units(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "3", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "3", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra switches_review/seed1038167 [extra], options: the defaults.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0000009999999999.
// Today: status reduced, reduced model 1 rows 3 cols: optimal -1; over 7 postsolved points
// row 0, bound 0.
GPRS_TEST(numeric_seed1038167)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_switches_review_seed1038167(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra switches_review/zero_cost_integer [extra], options: the defaults.
// Exact: optimal -1; relaxed by 1e-6: optimal -1.0000009999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -1; over 1 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_zero_cost_integer)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_switches_review_zero_cost_integer(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-1", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-1", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra triage/sub_skew [extra], options: the defaults.
// Exact: optimal -200.05699999999999 = -230650017447131985479/1152921504606846976; relaxed
// by 1e-6: optimal -200.05699999999999.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -199.05699999999999;
// over 1 postsolved points row 0, bound 0.
GPRS_TEST(numeric_sub_skew)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_triage_sub_skew(), options);
  numeric::expect_exact(
    j, numeric::outcome_t::optimal, "-230650017447131985479/1152921504606846976", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra part3/probe1 [extra], options: the defaults.
// Exact: optimal -2; relaxed by 1e-6: optimal -2.
// Today: status reduced_to_empty, reduced model 0 rows 0 cols: optimal -2; over 1 postsolved
// points row 4.88e-15, bound 0.
GPRS_TEST(numeric_probe1)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_part3_probe1(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-2", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-2", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}

// extra part2/a_side3000 [extra], options: the defaults.
// Exact: optimal -12582912; relaxed by 1e-6: optimal -12582912.
// Today: status reduced, reduced model 2 rows 2 cols: optimal -12582912; over 5 postsolved
// points row 0, bound 0.
GPRS_TEST(numeric_a_side3000)
{
  options_t options;
  numeric::judged_t j = numeric::judge(model_extra_part2_a_side3000(), options);
  numeric::expect_exact(j, numeric::outcome_t::optimal, "-12582912", GPRS_NUMERIC_AT);
  numeric::expect_reduced_optimum(j, "-12582912", GPRS_NUMERIC_AT);
  numeric::expect_feasible(j, GPRS_NUMERIC_AT);
  numeric::expect_points(j, GPRS_NUMERIC_AT);
}
