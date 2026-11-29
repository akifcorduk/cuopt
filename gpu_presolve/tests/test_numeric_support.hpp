/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Support of the tests of the numerical repair (tests/test_numeric_*.cpp): the exact judge of
// tools/numeric (exact.py, judge.py) in C++, so that a unit test can hold a presolve result
// against the exact optimum of its model without a tool.
//
// rational_t is an exact rational number. exact_solve is a branch and bound over an exact
// simplex method with Bland's rule, on the doubles of a model as they are (the port of
// exact.lp and exact.solve, step by step: the two give the same value and the same point).
// judge() presolves a model and computes what judge.py computes of a result: the exact
// optimum of the model, the exact optimum of the reduced model with its offset as the pair
// of the result, the test points of the reduced model (its exact optimal point and, per
// reduced column, a point with the smallest and one with the largest value of that column)
// postsolved by the engine, with their largest row, bound and integrality violation in the
// model, exactly, and the structure check.
// The expect_* functions are the checks of a test; each reports through the harness what it
// saw, so that the output of a pending test says which value is wrong and what it is.
// The witness reading of judge.py ("tol") is not here: a test says what it asks of a result.

#include "harness.hpp"

#include <gprs/presolve.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace gprs {
namespace numeric {

// An integer of any size: sign and magnitude, the magnitude in 32-bit digits from the least
// significant one, without leading zeros (zero has none).
struct integer_t {
  bool negative = false;
  std::vector<uint32_t> digits;
};

// num / den with den > 0 and no common factor.
struct rational_t {
  integer_t num;
  integer_t den;

  rational_t();
  rational_t(int64_t value);
  // The double exactly; it must be finite.
  static rational_t of(double value);
  // "7", "-4/3", or a decimal or hex floating-point literal, which is read as its double.
  static rational_t parse(const char* text);

  bool is_zero() const { return num.digits.empty(); }
  bool is_integer() const;
  int sign() const { return is_zero() ? 0 : num.negative ? -1 : 1; }
  // The nearest double, ties to even.
  double value() const;
  rational_t floor() const;
  rational_t ceil() const;
  rational_t abs() const;
  std::string text() const;
};

rational_t operator+(const rational_t& a, const rational_t& b);
rational_t operator-(const rational_t& a, const rational_t& b);
rational_t operator*(const rational_t& a, const rational_t& b);
rational_t operator/(const rational_t& a, const rational_t& b);
rational_t operator-(const rational_t& a);
// < 0, 0, > 0.
int compare(const rational_t& a, const rational_t& b);
inline bool operator<(const rational_t& a, const rational_t& b) { return compare(a, b) < 0; }
inline bool operator>(const rational_t& a, const rational_t& b) { return compare(a, b) > 0; }
inline bool operator<=(const rational_t& a, const rational_t& b) { return compare(a, b) <= 0; }
inline bool operator>=(const rational_t& a, const rational_t& b) { return compare(a, b) >= 0; }
inline bool operator==(const rational_t& a, const rational_t& b) { return compare(a, b) == 0; }
inline bool operator!=(const rational_t& a, const rational_t& b) { return compare(a, b) != 0; }

// A bound or a side: a value or infinite.
struct limit_t {
  bool finite = false;
  rational_t value;
};

struct exact_col_t {
  limit_t lower, upper;
  bool integer = false;
  rational_t cost;
};

struct exact_row_t {
  std::vector<int32_t> cols;
  std::vector<rational_t> values;
  limit_t lower, upper;
};

struct exact_model_t {
  std::vector<exact_col_t> cols;
  std::vector<exact_row_t> rows;
  rational_t offset;
};

// The model with every number as the double it is. offset_low is added to the offset: the low
// part of the offset of a reduced model.
exact_model_t exact_model(const model_t& model, double offset_low = 0.);

enum class outcome_t : uint8_t { optimal, infeasible, unbounded, limit };

const char* outcome_name(outcome_t outcome);

struct exact_solution_t {
  outcome_t outcome = outcome_t::infeasible;
  // With the offset of the model.
  rational_t value;
  std::vector<rational_t> x;
};

// The model solved exactly; with `cost` that objective in place of the costs of the model
// (the offset is still added). limit after node_limit nodes of the branch and bound.
exact_solution_t exact_solve(const exact_model_t& m,
                             const std::vector<rational_t>* cost = nullptr,
                             int32_t node_limit                  = 4000);

// The model with every side and bound moved outward by tol (exact.relaxed).
exact_model_t relaxed(const exact_model_t& m, const rational_t& tol);

// Largest violation of a row, of a bound, and largest distance of an integer column from an
// integer, of the point x of the model.
struct violation_t {
  rational_t row, bound, integer;
  int32_t worst_row = -1, worst_col = -1;
};

violation_t violations(const exact_model_t& m, const std::vector<rational_t>& x);

rational_t objective(const exact_model_t& m, const std::vector<rational_t>& x);

// What the judge knows of one presolve result.
struct judged_t {
  result_t result;
  // The model itself, exactly, and relaxed by the feasibility tolerance 1e-6.
  exact_solution_t exact;
  exact_solution_t relaxed;
  // True when the status is one with a reduced model (reduced, unchanged, reduced_to_empty,
  // limit); the fields below are filled only then.
  bool carries = false;
  exact_solution_t reduced;
  // The test points of the reduced model, postsolved: how many, and the largest violations.
  int32_t points = 0;
  violation_t worst;
  std::string worst_point;
  // The postsolved optimal point of the reduced model, when it has one, and its objective in
  // the model, exactly.
  std::vector<double> optimal_point;
  bool has_optimal_point = false;
  rational_t optimal_objective;
  bool structure_silent = false;
};

judged_t judge(const model_t& model, const options_t& options);

// The same of a result that is already there: a test of the checks hands in a result that is
// not the one of the engine.
judged_t judge_result(const model_t& model, const options_t& options, const result_t& result);

// A model from its columns {lower, upper, integer, cost} and rows {lower, upper, {{column,
// value}, ...}}, as the model files of tools/numeric/models give them.
struct col_text_t {
  double lower, upper;
  int integer;
  double cost;
};

struct entry_text_t {
  int32_t col;
  double value;
};

struct row_text_t {
  double lower, upper;
  std::vector<entry_text_t> entries;
};

model_t make_model(const std::vector<col_text_t>& cols,
                   const std::vector<row_text_t>& rows,
                   double offset = 0.);

// The checks. `at` is the place of the call (GPRS_NUMERIC_AT).
struct at_t {
  const char* file;
  int line;
};

// The exact outcome of the model is `outcome`, with the optimum `value` when it is optimal
// (rational_t::parse): the value that the test states is the one that this solver computes.
// It is what the test presupposes of its model, not what it tests of the engine: a failure is
// one of a requirement (test::fail_premise), which a pending test may not have.
void expect_exact(const judged_t& j, outcome_t outcome, const char* value, at_t at);
// The result carries a reduced model whose exact optimum is `value` within 1e-9 relative to
// max(1, |value|), and the postsolved optimal point of the reduced model has that objective
// in the model within the same: the rule of judge.py. Without the second half a reduced
// model whose offset or costs are off passes with a point that is not optimal.
void expect_reduced_optimum(const judged_t& j, const char* value, at_t at);
// No postsolved test point of the reduced model is off by more than 1e-6 in a row, a bound
// or the integrality of a column. Holds for a result without a reduced model.
void expect_points(const judged_t& j, at_t at);
// The status is not infeasible and not unbounded_or_infeasible, and the reduced model is not
// infeasible: for a model that has a point.
void expect_feasible(const judged_t& j, at_t at);
// The status is not infeasible: for a model that is infeasible in exact arithmetic and has
// a point within the tolerance, where "infeasible" means beyond the tolerance (rules.hpp (a))
// and a reduced model that is infeasible as the model is says nothing wrong.
void expect_no_infeasible_status(const judged_t& j, at_t at);
// The status is infeasible, or the reduced model is: for a model that has no point within the
// tolerance.
void expect_infeasible(const judged_t& j, at_t at);
// The reduced model is unbounded or the status is unbounded_or_infeasible.
void expect_unbounded(const judged_t& j, at_t at);
// The structure check is silent on the result.
void expect_structure(const judged_t& j, at_t at);

}  // namespace numeric
}  // namespace gprs

#define GPRS_NUMERIC_AT \
  ::gprs::numeric::at_t { __FILE__, __LINE__ }
