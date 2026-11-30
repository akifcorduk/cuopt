/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "bulk_tests.hpp"

#include <gprs/assert.hpp>
#include <gprs/presolve.hpp>
#include <gprs/rules.hpp>

#include <vector>

namespace gprs {

struct dual_fixing_t::work_t {
  std::vector<int32_t> cols;
};

dual_fixing_t::dual_fixing_t() : work(new work_t) {}

dual_fixing_t::~dual_fixing_t() = default;

rule_result_t dual_fixing_t::run(state_t& st,
                                 work_budget_t& budget,
                                 postsolve_t& ps,
                                 const options_t& opt)
{
  gprs_assert(!opt.primal_only);
  rule_result_t result;
  std::vector<int32_t>& cols = work->cols;
  st.col_frontier.take(col_list::dual_fixing, cols);
  size_t k = 0;
  for (; k < cols.size() && !budget.stop(); ++k) {
    int32_t col = cols[k];
    if (!st.is_live(col)) { continue; }
    budget.spend(line_visit_work);
    double value         = 0.;
    bulk::dual_fix_t fix = bulk::dual_fix(st.cost[col],
                                          st.down_locks[col],
                                          st.up_locks[col],
                                          st.col_lower[col],
                                          st.col_upper[col],
                                          value);
    if (fix == bulk::dual_fix_t::none) { continue; }
    if (fix == bulk::dual_fix_t::unbounded) {
      result.outcome = rule_outcome_t::unbounded_or_infeasible;
      return result;
    }
    budget.spend(st.csc.used[col]);
    fix_column(st, ps, col, value);
    budget.found();
    ++result.findings;
    ++result.dual_findings;
  }
  result.stopped = k < cols.size();
  for (; k < cols.size(); ++k) {
    st.col_frontier.push(list_bit(col_list::dual_fixing), cols[k]);
  }
  return result;
}

}  // namespace gprs
