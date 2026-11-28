/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Scratch code of milestone M0 of the Stage 1 GPU plan (gprs/batch_proto.hpp): the batch rounds
// of the row rules and of bound propagation, each in a translation unit of its own. The files
// of the sequential loops hold one call of these and nothing else of the prototype but its
// counters, so that with the switch off they compile to the code of the project branch.

#include <gprs/rules.hpp>

#include <cstdint>
#include <vector>

namespace gprs {
namespace proto {

// GPRS_BATCH bit 2: row_rules_t::run as batch rounds (rules_rows_batch.cpp).
rule_result_t run_row_rules_batch(state_t& st,
                                  work_budget_t& budget,
                                  postsolve_t& ps,
                                  const tolerances_t& tol);

// GPRS_BATCH bit 1: bound_propagation_t::run as batch rounds (rules_propagation_batch.cpp).
// The last three arguments are what the family keeps between calls.
rule_result_t run_propagation_batch(state_t& st,
                                    work_budget_t& budget,
                                    postsolve_t& ps,
                                    const tolerances_t& tol,
                                    bool explicit_bounds,
                                    std::vector<uint8_t>& pending,
                                    std::vector<uint8_t>& steps);

}  // namespace proto
}  // namespace gprs
