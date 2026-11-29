# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write deliberately wrong copies of the engine sources, to test the check.

Usage: make_mutants.py <out dir> [name ...]
Each mutant is <out dir>/<name>/src: the engine sources, internal headers
included, with one exact text replacement, or a few. The script stops when
the text of a replacement is not found exactly once, so a mutant that the
engine has outgrown is noticed. A replacement in a header changes every
source that includes it: a build of a mutant compiles all of its sources.

A check tool with a mutant engine is built with
  cmake -S gpu_presolve/check -B <build dir> -DGPRS_ENGINE_SRC=<out dir>/<name>/src
and run with run_check.py as the tool of the real engine. The check is
expected to fail on the instances whose presolve the mutant changes; where
it does not, it cannot see that kind of error on that instance.

Two mutants are of a file outside src/, named from src/: the default of an
option (../include/gprs/presolve.hpp) and a value of --pin
(../tools/switch_values.hpp). The wrong file is written beside the sources,
at <out dir>/<name>/include/gprs/presolve.hpp or
<out dir>/<name>/tools/switch_values.hpp, and src is the copy without a
change. A build of such a mutant puts that file over the one of the tree
and compiles everything that includes it, the tests as well
(results/numeric/m1m3_hold/tools/run_mutants_hold.sh); the check tool of the
line above reads src alone and does not see it.
"""

import shutil
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DUAL_FIXING = (
    "bool to_lower = cost >= 0 && st.down_locks[col] == 0;\n"
    "    bool to_upper = cost <= 0 && st.up_locks[col] == 0;"
)
PROPAGATED_UPPER = "tighten_upper(st, c.ps, col, bound + rounding, crossing)"
MERGE_SWAP = "if (ratio < 0) { std::swap(lower, upper); }"
# Dual fixing with locks counted from the column, an equation as a <= row.
DUAL_FIXING_EQUATION = """\
int32_t down_count = 0, up_count = 0;
    for (int64_t p = st.csc.begin(col); p < st.csc.end(col); ++p) {
      if (!st.csc.live(p)) { continue; }
      int32_t row       = st.csc.index[p];
      bool positive     = st.csc.value[p] > 0;
      bool equation     = st.row_lower[row] == st.row_upper[row];
      bool lower_finite = st.row_lower[row] > -inf && !equation;
      bool upper_finite = st.row_upper[row] < inf;
      up_count += positive ? upper_finite : lower_finite;
      down_count += positive ? lower_finite : upper_finite;
    }
    bool to_lower = cost >= 0 && down_count == 0;
    bool to_upper = cost <= 0 && up_count == 0;"""
FORCING_TEST = "  if (!(std::fabs(gap) + error <= %s)) { return false; }"
# The forcing test with an allowance `wrong` on its tolerance, for a caller
# that passes one: the forcing row (r_forcing) or simple probing (sp_gap).
FORCING_WRONG = [
    (
        "forcing.hpp",
        "double error, bool at_minimum)\n{",
        "double error, bool at_minimum,\n  double wrong = 0.)\n{",
    ),
    (
        "forcing.hpp",
        FORCING_TEST % "tolerance",
        FORCING_TEST % "tolerance + wrong",
    ),
]
SUBTRACT_SHIFT = "st.shift_row_sides(target.row, factor, rhs);"
SUBTRACT_RECORD = "  ps.push_row_addition(target.row, equation.row, factor);\n"
EXPLICIT_BOUND = "    bound        = is_upper ? bound + slack : bound - slack;"
EXPLICIT_SLACK = "    double slack = candidate_slack(k);\n" + EXPLICIT_BOUND
COST_CANCEL = (
    "if (std::fabs(sum) <= tol.cancellation * (std::fabs(old) + "
    "std::fabs(moved))) { sum = 0.; }"
)
DUAL_FIX = (
    "    budget.spend(st.csc.used[col]);\n    fix_column(st, ps, col, value);"
)
# The two bound writes of the singleton row (rules_rows.cpp).
SINGLETON_LOWER = (
    "  bound_change_t change = tighten_lower(st, c.ps, col, lower, crossing);"
)
SINGLETON_UPPER = "    change = tighten_upper(st, c.ps, col, upper, crossing);"
# The bound functions report a crossing (rules_bounds.cpp).
CROSSED_LOWER = (
    "      return {rule_outcome_t::ok, true, "
    "crosses(candidate - upper, candidate, upper)};"
)
CROSSED_UPPER = (
    "      return {rule_outcome_t::ok, true, "
    "crosses(lower - candidate, candidate, lower)};"
)
INFINITE_LOWER = "    if (lower == inf) { return {rule_outcome_t::infeasible, false, false}; }"
INFINITE_UPPER = "    if (upper == -inf) { return {rule_outcome_t::infeasible, false, false}; }"
# The verdict of bound propagation on a bound that crosses
# (rules_propagation.cpp).
CROSSING_INFEASIBLE = (
    "  return beyond > tol.feasibility && "
    "std::fabs(a) * (beyond - reach) > tol.feasibility + error;"
)
# The rest of an activity summed by itself (implied.hpp).
REST_OF_CANDIDATE = (
    "  if (rest_error == rest_error_t::rest_only && infinite == 0 &&"
)
REST_OF_ROW = (
    "  if (rest_error == rest_error_t::rest_only && finite && "
    "std::isfinite(side) &&"
)
OFFSET_LOW = (
    "opt.offset_low == offset_low_t::returned ? "
    "dd_low(st.objective_offset) : 0.;"
)
IMPLIED_BAND = (
    "  return band == implied_band_t::rounding ? 2. * bound_rounding(bound)\n"
    "                                          : implied_tolerance(tol, bound);"
)

# name: (file, text, replacement), or a list of them
MUTANTS = {
    # A wrong "infeasible": a row whose minimum activity meets its upper
    # side (a forcing row) is reported infeasible.
    "m_infeasible": (
        "rules_rows.cpp",
        "if (upper_gap < -(feas + min_error) || lower_gap > feas + max_error) {",
        "if (upper_gap < feas + min_error || lower_gap > feas + max_error) {",
    ),
    # Dual fixing with the lock direction swapped.
    "m_duallock": (
        "rules_dual_fixing.cpp",
        DUAL_FIXING,
        "bool to_lower = cost >= 0 && st.up_locks[col] == 0;\n"
        "    bool to_upper = cost <= 0 && st.down_locks[col] == 0;",
    ),
    # Dual fixing that ignores the sign of the cost.
    "m_dualcost": (
        "rules_dual_fixing.cpp",
        DUAL_FIXING,
        "bool to_lower = st.down_locks[col] == 0;\n"
        "    bool to_upper = st.up_locks[col] == 0;",
    ),
    # A row deleted as redundant although its maximum activity is up to 1
    # above its upper side.
    "m_redundant": (
        "rules_rows.cpp",
        "upper == inf || (max_finite && "
        "dd_residual(upper, max_sum) >= max_error - feas);",
        "upper == inf || (max_finite && "
        "dd_residual(upper, max_sum) >= max_error - feas - 1.);",
    ),
    # A wrong objective offset: half the cost of a fixed column.
    "m_offset": (
        "state_ops.cpp",
        "add_objective_offset(cost[col], value);",
        "add_objective_offset(0.5 * cost[col], value);",
    ),
    # An upper bound from propagation one unit too tight, on every integer
    # column: most instances end infeasible.
    "m_propcut": (
        "rules_propagation.cpp",
        PROPAGATED_UPPER,
        "tighten_upper(st, c.ps, col, bound + rounding - "
        "(st.col_upper[col] - st.col_lower[col] >= 1 ? 1. : 0.), crossing)",
    ),
    # The same on one integer column in five, and only where the bound
    # stays at or above the lower bound: a restriction that does not make
    # the model infeasible at once.
    "m_bound_sparse": (
        "rules_propagation.cpp",
        PROPAGATED_UPPER,
        "tighten_upper(st, c.ps, col, bound + rounding - (col % 5 == 0 && "
        "std::floor(bound + rounding) - 1. >= st.col_lower[col] ? 1. : 0.), "
        "crossing)",
    ),
    # A coefficient strengthened too far: half the valid magnitude.
    "m_coef": (
        "rules_tightening.cpp",
        "double magnitude = d + error;",
        "double magnitude = 0.5 * (d + error);",
    ),
    # A wrong side after a parallel-row merge: the sides of a row with a
    # negative ratio are not swapped.
    "m_parallel_swap": ("rules_parallel_rows.cpp", MERGE_SWAP, ""),
    # ... the side is multiplied by the ratio instead of divided: the
    # quotient of the two rows is taken the wrong way round.
    "m_parallel_ratio": (
        "rules_parallel_rows.cpp",
        "    parts_t numerator = parts_of(kept_first), "
        "denominator = parts_of(removed_first);",
        "    parts_t numerator = parts_of(removed_first), "
        "denominator = parts_of(kept_first);",
    ),
    # ... the upper side taken from the removed row is one unit too small.
    "m_parallel_tight": (
        "rules_parallel_rows.cpp",
        MERGE_SWAP,
        MERGE_SWAP + "\n  upper.value -= 1.;",
    ),
    # ... the sides of the removed row are dropped.
    "m_parallel_loose": (
        "rules_parallel_rows.cpp",
        MERGE_SWAP,
        "lower       = image_t();\n  lower.value = -inf;\n"
        "  upper       = image_t();\n  upper.value = inf;",
    ),
    # Dual fixing left on in primal-only mode.
    "m_primal": (
        "presolve.cpp",
        "return opt.enabled[rule] && "
        "!(rule == rule::dual_fixing && opt.primal_only);",
        "return opt.enabled[rule];",
    ),
    # The mutants of the review of the check (r_*). Relaxations first.
    # The bounds of a substituted column do not reach its root.
    # The substitution of a doubleton equation is the code of every alias
    # batch (alias_apply.hpp): these six act on simple probing as well.
    "r_dbl_bounds": (
        "alias_apply.hpp",
        "      outcome = transfer_bounds(st, ps, tol, map);",
        "      outcome = rule_outcome_t::ok;",
    ),
    # An integer column is substituted by a continuous one.
    "r_alias_dir": [
        (
            "alias_forest.cpp",
            "st.is_integer(parent) && usable(scale, offset) && "
            "form.integral &&",
            "usable(scale, offset) && form.integral &&",
        ),
        (
            "alias_forest.cpp",
            "if (st.is_integer(col)) { best = v; }",
            "if (!st.is_integer(col)) { best = v; }",
        ),
    ],
    # One integer column in ten is continuous in the reduced model.
    "r_coltype": (
        "state_storage.cpp",
        "    model.col_type[cols]  = (uint8_t)st.col_type[j];",
        "    model.col_type[cols]  = "
        "j % 10 == 0 ? 0 : (uint8_t)st.col_type[j];",
    ),
    # One one-sided row in fifty is deleted whatever its activity is.
    "r_rowdrop": (
        "rules_rows.cpp",
        "  if (upper_redundant && lower_redundant) {",
        "  if ((upper_redundant && lower_redundant) ||\n"
        "      (row % 50 == 0 && (upper_redundant || lower_redundant))) {",
    ),
    # The upper bound of a singleton row is lost, one row in three.
    "r_singleton": (
        "rules_rows.cpp",
        SINGLETON_UPPER,
        "    change = row % 3 == 0 ? bound_change_t{} : "
        "tighten_upper(st, c.ps, col, upper, crossing);",
    ),
    # The lower bound of an integer column from a singleton row is one
    # unit too loose.
    "r_singleton_round": (
        "rules_rows.cpp",
        SINGLETON_LOWER,
        "  bound_change_t change = tighten_lower(st, c.ps, col, "
        "st.is_integer(col) && std::isfinite(lower) ? "
        "std::floor(lower) - 1. : lower, crossing);",
    ),
    # Coefficient strengthening without the move of the side.
    "r_strengthen_side": (
        "rules_tightening.cpp",
        "  if (value == side) { return; }\n",
        "  if (value == value) { return; }\n",
    ),
    # The side divided by the gcd is rounded outward.
    "r_gcd": (
        "rules_tightening.cpp",
        "is_lower ? std::ceil(integral / divisor) : "
        "std::floor(integral / divisor);",
        "is_lower ? std::floor(integral / divisor) : "
        "std::ceil(integral / divisor);",
    ),
    # The side of an integer row is rounded outward (no local instance
    # has such a side).
    "r_gcd_side": (
        "rules_tightening.cpp",
        "is_lower ? std::ceil(scaled - feas) : std::floor(scaled + feas);",
        "is_lower ? std::floor(scaled + feas) : std::ceil(scaled - feas);",
    ),
    # The reduced model drops the fixed terms of one column in four from
    # the sides of its rows: looser or tighter by the sign of the term.
    "r_rebuild": (
        "state_storage.cpp",
        "dd_add_product(fixed_terms, csr.value[e], st.col_lower[j]);",
        "dd_add_product(fixed_terms, csr.value[e], "
        "j % 4 == 0 ? 0. : st.col_lower[j]);",
    ),
    # A parallel-row merge forgets the fixed terms of the kept row.
    "r_parallel_fixed": (
        "rules_parallel_rows.cpp",
        "  double fixed = dd_value(kept_fixed);",
        "  double fixed = 0.;",
    ),
    # Wrong substitutions. The sides of the rows of a substituted column
    # move the wrong way.
    "r_dbl_side": (
        "alias_apply.hpp",
        "st.shift_row_sides(row, a, map.offset);",
        "st.shift_row_sides(row, a, -map.offset);",
    ),
    # The substituted coefficient loses the sign of the scale.
    "r_dbl_scale": (
        "alias_apply.hpp",
        "double moved = a * map.scale;",
        "double moved = a * std::fabs(map.scale);",
    ),
    # The substituted cost is not scaled.
    "r_dbl_cost": (
        "alias_apply.hpp",
        "double moved = cost * map.scale;",
        "double moved = cost;",
    ),
    # The offset of a substituted column does not reach the objective.
    "r_dbl_objoff": (
        "alias_apply.hpp",
        "    st.add_objective_offset(cost, map.offset);\n",
        "",
    ),
    # Wrong postsolve. The alias record holds a wrong offset.
    "r_alias_offset": (
        "alias_apply.hpp",
        "map.scale, map.offset, origin);",
        "map.scale, map.offset + 1., origin);",
    ),
    # The records are undone in the order they were pushed.
    "r_order": [
        (
            "postsolve.cpp",
            "  size_t fixed = fixed_cols.size(), alias = aliases.size();\n"
            "  for (size_t k = order.size(); k-- > 0;) {",
            "  size_t fixed = 0, alias = 0;\n"
            "  for (size_t k = 0; k < order.size(); ++k) {",
        ),
        ("postsolve.cpp", "fixed_cols[--fixed];", "fixed_cols[fixed++];"),
        ("postsolve.cpp", "aliases[--alias];", "aliases[alias++];"),
    ],
    # Restrictions. A row whose minimum activity is within 1 of its side
    # is taken as forcing, one row in seven.
    "r_forcing": [
        (
            "rules_rows.cpp",
            "  if (!forcing_possible(c.tol, gap, error)) { return false; }",
            "  double wrong = row % 7 == 0 ? 1. : 0.;\n"
            + FORCING_TEST % "c.tol.feasibility + wrong",
        ),
        (
            "rules_rows.cpp",
            "  if (!forcing(c.tol, entries, gap, error, at_minimum)) "
            "{ return false; }",
            "  if (!forcing(c.tol, entries, gap, error, at_minimum, wrong)) "
            "{ return false; }",
        ),
    ]
    + FORCING_WRONG,
    # A forcing row fixes its columns at the other bound.
    "r_forcing_end": (
        "rules_rows.cpp",
        "    c.work.values.push_back(at_minimum",
        "    c.work.values.push_back(!at_minimum",
    ),
    # Propagation over a row with one infinite term as if it had none,
    # one row in three. The candidate of an entry is computed in implied.hpp,
    # by the function that bound propagation shares with the column rules:
    # candidate_of_finite_rest, which tests no infinite term itself. The
    # test of candidate(), which the column rules call, stays as it is.
    "r_prop_inf": [
        (
            "rules_propagation.cpp",
            "  if (act.inf_count[row] == 1) {",
            "  if (act.inf_count[row] == 1 && row % 3 != 0) {",
        ),
        (
            "implied.hpp",
            "  if (infinite == 0) {",
            "  if (infinite == 0 || act.inf_slot[row] != e) {",
        ),
    ],
    # An implied upper bound made explicit a little too tight.
    "r_explicit": (
        "rules_propagation.cpp",
        "bound_change_t change = "
        "tighten_upper(st, ps, col, bound, opt.column_crossing);",
        "bound_change_t change = tighten_upper(st, ps, col, "
        "bound - 1e-4 * (1. + std::fabs(bound)), opt.column_crossing);",
    ),
    # Dual fixing takes an equation as a <= row.
    "r_dual_eq": ("rules_dual_fixing.cpp", DUAL_FIXING, DUAL_FIXING_EQUATION),
    # Dual fixing at the other bound when the wanted one is infinite.
    "r_dual_inf": (
        "rules_dual_fixing.cpp",
        "        continue;\n      }\n    }\n"
        "    budget.spend(st.csc.used[col]);",
        "        value = to_lower ? upper : lower;\n"
        "        if (!std::isfinite(value)) { continue; }\n"
        "      }\n    }\n    budget.spend(st.csc.used[col]);",
    ),
    # The mutants of the two rules of the merge 0ee2ce720 (a_*). First the
    # subtraction of an equation from a row that is parallel to it up to
    # singleton columns: row <- row - factor * equation. The first five
    # leave a row that is off by a multiple of the right-hand side or of
    # an entry: each relaxes the row where the error moves a side outward
    # (for the structure check) and restricts it where it moves one inward
    # (for the oracle and the crush check), by the signs of the instance.
    # The sides of the row move with the wrong sign: off by twice the
    # factor times the right-hand side.
    "a_sub_sign": (
        "rules_parallel_rows.cpp",
        SUBTRACT_SHIFT,
        "st.shift_row_sides(target.row, -factor, rhs);",
    ),
    # The sides of the row are not moved: off by the factor times the
    # right-hand side.
    "a_sub_side": (
        "rules_parallel_rows.cpp",
        "  if (factor * rhs != 0. && (lower > -inf || upper < inf)) {\n"
        "    " + SUBTRACT_SHIFT + "\n  }\n",
        "",
    ),
    # A wrong factor, 1.5 times the ratio of the first shared entries, in
    # the sides, in the entry that enters the row and in the record: the
    # sides are off by half the factor times the right-hand side, and the
    # entry of the equation's singleton column is half too large. The
    # limit on the factor reads the right one, so that the subtractions
    # are those of the engine. Where the right-hand side is zero and the
    # equation has no singleton column, only the factor of the record is
    # wrong, which no check reads.
    "a_sub_factor": [
        (
            "rules_parallel_rows.cpp",
            "  double factor           = target.first / equation.first;",
            "  double factor           = 1.5 * target.first / equation.first;",
        ),
        (
            "rules_parallel_rows.cpp",
            "  double scale = std::fabs(factor);",
            "  double scale = std::fabs(factor) / 1.5;",
        ),
    ],
    # The entry of the equation's singleton column enters the row with the
    # wrong sign: off by twice that entry.
    "a_sub_single": (
        "rules_parallel_rows.cpp",
        "equation.singles == 1 ? -factor * equation.single_value : 0.;",
        "equation.singles == 1 ? factor * equation.single_value : 0.;",
    ),
    # A row with a finite upper side is taken as an equation at that side.
    # Relaxes the side of the target that needs the lower side of that row
    # (the row holds below its upper side only) and restricts the other.
    "a_sub_inequality": (
        "rules_parallel_rows.cpp",
        "  return is_equation(st, equation.row) &&",
        "  return (is_equation(st, equation.row) ||\n"
        "          st.row_upper[equation.row] < inf) &&",
    ),
    # The subtraction leaves no record. Neither relaxes nor restricts: the
    # reduced model is the right one and the primal postsolve ignores the
    # record. Only the structure check sees it, which cannot prove the row
    # from its own reduced row.
    "a_sub_record": (
        "rules_parallel_rows.cpp",
        SUBTRACT_RECORD,
        "  (void)ps;\n",
    ),
    # The record names the two rows the other way round. As a_sub_record
    # for the row; the equation is tested with the row as its equation.
    "a_sub_swap": (
        "rules_parallel_rows.cpp",
        SUBTRACT_RECORD,
        "  ps.push_row_addition(equation.row, target.row, factor);\n",
    ),
    # The sides of the row are off by the factor, whatever the right-hand
    # side is: an error that does not grow with the sides of the equation,
    # for the scaling of a violation (a huge side must not forgive it).
    "a_sub_unit": (
        "rules_parallel_rows.cpp",
        SUBTRACT_SHIFT,
        "st.shift_row_sides(target.row, factor, rhs - 1.);",
    ),
    # ... off by a thousandth of the factor: 100 times the tolerance of the
    # structure check on a row with terms of size 1.
    "a_sub_small": (
        "rules_parallel_rows.cpp",
        SUBTRACT_SHIFT,
        "st.shift_row_sides(target.row, factor, rhs - 1e-3);",
    ),
    # The last entry that the two rows share stays in the row.
    "a_sub_keep": (
        "rules_parallel_rows.cpp",
        "  for (; k < slots.size(); ++k) {\n    st.delete_entry(slots[k]);",
        "  for (; k + 1 < slots.size(); ++k) {\n"
        "    st.delete_entry(slots[k]);",
    ),
    # The entry of the equation's singleton column enters the row with
    # half its value.
    "a_sub_half": (
        "rules_parallel_rows.cpp",
        "equation.singles == 1 ? -factor * equation.single_value : 0.;",
        "equation.singles == 1 ? -0.5 * factor * equation.single_value : 0.;",
    ),
    # Then the rounds on explicit bounds. Both restrict: a bound of the
    # reduced model that is tighter than the rows allow cuts feasible
    # points off and relaxes nothing, so the structure check passes.
    # A candidate bound of a continuous column is taken a little too tight.
    "a_exp_tight": (
        "rules_propagation.cpp",
        EXPLICIT_SLACK,
        "    double slack = candidate_slack(k);\n"
        "    if (c.work.explicit_bounds) {\n"
        "      slack -= 1e-4 * (1. + std::fabs(bound));\n"
        "    }\n" + EXPLICIT_BOUND,
    ),
    # A candidate of a continuous column is taken on the wrong side, the
    # upper bound that a row gives as a lower bound, one row in three.
    "a_exp_side": (
        "rules_propagation.cpp",
        "  bool is_upper = (st.csr.value[e] > 0) == upper_side;",
        "  bool is_upper = ((st.csr.value[e] > 0) == upper_side) !=\n"
        "                  (c.work.explicit_bounds && !st.is_integer(col) &&\n"
        "                   row % 3 == 0);",
    ),
    # The mutants of the groundwork of the column rules (ev_*): an event
    # that their lists do not get. A presolve result shows such an engine
    # only through a reduction that reads the list: a second presolve of a
    # fixed point then still reduces. Until the families hold reductions,
    # the tests of the state are what fails (tests/test_state_ops.cpp,
    # test_state_random.cpp, test_bounds_tighten.cpp), and the test that
    # runs the Stage 1 families and reads the lists after each
    # (tests/test_columns_events.cpp), with gprs_tests built on the mutant
    # sources.
    # A bound change whose activity propagation does not read (the side
    # that reads it is infinite) does not list the row for the column rules.
    "ev_unread": (
        "state_ops.cpp",
        "st.row_frontier.push(propagates ? row_event::activity "
        ": row_event::activity_unread, row);",
        "st.row_frontier.push(\n"
        "      propagates\n"
        "        ? row_event::activity\n"
        "        : (list_mask_t)(row_event::activity_unread &\n"
        "                        ~row_event::column_rules),\n"
        "      row);",
    ),
    # scale_row lists no column.
    "ev_scale": (
        "state_ops.cpp",
        "    if (is_live(csr.index[e])) { "
        "col_frontier.push(col_event::entries, csr.index[e]); }\n",
        "",
    ),
    # The mutants of a cost or an offset (obj_*): the objective part of the
    # structure check must catch each, next to the optimum of the oracle.
    # A fixing books cost * (old lower bound) where it fixes elsewhere.
    "obj_fix_bound": (
        "state_ops.cpp",
        "  add_objective_offset(cost[col], value);",
        "  add_objective_offset(cost[col], lower > -inf ? lower : value);",
    ),
    # A substitution moves the cost with the absolute value of the scale.
    "obj_alias_abs": (
        "alias_apply.hpp",
        "    double moved = cost * map.scale;",
        "    double moved = cost * std::fabs(map.scale);",
    ),
    # A moved cost of size up to 1 counts as a cancellation.
    "obj_cancel_wide": (
        "alias_apply.hpp",
        COST_CANCEL,
        "if (std::fabs(sum) <= 1.) { sum = 0.; }",
    ),
    # The offset of a substitution is booked with the moved cost.
    "obj_offset_scale": (
        "alias_apply.hpp",
        "    st.add_objective_offset(cost, map.offset);",
        "    st.add_objective_offset(moved, map.offset);",
    ),
    # The mutants of the forward map (cr_*): the optimum and every
    # postsolved point are right, so the crush test of the oracle is the
    # check that must catch each, on results with a dual finding.
    # Dual fixing does not report its findings as dual: a crushed point
    # must then cost the same and costs less.
    "cr_uncounted": (
        "rules_dual_fixing.cpp",
        "    ++result.dual_findings;\n",
        "",
    ),
    # An integer column with cost > 0 and no down lock is not fixed: it
    # keeps its lower bound and the value above it and stays in the model.
    # Every optimal point is kept, but no record moves a feasible point
    # with a larger value into the new bounds.
    "cr_clip": (
        "rules_dual_fixing.cpp",
        DUAL_FIX,
        "    if (cost > 0 && st.is_integer(col) && lower > -inf && "
        "upper - lower >= 2) {\n"
        "      tighten_upper(st, ps, col, lower + 1);\n"
        "      ++result.findings;\n"
        "      ++result.dual_findings;\n"
        "      continue;\n"
        "    }\n" + DUAL_FIX,
    ),
    # crush exchanges the first two columns of the reduced point.
    "cr_crush_swap": (
        "postsolve.cpp",
        "    x_reduced[k] = x_original[col_origin[k]];\n  }\n",
        "    x_reduced[k] = x_original[col_origin[k]];\n  }\n"
        "  if (x_reduced.size() >= 2) {\n"
        "    double first = x_reduced[0];\n"
        "    x_reduced[0] = x_reduced[1];\n"
        "    x_reduced[1] = first;\n"
        "  }\n",
    ),
    # The mutants of the singleton-column rules, with the check that must
    # catch each. First the free singleton column (fs_*).
    # The lower end of the range that the pivot row gives the column is not
    # tested against its bound: a relaxation of that bound. The box part
    # of the structure check; the oracle.
    "fs_implied": (
        "rules_singleton_cols.cpp",
        "  if (lower > -inf) {\n"
        "    if (!range_end(c, row, s.slot, side, s.a < 0, k)) "
        "{ return false; }",
        "  if (lower > -inf && c.opt.max_rounds < 0) {\n"
        "    if (!range_end(c, row, s.slot, side, s.a < 0, k)) "
        "{ return false; }",
    ),
    # The cost of the column is not moved onto the other columns of its
    # pivot row. The objective part of the structure check; requirement 4
    # of the crush check; the optimum of the oracle.
    "fs_cost": (
        "rules_singleton_cols.cpp",
        "      st.set_cost(other, sum);\n",
        "",
    ),
    # ... the offset is not moved. The same checks.
    "fs_offset": (
        "rules_singleton_cols.cpp",
        "    st.add_objective_offset(q, free_side);\n",
        "",
    ),
    # An integer column is defined by a row that is not integral for it.
    # The integral test of the structure check; the oracle. Not the crush
    # check: a point of the model has integers that meet the row.
    "fs_int": (
        "rules_singleton_cols.cpp",
        "    if (!form.integral ||\n"
        "        !drift_within(c.tol, c.tol.integral_drift_share, s.a, form, "
        "drift_units_t::row)) {",
        "    if (c.opt.max_rounds < 0 && !form.integral &&\n"
        "        !drift_within(c.tol, c.tol.integral_drift_share, s.a, form, "
        "drift_units_t::row)) {",
    ),
    # An inequality is taken as tight at the side that the cost of the
    # column pushes it away from: a restriction to points that cost more.
    # Requirement 4 of the crush check; the optimum of the oracle.
    "fs_side": (
        "rules_singleton_cols.cpp",
        "    side       = rises ? st.row_upper[row] : st.row_lower[row];",
        "    side       = rises ? st.row_lower[row] : st.row_upper[row];",
    ),
    # The inequality as pivot row in primal-only mode. The stack part of
    # the structure check (a dual finding and a dual record in a result of
    # that mode); requirement 5 of the crush check.
    "fs_primal": (
        "rules_singleton_cols.cpp",
        "  if (scanned.free_entries >= 2 && sub_rule_active(c.opt, sub)) {",
        "  if (scanned.free_entries >= 2 && c.opt.sub_enabled[sub]) {",
    ),
    # Then the zero-cost singleton columns (zs_*). The new lower side is
    # one unit too wide: a relaxation of the row. The snapshot of the
    # structure check; the oracle.
    "zs_wide": (
        "rules_singleton_cols.cpp",
        "  double new_lower  = most_infinite ? -inf : "
        "dd_residual(lower, most);",
        "  double new_lower  = most_infinite ? -inf : "
        "dd_residual(lower, most) - 1.;",
    ),
    # The largest and the smallest sum of the terms are exchanged: sides
    # that are too tight, a restriction. Requirement 2 of the crush check;
    # the oracle. Not the structure check.
    "zs_side": (
        "rules_singleton_cols.cpp",
        "  double new_lower  = most_infinite ? -inf : "
        "dd_residual(lower, most);\n"
        "  double new_upper  = least_infinite ? inf : "
        "dd_residual(upper, least);",
        "  double new_lower  = least_infinite ? -inf : "
        "dd_residual(lower, least);\n"
        "  double new_upper  = most_infinite ? inf : "
        "dd_residual(upper, most);",
    ),
    # A column with a cost is taken. The objective part of the structure
    # check; the oracle.
    "zs_cost": (
        "rules_singleton_cols.cpp",
        "    if (st.cost[s.col] != 0.) {\n"
        "      c.count(column_count::zero_cost_small_cost,\n"
        "              std::fabs(st.cost[s.col]) <= small_cost && "
        "!st.is_integer(s.col));\n"
        "      continue;\n"
        "    }\n",
        "",
    ),
    # An integer column is taken. The stack part of the structure check;
    # the oracle.
    "zs_int": (
        "rules_singleton_cols.cpp",
        "    if (st.is_integer(s.col)) {\n"
        "      ++integers;\n"
        "      continue;\n"
        "    }\n",
        "",
    ),
    # The undo leaves the columns at prefer whatever the row needs.
    # Requirement 3 of the crush check; the oracle.
    "zs_undo": (
        "postsolve.cpp",
        "  if (!(below > 0) && !(above > 0)) { return; }",
        "  if (!(below > 1e300) && !(above > 1e300)) { return; }",
    ),
    # Last the forcing column (fc_*). A lock in the free direction is
    # ignored: rows that hold the column from both ends are deleted with
    # it. The stack part of the structure check (a row of the record that
    # does not bound the column from the one end); the oracle.
    "fc_lock": (
        "rules_singleton_cols.cpp",
        "  bool down = st.down_locks[col] == 0 && lower == -inf && "
        "st.up_locks[col] >= 1;",
        "  bool down = lower == -inf && st.up_locks[col] >= 1;",
    ),
    # A column with a cost is taken. The objective part of the structure
    # check.
    "fc_cost": (
        "rules_singleton_cols.cpp",
        "  if (st.cost[col] != 0.) { return true; }\n",
        "",
    ),
    # The undo rounds an integer column out of its rows. The postsolve part
    # of the structure check; requirement 3 of the crush check; the oracle.
    "fc_round": (
        "postsolve.cpp",
        "      value = from_above ? std::floor(value + rounding) : "
        "std::ceil(value - rounding);",
        "      value = from_above ? std::ceil(value + rounding) : "
        "std::floor(value - rounding);",
    ),
    # The mutants of the validity review of the singleton-column rules.
    # The implied-bound test reads the side less the fixed terms with
    # activities that still hold those terms, so the terms come off
    # twice. The box part of the structure check; the oracle; the second
    # presolve of the campaign.
    "fs_fixed": (
        "rules_singleton_cols.cpp",
        "  if (!implied_free(c, row, s, side)) {",
        "  if (!implied_free(c, row, s, free_side)) {",
    ),
    # Each end of the range is computed with the other extreme of the
    # rest. The box part of the structure check; the oracle.
    "fs_ends": [
        (
            "rules_singleton_cols.cpp",
            "    if (!range_end(c, row, s.slot, side, s.a > 0, k)) "
            "{ return false; }",
            "    if (!range_end(c, row, s.slot, side, s.a == 0, k)) "
            "{ return false; }",
        ),
        (
            "rules_singleton_cols.cpp",
            "    if (!range_end(c, row, s.slot, side, s.a < 0, k)) "
            "{ return false; }",
            "    if (!range_end(c, row, s.slot, side, s.a > 0, k)) "
            "{ return false; }",
        ),
        (
            "rules_singleton_cols.cpp",
            "    if (!range_end(c, row, s.slot, side, s.a == 0, k)) "
            "{ return false; }",
            "    if (!range_end(c, row, s.slot, side, s.a < 0, k)) "
            "{ return false; }",
        ),
    ],
    # The record and the offset get the stored side, with the terms of the
    # fixed columns in it. The rows and columns parts of the structure
    # check; the oracle.
    "fs_stored": (
        "rules_singleton_cols.cpp",
        "  return substitute(c, row, s, free_side, !equation, growth, "
        "largest_other);",
        "  return substitute(c, row, s, side, !equation, growth, "
        "largest_other);",
    ),
    # The side of the row is not asked to be integral for an integer
    # column (2 k + 2 y = 3). The integral test and the postsolve part of
    # the structure check; the oracle.
    "fs_int_side": (
        "integral.hpp",
        "  integral_form_t f;\n  integral_side(tol, a, side, f);\n",
        "  integral_form_t f;\n  (void)side;\n",
    ),
    # A band of 1e-3 in place of implied_band. The box part of the
    # structure check; the oracle.
    "fs_band": [
        (
            "rules_singleton_cols.cpp",
            "  implied_band_t band = c.opt.implied_band;\n  candidate_t k;",
            "  candidate_t k;",
        ),
        (
            "rules_singleton_cols.cpp",
            "<= upper + implied_band(band, c.tol, upper))) {",
            "<= upper + 1e-3)) {",
        ),
        (
            "rules_singleton_cols.cpp",
            ">= lower - implied_band(band, c.tol, lower))) {",
            ">= lower - 1e-3)) {",
        ),
    ],
    # With an inequality as pivot row only the bound ahead of the move is
    # tested: the value passes the bound behind it at points of the
    # reduced model. The box part of the structure check; the oracle.
    "fs_ahead": [
        (
            "rules_singleton_cols.cpp",
            "bool implied_free(context_t& c, int32_t row, "
            "const single_t& s, double side)\n{",
            "bool implied_free(\n  context_t& c, int32_t row, "
            "const single_t& s, double side, int32_t skip = 0)\n{",
        ),
        (
            "rules_singleton_cols.cpp",
            "  if (upper < inf) {\n",
            "  if (upper < inf && skip != 1) {\n",
        ),
        (
            "rules_singleton_cols.cpp",
            "  if (lower > -inf) {\n    if (!range_end(",
            "  if (lower > -inf && skip != -1) {\n    if (!range_end(",
        ),
        (
            "rules_singleton_cols.cpp",
            "  if (!implied_free(c, row, s, side)) {",
            "  if (!implied_free(c, row, s, side, "
            "equation ? 0 : cost > 0 ? 1 : -1)) {",
        ),
    ],
    # The inequality as pivot row is recorded and counted as a primal
    # reduction. The crush test of the oracle (a crushed point that costs
    # more than its point); requirement 5 of the crush check. Not the
    # structure check.
    "fs_not_dual": (
        "rules_singleton_cols.cpp",
        "  return substitute(c, row, s, free_side, !equation, growth, "
        "largest_other);",
        "  return substitute(c, row, s, free_side, false, growth, "
        "largest_other);",
    ),
    # When the side that the cost pushes the column against is infinite,
    # the other side is taken. The optimum and the crush test of the
    # oracle. Not the structure check: a restriction.
    "fs_any_side": (
        "rules_singleton_cols.cpp",
        "  if (!side_readable(c.tol, side)) { return false; }\n"
        "  double free_side = dd_residual(side, scanned.fixed_terms);",
        "  if (!equation && std::isinf(side)) {\n"
        "    side = side > 0 ? st.row_lower[row] : st.row_upper[row];\n"
        "  }\n"
        "  if (!side_readable(c.tol, side)) { return false; }\n"
        "  double free_side = dd_residual(side, scanned.fixed_terms);",
    ),
    # An infinite bound of a zero-cost singleton column adds nothing to
    # the range of its term, so the new side stays finite: a restriction.
    # The oracle. Not the structure check.
    "zs_infinite": (
        "rules_singleton_cols.cpp",
        "    if (std::isinf(at_most)) {\n      most_infinite = true;\n"
        "    } else {",
        "    if (std::isinf(at_most)) {\n    } else {",
    ),
    # The record of the zero-cost singleton columns holds the stored
    # sides, with the terms of the fixed columns in them. The kept-rows
    # and columns parts of the structure check; the oracle.
    "zs_stored": (
        "rules_singleton_cols.cpp",
        "  saved.lower = free_lower;\n  saved.upper = free_upper;",
        "  saved.lower = lower;\n  saved.upper = upper;",
    ),
    # The undo measures the room of a column without its coefficient.
    # The postsolve part of the structure check; the oracle.
    "zs_room": (
        "postsolve.cpp",
        "    double room           = std::fabs(a) * "
        "std::fabs(target - c.prefer);",
        "    double room           = std::fabs(target - c.prefer);",
    ),
    # The upper side is not widened: a restriction. The oracle.
    "zs_one_side": (
        "rules_singleton_cols.cpp",
        "    if (!upper_first && new_upper != upper) "
        "{ st.set_row_upper(row, new_upper); }\n",
        "",
    ),
    # The new lower side is taken from the side less the fixed terms
    # although the terms stay in the row. The columns part of the
    # structure check; the oracle.
    "zs_fixed": (
        "rules_singleton_cols.cpp",
        "  double new_lower  = most_infinite ? -inf : "
        "dd_residual(lower, most);",
        "  double new_lower  = most_infinite\n"
        "                        ? -inf\n"
        "                        : dd_residual(dd_residual(lower, "
        "scanned.fixed_terms), most);",
    ),
    # A forcing column with a finite bound in its free direction. The
    # stack part of the structure check; the oracle.
    "fc_bound": (
        "rules_singleton_cols.cpp",
        "  bool down = st.down_locks[col] == 0 && lower == -inf && "
        "st.up_locks[col] >= 1;",
        "  bool down = st.down_locks[col] == 0 && st.up_locks[col] >= 1;",
    ),
    # The undo of a forcing column reads its first row only. The
    # postsolve part of the structure check; the oracle.
    "fc_first_row": (
        "postsolve.cpp",
        "    for (int32_t k = r.rows_begin; k < r.rows_end; ++k) {\n"
        "      const saved_row_t& row = ps.saved_rows[k];\n"
        "      double a               = ",
        "    for (int32_t k = r.rows_begin; k < r.rows_begin + 1; ++k) {\n"
        "      const saved_row_t& row = ps.saved_rows[k];\n"
        "      double a               = ",
    ),
    # The saved rows of a forcing column keep the stored sides. The
    # kept-rows part of the structure check; the oracle.
    "fc_stored": (
        "rules_singleton_cols.cpp",
        "    saved.push_back(copy);\n    values[kept++] = values[k];",
        "    copy.lower = st.row_lower[row];\n"
        "    copy.upper = st.row_upper[row];\n"
        "    saved.push_back(copy);\n    values[kept++] = values[k];",
    ),
    # The coefficients of a forcing record are not moved up when a row
    # without a finite side is skipped. The stack and kept-rows parts of
    # the structure check; the oracle; tests/test_columns_review.cpp.
    "fc_shift": (
        "rules_singleton_cols.cpp",
        "    values[kept++] = values[k];",
        "    ++kept;",
    ),
    # The family drops its row list: a bound that changes next to a
    # singleton column is not served. The second presolve of the campaign.
    "ev_rows": (
        "rules_singleton_cols.cpp",
        "    st.row_frontier.take(row_list::singleton_cols, w.rows);\n"
        "    if (w.cols.empty()",
        "    st.row_frontier.take(row_list::singleton_cols, w.rows);\n"
        "    w.rows.clear();\n"
        "    if (w.cols.empty()",
    ),
    # The pass counter stands still: a row is visited once in a presolve.
    # The second presolve of the campaign.
    "ev_stamp": (
        "rules_singleton_cols.cpp",
        "    ++w.pass;\n",
        "    w.pass = 1;\n",
    ),
    # Wrong engines that the generator of the campaign does not reach.
    # Each fails the unit test named for it and no check of the campaign:
    # no generated model has a side that loses digits next to a fixed
    # term beside a column of these rules, a ratio that is an integer only
    # within the tolerance, a chain of pivot ratios above the growth limit
    # or a side that turns readable.
    # No guard on the side less the fixed terms, for each of the three
    # readers (columns_singleton_side_less_the_fixed_terms,
    # columns_singleton_forcing_column,
    # columns_review_side_swallowed_by_a_fixed_term).
    "fs_guard": (
        "rules_singleton_cols.cpp",
        "  if (!free_side_readable(c.tol, free_side)) { return false; }\n"
        "  double q = cost / s.a;",
        "  double q = cost / s.a;",
    ),
    "zs_guard": (
        "rules_singleton_cols.cpp",
        "      (new_upper < inf && !free_side_readable(c.tol, new_upper)) "
        "||\n      (free_lower > -inf && "
        "!free_side_readable(c.tol, free_lower)) ||\n"
        "      (free_upper < inf && "
        "!free_side_readable(c.tol, free_upper))) {",
        "      (new_upper < inf && !free_side_readable(c.tol, new_upper))) {",
    ),
    "fc_guard": (
        "rules_singleton_cols.cpp",
        "  if (!usable) {\n    pool.col.resize(pool_begin);",
        "  if (!usable && c.opt.max_rounds < 0) {\n"
        "    pool.col.resize(pool_begin);",
    ),
    # No drift guard for an integer free singleton column
    # (columns_singleton_integer_column_and_the_drift), and none in the
    # alias forest (alias_integer_edge_needs_integral_scale_and_offset).
    "fs_drift": (
        "rules_singleton_cols.cpp",
        "    if (!form.integral ||\n"
        "        !drift_within(c.tol, c.tol.integral_drift_share, s.a, form, "
        "drift_units_t::row)) {",
        "    if (!form.integral) {",
    ),
    "r_alias_drift": (
        "alias_forest.cpp",
        "form.integral &&\n      drift_within(st.tol, "
        "st.tol.integral_drift_share, child_coef, form, drift_units_t::row);",
        "form.integral;",
    ),
    # The side that is taken as integral and the drift each keep their own
    # limit and not the tolerance together
    # (columns_review_integral_side_and_drift_share_the_tolerance,
    # alias_integer_edge_needs_integral_scale_and_offset).
    "fs_shared": (
        "integral.hpp",
        "  return size * f.drift <= limit && "
        "f.side_error + size * f.drift <= tol.feasibility;",
        "  return size * f.drift <= limit;",
    ),
    # A column that only the growth factor of earlier substitutions kept
    # does not report limited
    # (columns_singleton_growth_factor_follows_a_chain).
    "fs_limited": (
        "rules_singleton_cols.cpp",
        "    if (st.is_live(col)) { c.result.limited = true; }",
        "    (void)col;",
    ),
    # A row whose side a forcing column was left for is not marked: the
    # column is not tested again when the side changes
    # (columns_review_forcing_column_follows_the_sides_of_its_rows,
    # columns_review_fixed_point_with_a_side_that_becomes_readable).
    "ev_sides": (
        "rules_singleton_cols.cpp",
        "    if (!usable) { c.w.unreadable[row] = 1; }\n",
        "",
    ),
    # The choices of the singleton-column rules (sw_*; options_t from
    # dual_integer_pivots on; tests/test_columns_switches.cpp). The campaign
    # reaches them with --switches.
    # dual_integer_pivots off is ignored: an integer column leaves on an
    # inequality all the same (switches_dual_integer_pivots).
    "sw_dual_integer": (
        "rules_singleton_cols.cpp",
        "    if (!c.opt.dual_integer_pivots && st.is_integer(s.col)) "
        "{ return false; }\n",
        "",
    ),
    # With primal_projections the dual pivot runs in primal-only mode as
    # well. The stack part of the structure check (a dual record and dual
    # findings in a primal-only result); the oracle's crush test.
    "sw_primal_dual": (
        "rules_singleton_cols.cpp",
        "  if (scanned.free_entries >= 2 && sub_rule_active(c.opt, sub)) {",
        "  if (scanned.free_entries >= 2 &&\n"
        "      (sub_rule_active(c.opt, sub) ||\n"
        "       (c.opt.primal_projections && c.opt.sub_enabled[sub]))) {",
    ),
    # growth_ratio continuous_columns reads the integer columns
    # (switches_growth_ratio_of_a_continuous_column).
    "sw_growth_continuous": (
        "rules_singleton_cols.cpp",
        "    if (!st.is_live(col) || st.is_integer(col)) { continue; }\n"
        "    largest = ",
        "    if (!st.is_live(col) || !st.is_integer(col)) { continue; }\n"
        "    largest = ",
    ),
    # growth_ratio integer_pivot_exempt exempts the continuous pivot columns
    # (switches_growth_ratio_of_a_continuous_column and _of_an_integer_column).
    "sw_integer_exempt": (
        "rules_singleton_cols.cpp",
        "growth_ratio_t::integer_pivot_exempt && st.is_integer(s.col)) {",
        "growth_ratio_t::integer_pivot_exempt && !st.is_integer(s.col)) {",
    ),
    # The undo of an interval record takes an infinite lower side as one
    # that the row misses: the columns go to the bounds that raise the row.
    # The oracle (a postsolved point outside the upper side) and the
    # postsolve part of the structure check, with zero_cost_one_sided.
    "sw_one_sided_undo": (
        "postsolve.cpp",
        "  double below = row.lower == -inf ? -inf : "
        "dd_residual(row.lower, activity);",
        "  double below = row.lower == -inf ? inf : "
        "dd_residual(row.lower, activity);",
    ),
    # A row whose columns all leave (zero_cost_whole_row) is deleted whatever
    # its new sides say, so the row rules never test them
    # (switches_zero_cost_whole_row); the snapshot of the structure check
    # and the oracle where the sides exclude the fixed terms.
    "sw_whole_row": (
        "rules_singleton_cols.cpp",
        "  bool row_stays  = new_lower > -inf || new_upper < inf;\n"
        "  int64_t entries = scanned.free_entries - taken;\n",
        "  int64_t entries = scanned.free_entries - taken;\n"
        "  bool row_stays  = (new_lower > -inf || new_upper < inf) && "
        "entries > 0;\n",
    ),
    # singleton_order largest_pivot tries the smallest coefficient first
    # (switches_order_largest_pivot).
    "sw_largest_pivot": (
        "rules_singleton_cols.cpp",
        "    return std::fabs(singles[a].a) > std::fabs(singles[b].a);",
        "    return std::fabs(singles[a].a) < std::fabs(singles[b].a);",
    ),
    # singleton_order zero_cost_first goes on with the pivot after the
    # zero-cost columns left, on the scan of the row as it was. An assertion
    # of the state; the oracle and the structure check.
    "sw_order_stale": (
        "rules_singleton_cols.cpp",
        "  if (c.opt.singleton_order == singleton_order_t::zero_cost_first "
        "&& projects && sided &&\n"
        "      zero_cost(c, row, scanned)) {\n"
        "    return;\n"
        "  }\n",
        "  if (c.opt.singleton_order == singleton_order_t::zero_cost_first "
        "&& projects && sided) {\n"
        "    zero_cost(c, row, scanned);\n"
        "  }\n",
    ),
    # singleton_order single_pass drops what its pass listed: the presolve
    # ends as a fixed point with reductions left. The second presolve of the
    # campaign (switches_order_single_pass).
    "sw_single_lost": (
        "rules_singleton_cols.cpp",
        "    if (opt.singleton_order == singleton_order_t::single_pass && "
        "c.reductions > 0) { break; }\n",
        "    if (opt.singleton_order == singleton_order_t::single_pass && "
        "c.reductions > 0) {\n"
        "      st.col_frontier.take(col_list::singleton_cols, w.cols);\n"
        "      st.row_frontier.take(row_list::singleton_cols, w.rows);\n"
        "      break;\n"
        "    }\n",
    ),
    # interval_start middle is the sum of the bounds and not their midpoint:
    # a start value outside the bounds. The stack part of the structure
    # check; the oracle.
    "sw_start_outside": (
        "rules_singleton_cols.cpp",
        ": 0.5 * lower + 0.5 * upper;",
        ": lower + upper;",
    ),
    # interval_order descending moves a column with the coefficient of the
    # column at its place in the ascending order. The oracle and the
    # postsolve part of the structure check.
    "sw_descending_coefficient": (
        "postsolve.cpp",
        "    double a              = ps.record_coefficients[r.coefficients + "
        "(k - r.cols_begin)];",
        "    double a              = ps.record_coefficients[r.coefficients + "
        "(n - r.cols_begin)];",
    ),
    # The band of an integer forcing column is counted in thousandths and
    # not in rounding units: the value is rounded out of its row. The
    # postsolve part of the structure check (the campaign draws no band
    # above the default, so its oracle sees few of them);
    # switches_review_forcing_band_above_the_rule_misses_the_row.
    "sw_band_units": (
        "postsolve.cpp",
        "          ps.forcing_rounding_units * rounding_unit * "
        "(std::fabs(side) + size) / std::fabs(a);",
        "          ps.forcing_rounding_units * 1e-3 * "
        "(std::fabs(side) + size) / std::fabs(a);",
    ),
    # The undo of an integer forcing column takes 64 rounding units as its
    # band where the stack names 8: a value up to 64 units below an integer
    # is rounded past its row. The postsolve part of the structure check,
    # which lets its two computations differ by their rounding and asks
    # for the value of the rule on the saved rows
    # (e2e_forcing_value_past_the_rounding_of_its_row_fails).
    "fc_band_wide": (
        "postsolve.cpp",
        "          ps.forcing_rounding_units * rounding_unit * "
        "(std::fabs(side) + size) / std::fabs(a);",
        "          64. * rounding_unit * "
        "(std::fabs(side) + size) / std::fabs(a);",
    ),
    # The undo of an integer forcing column takes twice the band that the
    # stack names, 16 rounding units at the defaults. That is inside what
    # the postsolve part of the structure check lets its two computations
    # differ by, so only the value of the rule on the saved rows tells it
    # (e2e_forcing_value_between_the_band_and_the_window_is_that_of_the_rule;
    # no other test and no campaign run of the review reached it).
    "fc_band_double": (
        "postsolve.cpp",
        "          ps.forcing_rounding_units * rounding_unit * "
        "(std::fabs(side) + size) / std::fabs(a);",
        "          2. * ps.forcing_rounding_units * rounding_unit * "
        "(std::fabs(side) + size) / std::fabs(a);",
    ),
    # The undo of an integer forcing column stops one unit before the value
    # of the rule. The point is feasible and costs the same, so no other
    # check sees it; the postsolve part of the structure check does, also
    # where the row leaves the column an integer and its two computations
    # may differ by a unit: the value must be that of the rule on the saved
    # rows (e2e_forcing_value_of_the_rule_stands_and_no_other).
    "fc_short": (
        "postsolve.cpp",
        "      value = from_above ? std::floor(value + rounding) : "
        "std::ceil(value - rounding);",
        "      value = from_above ? std::floor(value + rounding) - 1. : "
        "std::ceil(value - rounding) + 1.;",
    ),
    # The side guard of the family reads every side, whatever
    # side_guard_scale is (switches_side_guard_scale and the tests of
    # fs_guard, zs_guard and fc_guard).
    "sw_guard_scale": (
        "rules_singleton_cols.cpp",
        "  tol.side_error   = opt.tol.side_error / opt.side_guard_scale;",
        "  tol.side_error   = 0.;",
    ),
    # singleton_cols_early is ignored (switches_singleton_cols_early).
    "sw_early": (
        "presolve.cpp",
        "      bool early = opt.singleton_cols_early;",
        "      bool early = false;",
    ),
    # zero_cost_one_sided is ignored: a row with one finite side keeps its
    # zero-cost singleton columns (switches_zero_cost_one_sided).
    "sw_one_sided_off": (
        "rules_singleton_cols.cpp",
        "    c.opt.zero_cost_one_sided ? lower > -inf || upper < inf : "
        "lower > -inf && upper < inf;",
        "    lower > -inf && upper < inf;",
    ),
    # The saved row of an interval record gets an upper side of 0 where the
    # row has none (zero_cost_one_sided): the undo moves the columns down
    # to it. The oracle and the structure check;
    # switches_zero_cost_one_sided_undo.
    "sw_one_sided_saved": (
        "rules_singleton_cols.cpp",
        "  double free_upper = upper == inf ? inf : "
        "dd_residual(upper, scanned.fixed_terms);",
        "  double free_upper = upper == inf ? 0. : "
        "dd_residual(upper, scanned.fixed_terms);",
    ),
    # singleton_order single_pass ends a call after any pass: a pass without
    # a reduction that listed columns leaves them, and the presolve ends as
    # a fixed point with a list (switches_order_single_pass_without_a_reduction).
    "sw_single_any_pass": (
        "rules_singleton_cols.cpp",
        "    if (opt.singleton_order == singleton_order_t::single_pass && "
        "c.reductions > 0) { break; }\n",
        "    if (opt.singleton_order == singleton_order_t::single_pass) "
        "{ break; }\n",
    ),
    # interval_start nearest_zero is 0 whatever the bounds are: a start
    # value outside them. The stack part of the structure check; the
    # assertion of the push; switches_interval_start_and_order.
    "sw_start_zero": (
        "rules_singleton_cols.cpp",
        "    case interval_start_t::nearest_zero: "
        "return lower > 0. ? lower : upper < 0. ? upper : 0.;",
        "    case interval_start_t::nearest_zero: return 0.;",
    ),
    # interval_start upper is the upper bound also where it is infinite.
    # The stack part of the structure check; the assertion of the push;
    # switches_interval_start_and_order.
    "sw_start_infinite": (
        "rules_singleton_cols.cpp",
        "    case interval_start_t::upper: "
        "return upper < inf ? upper : lower > -inf ? lower : 0.;",
        "    case interval_start_t::upper: return upper;",
    ),
    # The engine does not write the two choices of the undo to the stack
    # (switches_undo_choices_reach_the_stack).
    "sw_stack_choices": [
        (
            "presolve.cpp",
            "  result.postsolve.interval_descending    = "
            "options.interval_order == interval_order_t::descending;\n",
            "",
        ),
        (
            "presolve.cpp",
            "  result.postsolve.forcing_rounding_units = "
            "options.forcing_rounding_units;\n",
            "",
        ),
    ],
    # The mutants of simple probing (sp_*), with the check that must catch
    # each. The alias takes a column to the wrong bound: with the binary at
    # its lower bound a column sits where it belongs with the binary at its
    # upper bound. The rows part of the structure check, on the equation
    # that left the model; the oracle.
    "sp_dir": (
        "rules_simple_probing.cpp",
        "    bool falls   = (p.a > 0) == (a > 0);",
        "    bool falls   = (p.a > 0) != (a > 0);",
    ),
    # A gap of 1e-3 between a side and an activity counts as forcing: the
    # columns are put on bounds that the row does not ask for. The oracle;
    # requirement 2 of the crush check.
    "sp_gap": [
        (
            "rules_simple_probing.cpp",
            "<= c.opt.probing_balance * c.tol.feasibility)) { return; }",
            "<= 2e-3)) { return; }",
        ),
        (
            "rules_simple_probing.cpp",
            "    if (forcing_possible(c.tol, g.low, g.low_error) &&\n"
            "        forcing_possible(c.tol, g.high, g.high_error)) {",
            "    if (std::fabs(g.low) <= 1e-3 && std::fabs(g.high) <= 1e-3) {",
        ),
        (
            "rules_simple_probing.cpp",
            "  if (!forcing(c.tol, at_min, g.low, g.low_error, true) ||\n"
            "      !forcing(c.tol, at_max, -g.high, g.high_error, false)) {",
            "  if (!forcing(c.tol, at_min, g.low, g.low_error, true, 1e-3) ||\n"
            "      !forcing(c.tol, at_max, -g.high, g.high_error, false, 1e-3)) {",
        ),
    ]
    + FORCING_WRONG,
    # An integer column with three values is taken as the binary when its
    # term carries half of the range of the row: its middle value leaves
    # the other columns free, and the alias takes them out of their bounds
    # at its third. The bounds and rows parts of the structure check; the
    # oracle.
    "sp_range": [
        (
            "rules_simple_probing.cpp",
            "    if (!st.is_integer(col) || range != 1.) { continue; }\n"
            "    double step = std::fabs(a);",
            "    if (!st.is_integer(col) || range > 2.) { continue; }\n"
            "    double step = std::fabs(a) * range;",
        ),
        (
            "rules_simple_probing.cpp",
            "  bool units = is_unit(st, p.col), in_range = true;",
            "  bool units = st.col_lower[p.col] == 0., in_range = true;",
        ),
    ],
    # A continuous column counts as an integer one in the forcing test: a
    # gap within the tolerance is taken although the column sits off its
    # bound. The generator has no such data: the fixed model of
    # tests/test_columns_probing.cpp
    # (columns_probing_leaves_a_continuous_column_that_is_off_its_bound)
    # through the oracle.
    "sp_cont": (
        "rules_simple_probing.cpp",
        "lower, upper), continuous);\n"
        "    at_max.add(a, max_activity_bound(a, lower, upper), continuous);",
        "lower, upper), false);\n"
        "    at_max.add(a, max_activity_bound(a, lower, upper), false);",
    ),
    # The last column of a row gets no alias, and the row is deleted: a
    # relaxation. The rows part of the structure check; the oracle.
    "sp_row": (
        "rules_simple_probing.cpp",
        "  for (size_t k = 0; k < w.edges.size(); ++k) {",
        "  for (size_t k = 0; k + 1 < w.edges.size(); ++k) {",
    ),
    # A row is deleted with its first map, although an edge of it was cut
    # and its column stays: a relaxation. The rows part of the structure
    # check; the oracle. (A doubleton equation has one edge: no change.)
    "sp_cut": (
        "alias_apply.hpp",
        "    if (--batch.open_edges[map.row] == 0) { st.delete_row(map.row); }",
        "    if (st.row_alive[map.row]) { st.delete_row(map.row); }",
    ),
    # An alias names its row although the row stays in the model. The stack
    # part of the structure check, when a later record names that row
    # (columns_probing_row_with_a_cut_edge_names_no_row).
    "sp_named": (
        "alias_apply.hpp",
        "st.row_alive[map.row] ? -1 : map.row, map.scale",
        "map.row, map.scale",
    ),
    # A column with bounds one apart that are not 0 and 1 is taken as the
    # binary or next to it, with the alias of a binary. The bounds and rows
    # parts of the structure check; the oracle.
    "sp_unit": (
        "rules_simple_probing.cpp",
        "  if (!units) { return probe_t::unit_refused; }\n",
        "  (void)units;\n",
    ),
    # Wrong engines of simple probing that the generator of the campaign
    # does not reach: each fails the unit test named for it. No test of the
    # size of an offset: a side takes a term that it cannot hold
    # (columns_probing_size_of_an_offset).
    "sp_size": (
        "rules_simple_probing.cpp",
        "  return size * reach(c, col) * c.tol.side_error <= c.tol.feasibility;",
        "  return size * reach(c, col) * c.tol.side_error <= inf;",
    ),
    # No test of the range of a continuous column against rounding: an
    # alias with a scale of rounding size
    # (columns_probing_leaves_a_column_whose_range_is_rounding, a model that
    # the campaign met six times in twenty million with --columns).
    "sp_narrow": (
        "rules_simple_probing.cpp",
        "  if (!wide || !(slack <= c.tol.zero * narrowest)) "
        "{ return probe_t::narrow_refused; }\n",
        "  if (c.opt.max_rounds < 0 && (!wide || !(slack <= c.tol.zero * narrowest))) "
        "{\n    return probe_t::narrow_refused;\n  }\n",
    ),
    # A row that is left for the size of an offset does not report limited
    # (columns_probing_size_of_an_offset).
    "sp_limited": (
        "rules_simple_probing.cpp",
        "    c.result.limited = true;\n",
        "",
    ),
    # The wrong engines of the validity review of simple probing. The sign
    # of the coefficient of the binary is not read: with a negative one
    # every column goes to the wrong bound. The rows part of the structure
    # check; the oracle.
    "sp_neg_binary": (
        "rules_simple_probing.cpp",
        "    bool falls   = (p.a > 0) == (a > 0);",
        "    bool falls   = a > 0;",
    ),
    # Only the gap at the minimum activity is tested: a row whose side
    # sits one step of the binary above its minimum activity is taken
    # although the binary does not carry half of its range, and at the
    # other value of the binary the columns are put on bounds that the row
    # does not ask for. The rows part of the structure check; the oracle.
    "sp_unbalanced": [
        (
            "rules_simple_probing.cpp",
            "<= c.opt.probing_balance * c.tol.feasibility)) { return; }",
            "<= inf)) { return; }",
        ),
        (
            "rules_simple_probing.cpp",
            "  g.high       = -dd_residual(side, high);",
            "  g.high       = g.low;",
        ),
    ],
    # The alias of a column behind the binary, in index order, gets an
    # offset that is off by one. The rows part of the structure check; the
    # oracle. (Not the bounds part: the bounds of the column are
    # transferred to the binary, which is fixed where the column fits.)
    "sp_edge_order": (
        "rules_simple_probing.cpp",
        ": alias_edge_t{row, p.col, col, -scale, 1., start});",
        ": alias_edge_t{row, p.col, col, -scale, 1., start + 1.});",
    ),
    # The offset is the bound that belongs to the other value of the
    # binary, with the scale as it is: at one value of the binary the
    # column is outside its bounds, and the transferred bounds fix the
    # binary at the other one. The rows part of the structure check; the
    # oracle.
    "sp_start_bound": (
        "rules_simple_probing.cpp",
        "    double start = falls ? upper : lower;",
        "    double start = falls ? lower : upper;",
    ),
    # A row is taken although the batch connects two of its columns
    # already: the edge that closes the cycle is dropped and the row is
    # deleted with the other ones, a relaxation where the row and the
    # batch disagree. The rows part of the structure check; the oracle.
    "sp_cycle": (
        "rules_simple_probing.cpp",
        "  if (connected) {\n    ++c.result.columns.probing_connected;",
        "  if (connected && c.opt.max_rounds < 0) {\n"
        "    ++c.result.columns.probing_connected;",
    ),
    # A continuous column with the bounds 0 and 1 is taken as the binary:
    # the aliases hold at its two bounds only, a restriction, which the
    # structure check cannot see. The oracle, on 2 of 4.8 million models:
    # the generator draws no such column as the binary of a probing row.
    # columns_probing_rows_that_are_left.
    "sp_int_binary": [
        (
            "rules_simple_probing.cpp",
            "    if (!st.is_integer(col) || range != 1.) { continue; }",
            "    if (range != 1.) { continue; }",
        ),
        (
            "rules_simple_probing.cpp",
            "  return st.is_integer(col) && st.col_lower[col] == 0. && "
            "st.col_upper[col] == 1.;",
            "  return st.col_lower[col] == 0. && st.col_upper[col] == 1.;",
        ),
    ],
    # A row that waits because two of its columns are connected is not put
    # back on the list: when the batch leaves it without an event, the
    # presolve ends with the row as it is and a second presolve takes it.
    # No campaign check in 4.8 million models (the second presolve would
    # see it; the generator does not draw the three rows it needs):
    # columns_probing_connected_row_without_an_event_is_listed.
    "sp_wait_lost": (
        "rules_simple_probing.cpp",
        "    st.row_frontier.push(list_bit(row_list::simple_probing), row);\n"
        "    return;",
        "    if (row < 0) {\n"
        "      st.row_frontier.push(list_bit(row_list::simple_probing), row);\n"
        "    }\n"
        "    return;",
    ),
    # The test of the slack of a continuous column is dropped: the two
    # models of tests/test_columns_probing_review.cpp, which the campaign
    # generator cannot draw (columns_probing_review_slack_next_to_a_large_
    # term, columns_probing_review_error_bound_next_to_huge_fixed_terms).
    "sp_slack": (
        "rules_simple_probing.cpp",
        "  return slack * r <= x.a * (forcing_rounding_units * rounding_unit "
        "* bound * r + floor);",
        "  return slack * r <= inf || x.a * bound * floor > 0.;",
    ),
    # A row that is left for the slack of a continuous column does not
    # report limited (columns_probing_review_slack_next_to_a_large_term).
    "sp_slack_limited": (
        "rules_simple_probing.cpp",
        "    c.result.limited = true;\n",
        "    c.result.limited = size_refused;\n",
    ),
    # The shared batch (alias_apply.hpp), so the doubleton equations as
    # well. The bounds of a column reach its root unswapped where the scale
    # is negative: the root gets crossing bounds or the wrong ones. The
    # oracle (a feasible model reported infeasible, a status without a
    # reduced model for the structure check).
    "ap_transfer_swap": (
        "alias_apply.hpp",
        "  if (map.scale < 0) { std::swap(lower, upper); }\n",
        "",
    ),
    # A column whose root was fixed by a transferred bound is fixed at the
    # offset of its map, without the scale times the value of the root.
    # The rows part of the structure check; the oracle.
    "ap_fixed_image": (
        "alias_apply.hpp",
        "        double value = map.scale * st.col_lower[root] + map.offset;",
        "        double value = map.offset;",
    ),
    # The rounding allowance of the forcing test in units of a large term
    # of the row, where it belongs to the smallest term of a continuous
    # column: rows_review_forcing_slack_next_to_a_large_term and
    # columns_probing_review_slack_next_to_a_large_term (the oracle of the
    # campaign reads rows with a relative 1e-9 and cannot see it).
    "r_forcing_sum": (
        "forcing.hpp",
        "forcing_rounding_units * rounding_unit * f.smallest_term);",
        "forcing_rounding_units * rounding_unit * (f.smallest_term + 4e7));",
    ),
    # The wrong engine of the worth review of simple probing. The entries of
    # a column are spent once per row of the batch that holds it, which grows
    # with the square of the rows of one binary: no wrong reduction, a call
    # that stops before it has served its list
    # (columns_probing_shared_binary_is_spent_once,
    # columns_probing_chain_moves_every_entry_once).
    "sp_spend_row": [
        (
            "rules_simple_probing.cpp",
            "  int64_t entries = forest.link[p.col] == -1 "
            "? st.csc.size[p.col] : 0;\n",
            "  int64_t entries = st.csc.size[p.col];\n",
        ),
        (
            "rules_simple_probing.cpp",
            "    if (forest.link[col] == -1) { entries += st.csc.size[col]; }\n",
            "    entries += st.csc.size[col];\n",
        ),
    ],
    # Which of two parallel rows is kept. The row with the smaller index
    # stays whatever the sizes, as before the larger row was kept: what a
    # later rule rounds in the kept row reaches a row that is a multiple of
    # it times the ratio of the two (the verdict sides of the campaign
    # profile scale_pair;
    # parallel_larger_row_is_kept_before_a_singleton_column_leaves).
    "pr_keep_index": (
        "rules_parallel_rows.cpp",
        "  if (keep_larger && size_a != size_b) { return size_a > size_b; }",
        "  if (keep_larger && size_a != size_b && false) "
        "{ return size_a > size_b; }",
    ),
    # The fixed terms of the two rows change places in the image of a
    # side: those of the kept row are taken off the side of the removed
    # row, and those of the removed row are added.
    "pr_fixed_roles": (
        "rules_parallel_rows.cpp",
        "    return image_of(side, removed.fixed_terms, kept.fixed_terms, "
        "kept.first, removed.first, tol);",
        "    return image_of(side, kept.fixed_terms, removed.fixed_terms, "
        "kept.first, removed.first, tol);",
    ),
    # Sides that cross are measured in the units of the kept row: a pair
    # whose removed row holds within its tolerance at the side of the kept
    # row is reported infeasible
    # (parallel_crossing_in_the_units_of_the_removed_row; the verdict
    # accepted of the campaign profile scale_chain).
    "pr_cross_kept": [
        (
            "rules_parallel_rows.cpp",
            "    double least = scale * (crossing - error - ahead.side_off) - "
            "behind.side_off - drift;",
            "    double least = (crossing - error - ahead.side_off) - "
            "behind.side_off - drift;",
        ),
        (
            "rules_parallel_rows.cpp",
            "    double off = (scale * (crossing + error) + drift) * "
            "(1. + crossing_error_units * rounding_unit);",
            "    double off = ((crossing + error) + drift) * "
            "(1. + crossing_error_units * rounding_unit);",
        ),
    ],
    # Rows that are parallel within tol.zero are merged whatever they
    # differ by over the bounds of their columns
    # (parallel_rows_that_are_not_exact_multiples). The generated rows are
    # exact multiples, so no campaign check sees it.
    "pr_no_drift": (
        "rules_parallel_rows.cpp",
        "          if (!(drift <= opt.parallel_drift_share * tol.feasibility)) {",
        "          if (false) {",
    ),
    # ... and an equation is subtracted from such a row whatever the two
    # cores differ by (near_core_that_is_not_an_exact_multiple). No
    # campaign check sees it, for the same reason.
    "pr_sub_no_drift": (
        "rules_parallel_rows.cpp",
        "    if (!(drift <= drift_limit)) "
        "{ return subtraction_t::left_to_the_bounds; }",
        "    (void)drift;\n    (void)drift_limit;",
    ),
    # A kept row takes the sides of a smaller row and is closed onto its
    # own side for it, as before the rows of unequal size were told apart:
    # such a side is held to the tolerance of the kept row, and a third row
    # of that size that crosses it within the tolerance of the smaller row
    # makes the model infeasible in one order of the rows
    # (parallel_no_side_that_a_row_of_the_larger_size_crosses; the verdict
    # accepted of the campaign profile scale_chain).
    "pq_takes_sides": (
        "rules_parallel_rows.cpp",
        "  if (changes && (skewed || (!unequal_sides && "
        "std::fabs(scale - 1.) > tol.zero))) {",
        "  if (changes && (skewed || (!unequal_sides && false && "
        "std::fabs(scale - 1.) > tol.zero))) {",
    ),
    # ... and only a side that the kept row takes is refused: it is still
    # closed onto its own side for a smaller row
    # (parallel_unequal_rows_leave_the_kept_row_as_it_is; the verdict
    # accepted of the campaign profile scale_chain).
    "pq_closed_onto_side": (
        "rules_parallel_rows.cpp",
        "  bool changes = new_lower != kept_lower || new_upper != kept_upper;",
        "  bool changes = (new_lower != kept_lower && new_lower == lower.value) ||\n"
        "                 (new_upper != kept_upper && new_upper == upper.value);",
    ),
    # The size comparison the other way round: the smaller of two parallel
    # rows is kept (the verdict sides of the campaign profile scale_pair).
    "pr_keep_smaller": (
        "rules_parallel_rows.cpp",
        "  if (keep_larger && size_a != size_b) { return size_a > size_b; }",
        "  if (keep_larger && size_a != size_b) { return size_a < size_b; }",
    ),
    # Of two rows of one size the one with the larger index is kept. A
    # valid engine with another choice than the contract states: no
    # campaign check can tell it from the right one, the tests of the
    # contract do (parallel_duplicates, parallel_keeps_larger_row).
    "pr_tie_index": (
        "rules_parallel_rows.cpp",
        "  if (keep_larger && size_a != size_b) { return size_a > size_b; }\n"
        "  return a.row < b.row;",
        "  if (keep_larger && size_a != size_b) { return size_a > size_b; }\n"
        "  return a.row > b.row;",
    ),
    # What the rows behind a removed row are off by is not limited: a row
    # that was closed onto a kept row is off by more than the tolerance
    # when that row is closed onto a third
    # (parallel_chain_of_rows_of_one_size; the verdict sides of the
    # campaign profile scale_chain with the sides of rows of unequal size
    # taken).
    "pr_chain_free": (
        "rules_parallel_rows.cpp",
        "  if (!(behind.owed + used <= limit.owed)) "
        "{ return merge_t::left_for_now; }",
        "  if (behind.owed + used > tol.feasibility && behind.owed == 0.) "
        "{ return merge_t::left_for_now; }",
    ),
    # A class of three rows merged with the wrong debts: what the kept row
    # carries is read in place of what the removed row carries
    # (parallel_chain_of_rows_of_one_size; the verdict sides of the
    # campaign profile scale_chain with the sides of rows of unequal size
    # taken).
    "pr_owed_of_kept": (
        "rules_parallel_rows.cpp",
        "                             w.carried[removed.row],\n"
        "                             w.carried[kept.row],\n"
        "                             limit,",
        "                             w.carried[kept.row],\n"
        "                             w.carried[kept.row],\n"
        "                             limit,",
    ),
    # A side that a kept row takes may be off the side it stands for by
    # any amount in the units of the kept row
    # (parallel_no_side_from_a_smaller_row_that_is_no_exact_multiple with
    # the sides of rows of unequal size taken; the verdict accepted of the
    # campaign profile scale_chain in that mode).
    "pr_side_free": (
        "rules_parallel_rows.cpp",
        "    if (!(after.side_off <= limit.side_off)) {",
        "    if (false && !(after.side_off <= limit.side_off)) {",
    ),
    # After a subtraction the equation does not take over what the target
    # owed (parallel_equation_owes_what_its_target_owed). The equation is
    # removed with a crossing only by a row that becomes parallel to it
    # after the subtraction, through another rule: no campaign profile
    # makes such a sequence with sides that cross by parts of the
    # tolerance.
    "pr_equation_free": (
        "rules_parallel_rows.cpp",
        "      of_equation.owed       = "
        "std::fmax(of_equation.owed, of_target.owed + used);",
        "      (void)of_equation;",
    ),
    # ... and the new target of a subtraction is given a share of its own
    # (parallel_target_of_a_subtraction_takes_no_further_step). The new
    # target has no core; it gets one only when another rule gives its
    # columns a second entry, which no generated model does.
    "pr_target_free": (
        "rules_parallel_rows.cpp",
        "      of_target.owed         = "
        "std::fmax(of_target.owed + used, limit.owed);",
        "      of_target.owed += used;",
    ),
    # The merges and subtractions take the whole tolerance from a row of
    # the model, and leave nothing to the rounding that the sides hold: a
    # crossing closed at the tolerance less a rounding unit, measured on
    # sides that took up fixed terms, leaves the row of the model off by
    # more (parallel_closing_leaves_the_rounding_of_the_sides_a_share). No
    # generated model has sides that cross within a rounding unit of the
    # tolerance.
    "pr_share_one": (
        "rules_parallel_rows.cpp",
        "  const carried_t limit{opt.parallel_tolerance_share * tol.feasibility,",
        "  const carried_t limit{std::fmax(1., opt.parallel_tolerance_share) * "
        "tol.feasibility,",
    ),
    # What a side of the kept row is off the side it stands for does not
    # count when two sides cross: rows that cross by the tolerance at a
    # side that is 2e-8 off are reported infeasible
    # (parallel_infeasible_whatever_a_side_is_off, with the whole
    # tolerance for a step: with the default share the rest of the
    # tolerance covers what a side may be off, so no campaign check, which
    # runs with the defaults, can see it).
    "pr_side_blind": (
        "rules_parallel_rows.cpp",
        "    double least = scale * (crossing - error - ahead.side_off) - "
        "behind.side_off - drift;",
        "    double least = scale * (crossing - error) - drift;\n"
        "    (void)ahead;",
    ),
    # A kept row takes the sides of a row that is parallel to it within
    # tol.zero and no multiple of it, and is closed onto its own side for
    # it, as before the two were told apart: the wedge that the two rows
    # describe becomes a line, the alias of that equation leaves what the
    # rows differ by as a coefficient where the true one cancels, and a
    # forcing row fixes an integer column on it
    # (parallel_skewed_rows_keep_the_optimum,
    # parallel_skewed_rows_leave_the_kept_row_as_it_is). The generated rows
    # are exact multiples: a campaign reaches it only through a
    # strengthened coefficient next to a huge bound, once in a billion
    # models (seed 1000213883241 with --columns, profile huge_parallel).
    "ps_takes_skewed": (
        "rules_parallel_rows.cpp",
        "  if (changes && (skewed || (!unequal_sides && "
        "std::fabs(scale - 1.) > tol.zero))) {",
        "  if (changes && ((false && skewed) || (!unequal_sides && "
        "std::fabs(scale - 1.) > tol.zero))) {",
    ),
    # The numerical repair, milestone S0: the objective offset of a result
    # is a pair (result_t::objective_offset_low, class C2 of the numerical
    # defects). The tests are those of tests/test_numeric_offset.cpp and
    # oracle_offset_of_the_reduced_model_is_a_pair; a campaign sees these
    # engines only on models with a finite bound of 1e19 or more.
    # The low part dropped although the option says returned: the engine
    # before the option (numeric_offset_low_of_a_fixed_column and the tests
    # of the seeds of C2).
    "ol_dropped": (
        "presolve.cpp",
        OFFSET_LOW,
        "opt.offset_low == offset_low_t::returned ? 0. : 0.;\n"
        "    (void)dd_low(st.objective_offset);",
    ),
    # The low part with the wrong sign.
    "ol_sign": (
        "presolve.cpp",
        OFFSET_LOW,
        "opt.offset_low == offset_low_t::returned ? "
        "-dd_low(st.objective_offset) : 0.;",
    ),
    # The low part returned although the option says dropped
    # (check_dropped of tests/test_numeric_offset.cpp).
    "ol_always": (
        "presolve.cpp",
        OFFSET_LOW,
        "opt.offset_low == offset_low_t::returned || true ? "
        "dd_low(st.objective_offset) : 0.;",
    ),
    # The low part of the state as it is, and not what the high part of
    # the result leaves: wrong where the nearest double of the sum is not
    # the high part of the state
    # (numeric_offset_low_is_what_the_high_part_leaves).
    "ol_state_lo": (
        "presolve.cpp",
        OFFSET_LOW,
        "opt.offset_low == offset_low_t::returned ? "
        "st.objective_offset.lo : 0.;",
    ),
    # One writer of the offset adds to the high part alone, each writer in
    # turn: a fixed column (numeric_offset_low_of_a_fixed_column), the
    # substitution of an alias (numeric_offset_low_of_an_alias), a free
    # singleton column (numeric_offset_low_of_a_free_singleton_column).
    "ol_fixed_col": (
        "state_ops.cpp",
        "  add_objective_offset(cost[col], value);",
        "  objective_offset.hi += cost[col] * value;",
    ),
    "ol_alias": (
        "alias_apply.hpp",
        "    st.add_objective_offset(cost, map.offset);",
        "    st.objective_offset.hi += cost * map.offset;",
    ),
    "ol_free_singleton": (
        "rules_singleton_cols.cpp",
        "    st.add_objective_offset(q, free_side);",
        "    st.objective_offset.hi += q * free_side;",
    ),
    # The numerical repair, milestone M1 ("columns exact"): the switches
    # singleton_rounding, column_crossing and rest_error in their first
    # position, each with a part of its rule taken away. The first four
    # are the wrong engines that the design names for the milestone.
    # The integer bound of a singleton row rounded with the tolerance in
    # the units of the column: 1e4 x >= 20000.004 gives x >= 2
    # (rows_singleton_row_rounds_in_the_units_of_the_row,
    # numeric_B2_int_singleton_1e4, numeric_B8_both_800068).
    "m1_slack_column": (
        "rules_rows.cpp",
        "      double tolerance = c.tol.feasibility / std::fmax(1., magnitude);",
        "      double tolerance = c.tol.feasibility;",
    ),
    # The singleton row writes its bounds with the tolerance in the units
    # of the column: a crossing within it is closed and the row leaves,
    # a larger one is infeasible
    # (rows_singleton_row_crossing_is_judged_in_the_units_of_the_row).
    "m1_closure_column": [
        (
            "rules_rows.cpp",
            SINGLETON_LOWER,
            "  bound_change_t change = tighten_lower(st, c.ps, col, lower, "
            "column_crossing_t::column_tolerance);",
        ),
        (
            "rules_rows.cpp",
            SINGLETON_UPPER,
            "    change = tighten_upper(st, c.ps, col, upper, "
            "column_crossing_t::column_tolerance);",
        ),
    ],
    # The singleton row is deleted before its bounds are written, also
    # where they cross: the column goes to the opposite bound and no row
    # is left to judge it (rows_singleton_row_integer,
    # rows_singleton_row_crossing_is_judged_in_the_units_of_the_row).
    "m1_delete_first": (
        "rules_rows.cpp",
        "    may_cross = no_value || low > high || low > st.col_upper[col] || "
        "high < st.col_lower[col];",
        "    may_cross = false && (no_value || low > high || "
        "low > st.col_upper[col] || high < st.col_lower[col]);",
    ),
    # The error bound of the rest of an activity counts the own term of
    # the column, as before the switch rest_error (the seeds of class C1,
    # numeric_C1_*_seed; columns_rest_without_the_own_term;
    # parallel_no_skewed_rows_without_the_own_term_in_the_error).
    "m1_rest_own": [
        (
            "implied.hpp",
            REST_OF_CANDIDATE,
            "  if (false && rest_error == rest_error_t::rest_only && "
            "infinite == 0 &&",
        ),
        (
            "implied.hpp",
            REST_OF_ROW,
            "  if (false && rest_error == rest_error_t::rest_only && finite && "
            "std::isfinite(side) &&",
        ),
    ],
    # More of the same milestone.
    # A bound that crosses the opposite bound beyond the tolerance in the
    # units of the column is infeasible, for every source
    # (numeric_X3_propagation_crossing,
    # propagation_crossing_is_infeasible_beyond_both_tolerances).
    "m1_verdict_column": [
        (
            "rules_bounds.cpp",
            INFINITE_LOWER,
            "    if (lower == inf || lower - upper > st.tol.feasibility) "
            "{ return {rule_outcome_t::infeasible, false, false}; }",
        ),
        (
            "rules_bounds.cpp",
            INFINITE_UPPER,
            "    if (upper == -inf || lower - upper > st.tol.feasibility) "
            "{ return {rule_outcome_t::infeasible, false, false}; }",
        ),
    ],
    # The bound functions fix the column at the opposite bound and do not
    # say that the bound crossed: the singleton row leaves
    # (rows_singleton_row_crossing_is_judged_in_the_units_of_the_row;
    # bounds_random_against_reference).
    "m1_cross_silent": [
        (
            "rules_bounds.cpp",
            CROSSED_LOWER,
            "      return {rule_outcome_t::ok, true, "
            "false && crosses(candidate - upper, candidate, upper)};",
        ),
        (
            "rules_bounds.cpp",
            CROSSED_UPPER,
            "      return {rule_outcome_t::ok, true, "
            "false && crosses(lower - candidate, candidate, lower)};",
        ),
    ],
    # A singleton row leaves with its bound whatever the rounding of its
    # term is: x <= -3e19 leaves x three doubles of room
    # (rows_singleton_row_stays_when_its_term_is_rounded,
    # numeric_B2_singleton_row_integer_bound_of_3e19).
    "m1_row_leaves": (
        "rules_rows.cpp",
        "      double share     = term_rounding_share * c.tol.feasibility;",
        "      double share     = inf * term_rounding_share * c.tol.feasibility;",
    ),
    # The rest is summed by itself and its error bound still reads the
    # largest term of the activity (columns_rest_without_the_own_term and
    # the seeds of class C1).
    "m1_rest_stale": (
        "implied.hpp",
        "    k.error         = activity_error(rest.terms, rest.max_term);",
        "    k.error         = activity_error(rest.terms, act.max_term[row]);",
    ),
    # The rest summed in storage order, in one lane, and not in the lanes
    # of a fresh sum (columns_rest_sum_is_a_fresh_sum_without_the_term).
    "m1_rest_order": (
        "implied.hpp",
        "    dd_t& into = lane[k & (lanes - 1)];",
        "    dd_t& into = lane[0 * (k & (lanes - 1))];",
    ),
    # A singleton row without an integer between its bounds gives its
    # column the integer above them, whatever the row loses by it:
    # 0.001 x = 0.0040004 gets x = 5 and is 1e-3 off
    # (rows_singleton_row_crossing_is_judged_in_the_units_of_the_row).
    "m1_no_value_above": (
        "rules_rows.cpp",
        "      low = high = lower = upper = "
        "row_lower - high <= low - row_upper ? high : low;",
        "      low = high = lower = upper = "
        "false && row_lower - high <= low - row_upper ? high : low;",
    ),
    # The singleton row whose bounds crossed is judged on the sum of its
    # terms as one double: with a fixed term of 2e11 a row that is 8e-6
    # off leaves
    # (rows_singleton_row_crossing_is_judged_in_the_units_of_the_row).
    "m1_crossed_rounded": [
        (
            "rules_rows.cpp",
            "    if ((row_low > -inf && "
            "dd_residual(row_low, fixed_terms) > c.tol.feasibility) ||",
            "    if ((row_low > -inf && "
            "row_low - dd_value(fixed_terms) > c.tol.feasibility) ||",
        ),
        (
            "rules_rows.cpp",
            "        (row_high < inf && "
            "-dd_residual(row_high, fixed_terms) > c.tol.feasibility)) {",
            "        (row_high < inf && "
            "dd_value(fixed_terms) - row_high > c.tol.feasibility)) {",
        ),
    ],
    # Bound propagation gives no verdict on a bound that crosses: the
    # column goes to the opposite bound whatever the row loses
    # (propagation_crossing_is_infeasible_beyond_both_tolerances,
    # propagation_property_feasible_set).
    "m1_propagation_silent": (
        "rules_propagation.cpp",
        CROSSING_INFEASIBLE,
        "  return false && beyond > tol.feasibility && "
        "std::fabs(a) * (beyond - reach) > tol.feasibility + error;",
    ),
    # Bound propagation judges a crossing in the units of the column
    # alone (numeric_X3_propagation_crossing,
    # propagation_crossing_is_infeasible_beyond_both_tolerances).
    "m1_propagation_column": (
        "rules_propagation.cpp",
        CROSSING_INFEASIBLE,
        "  return beyond > tol.feasibility && "
        "(true || std::fabs(a) * (beyond - reach) > tol.feasibility + error);",
    ),
    # Bound propagation judges a crossing in the units of the row alone:
    # 1e4 x + y >= 20000.0031 with x <= 2 continuous is infeasible for a
    # point that has x 1e-7 beyond its bound
    # (propagation_crossing_is_infeasible_beyond_both_tolerances).
    "m1_propagation_row": (
        "rules_propagation.cpp",
        CROSSING_INFEASIBLE,
        "  return std::fabs(a) * (beyond - 0. * reach) > "
        "tol.feasibility + error;",
    ),
    # A continuous column cannot pass its bound: a crossing above the
    # tolerance of the column is infeasible when the row is off by more
    # than its tolerance with the column on the bound
    # (propagation_crossing_is_infeasible_beyond_both_tolerances).
    "m1_propagation_no_reach": (
        "rules_propagation.cpp",
        "  double reach = integer ? 0. : tol.feasibility;",
        "  double reach = 0. * tol.feasibility + 0. * integer;",
    ),
    # A recorded bound that becomes explicit and crosses gives no
    # verdict (propagation_crossing_is_infeasible_beyond_both_tolerances).
    "m1_explicit_silent": (
        "rules_propagation.cpp",
        "  if (!(beyond > tol.feasibility)) { return false; }",
        "  if (!(beyond > inf)) { return false; }",
    ),
    # The review of milestone M1: one side of a rule that the wrong
    # engines above take away on both sides, and the two guards that
    # they leave alone.
    # A lower bound from a singleton row never makes the row stay:
    # x >= 3e19 from a row with a binary leaves x three doubles of room
    # below the row. It passed the 806 tests of the milestone
    # (rows_singleton_row_stays_when_its_term_is_rounded with its lower
    # bounds, numeric_B2_singleton_row_integer_lower_bound_of_3e19).
    "m1_stays_upper_only": (
        "rules_rows.cpp",
        "        double before   = round_lower_integer(lower - rounding, c.tol);\n"
        "        stays           = stays || magnitude * rounding > share;",
        "        double before   = round_lower_integer(lower - rounding, c.tol);\n"
        "        stays           = stays || 0. * magnitude * rounding > share;",
    ),
    # The same for an upper bound
    # (rows_singleton_row_stays_when_its_term_is_rounded,
    # numeric_B2_singleton_row_integer_bound_of_3e19).
    "m1_stays_lower_only": (
        "rules_rows.cpp",
        "        double before   = round_upper_integer(upper + rounding, c.tol);\n"
        "        stays           = stays || magnitude * rounding > share;",
        "        double before   = round_upper_integer(upper + rounding, c.tol);\n"
        "        stays           = stays || 0. * magnitude * rounding > share;",
    ),
    # The slack of a singleton row is the tolerance in the units of the
    # row also where the coefficient is below 1: 0.001 x >= 0.0020004
    # with x at most 2 gives x >= 2 and no crossing
    # (rows_singleton_row_crossing_is_judged_in_the_units_of_the_row; the
    # pending tests numeric_A3_a_sub68 and numeric_A7_a_sub60 pass on
    # it).
    "m1_slack_row_below_one": (
        "rules_rows.cpp",
        "      double tolerance = c.tol.feasibility / std::fmax(1., magnitude);",
        "      double tolerance = c.tol.feasibility / magnitude;",
    ),
    # The rest of a maximum activity summed over the bounds of the
    # minimum activity (columns_rest_sum_is_a_fresh_sum_without_the_term
    # with its maximum activity; before that test read it, generated
    # models of the engine tests alone, and the test program ended with
    # a segmentation fault).
    "m1_rest_max_as_min": (
        "implied.hpp",
        "    double bound = minimum ? min_activity_bound(a, st.col_lower[j], "
        "st.col_upper[j])",
        "    double bound = minimum || true ? min_activity_bound(a, "
        "st.col_lower[j], st.col_upper[j])",
    ),
    # The rest is summed by itself whatever the size of the error bound:
    # a candidate of exactly 0 asks for a sum of the row. It passed the
    # 806 tests of the milestone
    # (propagation_rest_sum_needs_an_error_bound_that_counts).
    "m1_rest_no_floor": (
        "implied.hpp",
        "  return error > tol.zero * tol.feasibility && "
        "std::fabs(a * own) >= act.max_term[row] &&",
        "  return error > 0. * tol.zero * tol.feasibility && "
        "std::fabs(a * own) >= act.max_term[row] &&",
    ),
    # The singleton row whose bounds crossed is judged on one side only
    # (rows_singleton_row_crossing_is_judged_in_the_units_of_the_row).
    "m1_crossed_lower_only": (
        "rules_rows.cpp",
        "        (row_high < inf && "
        "-dd_residual(row_high, fixed_terms) > c.tol.feasibility)) {",
        "        (false && row_high < inf && "
        "-dd_residual(row_high, fixed_terms) > c.tol.feasibility)) {",
    ),
    "m1_crossed_upper_only": (
        "rules_rows.cpp",
        "    if ((row_low > -inf && "
        "dd_residual(row_low, fixed_terms) > c.tol.feasibility) ||",
        "    if ((false && row_low > -inf && "
        "dd_residual(row_low, fixed_terms) > c.tol.feasibility) ||",
    ),
    # A recorded upper bound that becomes explicit and crosses gives no
    # verdict. It passed the 806 tests of the milestone
    # (propagation_crossing_is_infeasible_beyond_both_tolerances with its
    # recorded upper bound).
    "m1_explicit_upper_silent": (
        "rules_propagation.cpp",
        "st, tol, st.implied_upper_row[col], col, st.col_lower[col] - bound)) {",
        "st, tol, st.implied_upper_row[col], col, -inf)) {",
    ),
    # The numerical repair, milestone M3: the band of the implied-bound
    # test (options_t::implied_band, src/implied.hpp implied_band). The
    # tests are numeric_B4_band_chain, numeric_UB1_band_times_alias_scale,
    # numeric_BCH6_band_chain_of_six, numeric_XL1_band_after_singleton and
    # numeric_band_bound (the five models of the milestone), those of
    # tests/test_numeric_band.cpp, columns_implied_band and the two tests
    # columns_singleton_needs_implied_bounds (the tolerance share) and
    # columns_singleton_needs_implied_bounds_within_rounding. Each test
    # sets the position of the band that it is about: the default is held
    # at the tolerance share (the two wrong trees at the end of this table).
    # The wrong engine that the design names: the band with the tolerance
    # share although the option says rounding, the engine before the
    # option.
    "ib_share": (
        "implied.hpp",
        IMPLIED_BAND,
        "  return band == implied_band_t::rounding ? "
        "implied_tolerance(tol, bound)\n"
        "                                          "
        ": implied_tolerance(tol, bound);",
    ),
    # The band of rounding in both positions: the switch has lost the
    # engine before it (columns_singleton_needs_implied_bounds,
    # numeric_band_models_with_the_tolerance_share).
    "ib_no_share": (
        "implied.hpp",
        IMPLIED_BAND,
        "  (void)tol;\n  (void)band;\n  return 2. * bound_rounding(bound);",
    ),
    # The two positions swapped.
    "ib_swapped": (
        "implied.hpp",
        "  return band == implied_band_t::rounding ? "
        "2. * bound_rounding(bound)",
        "  return band != implied_band_t::rounding ? "
        "2. * bound_rounding(bound)",
    ),
    # A band of 800 rounding units of the bound in place of 8: no share of
    # the tolerance, and no rounding of the bound either
    # (columns_implied_band; a bound 6 units inside what the row gives in
    # columns_singleton_needs_implied_bounds_within_rounding).
    "ib_wide": (
        "implied.hpp",
        "  return band == implied_band_t::rounding ? "
        "2. * bound_rounding(bound)",
        "  return band == implied_band_t::rounding ? "
        "200. * bound_rounding(bound)",
    ),
    # One end of the range keeps the tolerance share whatever the option
    # is: the end at the lower bound (B4 band_chain, band_bound), the end
    # at the upper bound (XL1).
    "ib_lower_end": (
        "rules_singleton_cols.cpp",
        ">= lower - implied_band(band, c.tol, lower))) {",
        ">= lower - implied_tolerance(c.tol, lower))) {",
    ),
    "ib_upper_end": (
        "rules_singleton_cols.cpp",
        "<= upper + implied_band(band, c.tol, upper))) {",
        "<= upper + implied_tolerance(c.tol, upper))) {",
    ),
    # The guard counter band_refused, which the campaign gate of the
    # milestone reads: counted for every refusal of the band, also where
    # the tolerance share refuses as well; and counted without the test of
    # the other end (columns_singleton_needs_implied_bounds_within_rounding
    # has both cases; numeric_band_models_fire_the_guard the count itself).
    "ib_count_all": [
        (
            "rules_singleton_cols.cpp",
            "      c.in_share = k.bound + candidate_slack(k) <= "
            "upper + implied_tolerance(c.tol, upper);",
            "      c.in_share = true;",
        ),
        (
            "rules_singleton_cols.cpp",
            "      c.in_share = k.bound - candidate_slack(k) >= "
            "lower - implied_tolerance(c.tol, lower);",
            "      c.in_share = true;",
        ),
    ],
    "ib_count_one_end": (
        "rules_singleton_cols.cpp",
        "      (!c.upper_end || lower_end_implied(c, row, s, side, "
        "implied_band_t::tolerance_share));",
        "      (!c.upper_end || true);",
    ),
    "ib_count_none": (
        "rules_singleton_cols.cpp",
        "    c.count(column_count::band_refused, share);",
        "    (void)share;",
    ),
    # From the review of the milestone. The candidate is compared without
    # its slack (F10 of the design keeps it: "moved outward by
    # candidate_slack before the comparison"): with the band of rounding
    # the slack is what keeps a candidate out whose own rounding or error
    # bound exceeds the rounding of the bound
    # (columns_band_of_rounding_keeps_the_slack_of_the_candidate).
    "ib_no_slack": [
        (
            "rules_singleton_cols.cpp",
            "    if (!(k.bound + candidate_slack(k) <= "
            "upper + implied_band(band, c.tol, upper))) {",
            "    if (!(k.bound <= upper + implied_band(band, c.tol, upper))) {",
        ),
        (
            "rules_singleton_cols.cpp",
            "    if (!(k.bound - candidate_slack(k) >= "
            "lower - implied_band(band, c.tol, lower))) {",
            "    if (!(k.bound >= lower - implied_band(band, c.tol, lower))) {",
        ),
    ],
    # A bound that the row gives exactly is refused: at a bound of 0 the
    # band of rounding is 0, and the test must still hold with equality
    # (columns_band_of_rounding_at_a_bound_of_zero).
    "ib_strict": [
        (
            "rules_singleton_cols.cpp",
            "    if (!(k.bound + candidate_slack(k) <= "
            "upper + implied_band(band, c.tol, upper))) {",
            "    if (!(k.bound + candidate_slack(k) < "
            "upper + implied_band(band, c.tol, upper))) {",
        ),
        (
            "rules_singleton_cols.cpp",
            "    if (!(k.bound - candidate_slack(k) >= "
            "lower - implied_band(band, c.tol, lower))) {",
            "    if (!(k.bound - candidate_slack(k) > "
            "lower - implied_band(band, c.tol, lower))) {",
        ),
    ],
    # The default hold of the band (results/numeric/m1m3_hold): the default
    # of options_t::implied_band is tolerance_share until milestone M2 of
    # the repair is merged, and rounding is the pinned value
    # implied_band_rounding. Two wrong trees whose text is in a header
    # outside src/ (the top of this file).
    # The default of the band is rounding again (columns_implied_band,
    # switch_table_other_positions_of_the_repair_are_pinned_only,
    # switch_table_values_set_another_value; the five pending tests
    # numeric_<model>_default of the models of M3 pass, which fails them).
    "ib_default_rounding": (
        "../include/gprs/presolve.hpp",
        "  implied_band_t implied_band = implied_band_t::tolerance_share;",
        "  implied_band_t implied_band = implied_band_t::rounding;",
    ),
    # The pinned value implied_band_rounding sets nothing: gprs_fuzz --pin
    # would run the default under the name of the band of rounding
    # (switch_table_values_set_another_value,
    # switch_table_other_positions_of_the_repair_are_pinned_only).
    "ib_pin_nothing": (
        "../tools/switch_values.hpp",
        "   [](gprs::options_t& o) { o.implied_band = "
        "gprs::implied_band_t::rounding; }},",
        "   [](gprs::options_t&) {}},",
    ),
}


def main():
    """Write the mutants and return the exit code."""
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1])
    for name in sys.argv[2:] or MUTANTS:
        edits = MUTANTS[name]
        target = out / name / "src"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(PROJECT_DIR / "src", target)
        edits = [edits] if isinstance(edits, tuple) else edits
        # A file outside src/ is copied to its place beside the sources.
        for file in sorted({f for f, _, _ in edits if f.startswith("../")}):
            (target / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PROJECT_DIR / "src" / file, target / file)
        for file, old, new in edits:
            text = (target / file).read_text()
            if text.count(old) != 1:
                print(
                    "%s: the text to replace occurs %d times in %s"
                    % (name, text.count(old), file)
                )
                return 1
            (target / file).write_text(text.replace(old, new))
        print("%s: %s" % (name, target))
    return 0


if __name__ == "__main__":
    sys.exit(main())
