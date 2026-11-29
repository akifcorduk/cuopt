# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the unit tests of the models of the numerical repair.

Usage: unit_tests.py <gprs_numeric> [--write] [--table <file>]

Every model of the catalogue and the named models of the critics
(catalogue.py) become unit tests of tests/test_numeric_catalogue.cpp and
tests/test_numeric_critics.cpp: one test per model and option set, each
with the exact outcome of its model, which exact.py computes here and the
test states (the test's own exact solver has to find the same).
tests/test_numeric_seeds.cpp holds the 17 campaign seeds of class C2 as
cases of the oracle of the campaign (tests/oracle.hpp), with the options
of their seeds written out: the oracle passes them with the offset pair
and fails them without its low part.

A test checks, of the result of the engine in its option set:
  optimum     the reduced model has the exact optimum of the model, and
              its postsolved optimal point has that objective in the model
  reduced     the same for a stated optimum (a value as written that is
              not the exact optimum of the doubles)
  points      no postsolved test point of the reduced model is off by more
              than 1e-6
  feasible    no status infeasible and no infeasible reduced model, for a
              model with a point
  no_verdict  no status infeasible, for a model that is infeasible in exact
              terms and has a point within 1e-6 (rules.hpp (a))
  infeasible  status infeasible or an infeasible reduced model, for a model
              without a point within 1e-6
  unbounded   status unbounded_or_infeasible or an unbounded reduced model
  structure   the structure check is silent

EXPLICIT lists the tests that the repair design names (final.json,
per_defect), each with its checks. Every other model of the catalogue gets
a test at the default options and one per option set of its own, with the
checks that its exact outcome asks for (auto_checks); the optimum is
checked where the engine has it today.

A test whose checks fail today is pending (GPRS_PENDING_TEST) and names
the milestone that repairs it and its catalogue id: PENDING. The script
runs every test through the engine and the judge of this directory and
stops when the table and the engine disagree: a pending test that passes
has to be enabled (taken out of PENDING), a test that fails has to get its
milestone. --write writes the two test files; --table writes one line per
test with what the engine does today.
"""

import argparse
import os
import re
import subprocess
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import catalogue as C  # noqa: E402
import exact as X  # noqa: E402
import judge as J  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests")
FAMILIES = J.FAMILIES
OFF_SETS = [("off_" + f, "off " + f) for f in FAMILIES]
DEFAULT = ("", "flags")
SKEW_OFF = ("skew_limit_off", "flags --parallel-skew-units inf")
# The switch of milestone M3 in its two positions. Its default is held at the
# tolerance share, the engine before it, until milestone M2 is merged
# (include/gprs/presolve.hpp, options_t::implied_band). A test of the band
# names its position in its options, and the written test sets it also where
# it is the default (pinned_band): a test of the band of rounding stays one,
# and a test of the tolerance share stays one when the default moves.
SHARE = "--implied-band tolerance-share"
ROUNDING = "--implied-band rounding"
BAND_NAMES = ["rounding", "tolerance-share"]

# name, model file (directory/name), option sets, checks
# An option set is (suffix of the test name, words of an O line), or "own:<set>" for
# an option set of the model file.
EXPLICIT = [
    (
        "A1_two_stage_b",
        "catalogue/A1_two_stage_b",
        [DEFAULT] + OFF_SETS,
        "optimum points",
    ),
    (
        "A2_decimal_c_one_batch",
        "catalogue/A2_decimal_c",
        [DEFAULT],
        "reduced:-3 points",
    ),
    (
        "A2_two_batches",
        "tests/A2_two_batches",
        ["own:two_batches"],
        "optimum points",
    ),
    (
        "A3_a_sub68",
        "catalogue/A3_a_sub68",
        [DEFAULT, ("off_parallel_rows", "off parallel_rows")],
        "optimum points",
    ),
    ("A4_reg1", "catalogue/A4_reg1", [DEFAULT], "optimum points"),
    (
        "A4_reg1_parallel_off",
        "catalogue/A4_reg1",
        [("", "off parallel_rows")],
        "optimum points",
    ),
    (
        "A5_seed_20000361780",
        "catalogue/A5_seed_20000361780",
        [DEFAULT, "own:seed"],
        "feasible optimum points",
    ),
    (
        "A5_seed_9000001738",
        "catalogue/A5_seed_9000001738",
        [("default", "flags"), ("", "variant 9000001738")],
        "feasible optimum points",
    ),
    (
        "A5_seed_20000017657",
        "catalogue/A5_seed_20000017657",
        [DEFAULT, "own:seed", SKEW_OFF],
        "feasible optimum points",
    ),
    # Found by the campaign gate of milestone M3 (gprs_fuzz
    # --skew-singletons): a substitution leaves a row with a residue, the
    # band of rounding leaves the free singleton column of that row in the
    # model, and bound propagation reads the row as exact: "infeasible" for
    # a model with a point. With the band of the tolerance share the column
    # left with the row, and the engine is right on both models.
    # Since M1 and M3 are merged both are right with the band of rounding:
    # with column_crossing = row_judges the bound that crosses is no verdict
    # in the units of the column, and the row rules delete the residue row.
    # The residue is still written (M2): the first model is wrong with the
    # band of rounding and the row rules or bound propagation off, where
    # the base and the tolerance share are right.
    # The tests without a suffix of the band are those of the band of
    # rounding, as they were while rounding was the default: the pending
    # ones are what M2 has to close before the default of the band moves.
    (
        "A5_skew_huge_equations_4300500178824",
        "tests/A5_skew_huge_equations_4300500178824",
        [
            ("", "flags " + ROUNDING),
            ("tolerance_share", "flags " + SHARE),
            ("off_row_rules", "off row_rules " + ROUNDING),
            ("off_propagation", "off propagation " + ROUNDING),
            ("off_row_rules_tolerance_share", "off row_rules " + SHARE),
            ("off_propagation_tolerance_share", "off propagation " + SHARE),
        ],
        "feasible optimum points",
    ),
    # Found by gate G4 of the merge of M1 and M3 (gprs_fuzz
    # --skew-singletons): the one seed whose result is wrong for the model
    # that the presolve got on the merged engine and right in the base.
    # The same residue row; M3 alone reports "infeasible", and with
    # column_crossing = row_judges the bound that bound propagation rounds
    # up is written: the optimum -608 comes back as -605. The side shift of
    # M2 would leave no residue. With the tolerance share, the default
    # while it is held, the engine is right: this lost optimum is one of
    # the results that hold the default.
    (
        "A5_skew_huge_parallel_9200500011310",
        "tests/A5_skew_huge_parallel_9200500011310",
        [("", "flags " + ROUNDING), ("tolerance_share", "flags " + SHARE)],
        "feasible optimum points",
    ),
    (
        "A5_skew_open_ends_4300500047988",
        "tests/A5_skew_open_ends_4300500047988",
        [
            ("", "variant 4300500047988 " + ROUNDING),
            ("tolerance_share", "variant 4300500047988 " + SHARE),
            ("default", "flags"),
            ("rounding", "flags " + ROUNDING),
        ],
        "feasible optimum points",
    ),
    (
        "A6_lost_head",
        "catalogue/A6_lost_head",
        [DEFAULT, SKEW_OFF],
        "optimum points",
    ),
    # Found by the planted campaign of milestone M3: three models that the
    # engine gets right with the band of the tolerance share only because
    # a free singleton column leaves before another rule reads its row.
    # With the band of rounding the column stays and the other rule shows:
    # the integer bound of a singleton row in column units (B2, milestone
    # M1), a strengthened row that is a unit in the last place inward (M4),
    # the verdict in row units for a model within the tolerance (M5).
    # The first is right since M1 and M3 are merged (singleton_rounding =
    # row). The tests without a suffix set the band of rounding.
    (
        "B2_after_zero_cost_singleton",
        "tests/B2_after_zero_cost_singleton",
        [
            ("", "off doubleton " + ROUNDING),
            ("tolerance_share", "off doubleton " + SHARE),
        ],
        "feasible optimum points",
    ),
    (
        "strengthened_planted_22_5039",
        "tests/strengthened_planted_22_5039",
        [("", "flags " + ROUNDING), ("tolerance_share", "flags " + SHARE)],
        "optimum points",
    ),
    (
        "VS1_planted_11_7124",
        "tests/VS1_planted_11_7124",
        [("", "flags " + ROUNDING), ("tolerance_share", "flags " + SHARE)],
        "no_verdict points",
    ),
    (
        "A6_lost_head_b",
        "catalogue/A6_lost_head_b",
        [DEFAULT],
        "optimum points",
    ),
    # With the row rules off, milestone M1 turns these two from exact to
    # WRONG for the judge (found by its catalogue gate). With rest_error =
    # rest_only the two rows are no longer skewed and are merged, the alias
    # of the equation leaves a row -2 x2 + 2 x3 = -2 + 1.95e-14, and once
    # its columns are fixed the row has no entry and no rule that is on
    # deletes it: the reduced model is one empty row that is 1.95e-14 off,
    # infeasible as written. At the defaults the empty-row rule deletes it
    # and the result is exact. The empty-row rule at extraction whatever
    # the switches are (M6) closes it, as it does for class B10.
    (
        "A6_lost_head",
        "catalogue/A6_lost_head",
        [("off_row_rules", "off row_rules")],
        "feasible optimum points",
    ),
    (
        "A6_lost_head_b",
        "catalogue/A6_lost_head_b",
        [("off_row_rules", "off row_rules")],
        "feasible optimum points",
    ),
    ("A7_a_side60", "catalogue/A7_a_side60", [DEFAULT], "optimum points"),
    ("A7_a_sub60", "catalogue/A7_a_sub60", [DEFAULT], "optimum points"),
    (
        "B1_alias_both_orders_first",
        "catalogue/B1_alias_large_row_first",
        [DEFAULT, "own:only_doubleton"],
        "no_verdict points",
    ),
    # Of the second order the design asks that no postsolved point is off
    # (M2). Who says "infeasible" is M5: with the alias part of M2 the kept
    # row is 5e-3 beyond its side and the row rules say infeasible (the
    # design, B1; measured on the exact prototype at mask 201), which the
    # test of M2 may not forbid.
    (
        "B1_alias_both_orders_second",
        "catalogue/B1_alias_large_row_second",
        [DEFAULT],
        "points",
    ),
    (
        "B1_alias_both_orders_second",
        "catalogue/B1_alias_large_row_second",
        [("only_doubleton", "only doubleton")],
        "no_verdict points",
    ),
    (
        "B2_int_singleton_1e4",
        "catalogue/B2_1e4_x_20000_004",
        [DEFAULT],
        "optimum points",
    ),
    (
        "B2_int_singleton_1e4_two_columns",
        "catalogue/B2_1e4_x_y_20000_004_y_0",
        [DEFAULT],
        "optimum points",
    ),
    # The design asks for no bound off, not for the optimum: the reading
    # with y = 0 (y >= 1.5e-7 is within the tolerance) has the optimum -2,
    # and with the band of the implied-bound test at the rounding of the
    # bound (milestone M3) the engine gives it, without a point off (the
    # judge: tol), as it does on band_chain5.
    # The test of the design sets the band of rounding. At the default
    # options the defect is open while the default of the band is held at
    # the tolerance share: the test with the suffix default is pending for
    # M3 until the default moves (PENDING below, for this model and the
    # four of the critics).
    (
        "B4_band_chain",
        "catalogue/B4_band_chain",
        [("", "flags " + ROUNDING), ("default", "flags")],
        "feasible points",
    ),
    (
        "B5_dbl_3461_two",
        "catalogue/B5_dbl_3461_two",
        [DEFAULT],
        "feasible optimum points",
    ),
    ("B5_dbl_35265", "catalogue/B5_dbl_35265", [DEFAULT], "no_verdict points"),
    ("B6_stack_c", "catalogue/B6_stack_c", [DEFAULT], "no_verdict points"),
    (
        "B7_stack_a",
        "catalogue/B7_stack_a",
        [DEFAULT, ("off_simple_probing", "off simple_probing")],
        "no_verdict points",
    ),
    (
        "B8_both_800068",
        "catalogue/B8_both_800068",
        [DEFAULT],
        "optimum points",
    ),
    (
        "B9_edge_5475757",
        "catalogue/B9_edge_5475757",
        [DEFAULT],
        "no_verdict points",
    ),
    (
        "B9_tiny_830892",
        "catalogue/B9_tiny_gap_seed_830892",
        [("default", "flags")],
        "no_verdict points",
    ),
    # With three and four families the design asks for no point off (M2),
    # not for the status: the exact prototype at mask 201 says infeasible
    # there, the units prototype does not.
    (
        "B9_tiny_830892",
        "catalogue/B9_tiny_gap_seed_830892",
        [
            ("", "only row_rules,doubleton,parallel_rows"),
            ("four", "only row_rules,doubleton,parallel_rows,simple_probing"),
        ],
        "points",
    ),
    (
        "B10_seed_163040003575",
        "catalogue/B10_seed_163040003575",
        [
            ("default", "flags"),
            ("", "switches 163040003575"),
            "own:seed_dbl_off",
        ],
        "feasible optimum points",
    ),
    # The minimal model of campaign seed 7000069906455 (3 x0 + 11 x1 = 26;
    # 3 x0 + 12 x1 >= 27; x0 free, x1 binary; the point x0 = 5, x1 = 1)
    # with its second row times 1e9. The alias x0 = fl(-11/3) x1 + fl(26/3)
    # of the doubleton equation shifts the side of that row by
    # 3e9 * fl(26/3), which is 1e9 * 2^-49 = 1.79e-6 off: the row becomes
    # 1e9 x1 >= 1e9 + 1.79e-6, beyond the tolerance in its own units. At
    # the defaults the row rules report it infeasible. With the row rules
    # off, row tightening (round_side) reads that side as it is stored:
    # 1.79e-6 above the integer 1e9 is more than the tolerance in the units
    # of the row with integral coefficients, so the side becomes 1e9 + 1,
    # the division by the gcd 1e9 makes it 2, and with x1 fixed at 1 the
    # reduced model is the row 0 >= 1. Row tightening takes no tolerance
    # there; the wrong number is the shifted side. Traced in M1, whose
    # three switches do not reach it: the side shift of the alias batch is
    # M2 (F9 of the design).
    (
        "B10_minimal_factor_1e9",
        "tests/B10_minimal_row_factor_1e9",
        [DEFAULT, ("row_rules_off", "off row_rules")],
        "feasible points",
    ),
    (
        "side_off_5923523",
        "catalogue/extra_parallel_rows_side_off_5923523",
        [DEFAULT, SKEW_OFF],
        "no_verdict points",
    ),
    (
        "probe2",
        "catalogue/extra_part3_probe2",
        [DEFAULT, SKEW_OFF],
        "optimum points",
    ),
    (
        "kept_off_A_40",
        "catalogue/extra_parallel_rows_kept_off_A_40",
        [DEFAULT],
        "feasible points",
    ),
    (
        "kept_off_A_958",
        "catalogue/extra_parallel_rows_kept_off_A_958",
        [DEFAULT],
        "feasible points",
    ),
    (
        "two_stage_a",
        "catalogue/extra_part3_two_stage_a",
        [DEFAULT],
        "optimum points",
    ),
]

# The 13 seeds of class C1 at the options of their seeds: the optimum, exactly (the
# oracle before the allowance slack_in_objective compared with 1e-9 as this check does).
# Twelve of them pass since milestone M1 (rest_error = rest_only); the thirteenth is in
# PENDING.
C1_CHECKS = "optimum points"

# The option sets of a model of milestone M3 (the band): the test of the design
# with the band of rounding, and the model at the default options.
BAND_SETS = [("", "flags " + ROUNDING), ("default", "flags")]

CRITICS = [
    (
        "S1_gain_then_int_root",
        "critics/S1_gain_then_int_root",
        [DEFAULT],
        "optimum points",
    ),
    (
        "S1c_gain_then_int_root_scale",
        "critics/S1c_gain_then_int_root_scale",
        [DEFAULT],
        "optimum points",
    ),
    (
        "S1r_redundant_gain_then_int_root",
        "critics/S1r_redundant_gain_then_int_root",
        [DEFAULT],
        "feasible points",
    ),
    (
        "S1r2_redundant_gain2",
        "critics/S1r2_redundant_gain2",
        [DEFAULT],
        "feasible points",
    ),
    (
        "S4_transfer_rounding",
        "critics/S4_gain_then_transfer_rounding",
        [DEFAULT],
        "feasible points",
    ),
    # The four models of the band (milestone M3): the test of the design
    # sets the band of rounding, and the one at the default options is
    # pending for M3 while the default is held at the tolerance share.
    (
        "UB1_band_times_alias_scale",
        "critics/UB1_band_times_alias_scale",
        BAND_SETS,
        "feasible points",
    ),
    (
        "BCH6_band_chain_of_six",
        "critics/BCH6_band_chain_of_six",
        BAND_SETS,
        "feasible points",
    ),
    # With the band of the implied-bound test at the rounding of the bound
    # (milestone M3) these two have the exact optimum; the three other
    # models of the band (B4 band_chain, UB1, BCH6) end in a reading within
    # the tolerance, so only their points are asked for.
    (
        "XL1_band_after_singleton",
        "critics/XL1_band_after_singleton",
        BAND_SETS,
        "feasible optimum points",
    ),
    (
        "band_bound",
        "critics/XU_band_bound",
        BAND_SETS,
        "feasible optimum points",
    ),
    (
        "X2_tightening_shared",
        "critics/XL3_tightening_side_and_drift",
        [DEFAULT],
        "optimum points",
    ),
    (
        "X3_propagation_crossing",
        "critics/P1_X3",
        [DEFAULT],
        "no_verdict points",
    ),
    ("LD1", "critics/LD1_drop_7units_reach1e9", [DEFAULT], "optimum points"),
    ("LD2", "critics/LD2_three_drops_reach1e8", [DEFAULT], "optimum points"),
    (
        "VD1",
        "critics/VD1_small_row_bound_then_cross",
        [DEFAULT],
        "no_verdict points",
    ),
    ("VS1", "critics/VS1_three_rows_spread", [DEFAULT], "no_verdict points"),
    (
        "T4_start_cross_int_alias_over",
        "critics/T4_start_cross_int_alias_over",
        [DEFAULT],
        "infeasible",
    ),
    ("zone_24_2600", "critics/ZONE_24_2600", [DEFAULT], "optimum points"),
    (
        "subtree_chain",
        "critics/subtree_chain",
        [("default", "flags"), ("primal", "flags --primal-only")]
        + OFF_SETS
        + ["own:dbl"],
        "structure",
    ),
]

# The tests that fail today: test name -> (milestone, catalogue id).
PENDING = {}
for _set in [""] + [s for s, _ in OFF_SETS if s != "off_doubleton"]:
    PENDING["A1_two_stage_b" + ("_" + _set if _set else "")] = ("M2", "A1")
PENDING.update(
    {
        "A2_decimal_c_one_batch": ("M2", "A2"),
        "A3_a_sub68": ("M4", "A3"),
        "A3_a_sub68_off_parallel_rows": ("M2", "A3"),
        "A6_lost_head_off_row_rules": ("M6", "B10"),
        "A6_lost_head_b_off_row_rules": ("M6", "B10"),
        "A4_reg1_parallel_off": ("M2", "A4"),
        "A5_skew_huge_equations_4300500178824_off_row_rules": ("M2", "A5"),
        "A5_skew_huge_equations_4300500178824_off_propagation": ("M2", "A5"),
        "A5_skew_huge_parallel_9200500011310": ("M2", "A5"),
        "strengthened_planted_22_5039": ("M4", "strengthened_row"),
        "VS1_planted_11_7124": ("M5", "VS1"),
        "A7_a_side60": ("M4", "A7"),
        "A7_a_sub60": ("M4", "A7"),
        "B1_alias_both_orders_second": ("M2", "B1"),
        "B1_alias_both_orders_second_only_doubleton": ("M2", "B1"),
        "B5_dbl_3461_two": ("M2", "B5"),
        "B5_dbl_35265": ("M2", "B5"),
        "B6_stack_c": ("M4", "B6"),
        "B7_stack_a": ("M4", "B7"),
        "B7_stack_a_off_simple_probing": ("M4", "B7"),
        "B9_edge_5475757": ("M4", "B9"),
        "B9_tiny_830892_default": ("M5", "B9"),
        "B9_tiny_830892": ("M2", "B9"),
        "B9_tiny_830892_four": ("M2", "B9"),
        "B10_seed_163040003575": ("M6", "B10"),
        "B10_minimal_factor_1e9": ("M2", "B10"),
        "B10_minimal_factor_1e9_row_rules_off": ("M2", "B10"),
        "side_off_5923523_skew_limit_off": ("M5", "side_off_5923523"),
        "kept_off_A_40": ("M6", "kept_off_A_40"),
        "kept_off_A_958": ("M6", "kept_off_A_958"),
        "two_stage_a": ("M2", "two_stage_a"),
        "S1_gain_then_int_root": ("M2", "S1"),
        "S1c_gain_then_int_root_scale": ("M2", "S1c"),
        "S1r_redundant_gain_then_int_root": ("M2", "S1r"),
        "S1r2_redundant_gain2": ("M2", "S1r2"),
        "S4_transfer_rounding": ("M2", "S4"),
        "X2_tightening_shared": ("M4", "X2"),
        "LD1": ("M2", "LD1"),
        "LD2": ("M2", "LD2"),
        "VD1": ("M5", "VD1"),
        "VS1": ("M5", "VS1"),
        # The five models of milestone M3 at the default options: open while the
        # default of implied_band is held at the tolerance share (until M2 is
        # merged and the gates G3 and G4 of the band are rerun). The tests of
        # the design, which set the band of rounding, pass.
        "B4_band_chain_default": ("M3", "B4"),
        "UB1_band_times_alias_scale_default": ("M3", "UB1"),
        "BCH6_band_chain_of_six_default": ("M3", "BCH6"),
        "XL1_band_after_singleton_default": ("M3", "XL1"),
        "band_bound_default": ("M3", "band_bound"),
        "T4_start_cross_int_alias_over": ("M4", "T4"),
        "subtree_chain_off_row_rules": ("M2", "chain"),
        "subtree_chain_dbl": ("M2", "chain"),
        # The one seed of class C1 that milestone M1 (rest_error = rest_only) leaves 2.2e-9
        # off at its own options, as the design expected. Traced in M1: the huge term in the
        # error bound is not the own term of the column in the activity but one that has
        # left it. Row 2 holds x2 with a bound of 8e22 (a term of 2.9e19); another row gives
        # x2 <= 40, the term in the maximum activity of row 2 is updated, and its largest
        # term ever (max_term) stays 2.9e19 until the activity is summed from scratch. The
        # tiny budgets of the seed stop the row rules before they visit the row (they would
        # sum it again, refresh_activity), bound propagation reads the activity as it is,
        # and x2 >= -32/3 is moved outward by 5.9e-9, which the cost 0.375 carries into the
        # objective. That is the source of milestone M1b, the addition to the design after
        # its round: a side whose largest term has left the sum is summed again before a
        # rule takes a candidate from it. A hand form of it closes this seed
        # (results/numeric/m1/tools/hand_refresh.sh).
        "C1_bounded_continuous_1000427998608_singletons_seed": ("M1b", "C1"),
    }
)

# A comment line in front of the checks of a test.
NOTES = {
    "B9_tiny_830892": "The design asks for the points, not for the status (M5).",
    "B9_tiny_830892_four": "The design asks for the points, not for the status (M5).",
}

WHAT = {
    "optimum": "the reduced model has the exact optimum",
    "reduced": "the reduced model has the stated optimum",
    "points": "no postsolved point off by more than 1e-6",
    "feasible": "no infeasible status and no infeasible reduced model",
    "no_verdict": "no status infeasible",
    "infeasible": "infeasible",
    "unbounded": "unbounded",
    "structure": "the structure check silent",
}


def pinned_band(words, code):
    """Return the options code with the band that the words name set.

    The driver writes the options that differ from the defaults. A test
    that names a position of implied_band sets it also where that position
    is the default, as the last option, where the driver writes it.
    """
    w = words.split()
    if "--implied-band" not in w or "options.implied_band" in code:
        return code
    k = BAND_NAMES.index(w[w.index("--implied-band") + 1])
    return code + "  options.implied_band = (implied_band_t)%d;\n" % k


def auto_checks(base, rel):
    """Return the checks that the exact outcome of a model asks for."""
    if base[0] == "optimal":
        return ["feasible", "points"]
    if base[0] == "unbounded":
        return ["unbounded", "points"]
    if rel[0] == "infeasible":
        return ["infeasible"]
    return ["no_verdict", "points"]


def literal(v):
    """Return a Fraction as the text that rational_t::parse reads."""
    if v.denominator == 1:
        return str(v.numerator)
    return "%d/%d" % (v.numerator, v.denominator)


def number(v, sign=1):
    """Return a number of a model as a C++ literal."""
    if v is None:
        return "inf" if sign > 0 else "-inf"
    text = repr(float(v))
    if "e" not in text and "." not in text and "inf" not in text:
        text += "."
    if text.endswith(".0"):
        text = text[:-1]
    return text


def slug(text):
    """Return the text as a part of a C++ name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


class Test:
    """One unit test: a model, an option set, its checks."""

    def __init__(self, name, entry, words, checks, group):
        self.name = name
        self.entry = entry
        self.words = words
        self.checks = checks
        self.group = group
        self.pending = None
        self.today = None
        self.fails = []
        self.options_code = ""


def own_words(entry, set_name):
    """Return the words of the O line of an option set of the model."""
    for line in entry["own"]:
        w = line.split()
        if w[1] == set_name:
            return " ".join(w[2:])
    sys.exit("%s has no option set %s" % (entry["file"], set_name))


def load(path):
    """Return the entry of a model file directory/name."""
    return C.load_file(os.path.join(C.MODELS, path + ".txt"))


def expand(table, group):
    """Return the tests of a table of explicit tests."""
    tests = []
    for name, path, sets, checks in table:
        entry = load(path)
        for s in sets:
            if isinstance(s, str):
                suffix, words = s[4:], own_words(entry, s[4:])
                # the main set of a model that has one option set is the test itself
                if len(sets) == 1:
                    suffix = ""
            else:
                suffix, words = s
            full = name + ("_" + suffix if suffix else "")
            tests.append(Test(full, entry, words, checks.split(), group))
    return tests


def catalogue_tests():
    """Return the tests of the catalogue: the named ones, then the others."""
    tests = expand(EXPLICIT, "catalogue")
    covered = {(t.entry["file"], t.words) for t in tests}
    for entry in C.entries():
        cls = entry["cls"]
        short = slug(entry["id"])
        if cls in ("C1", "C2", "X"):
            # "C1 a2 open_ends 5302642968 --singletons" -> C1_open_ends_5302642968_singletons
            w = entry["id"].split()
            short = slug(" ".join([w[0]] + w[2:]))
        elif short.startswith("extra_"):
            short = slug(entry["id"].split("/", 1)[1])
        sets = [("", "flags")] + [
            (line.split()[1], " ".join(line.split()[2:]))
            for line in entry["own"]
        ]
        for suffix, words in sets:
            if (entry["file"], words) in covered:
                continue
            name = short + ("_" + suffix if suffix else "")
            checks = "auto"
            if cls == "C1" and suffix == "seed":
                checks = C1_CHECKS.split()
            tests.append(Test(name, entry, words, checks, "catalogue"))
    return tests


def point_objective_off(r, value):
    """Return whether the postsolved optimal point has another objective.

    The second half of expect_reduced_optimum of the tests: the objective
    of the postsolved optimal point of the reduced model, in the model, is
    the optimum within 1e-9.
    """
    point = r.get("postsolved_optimum")
    if point is None:
        return False
    size = max(1, abs(float(value)))
    return abs(point["objective"] - float(value)) > 1e-9 * size


def run_test(driver, t):
    """Judge the test's model in its option set; fill what it does today."""
    entry = dict(t.entry)
    entry["own"] = ["O t " + t.words]
    report, _ = J.judge_entries(driver, [entry], "t")
    item = report[0]
    r = item["results"][0]
    t.item, t.result = item, r
    m = t.entry["model"]
    base = X.solve(m)
    rel = X.solve(X.relaxed(m, J.TOL))
    t.base, t.rel = base, rel
    auto = t.checks == "auto"
    if auto:
        t.checks = auto_checks(base, rel)
    carries = "reduced_exact" in r
    reduced = r.get("reduced_exact", "")
    fails = []
    for check in t.checks:
        kind, _, arg = check.partition(":")
        if kind == "optimum":
            if base[0] != "optimal":
                sys.exit(
                    "%s: optimum for a model that is %s" % (t.name, base[0])
                )
            if not carries:
                fails.append("status %s" % r["status"])
            elif r.get("deviates"):
                fails.append(
                    "reduced model %s, exact %s" % (reduced, J.brief(base))
                )
            elif point_objective_off(r, base[1]):
                fails.append(
                    "the postsolved optimal point has the objective %.17g, "
                    "the optimum is %s"
                    % (r["postsolved_optimum"]["objective"], J.brief(base))
                )
        elif kind == "reduced":
            value = F(arg)
            ok = carries and reduced.startswith("optimal ")
            if ok:
                got = float(reduced.split()[1])
                ok = abs(got - float(value)) <= 1e-9 * max(1, abs(value))
            if not ok:
                fails.append(
                    "reduced model %s, stated optimum %s"
                    % (reduced or r["status"], arg)
                )
            elif point_objective_off(r, value):
                fails.append(
                    "the postsolved optimal point has the objective %.17g, "
                    "the stated optimum is %s"
                    % (r["postsolved_optimum"]["objective"], arg)
                )
        elif kind == "points":
            if "row_excess_over_1e-6" in r:
                fails.append(
                    "a postsolved point is off: row %.9g, bound %.9g, integer %.3g"
                    % (
                        r["worst_row_violation"][0],
                        r["worst_bound_violation"][0],
                        r["worst_integer_violation"],
                    )
                )
        elif kind == "feasible":
            if not carries:
                fails.append("status %s" % r["status"])
            elif reduced == "infeasible":
                fails.append("the reduced model is infeasible")
        elif kind == "no_verdict":
            if r["status"] == "infeasible":
                fails.append("status infeasible")
        elif kind == "infeasible":
            if not (r["status"] == "infeasible" or reduced == "infeasible"):
                fails.append(
                    "status %s, reduced model %s" % (r["status"], reduced)
                )
        elif kind == "unbounded":
            if not (
                r["status"] == "unbounded_or_infeasible"
                or reduced == "unbounded"
            ):
                fails.append(
                    "status %s, reduced model %s" % (r["status"], reduced)
                )
        elif kind == "structure":
            if r.get("structure_silent") is False:
                fails.append("the structure check is not silent")
        else:
            sys.exit("%s: no check %s" % (t.name, check))
    # The optimum is a check of an automatic test where the engine has it today.
    if auto and base[0] == "optimal" and not fails and r["verdict"] == "exact":
        t.checks = ["optimum"] + t.checks
    t.fails = fails
    today = "status %s" % r["status"]
    if carries:
        today += ", reduced model %s: %s" % (r["reduced"], reduced)
        if "worst_row_violation" in r:
            today += "; over %d postsolved points row %.3g, bound %.3g" % (
                r["points_tested"],
                r["worst_row_violation"][0],
                r["worst_bound_violation"][0],
            )
    t.today = today
    code = subprocess.run(
        [driver, "options"] + t.words.split(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    t.options_code = pinned_band(t.words, code)


def model_code(entry, name):
    """Return the C++ function that builds the model."""
    m = entry["model"]
    lines = ["model_t %s()" % name, "{", "  return numeric::make_model("]
    cols = ", ".join(
        "{%s, %s, %d, %s}"
        % (number(lo, -1), number(hi, 1), 1 if is_int else 0, number(cost))
        for lo, hi, is_int, cost in m["cols"]
    )
    lines.append("    {%s}," % cols)
    rows = []
    for entries, lo, hi in m["rows"]:
        items = ", ".join(
            "{%d, %s}" % (j, number(a)) for j, a in sorted(entries.items())
        )
        rows.append("{%s, %s, {%s}}" % (number(lo, -1), number(hi, 1), items))
    offset = "" if m["offset"] == 0 else ",\n    %s" % number(m["offset"])
    lines.append("    {%s}%s);" % (",\n     ".join(rows), offset))
    lines.append("}")
    return "\n".join(lines)


def wrap(text, width=93):
    """Return the text as comment lines."""
    out, line = [], "//"
    for word in text.split():
        if len(line) + 1 + len(word) > width:
            out.append(line)
            line = "//"
        line += " " + word
    out.append(line)
    return out


def test_code(t, model_name):
    """Return the C++ of one test."""
    lines = []
    e = t.entry
    head = "%s [%s], options: %s." % (
        " ".join(e["id"].split()),
        e["cls"],
        "the defaults" if t.words == "flags" else t.words,
    )
    lines += wrap(head)
    exact = "Exact: %s" % J.brief(t.base)
    if t.base[0] == "optimal" and t.base[1].denominator != 1:
        exact += " = %s" % literal(t.base[1])
    exact += "; relaxed by 1e-6: %s." % J.brief(t.rel)
    lines += wrap(exact)
    lines += wrap("Today: %s." % t.today)
    if t.fails:
        lines += wrap("Fails today: %s." % "; ".join(t.fails))
    if t.pending:
        lines.append(
            'GPRS_PENDING_TEST(numeric_%s, "%s", "%s")'
            % (t.name, t.pending[0], t.pending[1])
        )
    else:
        lines.append("GPRS_TEST(numeric_%s)" % t.name)
    lines.append("{")
    lines.append(t.options_code.rstrip("\n"))
    lines.append(
        "  numeric::judged_t j = numeric::judge(%s(), options);" % model_name
    )
    outcome = t.base[0]
    value = literal(t.base[1]) if outcome == "optimal" else ""
    lines.append(
        '  numeric::expect_exact(j, numeric::outcome_t::%s, "%s", GPRS_NUMERIC_AT);'
        % (outcome, value)
    )
    if t.name in NOTES:
        lines.append("  // " + NOTES[t.name])
    for check in t.checks:
        kind, _, arg = check.partition(":")
        if kind == "optimum":
            lines.append(
                '  numeric::expect_reduced_optimum(j, "%s", GPRS_NUMERIC_AT);'
                % value
            )
        elif kind == "reduced":
            lines.append(
                '  numeric::expect_reduced_optimum(j, "%s", GPRS_NUMERIC_AT);'
                % arg
            )
        else:
            name = {"no_verdict": "no_infeasible_status"}.get(kind, kind)
            lines.append("  numeric::expect_%s(j, GPRS_NUMERIC_AT);" % name)
    lines.append("}")
    return "\n".join(lines)


HEAD = """/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// %s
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

%s

}  // namespace

%s
"""


def file_text(tests, what):
    """Return the text of a test file."""
    names, models, bodies = {}, [], []
    for t in tests:
        key = t.entry["file"]
        if key not in names:
            names[key] = "model_" + slug(
                os.path.splitext(os.path.basename(key))[0]
            )
            comment = wrap(
                "%s. %s%s"
                % (
                    " ".join(t.entry["id"].split()),
                    t.entry["source"],
                    (" (" + t.entry["note"] + ")") if t.entry["note"] else "",
                )
            )
            models.append(
                "\n".join(comment) + "\n" + model_code(t.entry, names[key])
            )
        bodies.append(test_code(t, names[key]))
    return HEAD % (what, "\n\n".join(models), "\n\n".join(bodies))


SEEDS_HEAD = """/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The 17 campaign seeds of class C2 of the numerical defects under the oracle of the campaign
// (tests/oracle.hpp), which allows nothing for the rounding of an objective offset.
//
// Written by tools/numeric/unit_tests.py: each case and the options of its seed are those of
// tools/gprs_fuzz.cpp for the seed, written out (gprs_numeric code), so that a change of the
// generator or of the options that a seed draws does not change the test.
// In every one a column with a cost is fixed at a bound of 1e19 to 1e22: the offset of the
// state is that term and a few units, and one double holds the term alone. With the low part
// of the offset in the result (options_t::offset_low returned, the default) the oracle passes;
// without it (dropped, the engine before milestone S0 of the repair) a crushed point costs 1
// to 12 more than its point of the model and the oracle fails with the message of the
// campaign. One seed (2000441508493) lost nothing: the failure of its campaign was the
// oracle's own sum, which the oracle has summed exactly since.

#include "harness.hpp"
#include "oracle.hpp"

#include <string>

using namespace gprs;
using oracle::verdict_t;

namespace {

// The oracle on the result with the low part of the offset, and on the one without.
void check_pair(const oracle::case_t& c, const options_t& options, bool loses)
{
  result_t result   = presolve(c.model, options);
  verdict_t verdict = oracle::check_result(c, options, result);
  if (!verdict.ok) { test::fail(__FILE__, __LINE__, verdict.message); }
  GPRS_CHECK(verdict.crushed_points > 0);
  options_t before  = options;
  before.offset_low = offset_low_t::dropped;
  result_t dropped  = presolve(c.model, before);
  GPRS_CHECK_EQ(dropped.hash, result.hash);
  GPRS_CHECK_EQ(dropped.objective_offset_low, 0.);
  GPRS_CHECK_EQ(result.objective_offset_low != 0., loses);
  verdict = oracle::check_result(c, before, dropped);
  if (loses) {
    GPRS_CHECK(!verdict.ok && verdict.message.rfind("feasible point", 0) == 0 &&
               verdict.message.find("its crushed point") != std::string::npos);
  } else {
    GPRS_CHECK(verdict.ok);
  }
}

}  // namespace
"""

# The seed of class C2 whose result has no low part.
C2_NOTHING_LOST = "2000441508493"


def seeds_text(driver):
    """Return the text of the oracle tests of the seeds of class C2."""
    out = [SEEDS_HEAD]
    count = 0
    for entry in C.entries():
        if entry["cls"] != "C2":
            continue
        profile, seed, flags = C.seed_of(entry)
        switches = ["--switches"] if "--switches" in entry["id"] else []
        code = subprocess.run(
            [driver, "code", profile, seed] + flags + switches,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        name = slug(" ".join([profile, seed] + flags + switches))
        out.append("GPRS_TEST(numeric_C2_oracle_%s)" % name)
        out.append("{")
        out.append(code.rstrip("\n"))
        out.append(
            "  check_pair(c, options, %s);"
            % ("false" if seed == C2_NOTHING_LOST else "true")
        )
        out.append("}")
        out.append("")
        count += 1
    return "\n".join(out), count


def main():
    """Run every test through the judge, check the table, write the files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--table")
    args = parser.parse_args()
    groups = [
        (
            "test_numeric_catalogue.cpp",
            "The models of the catalogue of numerical defects as unit tests.",
            catalogue_tests(),
        ),
        (
            "test_numeric_critics.cpp",
            "The models that the critics of the repair design built, as unit tests.",
            expand(CRITICS, "critics"),
        ),
    ]
    bad = 0
    seen = set()
    table = []
    used = set()
    for _, _, tests in groups:
        for t in tests:
            if t.name in seen:
                sys.exit("two tests with the name %s" % t.name)
            seen.add(t.name)
            run_test(args.driver, t)
            t.pending = PENDING.get(t.name)
            if t.name in PENDING:
                used.add(t.name)
            if t.pending and not t.fails:
                print(
                    "%s: pending (%s) and passes today: enable it"
                    % (t.name, t.pending[0])
                )
                bad += 1
            if t.fails and not t.pending:
                print(
                    "%s: fails today and has no milestone: %s"
                    % (t.name, "; ".join(t.fails))
                )
                bad += 1
            table.append(
                "\t".join(
                    [
                        "numeric_" + t.name,
                        t.pending[0] if t.pending else "-",
                        t.pending[1] if t.pending else "-",
                        " ".join(t.entry["id"].split()),
                        "defaults" if t.words == "flags" else t.words,
                        " ".join(t.checks),
                        J.brief(t.base),
                        t.today,
                        "; ".join(t.fails) or "passes",
                    ]
                )
            )
    for name in sorted(set(PENDING) - used):
        print("%s: in PENDING and no test" % name)
        bad += 1
    count = sum(len(tests) for _, _, tests in groups)
    pending = sum(1 for _, _, tests in groups for t in tests if t.pending)
    print("%d tests, %d of them pending" % (count, pending))
    if args.table:
        with open(args.table, "w") as f:
            f.write(
                "test\tmilestone\tid\tmodel\toptions\tchecks\texact\ttoday\twhat fails today\n"
            )
            f.write("\n".join(table) + "\n")
    if bad:
        print("%d disagreements between the table and the engine" % bad)
        return 1
    if args.write:
        for name, what, tests in groups:
            with open(os.path.join(TESTS, name), "w") as f:
                f.write(file_text(tests, what))
            print("wrote tests/%s: %d tests" % (name, len(tests)))
        text, seeds = seeds_text(args.driver)
        with open(os.path.join(TESTS, "test_numeric_seeds.cpp"), "w") as f:
            f.write(text)
        print("wrote tests/test_numeric_seeds.cpp: %d tests" % seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
