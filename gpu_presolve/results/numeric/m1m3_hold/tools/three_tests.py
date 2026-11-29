# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The three tests that the merge of M1 and M3 enabled, position by position.

Usage: three_tests.py <gpu_presolve dir> <gprs_numeric of the tree>
                      [<gprs_numeric of the base>]

numeric_A5_skew_huge_equations_4300500178824,
numeric_A5_skew_open_ends_4300500047988 and
numeric_B2_after_zero_cost_singleton were pending on the branch of M3 and
pass on the merged tree. Each is judged here with the checks of its test
(tools/numeric/unit_tests.py, run_test) in the option set of the test and
the positions of the four switches of the repair that say what it needs:
the defaults of the tree (the band at the tolerance share), the band of
rounding, the band of rounding with each switch of M1 set back in turn,
and with all three set back (M3 alone). With a third argument the driver
of the base judges the option set as well: it knows none of the switches.
"""

import os
import sys

tree = sys.argv[1]
sys.path.insert(0, os.path.join(tree, "tools", "numeric"))
import unit_tests as U  # noqa: E402

ROUNDING = "--implied-band rounding"
M1 = [
    ("singleton_rounding column", "--singleton-rounding column"),
    ("column_crossing column_tolerance", "--column-crossing column-tolerance"),
    ("rest_error with_own_term", "--rest-error with-own-term"),
]
TESTS = [
    (
        "numeric_A5_skew_huge_equations_4300500178824",
        "tests/A5_skew_huge_equations_4300500178824",
        "flags",
    ),
    (
        "numeric_A5_skew_open_ends_4300500047988",
        "tests/A5_skew_open_ends_4300500047988",
        "variant 4300500047988",
    ),
    (
        "numeric_B2_after_zero_cost_singleton",
        "tests/B2_after_zero_cost_singleton",
        "off doubleton",
    ),
]
CHECKS = "feasible optimum points"


def outcome(driver, path, words):
    """Return what the checks of the test say of the engine in these options."""
    t = U.Test("t", U.load(path), words, CHECKS.split(), "catalogue")
    U.run_test(driver, t)
    return (
        "passes" if not t.fails else "FAILS: " + "; ".join(t.fails)
    ), t.today


def main():
    """Print the table and return 0."""
    driver = sys.argv[2]
    base = sys.argv[3] if len(sys.argv) > 3 else None
    for name, path, words in TESTS:
        print("%s (model %s, option set: %s)" % (name, path, words))
        positions = [
            ("the defaults of the tree (band: tolerance share)", words),
            ("band of rounding", words + " " + ROUNDING),
        ]
        for label, flag in M1:
            positions.append(
                (
                    "band of rounding, " + label,
                    "%s %s %s" % (words, ROUNDING, flag),
                )
            )
        positions.append(
            (
                "band of rounding, the three of M1 set back (M3 alone)",
                "%s %s %s" % (words, ROUNDING, " ".join(f for _, f in M1)),
            )
        )
        positions.append(
            (
                "tolerance share, the three of M1 set back (today's position)",
                "%s %s" % (words, " ".join(f for _, f in M1)),
            )
        )
        for label, w in positions:
            verdict, today = outcome(driver, path, w)
            print("  %-62s %s" % (label, verdict))
            print("      %s" % today)
        if base:
            verdict, today = outcome(base, path, words)
            print("  %-62s %s" % ("the base engine", verdict))
            print("      %s" % today)
    return 0


if __name__ == "__main__":
    sys.exit(main())
