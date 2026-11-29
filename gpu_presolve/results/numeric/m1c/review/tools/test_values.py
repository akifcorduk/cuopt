# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The constants of the tests of step M1c, recomputed in rationals.

Usage: test_values.py

Each line: what the constant is, the value that the test file states, the
value computed here with Python fractions from the model data, and whether
the two are the same double. "today" is the side that the rounded factor
leaves: side - fl(t / e) * rhs, the product exact and the difference rounded
once; "exact" is side - rhs * t / e rounded once.
"""

from fractions import Fraction as F


def today(side, rhs, t, e):
    """Return the side that the engine before the step leaves."""
    return float(F(side) - F(t / e) * F(rhs))


def exact(side, rhs, t, e):
    """Return the exact side rounded once."""
    return float(F(side) - F(rhs) * F(t) / F(e))


def line(what, stated, computed):
    """Print one comparison."""
    print(
        "%-58s %-26r %-26r %s"
        % (
            what,
            stated,
            computed,
            "same" if stated == computed else "DIFFERENT",
        )
    )


def main():
    """Print the table."""
    s0, s1 = 524288.0, 999999.0
    line(
        "min_3col, today, row 0",
        float.fromhex("-0x1.4ceb6p-30"),
        today(-24 * s0, 24 * s1, -3 * s0, 3 * s1),
    )
    line(
        "the same as a decimal",
        -1.2111538438830394e-09,
        float.fromhex("-0x1.4ceb6p-30"),
    )
    line(
        "the same as -681819 / 2^49",
        float(F(-681819, 2**49)),
        float.fromhex("-0x1.4ceb6p-30"),
    )
    line(
        "min_3col, exact, row 0",
        0.0,
        exact(-24 * s0, 24 * s1, -3 * s0, 3 * s1),
    )
    line(
        "min_3col with 3 and 7, today",
        float.fromhex("-0x1.2p-48"),
        today(-24 * 3.0, 24 * 7.0, -9.0, 21.0),
    )
    line(
        "the same as a decimal",
        -3.9968028886505635e-15,
        float.fromhex("-0x1.2p-48"),
    )
    line(
        "side one off, today",
        0.99999999878884616,
        today(-24 * s0 + 1, 24 * s1, -3 * s0, 3 * s1),
    )
    line(
        "side one off, exact",
        1.0,
        exact(-24 * s0 + 1, 24 * s1, -3 * s0, 3 * s1),
    )
    # Row 1 of the seed: 3 x0 - 3 x2 - 2 x4 + x7 = -12 with x2 fixed at 12,
    # against 999999 times (3 x0 - 3 x2 - 2 x4 = -12): the right-hand side
    # less the fixed term is 24 * 999999, and the term -36 of x2 has left
    # the row for its side, 24, before the subtraction.
    line(
        "the seed, row 1 (factor 1 against 999999), today",
        float.fromhex("0x1.4ceb6p-49"),
        today(24.0, 24 * s1, 3.0, 3 * s1),
    )
    line(
        "obj_A2_13885, today, kept lower",
        -6.0000000025724418,
        today(34145994.0, 99999000.0, -28.0, -82.0),
    )
    line(
        "obj_A2_13885, exact, kept lower",
        -6.0,
        exact(34145994.0, 99999000.0, -28.0, -82.0),
    )
    line(
        "continuous singleton, today, 3 times the kept side",
        3.3414604416748261e-09,
        abs(3 * today(10034700.0, 20068400.0, 301041.0, 602052.0)),
    )
    line(
        "continuous singleton, exact",
        0.0,
        exact(10034700.0, 20068400.0, 301041.0, 602052.0),
    )
    line(
        "a quotient that is no double, exact lower",
        1.0 / 3,
        exact(20000001.0, 30000001.0, 2.0, 3.0),
    )
    line(
        "a quotient that is no double, exact upper",
        5.0 + 1.0 / 3,
        exact(20000006.0, 30000001.0, 2.0, 3.0),
    )
    # The review's tests.
    v = F(0.1)
    rhs = F(60000000) - 3 * v
    line(
        "fixed column, exact kept side after the fixed term left",
        0.0,
        float(F(float(F(40000000) - rhs * 2 / 3)) - 2 * v),
    )
    line(
        "fixed column, one double for the right-hand side",
        -1.9868215128671096e-09,
        float(F(float(F(40000000) - F(float(rhs)) * 2 / 3)) - 2 * v),
    )
    side = float(F(30000002) * 2 / 3)
    line("rounded target side, the side of T", 20000001.333333332, side)
    line(
        "rounded target side, exact kept side",
        -1.2417634328206379e-09,
        float(F(side) - F(30000002) * 2 / 3),
    )
    line(
        "rounded target side, today",
        float.fromhex("-0x1.2142ap-33"),
        today(side, 30000002.0, 2.0, 3.0),
    )
    side = float(F(30000001) * 2 / 3)
    line(
        "its neighbour, today",
        float.fromhex("0x1.43412bp-29"),
        today(side, 30000001.0, 2.0, 3.0),
    )


if __name__ == "__main__":
    main()
