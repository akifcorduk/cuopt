# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Boundary models of the review of milestone M1 of the numerical repair.

Usage: boundary_models.py <out dir>

Writes one model file (tools/numeric, format tagged) per model, for the
exact judge (judge_dir.py). The families, each at the edges of a rule of
the milestone:
  S  the integer bound of a singleton row: a x >= a k + d (and the upper
     side), |a| from 1e-9 to 1e15, d from half a tolerance to three, in the
     units of the row; inside the box of the column and with the column
     ending at k.
  H  singleton rows of an integer column with bounds from the size at
     which the row stays (a term of 2.25e8) to 1e22: both sides, an
     equation, and a row with a binary of the same size.
  N  a bound next to a half: a x = a (k + 1/2 + e).
  C  a crossing from a singleton row, from bound propagation, between two
     singleton rows of unequal size (both orders) and through a doubleton
     equation, within the tolerance, at it and beyond it.
  T  the rest of an activity when the own term is the largest (class C1)
     and when another term is as large.
"""

import math
import os
import sys

INF = float("inf")
FEAS = 1e-6


def num(v):
    """Return the text of a double that reads back as it."""
    if v == INF:
        return "inf"
    if v == -INF:
        return "-inf"
    return repr(float(v))


class Writer:
    """Writes model files into a directory."""

    def __init__(self, out):
        """Create the directory."""
        self.out = out
        self.count = 0
        os.makedirs(out, exist_ok=True)

    def model(self, name, cols, rows, note=""):
        """Write one model: cols (lower, upper, integer, cost), rows (lower, upper, entries)."""
        lines = [
            "# id: %s" % name,
            "# class: boundary",
            "# note: %s" % note,
            "M %s %d %d 0.0" % (name, len(cols), len(rows)),
        ]
        for lo, hi, integer, cost in cols:
            lines.append(
                "C %s %s %d %s" % (num(lo), num(hi), integer, num(cost))
            )
        for lo, hi, entries in rows:
            lines.append(
                "R %s %s %d %s"
                % (
                    num(lo),
                    num(hi),
                    len(entries),
                    " ".join("%d %s" % (j, num(a)) for j, a in entries),
                )
            )
        with open(os.path.join(self.out, name + ".txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        self.count += 1


def tag(v):
    """Return a file-name form of a number."""
    return ("%g" % v).replace("+", "").replace("-", "m").replace(".", "p")


def family_s(w):
    """The slack of the integer bound of a singleton row."""
    coefficients = [
        1e-9,
        1e-6,
        1e-3,
        0.5,
        1.0 - 2.0**-53,
        1.0,
        1.0 + 2.0**-52,
        2.0,
        3.0,
        1e3,
        1e6,
        1e9,
        1e12,
        1e15,
    ]
    gaps = [0.5e-6, 0.999e-6, 1e-6, 1.001e-6, 1.5e-6, 3e-6]
    k = 2.0
    for ia, a in enumerate(coefficients):
        sides = []
        for d in gaps:
            sides.append(("d%s" % tag(d), a * k + d, a * k - d))
        # One double next to the term on either side, where the gaps above
        # are below the spacing of the doubles.
        sides.append(
            (
                "ulp",
                math.nextafter(a * k, INF),
                math.nextafter(a * k, -INF),
            )
        )
        at = a * k + FEAS
        sides.append(
            (
                "at_down",
                math.nextafter(at, -INF),
                math.nextafter(a * k - FEAS, INF),
            )
        )
        sides.append(
            (
                "at_up",
                math.nextafter(at, INF),
                math.nextafter(a * k - FEAS, -INF),
            )
        )
        seen = set()
        for label, low_side, high_side in sides:
            if (low_side, high_side) in seen or low_side == a * k:
                continue
            seen.add((low_side, high_side))
            base = "S_a%02d_%s" % (ia, label)
            note = "a = %r, side %r for the term %r" % (a, low_side, a * k)
            # a x >= side, minimise x: inside the box, and the box ends at k.
            w.model(
                base + "_low_in",
                [(0.0, 10.0, 1, 1.0)],
                [(low_side, INF, [(0, a)])],
                note,
            )
            w.model(
                base + "_low_edge",
                [(0.0, k, 1, 1.0)],
                [(low_side, INF, [(0, a)])],
                note,
            )
            # a x <= side, maximise x.
            w.model(
                base + "_up_in",
                [(0.0, 10.0, 1, -1.0)],
                [(-INF, high_side, [(0, a)])],
                note,
            )
            w.model(
                base + "_up_edge",
                [(k, 10.0, 1, -1.0)],
                [(-INF, high_side, [(0, a)])],
                note,
            )
            # The same row with a second column that leaves it: the row is a
            # singleton row only after y is fixed.
            w.model(
                base + "_low_two",
                [(0.0, 10.0, 1, 1.0), (0.0, 0.0, 0, 0.0)],
                [(low_side, INF, [(0, a), (1, 1.0)])],
                note,
            )


def family_h(w):
    """Singleton rows of an integer column with large bounds."""
    sizes = [
        225179981.0,
        225179982.0,
        1e9,
        2.0**53,
        2.0**53 + 2.0,
        1e15,
        3e19,
        1e22,
    ]
    coefficients = [1.0, 3.0, 1e-5, 1e5]
    for ib, b in enumerate(sizes):
        for ia, a in enumerate(coefficients):
            if abs(a * b) > 1e24:
                continue
            base = "H_b%d_a%d" % (ib, ia)
            note = "a = %r, bound %r, term %r" % (a, b, a * b)
            # a x <= a b, maximise x.
            w.model(
                base + "_up",
                [(0.0, INF, 1, -1.0)],
                [(-INF, a * b, [(0, a)])],
                note,
            )
            # a x >= -a b, minimise x.
            w.model(
                base + "_low",
                [(-INF, 0.0, 1, 1.0)],
                [(-a * b, INF, [(0, a)])],
                note,
            )
            # a x = a b, both directions of the cost.
            w.model(
                base + "_eq_min",
                [(0.0, INF, 1, 1.0)],
                [(a * b, a * b, [(0, a)])],
                note,
            )
            w.model(
                base + "_eq_max",
                [(0.0, INF, 1, -1.0)],
                [(a * b, a * b, [(0, a)])],
                note,
            )
            # Catalogue B12 with these numbers: x + b y <= b next to a binary.
            w.model(
                base + "_binary",
                [(0.0, INF, 1, -3.0), (0.0, 1.0, 1, 1.0)],
                [(-INF, a * b, [(0, a), (1, a * b)])],
                note,
            )
            # The mirror of B12: a lower bound of -b from a row with a binary.
            w.model(
                base + "_binary_low",
                [(-INF, 0.0, 1, 3.0), (0.0, 1.0, 1, 1.0)],
                [(-a * b, INF, [(0, a), (1, -a * b)])],
                note,
            )


def family_n(w):
    """An integer bound next to a half."""
    k = 3.0
    for ia, a in enumerate(
        [1e-7, 1e-6, 2e-6 * (1 - 1e-9), 2e-6, 2e-6 * (1 + 1e-6), 1e-3, 1.0]
    ):
        for ie, e in enumerate([-1e-9, 0.0, 1e-9]):
            side = a * (k + 0.5 + e)
            note = "a = %r, side %r: x = %r" % (a, side, k + 0.5 + e)
            for cost, label in ((1.0, "min"), (-1.0, "max")):
                w.model(
                    "N_a%d_e%d_eq_%s" % (ia, ie, label),
                    [(0.0, 10.0, 1, cost)],
                    [(side, side, [(0, a)])],
                    note,
                )
            w.model(
                "N_a%d_e%d_low" % (ia, ie),
                [(0.0, 10.0, 1, 1.0)],
                [(side, INF, [(0, a)])],
                note,
            )
            w.model(
                "N_a%d_e%d_box" % (ia, ie),
                [(k, k, 1, 1.0), (0.0, 1.0, 0, 1.0)],
                [(side, side, [(0, a), (1, 1e-9)])],
                note + "; x fixed at k by its bounds, y continuous",
            )


def family_c(w):
    """A crossing from each source that keeps or can keep its row."""
    gaps = [0.5e-6, 0.999e-6, 1.001e-6, 1.5e-6, 3e-6]
    for ia, a in enumerate([1e-4, 1e-2, 1.0, 1e2, 1e4]):
        for d in gaps:
            base = "C_a%d_d%s" % (ia, tag(d))
            note = (
                "a = %r, the row misses its side by %r with the column on its bound"
                % (a, d)
            )
            for integer in (0, 1):
                kind = "int" if integer else "cont"
                # The singleton row a x >= a + d with x at most 1.
                w.model(
                    base + "_single_" + kind,
                    [(0.0, 1.0, integer, 1.0)],
                    [(a + d, INF, [(0, a)])],
                    note,
                )
                # Bound propagation: a x + y >= a + 1 + d with both at most 1.
                w.model(
                    base + "_prop_" + kind,
                    [(0.0, 1.0, integer, 1.0), (0.0, 1.0, 0, 1.0)],
                    [(a + 1.0 + d, INF, [(0, a), (1, 1.0)])],
                    note,
                )
                # The same with a second row that keeps both columns.
                w.model(
                    base + "_prop2_" + kind,
                    [
                        (0.0, 1.0, integer, 1.0),
                        (0.0, 1.0, 0, 1.0),
                        (0.0, 5.0, 0, 1.0),
                    ],
                    [
                        (a + 1.0 + d, INF, [(0, a), (1, 1.0)]),
                        (1.0, INF, [(0, 1.0), (1, 1.0), (2, 1.0)]),
                    ],
                    note,
                )
            # A doubleton equation x - a z = 0 whose bounds cross by d in the
            # units of x: x at most 1 and z at least (1 + d) / a.
            w.model(
                base + "_alias",
                [
                    (0.0, 1.0, 0, 1.0),
                    ((1.0 + d) / a, 10.0 / a, 0, 1.0),
                    (0.0, 5.0, 0, 1.0),
                ],
                [
                    (0.0, 0.0, [(0, 1.0), (1, -a)]),
                    (1.0, INF, [(0, 1.0), (1, a), (2, 1.0)]),
                ],
                note,
            )
    # Two singleton rows of unequal size whose bounds cross: a point is within
    # the tolerance of the small row. Both row orders.
    v = 3.0
    for d in (4e-7, 9e-7, 1.5e-6):
        big = (1e3 * v + 4e-7, INF, [(0, 1e3)])
        small = (-INF, 1e-3 * v - d, [(0, 1e-3)])
        for integer in (0, 1):
            kind = "int" if integer else "cont"
            col = [(0.0, 10.0, integer, 1.0)]
            w.model(
                "C_two_d%s_big_first_%s" % (tag(d), kind),
                col,
                [big, small],
                "x >= v + 4e-10 and x <= v - %g in the units of the column"
                % (d * 1e3),
            )
            w.model(
                "C_two_d%s_small_first_%s" % (tag(d), kind),
                col,
                [small, big],
                "x >= v + 4e-10 and x <= v - %g in the units of the column"
                % (d * 1e3),
            )


def family_t(w):
    """The rest of an activity without the own term (class C1)."""
    for ib, big in enumerate([3e15, 3e17, 3e19, 1e22]):
        for ic, cost in enumerate([1.0, 1e3]):
            # 3 x0 + x1 + x2 <= 7, x0 >= -big: x0 <= 4/3.
            w.model(
                "T_own_b%d_c%d" % (ib, ic),
                [
                    (-big, 10.0, 0, -cost),
                    (1.0, 3.0, 0, 1.0),
                    (2.0, 5.0, 0, 1.0),
                ],
                [(-INF, 7.0, [(0, 3.0), (1, 1.0), (2, 1.0)])],
                "the term of x0 is the largest of the minimum activity",
            )
            # The same with a second column of the same size on its bound.
            w.model(
                "T_tie_b%d_c%d" % (ib, ic),
                [
                    (-big, 10.0, 0, -cost),
                    (1.0, 3.0, 0, 1.0),
                    (2.0, 5.0, 0, 1.0),
                    (-big, -big, 0, 0.0),
                ],
                [
                    (
                        -INF,
                        7.0 - 3.0 * big,
                        [(0, 3.0), (1, 1.0), (2, 1.0), (3, 3.0)],
                    )
                ],
                "a fixed column has a term as large as the own term of x0",
            )
            # The other term larger by a hair and not fixed.
            w.model(
                "T_hair_b%d_c%d" % (ib, ic),
                [
                    (-big, 10.0, 0, -cost),
                    (1.0, 3.0, 0, 1.0),
                    (2.0, 5.0, 0, 1.0),
                    (math.nextafter(-big, -INF), -big, 0, 1.0),
                ],
                [
                    (
                        -INF,
                        7.0 - 3.0 * big,
                        [(0, 3.0), (1, 1.0), (2, 1.0), (3, 3.0)],
                    )
                ],
                "a column with a term larger by one double than the own term of x0",
            )
            # A singleton column reads the same rest (the singleton-column rules).
            w.model(
                "T_single_b%d_c%d" % (ib, ic),
                [
                    (-big, 10.0, 0, -cost),
                    (1.0, 3.0, 0, 1.0),
                    (2.0, 5.0, 0, 1.0),
                    (0.0, 4.0, 0, 1.0),
                ],
                [
                    (-INF, 7.0, [(0, 3.0), (1, 1.0), (2, 1.0)]),
                    (2.0, INF, [(1, 1.0), (2, 1.0), (3, 1.0)]),
                ],
                "the term of x0 is the largest; a second row holds the other columns",
            )


def main():
    """Write the models and return the exit code."""
    out = sys.argv[1]
    for name, family in (
        ("S", family_s),
        ("H", family_h),
        ("N", family_n),
        ("C", family_c),
        ("T", family_t),
    ):
        w = Writer(os.path.join(out, name))
        family(w)
        print("family %s: %d models" % (name, w.count))
    return 0


if __name__ == "__main__":
    sys.exit(main())
