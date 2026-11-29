# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boundary models of the review of milestone M3 (the band of the implied-bound test).

Writes model files (format tagged of tools/numeric/judge.py) into the directory of this script.
Every number is written as a hex float, so the file holds the double that is meant.
"""

import os
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
INF = float("inf")


def h(v):
    """Return a double as text: hex, or inf."""
    if v == INF:
        return "inf"
    if v == -INF:
        return "-inf"
    v = float(v)
    return v.hex()


def exact(fr):
    """Return the Fraction as a double and assert that it is one."""
    v = float(fr)
    assert F(v) == F(fr), "not a double: %s" % fr
    return v


def write(name, note, cols, rows, own=()):
    """Write a model file; cols are (lower, upper, integer, cost), rows (lower, upper, terms)."""
    lines = ["# id: %s" % name, "# class: review of M3", "# note: %s" % note]
    lines.append("M %s %d %d 0.0" % (name, len(cols), len(rows)))
    for lo, up, integer, cost in cols:
        lines.append("C %s %s %d %s" % (h(lo), h(up), integer, h(cost)))
    for lo, up, terms in rows:
        lines.append(
            "R %s %s %d %s"
            % (
                h(lo),
                h(up),
                len(terms),
                " ".join("%d %s" % (j, h(a)) for j, a in terms),
            )
        )
    lines += list(own)
    with open(os.path.join(HERE, name + ".txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def chain(name, big, ulps, shift, note):
    """B4 with a bound of y of size `big` and a pivot of 2^-shift in the row of x.

    2^-shift x + y + w = big + 1/2 and y + z/2 + v/2 = big + 1; y >= big + ulps units in the
    last place, where its row gives big; x <= what its row gives with that bound of y.
    """
    ulp = F(2) ** (big.bit_length() - 1 - 52)
    assert big == 2 ** (big.bit_length() - 1)
    grow = F(2) ** shift
    yl = F(big) + ulps * ulp
    x_up = grow * (F(1, 2) - ulps * ulp)
    x_lo = grow * (F(1, 2) - 2)
    cols = [
        (exact(x_lo), exact(x_up), 0, 0.0),
        (exact(yl), exact(F(big) + 1), 0, 0.0),
        (0.0, 1.0, 0, 1.0),
        (0.0, 1.0, 1, -1.0),
        (0.0, 1.0, 1, -1.0),
    ]
    rows = [
        (
            exact(F(big) + F(1, 2)),
            exact(F(big) + F(1, 2)),
            [(0, exact(1 / grow)), (1, 1.0), (2, 1.0)],
        ),
        (exact(F(big) + 1), exact(F(big) + 1), [(1, 1.0), (3, 0.5), (4, 0.5)]),
    ]
    write(name, note, cols, rows)
    return float(grow * ulps * ulp)


def single(name, big, ulps, note):
    """One column: x + z/2 + v/2 = big + ulps units, x <= big, `ulps` units inside the row."""
    ulp = F(2) ** (big.bit_length() - 1 - 52)
    side = exact(F(big) + ulps * ulp)
    cols = [(0.0, float(big), 0, 0.0), (0.0, 1.0, 1, 1.0), (0.0, 1.0, 1, 1.0)]
    rows = [(side, side, [(0, 1.0), (1, 0.5), (2, 0.5)])]
    write(name, note, cols, rows)
    return float(ulps * ulp)


def chain_alias(name, ulps, note):
    """The band times the growth of a chain times the scale of an alias, bounds of size 1.

    2^10 p + 2^-13 c = 0 (c = -2^23 p) with c in [-2^20, 0]; 2^-9 p + y + w = 1 + 2^-12 + ulps
    units; y + 2^-14 z + 2^-14 v = 1 + 2^-13 with y >= 1 + ulps units, where its row gives 1.
    """
    e = ulps * F(2) ** -52
    cols = [
        (-(2.0**20), 0.0, 0, 0.0),  # c
        (-1.0, 1.0, 0, 0.0),  # p: its bounds come from c
        (exact(1 + e), exact(1 + F(2) ** -13), 0, 0.0),  # y
        (0.0, exact(F(2) ** -13 + e), 0, 1.0),  # w
        (0.0, 1.0, 1, -1.0),  # z
        (0.0, 1.0, 1, -1.0),  # v
    ]
    sb = exact(1 + F(2) ** -12 + e)
    sc = exact(1 + F(2) ** -13)
    rows = [
        (0.0, 0.0, [(0, 2.0**-13), (1, 2.0**10)]),
        (sb, sb, [(1, 2.0**-9), (2, 1.0), (3, 1.0)]),
        (sc, sc, [(2, 1.0), (4, 2.0**-14), (5, 2.0**-14)]),
    ]
    write(name, note, cols, rows)


def main():
    """Write the models and print what each is off by when the column leaves."""
    for u in (1, 3, 4, 5):
        chain_alias(
            "chain_alias_u%d" % u,
            u,
            "band times growth 512 times alias scale 2^23: c = -2^23 p, 2^-9 p + y + w = S, "
            "y + 2^-14 (z + v) = 1 + 2^-13, y >= 1 + %d units where its row gives 1"
            % u,
        )
    out = []
    # The band times the growth of a chain, with bounds of y from 1 to 2^26.
    for exp in (0, 10, 20, 21, 23, 26):
        for ulps in (3, 4, 5):
            name = "chain_2p%d_u%d" % (exp, ulps)
            d = chain(
                name,
                2**exp,
                ulps,
                9,
                "B4 with y near 2^%d: its lower bound %d units in the last place inside what its "
                "row gives; pivot 2^-9 in the row of x (growth 512)"
                % (exp, ulps),
            )
            out.append((name, d))
    # One column, no chain: a bound of 2^26 (the largest side that is read is 1e8).
    for exp in (20, 26):
        for ulps in (3, 4, 5):
            name = "single_2p%d_u%d" % (exp, ulps)
            d = single(
                name,
                2**exp,
                ulps,
                "x <= 2^%d, the row gives %d units more" % (exp, ulps),
            )
            out.append((name, d))
    # A bound of 0 that the row gives exactly, and one that it gives within the rounding of
    # decimal terms: x + 0.1 y + 0.2 z = 0.3 with y, z in [0, 1] gives x >= 0.3 - 0.1 - 0.2,
    # which is -2^-55 as doubles; x - y - z = -2 gives x >= 0 exactly.
    write(
        "zero_exact",
        "x - y - z = -2, y and z binary: the row gives x in [0, 2] exactly; x in [0, 2], cost 1",
        [(0.0, 2.0, 0, 1.0), (0.0, 1.0, 1, -3.0), (0.0, 1.0, 1, 0.5)],
        [(-2.0, -2.0, [(0, 1.0), (1, -1.0), (2, -1.0)])],
    )
    write(
        "zero_decimal",
        "x + 0.1 y + 0.2 z = 0.3, y and z binary: the row gives x >= -2^-55 as doubles; x >= 0",
        [(0.0, 1.0, 0, 1.0), (0.0, 1.0, 1, -3.0), (0.0, 1.0, 1, -0.5)],
        [(0.3, 0.3, [(0, 1.0), (1, 0.1), (2, 0.2)])],
    )
    # Tiny bounds: the row gives x in [2^-1000, 3 * 2^-1000]; bounds as given, and one unit in
    # the last place of the tolerance inside.
    t = 2.0**-1000
    write(
        "tiny_exact",
        "x + 2^-1000 y + 2^-1000 z = 3 * 2^-1000, y and z binary: x in [2^-1000, 3 * 2^-1000]",
        [(t, 3 * t, 0, 1.0), (0.0, 1.0, 1, 1.0), (0.0, 1.0, 1, 1.0)],
        [(3 * t, 3 * t, [(0, 1.0), (1, t), (2, t)])],
    )
    for name, d in out:
        print("%-22s %.6g" % (name, d))


if __name__ == "__main__":
    main()
