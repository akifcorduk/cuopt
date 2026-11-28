#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Reviewer's recomputation of the decisive steps of the two seeds, in exact rational arithmetic
# next to IEEE doubles. Nothing is read from the author's scripts. Inputs are the two models as
# gprs_fuzz printed them (typed in below from the reproduction) and the engine state that my own
# instrumented build printed (which columns are fixed in the row when row tightening scales it).
#
# Python floats are IEEE doubles with round to nearest even, and the engine is compiled with
# -ffp-contract=off, so every float operation below is the engine's operation. The only fused
# operation of the engine is the error term of two_prod, which is exact: it is computed here as
# the exact difference.
from fractions import Fraction as F
import math

U = 2.0**-53
inf = float("inf")


def two_sum(a, b):
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def two_prod(a, b):
    p = a * b
    e = F(a) * F(b) - F(p)
    ef = float(e)
    assert F(ef) == e
    return p, ef


class DD:
    def __init__(self):
        self.hi, self.lo = 0.0, 0.0

    def add_product(self, a, b):
        p, pe = two_prod(a, b)
        t, se = two_sum(self.hi, p)
        self.lo += se + pe
        self.hi = t

    def value(self):
        return self.hi + self.lo

    def exact(self):
        return F(self.hi) + F(self.lo)


def dd_residual(side, s):
    d, e = two_sum(side, -s.hi)
    return d + (e - s.lo)


def show(x):
    return "%s (%s)" % (
        float(x).hex() if isinstance(x, float) else str(x),
        str(F(x)),
    )


def tighten(name, row, side, fixed, live, divisor, moved, new_integer):
    """Return the row as row tightening stores it and its free side.

    row: {col: coefficient}; fixed: {col: value}; live: set of columns; the
    row is a <= row. Reproduces integer_row() of rules_tightening.cpp:
    scale_row(row, 1 / divisor, integral) and the rewrite of the side when
    it moved. The free side is what save_row() computes.
    """
    print("--", name, ": row tightening, row / %d" % divisor)
    factor = 1.0 / divisor
    print("   factor fl(1/%d) =" % divisor, show(factor))
    scaled = {}
    for col, a in row.items():
        v = a * factor
        if col in live:
            v = float(round(v))
        scaled[col] = v
    new_side = side * factor
    print("   scaled side fl(%g * factor) =" % side, show(new_side))
    terms = DD()
    for col, a in scaled.items():
        if col in fixed:
            terms.add_product(a, fixed[col])
    print(
        "   fixed terms as stored: hi",
        terms.hi.hex(),
        "lo",
        terms.lo.hex(),
        "=",
        terms.exact(),
    )
    exact_fixed = sum(F(row[c]) * F(fixed[c]) for c in fixed) / divisor
    print("   fixed terms of the exact row:", exact_fixed)
    if moved:
        new_side = new_integer + terms.value()
        print(
            "   side rewritten as fl(%g + fl(fixed terms)) =" % new_integer,
            show(new_side),
        )
    stored_free = F(new_side) - terms.exact()
    exact_free = F(side) / divisor - exact_fixed
    saved = dd_residual(new_side, terms)
    print(
        "   free side, exact row (before rounding to an integer):",
        exact_free,
        "-> integer side",
        math.floor(exact_free),
    )
    print(
        "   free side, stored numbers, exact difference:",
        stored_free,
        "= 2^%d * %s"
        % (
            int(math.log2(abs(stored_free))) if stored_free else 0,
            "-1" if stored_free < 0 else "1",
        ),
    )
    print("   free side as save_row computes it (dd_residual):", show(saved))
    assert F(saved) == stored_free
    return scaled, new_side, saved


def undo(saved_side, entries, x, a, units=8.0):
    """Return limit, band and value of undo_from_rows (postsolve.cpp).

    A forcing column that is free to go down, with one saved row.
    """
    rest = DD()
    size = 0.0
    for col, b in entries.items():
        rest.add_product(b, x[col])
        size += abs(b * x[col])
    limit = dd_residual(saved_side, rest) / a
    rounding = units * U * (abs(saved_side) + size) / abs(a)
    return limit, rounding, math.floor(limit + rounding)


class Sum:
    def __init__(self):
        self.hi, self.lo = 0.0, 0.0

    def add(self, a, b):
        p, pe = two_prod(a, b)
        s = self.hi + p
        z = s - self.hi
        self.lo += ((self.hi - (s - z)) + (p - z)) + pe
        self.hi = s

    def value(self):
        return self.hi + self.lo


def check(saved_side, entries, maps, offset_parts, a, point, units=8.0):
    """Return the second computation of structure_check.hpp of 694a644bb.

    The anchor of the saved row with the later records composed
    (compose_records), and the forcing branch of replay(). maps: col ->
    (root, scale, offset), root None for a constant. point: values of the
    roots.
    """
    constant = Sum()
    side_parts = abs(saved_side)
    coefficient = {}
    for col, b in entries.items():
        root, scale, offset = maps[col]
        constant.add(b, offset)
        side_parts += abs(b) * offset_parts[col]
        if root is not None:
            coefficient.setdefault(root, Sum()).add(b, scale)
    anchor_side = saved_side - constant.value()
    rest = Sum()
    terms = side_parts
    for root, s in coefficient.items():
        rest.add(s.value(), point[root])
        terms += abs(s.value() * point[root])
    limit = (anchor_side - rest.value()) / a
    rounding = units * U * terms / abs(a)
    return (
        anchor_side,
        {r: s.value() for r, s in coefficient.items()},
        limit,
        rounding,
        math.floor(limit + rounding),
        terms,
    )


def feasible(model, x):
    rows, lower, upper, col_lower, col_upper, integer = model
    ok = True
    for i, row in enumerate(rows):
        act = sum(F(a) * F(x[c]) for c, a in row.items())
        if lower[i] != -inf and act < F(lower[i]):
            ok = False
        if upper[i] != inf and act > F(upper[i]):
            ok = False
    for j in range(len(col_lower)):
        if col_lower[j] != -inf and F(x[j]) < F(col_lower[j]):
            ok = False
        if col_upper[j] != inf and F(x[j]) > F(col_upper[j]):
            ok = False
        if integer[j] and F(x[j]).denominator != 1:
            ok = False
    return ok


def objective(cost, x):
    return sum(F(c) * F(v) for c, v in zip(cost, x))


print("=" * 100)
print(
    "SEED 2000296343710 (profile open_ends, --columns, singleton_cols_early alone)"
)
# The model as printed by gprs_fuzz.
rows2 = [
    {2: 3.0, 3: -3.0, 5: 3.0},
    {0: 3.0, 1: 1.0, 2: -3.0, 6: -1.0, 7: -2.0},
    {1: 3.0, 2: -1.0, 3: -3.0, 8: -1.0, 10: -2.0},
    {1: -2.0, 2: 1.0, 9: 3.0},
]
model2 = (
    rows2,
    [8.0, -inf, 1.0, -3.0],
    [10.0, -3.0, inf, -3.0],
    [-inf, 0.0, 0.0, 0.0, -inf, 0.0, 0.0, 0.0, 0.0, -inf, -inf],
    [4e19, 0.0, 3.0, 2.0, inf, 3.0, 1.0, 1.0, 1.0, inf, inf],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
)
cost2 = [0.0, 2.0, 0.0, 2.0, 0.0, 1.0, -2.0, 0.0, -1.0, 2.0, 0.0]
# State at the scaling (my instrumented build): x1 = -0, x6 = 1, x7 = 1 fixed and in the row;
# x0 and x2 live. round_side: scaled = (-3) - (-3) = 0, value floor(0 / 3) = 0, not moved.
fixed = {1: -0.0, 6: 1.0, 7: 1.0}
before = dd_residual(
    -3.0,
    (
        lambda d: (
            d.add_product(1.0, -0.0),
            d.add_product(-1.0, 1.0),
            d.add_product(-2.0, 1.0),
            d,
        )[-1]
    )(DD()),
)
print(
    "   free side before the scaling: -3 - (fixed terms -3) =",
    before,
    "-> floor(0 / 3) = 0, moved: no",
)
scaled, side, saved = tighten(
    "row 1: 3 x0 + x1 - 3 x2 - x6 - 2 x7 <= -3",
    rows2[1],
    -3.0,
    fixed,
    {0, 2},
    3,
    moved=False,
    new_integer=0.0,
)
assert saved == -(2.0**-54)
entries = {
    2: scaled[2]
}  # the saved row without the forcing column x0 and the fixed columns
a = scaled[0]
print("   saved row: %g * x2 (+ %g * x0) <= %s" % (entries[2], a, saved.hex()))
# Later records: alias x2 = -3 * x9 - 3 (doubleton, row 3); x9 stays in the reduced model.
maps = {2: ("x9", -3.0, -3.0)}
parts = {2: 3.0}
for x9 in (-1.0, -2.0):
    x2 = -3.0 * x9 + -3.0
    limit, rounding, value = undo(saved, entries, {2: x2}, a)
    print("-- reduced x9 = %g: x2 = %g" % (x9, x2))
    print(
        "   UNDO  : limit",
        show(limit),
        "band",
        rounding.hex(),
        "-> floor =",
        value,
    )
    anchor_side, coef, climit, crounding, cvalue, terms = check(
        saved, entries, maps, parts, a, {"x9": x9}
    )
    print(
        "   CHECK : anchor %s <= %s, limit %s, terms %g, band %s -> floor = %d"
        % (
            " + ".join("%g * %s" % (v, r) for r, v in coef.items()) + " + x0",
            anchor_side.hex(),
            show(climit),
            terms,
            crounding.hex(),
            cvalue,
        )
    )
    # The right undo: the largest integer x0 with the original row 1 at the other values.
    exact_limit = (
        F(-3) - (F(1) * 0 + F(-3) * F(x2) + F(-1) * 1 + F(-2) * 1)
    ) / 3
    print(
        "   EXACT : original row 1 gives x0 <=",
        exact_limit,
        "-> largest integer",
        math.floor(exact_limit),
    )
    print(
        "   reported difference |undo - check| / 3 =",
        abs(value - cvalue) / 3.0,
    )
# Feasibility of the postsolved points at every feasible point of the reduced model
# (6 <= -x3 + x5 - 3 x9 <= 6, x3 in [0, 2], x5 in [0, 3], x9 in [-2, -1]; x8 = 1 fixed later).
print(
    "-- every feasible point of the reduced model, postsolved by the rules of the records"
)
best = None
for x9 in (-2.0, -1.0):
    for x3 in (0.0, 1.0, 2.0):
        for x5 in (0.0, 1.0, 2.0, 3.0):
            if -x3 + x5 - 3.0 * x9 != 6.0:
                continue
            x2 = -3.0 * x9 - 3.0
            _, _, x0 = undo(saved, entries, {2: x2}, a)
            # x10: continuous forcing column free to go up, coefficient -2, saved row 2
            # "1 <= -x2 - 3 x3 - x8 (- 2 x10)": x10 = (1 - rest) / -2 (lower end is free).
            x8 = 1.0
            x10 = (1.0 - (-x2 - 3.0 * x3 - x8)) / -2.0
            x = [x0, 0.0, x2, x3, 0.0, x5, 1.0, 1.0, x8, x9, x10]
            for label, pt in (
                ("engine", x),
                ("x0 + 1", [x0 + 1.0] + x[1:]),
                ("x0 + 2", [x0 + 2.0] + x[1:]),
            ):
                print(
                    "   x9 %g x3 %g x5 %g: %s x0 = %g: feasible %s objective %s"
                    % (
                        x9,
                        x3,
                        x5,
                        label,
                        pt[0],
                        feasible(model2, pt),
                        objective(cost2, pt),
                    )
                )
            obj = objective(cost2, x)
            if best is None or obj < best:
                best = obj
print("   best objective over the postsolved feasible reduced points:", best)
# Brute force of the original model. x4 is in no row and x0, x10 cost nothing and are free at
# the end that their rows push: they are feasible whenever the rest is. x9 = (-3 - x2) / 3.
opt = None
for x2 in range(0, 4):
    if (-3 - x2) % 3:
        continue
    x9 = (-3 - x2) // 3
    for x3 in range(0, 3):
        for x5 in range(0, 4):
            if not (8 <= 3 * x2 - 3 * x3 + 3 * x5 <= 10):
                continue
            for x6 in (0, 1):
                for x7 in (0, 1):
                    for x8 in (0, 1):
                        obj = 2 * x3 + x5 - 2 * x6 - x8 + 2 * x9
                        if opt is None or obj < opt:
                            opt = obj
print("   optimal value of the original model by enumeration:", opt)

print("=" * 100)
print("SEED 2000233967891 (profile parallel, --columns, six values drawn)")
rows1 = [
    {0: -2.0, 4: 1.0, 5: -1.0, 6: -2.0},
    {0: -2.0, 4: 1.0},
    {0: 2.0, 1: -3.0, 2: 2.0, 4: -2.0},
    {1: 2.0, 2: -2.0, 4: -3.0, 9: 3.0},
    {1: 2.0, 2: -2.0, 3: -2.0, 4: 2.0},
    {1: -2.0, 2: 2.0, 4: 3.0, 7: 2.0, 8: 1.0},
]
model1 = (
    rows1,
    [-12.0, -12.0, 12.0, -inf, -inf, 4.0],
    [inf, -12.0, inf, -4.0, 4.0, inf],
    [-inf, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -8.5, -inf],
    [10.0, 0.0, 3.0, inf, 3.0, 1.0, 1.0, 1.0, 10.0, inf],
    [1, 1, 1, 0, 1, 1, 1, 1, 1, 1],
)
cost1 = [0.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0]
# State at the scaling (my instrumented build): x1 = -0 and x2 = 3 fixed and in the row; x4 and
# x9 live. round_side: scaled = -4 - (-6) = 2, floor(2 / 3) = 0, moved (|0 * 3 - 2| > 1e-6).
fixed = {1: -0.0, 2: 3.0}
scaled, side, saved = tighten(
    "row 3: 2 x1 - 2 x2 - 3 x4 + 3 x9 <= -4",
    rows1[3],
    -4.0,
    fixed,
    {4, 9},
    3,
    moved=True,
    new_integer=0.0,
)
assert saved == -(2.0**-53)
entries = {4: scaled[4]}
a = scaled[9]
print("   saved row: %g * x4 (+ %g * x9) <= %s" % (entries[4], a, saved.hex()))
# Later records: alias x4 = 2 * x0 - 12 (doubleton, row 0), then x0 = 6 fixed: x4 is the
# constant 2 * 6 - 12 with offset parts 2 * 6 + 12 = 24.
x0 = 6.0
x4 = 2.0 * x0 + -12.0
maps = {4: (None, 0.0, 2.0 * 6.0 + -12.0)}
parts = {4: 2.0 * 6.0 + 12.0}
limit, rounding, value = undo(saved, entries, {4: x4}, a)
print("-- the one point (the reduced model is empty): x0 = 6, x4 =", x4)
print(
    "   UNDO  : limit",
    show(limit),
    "band",
    rounding.hex(),
    "-> floor =",
    value,
)
anchor_side, coef, climit, crounding, cvalue, terms = check(
    saved, entries, maps, parts, a, {}
)
print(
    "   CHECK : anchor x9 <= %s, limit %s, terms %g, band %s (%g) -> floor = %d"
    % (
        anchor_side.hex(),
        show(climit),
        terms,
        crounding.hex(),
        crounding,
        cvalue,
    )
)
exact_limit = (F(-4) - (F(2) * 0 + F(-2) * 3 + F(-3) * F(x4))) / 3
print(
    "   EXACT : original row 3 gives x9 <=",
    exact_limit,
    "-> largest integer",
    math.floor(exact_limit),
)
print("   reported difference |undo - check| / 1 =", abs(value - cvalue))
x = [6.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, value]
for label, pt in (
    ("engine", x),
    ("x9 + 1", x[:9] + [value + 1.0]),
    ("x9 + 2", x[:9] + [value + 2.0]),
):
    print(
        "   %s x9 = %g: feasible %s objective %s"
        % (label, pt[9], feasible(model1, pt), objective(cost1, pt))
    )
# Brute force. x9 costs nothing and is free downwards; x3 is continuous, costs nothing, free
# upwards and is in row 4 with a negative coefficient only: feasible whenever the rest is.
opt = None
for x0 in range(-40, 11):
    for x2 in range(0, 4):
        for x4 in range(0, 4):
            if -2 * x0 + x4 != -12:
                continue
            for x5 in (0, 1):
                for x6 in (0, 1):
                    if -2 * x0 + x4 - x5 - 2 * x6 < -12:
                        continue
                    if 2 * x0 + 2 * x2 - 2 * x4 < 12:
                        continue
                    for x7 in (0, 1):
                        for x8 in range(-8, 11):
                            if 2 * x2 + 3 * x4 + 2 * x7 + x8 < 4:
                                continue
                            obj = -3 * x7
                            if opt is None or obj < opt:
                                opt = obj
print("   optimal value of the original model by enumeration:", opt)
