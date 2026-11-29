# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The planted-class campaign: random models of the class under the judge.

Usage:
  campaign.py run <gprs_numeric> <seed> <count> <out dir> [--sets a,b]
                  [--knobs k1,k3=0.2,...] [--flags "<flag> ..."]
  campaign.py total <out dir> [<seed> ...]
  campaign.py show <seed> <index> [--knobs ...]
  campaign.py compare <out dir a> <out dir b>

run: <count> random small models of the class of the numerical defects
(tolerance-size offsets next to coefficients of unequal size, integer
columns, doubleton equations, singleton rows) through the engine in the
option sets (default: the set "default"; "all" for the standard sets of
the driver), each result judged by the exact judge (judge.py). Writes
<out dir>/seed_<seed>.json (the totals), seed_<seed>.wrong.tsv (one line
per wrong result) and seed_<seed>.verdicts.txt (one letter per model and
set: e exact, t tol, W wrong, n not judged), and prints the totals.
total: the totals of the stored seeds of a directory, summed.
show: the model of a seed and an index as a model file.
compare: the verdicts of the seeds that two directories both hold, model
by model and set by set: how many results go from one letter to another,
and every result that is right (e, t) in a and wrong (W) in b, by seed,
index and position of its set. The exit code is 1 when there is one.

The totals also hold the counters of the numerical repair that the driver
prints per result: the counters of numeric_stats_t of rules.hpp (line NS
of gprs_numeric, milestone M1) and the guards by name (line GC: what a
guard of a milestone refused; band_refused of M3). Per counter the
results in which it is not zero and its sum, the sum per option set, and
per knob the results of its models in which it is not zero.

The generator without a knob is the generator of the validity critique of
the repair design, draw by draw: seed 11 gives its 10,000 models. A knob
plants one more structure into a model with a probability (0.5 when only
the name is given), from a random stream of its own, so that the models
without the structure stay what they are:
  k1  a singleton or a propagation row with |a| from 1e-7 to 1e7 and a
      side at an integer value plus d, where d or |a| d is 0.1 to 3
      feasibility tolerances
  k2  a singleton or a redundant row with |a| up to 1e6 on a column that
      an alias then takes to an integer or a continuous root (scale 1e-3
      to 1e7, offset up to 1e8), or that heads a chain of free singleton
      columns
  k3  coefficients that cancel through doubleton equations and a third
      row up to k rounding units, k from 0 to 4096, in one and in two
      stages, in one and in two batches, binary and decimal
  k4  several takers on one row: crossing sides and an integer alias; a
      parallel pair and a probing gap; a rounded side and a drifting
      scale
  k5  sides, offsets and fixed terms from 1e8 to 1e12
  k6  a row that is parallel to an earlier row within 1e-9 and no
      multiple of it (the skew of gprs_fuzz --skew: one coefficient times
      1 + k 2^-38)
  k7  gaps spread over several rows, a bound from a row with a small
      coefficient, a contradiction inside an alias tree
  k8  bounds of 1e19 to 1e22 with costs: two terms that cancel in the
      objective, a bound from a row that holds the huge term

Kinds of a wrong result: point_off (a postsolved point off by more than
1e-6; point_off_le_1e-4, point_off_gt_1e-4), verdict_hard ("infeasible"
for a model that has a point with every row within 1e-6 and every bound
exact), verdict_soft (the other models whose relaxed reading has a
point), status_wrong, reduced_infeasible, reduced_unbounded, no_reading.
handed_*: a reduced model that is infeasible in exact terms, by what its
relaxed reading gives back.
"""

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact as X  # noqa: E402
import judge as J  # noqa: E402

INF = float("inf")
FEAS = 1e-6
COEF = [
    1.0,
    -1.0,
    2.0,
    -2.0,
    0.5,
    3.0,
    1e3,
    -1e3,
    1e4,
    1e-3,
    -1e-3,
    1e-4,
    1.0 / 3.0,
    8.0,
    1e6,
]
DS = [
    0.0,
    0.0,
    3e-7,
    -3e-7,
    6e-7,
    -6e-7,
    9e-7,
    -9e-7,
    1.2e-6,
    -1.2e-6,
    4e-7,
    -4e-7,
]
KNOBS = ("k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8")
NODE_LIMIT = 600


def gen(rng):
    """Return one model of the class and its anchor point.

    The generator of the validity critique: every draw as it was.
    """
    n = rng.choice([2, 3, 3, 4])
    m = rng.choice([1, 2, 2, 3])
    cols, anchor = [], []
    for j in range(n):
        is_int = rng.random() < 0.5
        lo = float(rng.choice([0, 0, 0, -1, 1, 2]))
        width = float(rng.choice([1, 1, 2, 5, 10, 1000]))
        hi = lo + width
        x = float(
            rng.choice([lo, hi, lo + rng.randint(0, int(min(width, 5)))])
        )
        if not is_int:
            if rng.random() < 0.3:
                d = rng.choice(DS)
                if rng.random() < 0.5:
                    lo = lo + d if lo + d <= x else lo
                else:
                    hi = hi + d if hi + d >= x else hi
            if rng.random() < 0.15:
                x = min(hi, max(lo, x + 0.5))
        cost = float(rng.choice([-1, 0, 0, 1]))
        cols.append((lo, hi, 1 if is_int else 0, cost))
        anchor.append(x)
    rows = []
    for i in range(m):
        k = rng.choice([1, 2, 2, 2, 3]) if n >= 3 else rng.choice([1, 2, 2])
        idx = rng.sample(range(n), min(k, n))
        ent = {j: rng.choice(COEF) for j in idx}
        act = sum(F(a) * F(anchor[j]) for j, a in ent.items())
        d = rng.choice(DS)
        if rng.random() < 0.4:
            d = d * abs(rng.choice(list(ent.values())))
        side = float(act + F(d))
        kind = rng.random()
        if kind < 0.45:
            rows.append((side, side, ent))
        elif kind < 0.72:
            rows.append((-INF, side, ent))
        else:
            rows.append((side, INF, ent))
    return {"cols": cols, "rows": rows}, anchor


# ---- the knobs: one planted structure each ----


def offset(rng):
    """Return a signed offset of 0.1 to 3 feasibility tolerances."""
    size = FEAS * 10.0 ** rng.uniform(-1.0, math.log10(3.0))
    return size if rng.random() < 0.5 else -size


def add_col(spec, anchor, lo, hi, is_int, cost, x):
    """Append a column with its anchor value; return its index."""
    spec["cols"].append(
        (float(lo), float(hi), 1 if is_int else 0, float(cost))
    )
    anchor.append(float(x))
    return len(anchor) - 1


def activity(ent, anchor):
    """Return the exact activity of the entries at the anchor."""
    return sum(F(a) * F(anchor[j]) for j, a in ent.items())


def add_row(spec, anchor, ent, kind, d=0.0):
    """Append a row whose side is the activity at the anchor plus d.

    kind: "=" an equation, "<" an upper side, ">" a lower side.
    """
    side = float(activity(ent, anchor) + F(d))
    if kind == "=":
        spec["rows"].append((side, side, dict(ent)))
    elif kind == "<":
        spec["rows"].append((-INF, side, dict(ent)))
    else:
        spec["rows"].append((side, INF, dict(ent)))
    return side


def plant_k1(rng, spec, anchor):
    """Plant a singleton or propagation row with |a| from 1e-7 to 1e7."""
    a = 10.0 ** rng.randint(-7, 7) * rng.choice([1.0, -1.0, 2.0, 3.0])
    v = rng.randint(0, 5)
    j = add_col(spec, anchor, 0, 10, True, rng.choice([-1, 0, 1]), v)
    d = offset(rng)
    if rng.random() < 0.5:
        d *= abs(a)
    ent = {j: a}
    kind = "singleton"
    if rng.random() < 0.5:
        kind = "propagation"
        at = rng.choice([0.0, 1.0])
        k = add_col(spec, anchor, 0, 1, False, rng.choice([-1, 0, 1]), at)
        ent[k] = rng.choice(COEF)
    add_row(spec, anchor, ent, rng.choice("<>="), d)
    return kind


def plant_k2(rng, spec, anchor):
    """Plant a row with a gain on a column, then an alias or a chain."""
    a = 10.0 ** rng.randint(0, 6)
    v = rng.randint(1, 5)
    way = rng.random()
    scale, integer, value = 1.0, False, 0.0
    if way < 0.75:
        scale = 10.0 ** rng.randint(-3, 7) * rng.choice([1.0, 0.5, 2.0, 3.0])
        integer = rng.random() < 0.5
        if rng.random() < 0.3:
            # an offset of up to 1e8 next to the value of the column
            value = float(rng.randint(1, 10**8)) / scale
            value = float(round(value)) if integer else value
        else:
            value = float(rng.randint(0, 5))
    # The bound that the row gives the column: its value plus an offset in
    # the units of the row, of the column or, for an integer root, of the
    # root (the root is then bounded by an integer plus the offset).
    d = offset(rng) * rng.choice([a, a, 1.0])
    if integer:
        d = offset(rng) * a * scale
    # room for the next values of the root
    room = float(round(10 + 3 * scale))
    if rng.random() < 0.7:
        c = add_col(spec, anchor, v - room, v + room, False, 0, v)
        add_row(spec, anchor, {c: a}, ">", d)
        kind = "singleton"
    else:
        # redundant on the lower bound of the column, within the offset
        c = add_col(spec, anchor, v, v + 100 * room, False, 0, v)
        z = add_col(spec, anchor, 0, 1, False, 0, 0)
        add_row(spec, anchor, {z: 1.0, c: a}, ">", -abs(d))
        kind = "redundant"
    if way < 0.75:
        cost = rng.choice([-1, 1, 1])
        reach = max(10.0, 2 * abs(value) + 10)
        p = add_col(spec, anchor, -reach, reach, integer, cost, value)
        # c - scale p = offset, which is what the anchor gives
        add_row(spec, anchor, {c: 1.0, p: -scale}, "=")
        return kind + ("_integer_root" if integer else "_continuous_root")
    # a chain of free singleton columns behind c, each bound of a link
    # inside the band of the implied-bound test
    links = rng.randint(1, 4)
    gap = 1.9e-7 * rng.choice([0.5, 1.0, 1.0])
    prev, total = c, 10.0
    for k in range(links):
        value = total - anchor[prev]
        if k % 2 == 0:
            lo, hi = -INF, value - (links - k) * gap
        else:
            lo, hi = value + (links - k) * gap, INF
        nxt = add_col(spec, anchor, lo, hi, False, rng.choice([-1, 1]), value)
        w = add_col(spec, anchor, 0, 1, False, rng.choice([-1, 0, 1]), 0)
        add_row(spec, anchor, {prev: 1.0, nxt: 1.0, w: 1.0}, "=")
        prev = nxt
    return kind + "_chain"


def plant_k3(rng, spec, anchor):
    """Plant coefficients that cancel through doubleton equations."""
    units = rng.choice([0, 0, 1, 2, 4, 7, 16, 68, 256, 4096])
    m = rng.choice([1.0, 49.0, 3.0, 0.5, 1e3])
    stages = rng.choice([1, 2])
    batches = rng.choice([1, 1, 2]) if stages == 2 else 1
    decimal = rng.random() < 0.3
    e = (1e-5 if decimal else 2.0**-17) if stages == 2 else 0.0
    v0 = float(rng.choice([-3, -2, -1, 0]))
    x0 = add_col(spec, anchor, -3, 0, True, 1, v0)
    x1 = add_col(spec, anchor, -3 / m, 3 / m, False, 0, v0 / m)
    # The equations have the side 0 whatever the division rounds to, and
    # the side of the third row is its activity at x1 = x0 / m exactly.
    spec["rows"].append((0.0, 0.0, {x0: 1.0, x1: -m}))
    third = {x0: -1.0 - e, x1: m * (1.0 + units * 2.0**-52)}
    side = F(third[x0]) * F(v0) + F(third[x1]) * F(v0) / F(m)
    if stages == 2:
        x2 = add_col(spec, anchor, -3, 0, True, 0, v0)
        second = {x0: 1.0, x2: -1.0}
        if batches == 2:
            # q is fixed only after the first substitution has made its
            # row a singleton row: the second equation is a doubleton
            # equation one round later
            q = add_col(spec, anchor, 0, 1, False, 0, 0)
            spec["rows"].append((-INF, 0.0, {x0: 1.0, x1: -m, q: 1.0}))
            second[q] = 1.0
        spec["rows"].append((0.0, 0.0, second))
        third[x2] = e
        side += F(e) * F(v0)
    b3 = add_col(spec, anchor, 0, 1, True, 0, rng.choice([0, 1]))
    b4 = add_col(spec, anchor, 0, 1, True, 0, rng.choice([0, 1]))
    third[b3] = -2.0
    third[b4] = 2.0
    side = float(side - 2 * F(anchor[b3]) + 2 * F(anchor[b4]))
    if rng.random() < 0.67:
        spec["rows"].append((side, side, third))
    else:
        spec["rows"].append((-INF, side, third))
    return "units_%d_stages_%d_batches_%d%s" % (
        units,
        stages,
        batches,
        # one stage has no coefficient that the choice changes
        "_decimal" if decimal and stages == 2 else "",
    )


def plant_k4(rng, spec, anchor):
    """Plant a row that several rules take a tolerance from."""
    d1, d2 = abs(offset(rng)), abs(offset(rng))
    way = rng.randint(0, 2)
    if way == 0:
        # crossing sides (the start step closes them) and an integer alias
        # edge that rounds the side
        a = rng.choice([1000.0, 1e4, 8.0])
        x = add_col(spec, anchor, 0, 10, True, 1, 1)
        y = add_col(spec, anchor, 0, 10, True, 0, 0)
        side = float(F(a) + F(d2))
        spec["rows"].append((float(F(side) + F(d1)), side, {x: a, y: -a}))
        return "crossing_integer_alias"
    if way == 1:
        # two parallel rows that cross by d1, and a probing row with a gap
        # of d2 at a bound
        p = add_col(spec, anchor, 0, 1, True, rng.choice([0, 1]), 0)
        x1 = add_col(
            spec, anchor, 0, float(F(1) - F(d2)), False, rng.choice([0, 1]), 1
        )
        x2 = add_col(spec, anchor, 0, 1, False, rng.choice([0, 1]), 1)
        ent = {p: 2.0, x1: 1.0, x2: 1.0}
        spec["rows"].append((2.0, 2.0, dict(ent)))
        spec["rows"].append((float(F(2) + F(d1)), INF, dict(ent)))
        return "parallel_probing"
    # a side that row tightening rounds and a scale that drifts
    x = add_col(spec, anchor, 0, 100, True, 1, 0)
    y = add_col(spec, anchor, 0, 100, True, 1, 50)
    spec["rows"].append(
        (float(F(100) + F(d1)), INF, {x: float(F(1) - F(d2) / 1000), y: 2.0})
    )
    spec["rows"].append((-INF, 150.0, {x: 1.0, y: 2.0}))
    return "tightening_drift"


def plant_k5(rng, spec, anchor):
    """Plant a side, an offset or a fixed term of 1e8 to 1e12."""
    size = 10.0 ** rng.uniform(8, 12)
    way = rng.randint(0, 2)
    if way == 0 and spec["rows"]:
        # a fixed column whose term leaves the sides of a row of the model
        i = rng.randrange(len(spec["rows"]))
        lo, hi, ent = spec["rows"][i]
        b = rng.choice([1.0, 3.0, 1e3, 1.0 / 3.0])
        value = float(round(size / b))
        f = add_col(spec, anchor, value, value, rng.random() < 0.5, 0, value)
        term = F(b) * F(value)
        ent = dict(ent)
        ent[f] = b
        new_lo = lo if lo == -INF else float(F(lo) + term)
        new_hi = hi if hi == INF else float(F(hi) + term)
        spec["rows"][i] = (new_lo, new_hi, ent)
        return "fixed_term"
    if way == 1:
        # an alias with an offset of that size into a row with small sides
        v = rng.randint(0, 5)
        c = add_col(
            spec, anchor, -2 * size, 2 * size, False, 0, v + round(size)
        )
        p = add_col(
            spec, anchor, 0, 10, rng.random() < 0.5, rng.choice([-1, 1]), v
        )
        add_row(spec, anchor, {c: 1.0, p: -1.0}, "=")
        w = add_col(spec, anchor, 0, 1, False, 0, 0)
        add_row(
            spec,
            anchor,
            {c: 1.0, w: rng.choice(COEF)},
            rng.choice("<>"),
            offset(rng),
        )
        return "alias_offset"
    # a row whose sides are of that size
    v = rng.randint(0, 5)
    a = rng.choice([1.0, 3.0, 1e3])
    x = add_col(
        spec, anchor, 0, 10, rng.random() < 0.5, rng.choice([-1, 1]), v
    )
    y = add_col(spec, anchor, 0, 2 * size, False, 0, float(round(size)))
    add_row(spec, anchor, {x: a, y: 1.0}, rng.choice("<>="), offset(rng))
    add_row(spec, anchor, {y: 1.0}, "=")
    return "large_side"


def plant_k6(rng, spec, anchor):
    """Plant a row that is parallel to another within 1e-9, no multiple."""
    rows = [i for i, r in enumerate(spec["rows"]) if len(r[2]) >= 2]
    if not rows:
        x = add_col(
            spec, anchor, 0, 5, True, rng.choice([-1, 1]), rng.randint(0, 5)
        )
        y = add_col(
            spec,
            anchor,
            0,
            5,
            False,
            rng.choice([-1, 0, 1]),
            rng.randint(0, 5),
        )
        add_row(
            spec,
            anchor,
            {x: rng.choice(COEF), y: rng.choice(COEF)},
            rng.choice("<>="),
        )
        rows = [len(spec["rows"]) - 1]
    lo, hi, ent = spec["rows"][rng.choice(rows)]
    factor = rng.choice([1.0, 2.0, 0.5, 3.0, 1e3, -1.0])
    skewed = rng.choice(sorted(ent))
    steps = rng.randint(1, 4)
    new = {j: a * factor for j, a in ent.items()}
    new[skewed] = new[skewed] * (1.0 + steps * 2.0**-38)
    add_row(
        spec,
        anchor,
        new,
        rng.choice("<>="),
        rng.choice([0.0, 0.0, offset(rng)]),
    )
    return "skew_%d" % steps


def plant_k7(rng, spec, anchor):
    """Plant gaps over several rows, a small-row bound or a chain."""
    way = rng.randint(0, 2)
    v = rng.randint(1, 3)
    if way == 0:
        # x = v + d1, y = v - d2, x - y = 0: every row within the tolerance
        # at one point, the three together are not
        d1, d2 = abs(offset(rng)), abs(offset(rng))
        x = add_col(spec, anchor, 0, 10, False, 1, v)
        y = add_col(spec, anchor, 0, 10, False, 1, v)
        add_row(spec, anchor, {x: 1.0}, "=", d1)
        add_row(spec, anchor, {y: 1.0}, "=", -d2)
        add_row(spec, anchor, {x: 1.0, y: -1.0}, "=")
        return "spread"
    if way == 1:
        # a bound from a row with a small coefficient, then a crossing
        a = 10.0 ** rng.randint(-5, -2)
        x = add_col(spec, anchor, 0, 10, False, 1, v)
        add_row(spec, anchor, {x: a}, ">")
        add_row(
            spec,
            anchor,
            {x: 1.0},
            "<",
            -abs(offset(rng)) * rng.choice([1, 100, 1000]),
        )
        return "small_row_bound"
    # a - g r = 0; r - c = 0; g c - e = 0 with c >= d and r <= 0
    g = 10.0 ** rng.randint(2, 5)
    d = abs(offset(rng))
    a = add_col(spec, anchor, -10 * g, 10 * g, False, 0, 0)
    r = add_col(spec, anchor, -1, 0, False, 0, 0)
    c = add_col(spec, anchor, d, 1, False, 0, 0)
    e = add_col(spec, anchor, -g, g, False, 0, 0)
    spec["rows"].append((0.0, 0.0, {a: 1.0, r: -g}))
    spec["rows"].append((0.0, 0.0, {r: 1.0, c: -1.0}))
    spec["rows"].append((0.0, 0.0, {c: g, e: -1.0}))
    return "alias_tree"


def plant_k8(rng, spec, anchor):
    """Plant bounds of 1e19 to 1e22 with costs."""
    huge = rng.choice([3e19, 1e20, 2e20, 1e21, 8e21, 1e22])
    cost = float(rng.choice([1, 2, 3]))
    if rng.random() < 0.5:
        # two columns without a row whose terms cancel at their bounds:
        # the offset of the reduced model is a small number next to them
        integer = rng.random() < 0.5
        add_col(spec, anchor, -huge, 5, integer, cost, -huge)
        add_col(spec, anchor, -2 * huge, -huge, integer, -cost, -huge)
        return "cancelling_terms"
    # Two rows give a continuous column with a huge lower bound an upper
    # bound, and the cost pushes the column against it. In the row that
    # binds, the term of the column at its huge bound is 1e19 to 1e20:
    # finite for the engine, and the largest of the activity that the
    # bound comes from (the model of campaign seed 1000052005627, with
    # other numbers: 3/8 s h + 2 s y <= s, -8 h + 192 y >= -128).
    huge = rng.choice([1e22, 3e22, 8e22])
    c1 = rng.choice([3.0, 1.0, 5.0]) / 8
    low = math.ceil(math.log2(1e19 / (c1 * huge)))
    high = math.floor(math.log2(9.9e19 / (c1 * huge)))
    s = 2.0 ** rng.randint(low, high)
    cost = float(rng.choice([1, 3, 8, 24]))
    h = add_col(spec, anchor, -huge, 8e15, False, -cost / 8, 0)
    y = add_col(spec, anchor, 0, 2, True, rng.choice([0, 0, 1]), 0)
    binding = {h: c1 * s, y: rng.choice([2.0, 1.0, 3.0]) * s}
    spec["rows"].append((-INF, rng.choice([1.0, 2.0, 3.0]) * s, binding))
    other = {h: -8.0, y: 64.0 * rng.choice([1, 2, 3])}
    spec["rows"].append((-64.0 * rng.choice([2, 4, 8]), INF, other))
    return "row_bound"


PLANT = {
    "k1": plant_k1,
    "k2": plant_k2,
    "k3": plant_k3,
    "k4": plant_k4,
    "k5": plant_k5,
    "k6": plant_k6,
    "k7": plant_k7,
    "k8": plant_k8,
}


def parse_knobs(text):
    """Return the probability of each knob named in the text."""
    knobs = {}
    for item in filter(None, (text or "").split(",")):
        name, _, value = item.partition("=")
        if name not in KNOBS:
            sys.exit("no knob %s (%s)" % (name, ", ".join(KNOBS)))
        knobs[name] = float(value) if value else 0.5
    return knobs


def fr(v):
    """Return a number of a model as an exact Fraction, None for infinity."""
    if v is None or v in (INF, -INF):
        return None
    return F(float(v))


def build(spec):
    """Return the exact model of a drawn model."""
    cols = [[fr(c[0]), fr(c[1]), bool(c[2]), fr(c[3])] for c in spec["cols"]]
    rows = [
        [{j: fr(a) for j, a in r[2].items()}, fr(r[0]), fr(r[1])]
        for r in spec["rows"]
    ]
    return {"cols": cols, "rows": rows, "offset": F(0)}


def models(seed, count, knobs):
    """Yield (spec, model, exact outcome, planted kinds) of the seed.

    A model whose exact solve ends on the node limit is left out, as in
    the validity critique; the index of a model counts those that stay.
    """
    rng = random.Random(seed)
    draw = 0
    found = 0
    while found < count:
        spec, anchor = gen(rng)
        planted = []
        if knobs:
            # a stream of its own per draw: the models without a planted
            # structure are those of the generator without a knob
            own = random.Random(seed * 1000003 + draw)
            for name in KNOBS:
                if name in knobs and own.random() < knobs[name]:
                    planted.append(name + ":" + PLANT[name](own, spec, anchor))
        draw += 1
        m = build(spec)
        base = X.solve(m, node_limit=NODE_LIMIT)
        if base[0] == "limit":
            continue
        found += 1
        yield spec, m, base, planted


def classify(why):
    """Return the kinds of a wrong result from its reasons."""
    kinds = set()
    for w in why:
        if w.startswith("a postsolved point"):
            kinds.add("point_off")
        elif "infeasible in exact terms, but the model relaxed" in w:
            kinds.add("verdict_within_tol")
        elif "for a model with" in w:
            kinds.add("status_wrong")
        elif "reduced model infeasible" in w:
            kinds.add("reduced_infeasible")
        elif "no reading within" in w:
            kinds.add("no_reading")
        elif "reduced model unbounded" in w:
            kinds.add("reduced_unbounded")
        else:
            kinds.add("other")
    return sorted(kinds)


def rows_only(m):
    """Return the model with every side moved outward by the tolerance."""
    r = X.copy_model(m)
    for row in r["rows"]:
        if row[1] is not None:
            row[1] -= J.TOL
        if row[2] is not None:
            row[2] += J.TOL
    return r


def run_seed(driver, seed, count, sets, knobs, flags):
    """Judge the models of a seed; return the totals and the wrong results."""
    specs, exact_models, bases, plants = [], [], [], []
    for spec, m, base, planted in models(seed, count, knobs):
        specs.append(spec)
        exact_models.append(m)
        bases.append(base)
        plants.append(planted)
    rels = [
        X.solve(X.relaxed(m, J.TOL), node_limit=NODE_LIMIT)
        for m in exact_models
    ]
    ros = [None] * len(exact_models)

    def ro(k):
        if ros[k] is None:
            ros[k] = X.solve(
                rows_only(exact_models[k]), node_limit=NODE_LIMIT
            )[0]
        return ros[k]

    tight = ("skipped",)
    tally, kinds = Counter(), Counter()
    # Per counter of the numerical repair: results in which it is not zero,
    # and its sum, also per option set. The NS lines of the driver give the
    # counters of numeric_stats_t (judge.NUMERIC), the GC lines the guards
    # by name (band_refused); an older driver prints neither.
    guard_results, guard_sums = Counter(), Counter()
    guards_by_set = {}
    by_knob = {name: Counter() for name in knobs}
    wrong = []
    verdicts = [""] * len(exact_models)
    lines = []
    for k, m in enumerate(exact_models):
        lines += X.write_tagged("m%d" % k, m) + ["E"]
    first = J.parse(J.run(driver, lines, sets, flags=flags))
    lines = []
    for k, m in enumerate(exact_models):
        lines += X.write_tagged("m%d" % k, m)
        for res in first.get("m%d" % k) or []:
            res["points"] = []
            if res["model"] is None:
                continue
            res["red_solved"] = X.solve(res["model"], node_limit=NODE_LIMIT)
            res["points"] = J.test_points(
                res["model"], res["red_solved"], NODE_LIMIT
            )
            for _, z in res["points"]:
                lines.append(
                    "Q %s %s" % (res["set"], " ".join(X.hexf(v) for v in z))
                )
            res["probe"] = None
            if res["red_solved"][0] == "infeasible":
                pr = X.solve(
                    X.relaxed(res["model"], J.TOL), node_limit=NODE_LIMIT
                )
                res["probe"] = pr
                if pr[0] == "optimal" and len(res["model"]["cols"]) > 0:
                    lines.append(
                        "Q %s %s"
                        % (res["set"], " ".join(X.hexf(v) for v in pr[2]))
                    )
        if bases[k][0] == "optimal":
            lines.append(
                "P " + " ".join(X.hexf(F(float(v))) for v in bases[k][2])
            )
        lines.append("E")
    second = J.parse(J.run(driver, lines, sets, flags=flags))
    for k, m in enumerate(exact_models):
        crush = []
        if bases[k][0] == "optimal":
            crush = [
                ("exact optimal point", [F(float(v)) for v in bases[k][2]])
            ]
        b1 = first.get("m%d" % k) or []
        b2 = second.get("m%d" % k) or []
        if not b1:
            tally["not_well_formed"] += 1
            verdicts[k] += "n"
        for r1, r2 in zip(b1, b2):
            counters = dict(zip(J.NUMERIC, r1.get("numeric") or []))
            counters.update(r1.get("guards", {}))
            for name, value in counters.items():
                guard_results[name] += value > 0
                guard_sums[name] += value
                per_set = guards_by_set.setdefault(r1["set"], Counter())
                per_set[name] += value
                if value > 0:
                    for item in plants[k]:
                        by_knob[item.split(":")[0]]["guard:" + name] += 1
            r2["red_solved"] = r1.get("red_solved")
            r2["points"] = r1["points"]
            r2["crush_points"] = crush
            if r1.get("probe") is not None:
                pr = r1["probe"]
                reading = (
                    "rows"
                    if ro(k) == "optimal"
                    else ("all" if rels[k][0] == "optimal" else "none")
                )
                if pr[0] == "infeasible":
                    handed = "deferred_infeasible_reading_" + reading
                elif pr[0] == "optimal":
                    if (
                        len(r1["model"]["cols"]) > 0
                        and len(r2["ps"]) == len(r1["points"]) + 1
                    ):
                        xp = r2["ps"].pop()
                        rv, _, cv, _, _ = X.violations(m, xp)
                        worst = max(rv, cv)
                    else:
                        worst = F(0)
                    handed = (
                        "handed_probe_ok"
                        if worst <= 2 * J.TOL
                        else (
                            "handed_probe_off_gt_2e-6"
                            if worst <= F(1, 10**4)
                            else "handed_probe_off_gt_1e-4"
                        )
                    )
                else:
                    # A probe that the exact solver did not finish, or an
                    # unbounded one: counted under its outcome, and printed
                    # by total as "handed_probe_not_solved".
                    handed = "probe_" + str(pr[0])
                tally[handed] += 1
            o, why_exact, why_wrong = J.judge_result(
                m, bases[k], rels[k], tight, r2
            )
            if o.get("note"):
                tally["not_judged"] += 1
                verdicts[k] += "n"
                continue
            v = "WRONG" if why_wrong else ("tol" if why_exact else "exact")
            tally[v] += 1
            verdicts[k] += {"WRONG": "W", "tol": "t", "exact": "e"}[v]
            for item in plants[k]:
                by_knob[item.split(":")[0]][v] += 1
            if v != "WRONG":
                continue
            ks = classify(why_wrong)
            if "verdict_within_tol" in ks:
                ks = [x for x in ks if x != "verdict_within_tol"] + [
                    "verdict_hard" if ro(k) == "optimal" else "verdict_soft"
                ]
            if "point_off" in ks:
                w = max(
                    o["worst_row_violation"][0], o["worst_bound_violation"][0]
                )
                ks.append(
                    "point_off_gt_1e-4" if w > 1e-4 else "point_off_le_1e-4"
                )
            for kk in ks:
                kinds[kk] += 1
                for item in plants[k]:
                    by_knob[item.split(":")[0]]["kind:" + kk] += 1
            row = o.get("worst_row_violation", [None])[0]
            bound = o.get("worst_bound_violation", [None])[0]
            wrong.append(
                [
                    k,
                    r2["set"],
                    "+".join(ks),
                    r2["status"],
                    "-" if row is None else "%.6g" % row,
                    "-" if bound is None else "%.6g" % bound,
                    ",".join(plants[k]) or "-",
                ]
            )
    planted = Counter()
    for items in plants:
        for item in items:
            planted[item.split(":")[0]] += 1
    return (
        {
            "seed": seed,
            "count": len(exact_models),
            "sets": sets or "all",
            "knobs": knobs,
            "flags": list(flags),
            "tally": dict(tally),
            "kinds": dict(kinds),
            "planted": dict(planted),
            "by_knob": {k: dict(v) for k, v in by_knob.items()},
            "guards": {
                name: [guard_results[name], guard_sums[name]]
                for name in guard_names(guard_sums)
            },
            "guards_by_set": {k: dict(v) for k, v in guards_by_set.items()},
        },
        wrong,
        verdicts,
    )


ORDER = [
    "exact",
    "tol",
    "WRONG",
    "not_judged",
    "not_well_formed",
    "handed_probe_ok",
    "handed_probe_off_gt_2e-6",
    "handed_probe_off_gt_1e-4",
    "deferred_infeasible_reading_rows",
    "deferred_infeasible_reading_all",
    "deferred_infeasible_reading_none",
]
KIND_ORDER = [
    "point_off",
    "point_off_le_1e-4",
    "point_off_gt_1e-4",
    "verdict_hard",
    "verdict_soft",
    "status_wrong",
    "reduced_infeasible",
    "reduced_unbounded",
    "no_reading",
    "other",
]


def guard_names(names, prefix=""):
    """Return the counters of the repair among the names, in one order.

    The counters of numeric_stats_t in the order of the struct, then the
    other guards by name; with a prefix, the names that start with it.
    """
    found = {n for n in names if n.startswith(prefix)}
    first = [prefix + n for n in J.NUMERIC if prefix + n in found]
    return first + sorted(found - set(first))


def guard_pair(item, name):
    """Return (results with one, sum) of a counter in the totals of a seed.

    The totals hold the pair; those that the campaign of milestone M3 wrote
    hold the sum under "guards" and the results under "guard_results".
    """
    value = item.get("guards", {}).get(name, [0, 0])
    if isinstance(value, list):
        return value
    return [item.get("guard_results", {}).get(name, 0), value]


def totals_text(items):
    """Return the table of the totals of one seed or of several."""
    lines = []
    head = ["seed", "models"] + ORDER + KIND_ORDER
    lines.append("\t".join(head))
    total = Counter()
    for item in items:
        row = [str(item["seed"]), str(item["count"])]
        row += [str(item["tally"].get(k, 0)) for k in ORDER]
        row += [str(item["kinds"].get(k, 0)) for k in KIND_ORDER]
        lines.append("\t".join(row))
        total["count"] += item["count"]
        for k in ORDER:
            total[k] += item["tally"].get(k, 0)
        for k in KIND_ORDER:
            total[k] += item["kinds"].get(k, 0)
    if len(items) > 1:
        row = ["all", str(total["count"])]
        row += [str(total[k]) for k in ORDER + KIND_ORDER]
        lines.append("\t".join(row))
    knobs = sorted({k for item in items for k in item.get("planted", {})})
    for name in knobs:
        models_with = sum(
            item.get("planted", {}).get(name, 0) for item in items
        )
        # Per knob and guard the results in which the guard is not zero. The
        # totals that the campaign of milestone M3 wrote (they hold
        # "guard_results") have the sum of the guard there instead: it is
        # printed as what it is.
        counts, fired = Counter(), Counter()
        for item in items:
            for key, value in item.get("by_knob", {}).get(name, {}).items():
                if key.startswith("guard:") and "guard_results" in item:
                    fired[key] += value
                else:
                    counts[key] += value
        parts = ["%s %d" % (k, counts[k]) for k in ORDER[:3]]
        parts += [
            "%s %d" % (k, counts["kind:" + k])
            for k in KIND_ORDER
            if counts["kind:" + k]
        ]
        parts += [
            "%s in %d" % (k[6:], counts[k])
            for k in guard_names(counts, "guard:")
            if counts[k]
        ]
        parts += [
            "%s fired %d" % (k[6:], fired[k])
            for k in guard_names(fired, "guard:")
            if fired[k]
        ]
        lines.append(
            "knob %s: planted in %d models; results of those models: %s"
            % (name, models_with, ", ".join(parts))
        )
    # An infeasible reduced model whose relaxed reading the exact solver does
    # not decide is in the tally under "probe_<outcome>" (limit, unbounded);
    # the totals that the campaign of milestone M3 wrote have it under
    # "handed_probe_not_solved". One line for both.
    unsolved = Counter()
    for item in items:
        for key, value in item["tally"].items():
            if key == "handed_probe_not_solved" or key.startswith("probe_"):
                unsolved[key] += value
    if unsolved:
        outcomes = ", ".join(
            "%s %d" % (k[6:], unsolved[k])
            for k in sorted(unsolved)
            if k.startswith("probe_")
        )
        lines.append(
            "handed_probe_not_solved: %d (an infeasible reduced model whose "
            "reading relaxed by 1e-6 the exact solver does not decide%s)"
            % (sum(unsolved.values()), "; " + outcomes if outcomes else "")
        )
    names = guard_names({g for item in items for g in item.get("guards", {})})
    if names:
        pairs = {
            name: [guard_pair(item, name) for item in items] for name in names
        }
        lines.append(
            "counters of the numerical repair, sum (results with one): "
            + ", ".join(
                "%s %d (%d)"
                % (
                    name,
                    sum(q[1] for q in pairs[name]),
                    sum(q[0] for q in pairs[name]),
                )
                for name in names
            )
        )
    for name in names:
        per_set = Counter()
        for item in items:
            for s, counts in item.get("guards_by_set", {}).items():
                per_set[s] += counts.get(name, 0)
        if not per_set:
            continue
        lines.append(
            "guard %s: fired %d times in %d results; per set: %s"
            % (
                name,
                sum(q[1] for q in pairs[name]),
                sum(q[0] for q in pairs[name]),
                ", ".join("%s %d" % (s, per_set[s]) for s in sorted(per_set)),
            )
        )
    return lines


def read_verdicts(path):
    """Return the verdict letters of a seed, one word per model."""
    words = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            words += line.split() if " " in line else list(line)
    return words


def compare(a, b):
    """Print the changes of the verdicts from directory a to b."""
    names = sorted(
        f
        for f in os.listdir(a)
        if f.endswith(".verdicts.txt") and os.path.exists(os.path.join(b, f))
    )
    moves, lost, models, results = Counter(), [], 0, 0
    for name in names:
        seed = name.split(".")[0]
        va = read_verdicts(os.path.join(a, name))
        vb = read_verdicts(os.path.join(b, name))
        if len(va) != len(vb):
            sys.exit("%s: %d and %d models" % (name, len(va), len(vb)))
        for k, (wa, wb) in enumerate(zip(va, vb)):
            if len(wa) != len(wb):
                sys.exit("%s model %d: %s and %s" % (name, k, wa, wb))
            models += 1
            for s, (x, y) in enumerate(zip(wa, wb)):
                results += 1
                if x != y:
                    moves[x + "->" + y] += 1
                    if x in "et" and y == "W":
                        lost.append("%s model %d set %d: %s" % (seed, k, s, x))
    print(
        "%d seeds, %d models, %d results; changed: %s"
        % (
            len(names),
            models,
            results,
            ", ".join("%s %d" % (k, moves[k]) for k in sorted(moves))
            or "none",
        )
    )
    print("right in a and wrong in b: %d" % len(lost))
    for line in lost[:200]:
        print("  " + line)
    return 1 if lost else 0


def model_file(spec, name):
    """Return a drawn model as the lines of a model file."""

    def text(v):
        return "inf" if v == INF else "-inf" if v == -INF else repr(float(v))

    lines = ["M %s %d %d 0.0" % (name, len(spec["cols"]), len(spec["rows"]))]
    for lo, hi, is_int, cost in spec["cols"]:
        lines.append(
            "C %s %s %d %s" % (text(lo), text(hi), is_int, text(cost))
        )
    for lo, hi, ent in spec["rows"]:
        items = " ".join(
            "%d %s" % (j, text(a)) for j, a in sorted(ent.items())
        )
        lines.append("R %s %s %d %s" % (text(lo), text(hi), len(ent), items))
    return lines


def main():
    """Run the command and return the exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("driver")
    p.add_argument("seed", type=int)
    p.add_argument("count", type=int)
    p.add_argument("out")
    p.add_argument("--sets", default="default")
    p.add_argument("--knobs", default="")
    p.add_argument("--flags", default="")
    p = sub.add_parser("total")
    p.add_argument("out")
    p.add_argument("seeds", nargs="*", type=int)
    p = sub.add_parser("show")
    p.add_argument("seed", type=int)
    p.add_argument("index", type=int)
    p.add_argument("--knobs", default="")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    args = parser.parse_args()
    if args.command == "compare":
        return compare(args.a, args.b)
    if args.command == "show":
        knobs = parse_knobs(args.knobs)
        for k, (spec, _, base, planted) in enumerate(
            models(args.seed, args.index + 1, knobs)
        ):
            if k == args.index:
                print("# id: planted seed %d #%d" % (args.seed, k))
                print("# class: planted")
                print(
                    "# note: exact %s; planted %s"
                    % (J.brief(base), ", ".join(planted) or "nothing")
                )
                name = "planted_%d_%d" % (args.seed, k)
                print("\n".join(model_file(spec, name)))
        return 0
    if args.command == "total":
        names = sorted(
            f
            for f in os.listdir(args.out)
            if f.startswith("seed_") and f.endswith(".json")
        )
        items = [json.load(open(os.path.join(args.out, f))) for f in names]
        if args.seeds:
            items = [i for i in items if i["seed"] in args.seeds]
        items.sort(key=lambda i: i["seed"])
        print("\n".join(totals_text(items)))
        return 0
    knobs = parse_knobs(args.knobs)
    sets = None if args.sets == "all" else args.sets
    item, wrong, verdicts = run_seed(
        args.driver, args.seed, args.count, sets, knobs, args.flags.split()
    )
    os.makedirs(args.out, exist_ok=True)
    prefix = os.path.join(args.out, "seed_%d" % args.seed)
    with open(prefix + ".json", "w") as f:
        json.dump(item, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(prefix + ".wrong.tsv", "w") as f:
        f.write("index\tset\tkinds\tstatus\tworst row\tworst bound\tplanted\n")
        for row in wrong:
            f.write("\t".join(str(v) for v in row) + "\n")
    with open(prefix + ".verdicts.txt", "w") as f:
        # 100 models per line; with several sets the letters of a model
        # are one word
        joint = "" if all(len(v) == 1 for v in verdicts) else " "
        for at in range(0, len(verdicts), 100):
            f.write(joint.join(verdicts[at : at + 100]) + "\n")
    print("\n".join(totals_text([item])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
