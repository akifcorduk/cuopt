# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""20 models of each knob: what was planted, and whether it is the class the knob names.

knob_look.py <tools/numeric dir> <seed> [count]
Per knob (probability 1): the label of each model, the planted columns and rows (those behind
the base model of the same draw), and a check of the property the knob's description names.
"""

import random
import sys
from fractions import Fraction as F

sys.path.insert(0, sys.argv[1])
import campaign as C  # noqa: E402

seed = int(sys.argv[2])
count = int(sys.argv[3]) if len(sys.argv) > 3 else 20
FEAS = F(1, 10**6)
INF = float("inf")


def sides(r):
    return [s for s in (r[0], r[1]) if s not in (INF, -INF)]


def near_integer_plus(d_candidates):
    return any(
        F(1, 10) * FEAS * F(999, 1000) <= abs(d) <= 3 * FEAS * F(1001, 1000)
        for d in d_candidates
    )


def check(name, label, spec, base_cols, base_rows):
    cols, rows = spec["cols"], spec["rows"]
    new_cols = list(range(base_cols, len(cols)))
    new_rows = rows[base_rows:]
    if name == "k1":
        r = new_rows[0]
        j = new_cols[0]
        a = r[2][j]
        ok_a = 1e-7 <= abs(a) <= 3e7
        # side = a v + (c at) + d with v, at integers: d or d / |a| is 0.1 to 3 feas
        ds = []
        for s in sides(r):
            for v in range(0, 6):
                for at in (0, 1):
                    rest = sum(F(c) * at for k, c in r[2].items() if k != j)
                    d = F(s) - F(a) * v - rest
                    ds += [d, d / abs(F(a))]
        return ok_a and near_integer_plus(ds) and cols[j][
            2
        ] == 1, "a %g, %d entries" % (a, len(r[2]))
    if name == "k2":
        gain = [
            r
            for r in new_rows
            if any(abs(a) >= 1 and k in new_cols for k, a in r[2].items())
            and len(r[2]) <= 2
            and r[0] != r[1]
        ]
        alias = [r for r in new_rows if len(r[2]) == 2 and r[0] == r[1]]
        chain = [r for r in new_rows if len(r[2]) == 3 and r[0] == r[1]]
        what = "gain rows %d alias rows %d chain rows %d" % (
            len(gain),
            len(alias),
            len(chain),
        )
        if label.endswith("_chain"):
            return len(gain) >= 1 and len(chain) >= 1, what
        r = alias[0]
        scale = max(abs(a) for a in r[2].values())
        small = min(abs(a) for a in r[2].values())
        int_root = any(cols[k][2] == 1 for k in r[2])
        return (
            len(gain) >= 1
            and (label.endswith("integer_root") == int_root)
            and 1e-3 * 0.5 <= scale / small <= 3e7
            and abs(r[0]) <= 1.1e8
        ), what + " scale %g offset %g" % (scale / small, r[0])
    if name == "k3":
        # x0 - m x1 = 0 (and x0 - x2 = 0): the coefficient of x0 in the third row after both
        # substitutions, exactly, in units of 2^-52 of the first term
        x0, x1 = new_cols[0], new_cols[1]
        eq = new_rows[0]
        m = -F(eq[2][x1])
        third = new_rows[-1][2]
        left = F(third[x0]) + F(third[x1]) / m
        two = [r for r in new_rows[1:-1] if r[0] == r[1] == 0.0]
        if two:
            x2 = [
                k for k in two[0][2] if k not in (x0,) and two[0][2][k] == -1.0
            ][0]
            left += F(third[x2])
        units = left / F(2) ** -52
        want = int(label.split("_")[1])
        stages = int(label.split("_")[3])
        batches = int(label.split("_")[5])
        return (
            abs(units - want) <= F(1, 2) + want * F(1, 10**4)
            and (len(two) == 1) == (stages == 2)
            and (len(new_rows) == 2 + (stages == 2) + (batches == 2))
        ), "left over %s units of 2^-52 (label %d), m %s" % (
            float(units),
            want,
            float(m),
        )
    if name == "k4":
        if label == "crossing_integer_alias":
            r = new_rows[0]
            return r[0] > r[1] and r[0] - r[1] <= 3.1e-6 and all(
                cols[k][2] for k in r[2]
            ), "sides cross by %.3g" % (r[0] - r[1])
        if label == "parallel_probing":
            a, b = new_rows
            return a[2] == b[2] and 0 < b[0] - a[1] <= 3.1e-6 and cols[
                new_cols[1]
            ][1] < 1, "pair crosses by %.3g, gap %.3g" % (
                b[0] - a[1],
                1 - cols[new_cols[1]][1],
            )
        a, b = new_rows
        return 0 < a[0] - 100 <= 3.1e-6 and 0 < 1 - a[2][
            new_cols[0]
        ] <= 3.1e-9, "side 100 + %.3g, coefficient 1 - %.3g" % (
            a[0] - 100,
            1 - a[2][new_cols[0]],
        )
    if name == "k5":
        big = [
            abs(v) for r in rows for v in sides(r) if 0.9e8 <= abs(v) <= 2.1e12
        ]
        bigc = [
            abs(v)
            for c in cols
            for v in c[:2]
            if v not in (INF, -INF) and 0.9e8 <= abs(v) <= 4.1e12
        ]
        return bool(big or bigc), "sides %s bounds %s" % (
            ["%.3g" % v for v in big[:3]],
            ["%.3g" % v for v in bigc[:3]],
        )
    if name == "k6":
        new = new_rows[-1]
        best = None
        for r in rows[: len(rows) - 1]:
            if set(r[2]) != set(new[2]):
                continue
            ratios = [F(new[2][k]) / F(r[2][k]) for k in r[2]]
            spread = max(abs(q / ratios[0] - 1) for q in ratios)
            if best is None or spread < best:
                best = spread
        return best is not None and 0 < best <= F(
            1, 10**9
        ), "ratios differ by %.3g relative" % (
            float(best) if best is not None else -1
        )
    if name == "k7":
        if label == "spread":
            a, b, c = new_rows
            return 0 < (a[0] - b[0]) <= 6.1e-6 and c[0] == c[
                1
            ] == 0, "x - y = %.3g against 0" % (a[0] - b[0])
        if label == "small_row_bound":
            a, b = new_rows
            x = new_cols[0]
            return 1e-5 <= a[2][x] <= 1e-2 and b[1] < a[0] / a[2][
                x
            ], "coefficient %g, crossing %.3g" % (
                a[2][x],
                a[0] / a[2][x] - b[1],
            )
        return len(new_rows) == 3 and all(
            r[0] == r[1] == 0 for r in new_rows
        ) and 0 < cols[new_cols[2]][0] <= 3.1e-6, "c >= %.3g" % cols[
            new_cols[2]
        ][0]
    if name == "k8":
        huge = [
            abs(v)
            for k in new_cols
            for v in cols[k][:2]
            if v not in (INF, -INF) and abs(v) >= 1e19
        ]
        costs = [cols[k][3] for k in new_cols]
        return bool(huge) and max(huge) <= 1.61e23 and any(
            c != 0 for c in costs
        ), "bounds %s costs %s" % (["%.3g" % v for v in huge], costs)
    return None, ""


for name in C.KNOBS:
    knobs = {name: 1.0}
    rng = random.Random(seed)
    draw = 0
    shown = 0
    good = 0
    labels = {}
    while shown < count:
        spec, anchor = C.gen(rng)
        base_cols, base_rows = len(spec["cols"]), len(spec["rows"])
        base_spec = {"cols": list(spec["cols"]), "rows": list(spec["rows"])}
        own = random.Random(seed * 1000003 + draw)
        own.random()
        label = C.PLANT[name](own, spec, anchor)
        draw += 1
        ok, what = check(name, label, spec, base_cols, base_rows)
        # the base part is untouched (k5 fixed_term changes one row of it by design)
        kept = spec["cols"][:base_cols] == base_spec["cols"] and (
            spec["rows"][:base_rows] == base_spec["rows"]
            or label == "fixed_term"
        )
        shown += 1
        good += bool(ok) and kept
        labels[label.split("_units")[0]] = labels.get(label, 0) + 1
        print(
            "%s #%02d %-34s %s | %s%s"
            % (
                name,
                shown,
                label,
                "ok " if ok else "NOT",
                what,
                "" if kept else " | BASE CHANGED",
            )
        )
    print(
        "%s: %d of %d models have the property of the knob"
        % (name, good, count)
    )
    print()
