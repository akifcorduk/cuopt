# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Models where the low part of the offset matters, judged exactly with the reviewer's solver.

offset_attack.py <attack dir> <gprs_numeric>
Per model and option set (default, primal; each with offset_low returned and dropped): the
exact optimum of the model (myexact.py), the exact optimum of the reduced model with the offset
high + low, their difference; and the objective of the exact optimal point of the model against
that of its crushed point (exact, with the pair). The expected pair is stated by hand.
"""

import subprocess
import sys
from fractions import Fraction as F

sys.path.insert(0, sys.argv[1])
import myexact as E  # noqa: E402

driver = sys.argv[2]
INF = E.INF
M = {}
# name: (cols, rows, offset, pair by hand or None, note)
M["fixed_1e22_cost_7"] = (
    [
        (1e22, 1e22, 0, 7.0),
        (3.0, 3.0, 1, 5.0),
        (0.0, 4.0, 1, 1.0),
        (0.0, 4.0, 1, 2.0),
    ],
    [(2.0, INF, [(2, 1.0), (3, 1.0)])],
    0.0,
    "7 * 1e22 + 15 + 2: the product is no double",
)
M["fixed_3e19_small_terms"] = (
    [(-3e19, -3e19, 1, 3.0)]
    + [(float(k), float(k), 0, 0.1) for k in range(1, 41)]
    + [(0.0, 5.0, 1, 1.0)],
    [],
    0.0,
    "-9e19 + 0.1 * (1 + ... + 40): forty small terms next to one huge one",
)
M["fixed_1e21_200_terms"] = (
    [(1e21, 1e21, 0, 1.0)]
    + [(float(k) + 0.3, float(k) + 0.3, 0, 1.0 / 3.0) for k in range(1, 201)],
    [],
    0.0,
    "1e21 + (1/3) * sum (k + 0.3): two hundred inexact products",
)
M["alias_offset_1e20"] = (
    [(0.0, 5.0, 1, 1.0), (-INF, INF, 0, 3.0)],
    [(1e20, 1e20, [(0, 1.0), (1, 1.0)])],
    0.0,
    "x1 = 1e20 - x0 with the cost 3: 3e20 - 2 x0, optimum 3e20 - 10",
)
M["alias_offset_1e20_plus_fixed"] = (
    [(0.0, 5.0, 1, 1.0), (-INF, INF, 0, 3.0), (5.0, 5.0, 1, 3.0)],
    [(1e20, 1e20, [(0, 1.0), (1, 1.0)])],
    -4.0,
    "3e20 - 10 + 15 - 4 = 3e20 + 1",
)
M["cancel_to_15"] = (
    [(1e20, 1e20, 0, 3.0), (-1e20, -1e20, 0, 3.0), (5.0, 5.0, 1, 3.0)],
    [],
    0.0,
    "3e20 - 3e20 + 15 = 15: one double holds it",
)
M["cancel_inexact_products"] = (
    [
        (1e22, 1e22, 0, 7.0),
        (3.0, 3.0, 1, 5.0),
        (-1e22, -1e22, 0, 7.0),
        (0.001, 0.001, 0, 1.0),
    ],
    [],
    0.0,
    "7e22 + 15 - 7e22 + 0.001",
)
M["cancel_partly"] = (
    [
        (1e22, 1e22, 0, 7.0),
        (3.0, 3.0, 1, 5.0),
        (-1e22, -1e22, 0, 7.000000000000001),
    ],
    [],
    0.0,
    "7e22 + 15 - 1e22 * (7 + 2^-50): what is left is -1e22 * 2^-50 + 15",
)
M["dual_fixing_at_1e20"] = (
    [(-1e20, 5.0, 1, 2.0), (0.0, 3.0, 1, -1.0), (7.0, 7.0, 1, 1.0)],
    [],
    0.0,
    "-2e20 - 3 + 7 = -2e20 + 4",
)
M["free_singleton_side_1e20"] = (
    [(-INF, INF, 0, 2.0), (0.0, 4.0, 0, 1.0), (0.0, 4.0, 0, 5.0)],
    [
        (1e20, 1e20, [(0, 1.0), (1, 1.0), (2, 1.0)]),
        (-INF, 3.0, [(1, 1.0), (2, -1.0)]),
    ],
    0.0,
    "x0 = 1e20 - x1 - x2 with the cost 2: 2e20 - x1 + 3 x2, optimum 2e20 - 3.5 at x1 = 3.5, x2 = 0.5? no: x1 = 3, x2 = 0",
)
M["kept_huge_column"] = (
    [
        (-3e19, -3e19, 1, 3.0),
        (-3e19, INF, 1, -3.0),
        (0.0, 1.0, 1, 0.0),
        (2.0, 2.0, 1, -5.0),
    ],
    [(-INF, -3e19, [(1, 1.0), (2, 3e19)])],
    0.0,
    "x1 <= -3e19 (1 - y) keeps x1; at x1 = -3e19, y = 0 the terms cancel: optimum -10",
)


def num(t):
    return INF if t == "inf" else -INF if t == "-inf" else float.fromhex(t)


def put(v):
    return "inf" if v == INF else "-inf" if v == -INF else float(v).hex()


def run(model, flags, points=()):
    cols, rows, offset = model[0], model[1], model[2]
    lines = ["M m %d %d %s" % (len(cols), len(rows), put(offset))]
    for lo, up, i, c in cols:
        lines.append("C %s %s %d %s" % (put(lo), put(up), i, put(c)))
    for lo, up, ent in rows:
        lines.append(
            "R %s %s %d %s"
            % (
                put(lo),
                put(up),
                len(ent),
                " ".join("%d %s" % (j, put(a)) for j, a in ent),
            )
        )
    for p in points:
        lines.append("P " + " ".join(put(float(v)) for v in p))
    lines.append("E")
    out = subprocess.run(
        [driver, "run", "default,primal"] + flags,
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    res, cur = [], None
    for line in out.splitlines():
        w = line.split()
        if w[0] == "RES":
            cur = {
                "set": w[2],
                "status": w[3],
                "dual": int(w[7]),
                "cols": [],
                "rows": [],
                "cr": [],
                "origin": [],
            }
            res.append(cur)
        elif w[0] == "RM":
            cur["high"], cur["low"] = num(w[3]), num(w[4])
        elif w[0] == "RC":
            cur["origin"].append(int(w[1]))
            cur["cols"].append((num(w[2]), num(w[3]), int(w[4]), num(w[5])))
        elif w[0] == "RR":
            n = int(w[3])
            cur["rows"].append(
                (
                    num(w[1]),
                    num(w[2]),
                    [(int(w[4 + 2 * k]), num(w[5 + 2 * k])) for k in range(n)],
                )
            )
        elif w[0] == "CR":
            cur["cr"].append([num(t) for t in w[2:]])
    return res


def solve_with(cols, rows, offset):
    nc, lower, upper, integer, cost, rws, _ = E.prep((cols, rows, 0.0))
    return E.bb(nc, lower, upper, integer, cost, rws, offset)


for name, (cols, rows, offset, note) in M.items():
    model = (cols, rows, offset)
    base = E.solve(model)
    print("== %s: %s" % (name, note))
    if base[0] != "optimal":
        print("   exact:", base[0])
        continue
    print("   exact optimum %s = %.17g" % (base[1], float(base[1])))
    xs = [base[2]]
    exact_point_is_doubles = all(F(float(v)) == v for v in base[2])
    for flags in ([], ["--offset-low", "dropped"]):
        for r in run(model, flags, xs if exact_point_is_doubles else ()):
            line = "   %-8s %-8s %-17s dual %d" % (
                "dropped" if flags else "returned",
                r["set"],
                r["status"],
                r["dual"],
            )
            if "high" not in r:
                print(line)
                continue
            off = F(r["high"]) + F(r["low"])
            red = solve_with(r["cols"], r["rows"], off)
            line += " pair (%.17g, %.17g) reduced %d cols" % (
                r["high"],
                r["low"],
                len(r["cols"]),
            )
            if red[0] == "optimal":
                d = red[1] - base[1]
                line += " | reduced optimum - exact optimum = %s (%.3g)" % (
                    d,
                    float(d),
                )
            else:
                line += " | reduced model " + red[0]
            if r["cr"]:
                z = [F(v) for v in r["cr"][0]]
                oz = off + sum(F(c[3]) * z[k] for k, c in enumerate(r["cols"]))
                line += (
                    " | crushed optimal point - its objective = %.3g"
                    % float(oz - base[1])
                )
            print(line)
