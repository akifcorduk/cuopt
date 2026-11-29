# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Outward moves of the bounds of continuous columns in a trace, against the rule (part 4 a).

  python3 -I moves.py <trace.jsonl>

For every explicit bound of a continuous column that changes between two steps: the exact
bound that each row of the earlier step implies for the column over the explicit bounds of
that step (rational arithmetic), the row whose exact bound lies nearest inside the new bound,
the outward move (new bound less that exact bound, in the units of the column), and what
rules.hpp (b) and candidate_slack (src/implied.hpp) allow for that row: four rounding units of
the bound plus the error bound of the activity that the candidate reads, with one more update
for the column's own term, over |a|; and the cap of the guard, activity_error_share *
feasibility = 1e-7. Own script of the attack.
"""

import json
import sys
from fractions import Fraction as F

INF = float("inf")
U = F(2) ** -53
CAP = F(1, 10**7)


def num(s):
    return INF if s == "inf" else -INF if s == "-inf" else F(float.fromhex(s))


def implied(rows, cols, col, upper):
    """Exact bounds that the rows imply for col: (bound, row, a, allowance of the rule)."""
    out = []
    for r in rows:
        a = dict((j, num(v)) for j, v in r["entries"]).get(col)
        if a is None:
            continue
        for side_is_upper in (True, False):
            # The upper side with the minimum activity bounds a column with a > 0 from above.
            gives_upper = (a > 0) == side_is_upper
            if gives_upper != upper:
                continue
            side = num(r["upper"] if side_is_upper else r["lower"])
            if abs(side) == INF:
                continue
            rest, ok = F(0), True
            for j, v in r["entries"]:
                if j == col:
                    continue
                v = num(v)
                c = cols[j]
                lo, hi = num(c["lower"]), num(c["upper"])
                b = (
                    (lo if v > 0 else hi)
                    if side_is_upper
                    else (hi if v > 0 else lo)
                )
                if abs(b) == INF:
                    ok = False
                    break
                rest += v * b
            if not ok:
                continue
            act = r["min" if side_is_upper else "max"]
            error = (act["updates"] + 1) * U * U * num(act["max_term"])
            bound = (side - rest) / a
            out.append(
                (
                    bound,
                    r["row"],
                    a,
                    4 * U * abs(bound) + error / abs(a),
                    error,
                )
            )
    return out


def main():
    prev = None
    for line in open(sys.argv[1]):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        if "result" in d:
            print(d)
            break
        if prev is not None:
            pcols = {c["col"]: c for c in prev["cols"]}
            for c in d["cols"]:
                p = pcols[c["col"]]
                if c["type"] != 0 or p["status"] != 0:
                    continue
                for key, upper in (("upper", True), ("lower", False)):
                    if c[key] == p[key] or c["status"] == 2:
                        continue
                    new = num(c[key])
                    if abs(new) == INF:
                        continue
                    cands = implied(prev["rows"], pcols, c["col"], upper)
                    # The source: the row whose exact bound is nearest to the new bound.
                    best = None
                    for bound, row, a, allow, error in cands:
                        move = new - bound if upper else bound - new
                        if best is None or abs(move) < abs(best[0]):
                            best = (move, row, a, allow, error, bound)
                    if best is None:
                        print(
                            "step %2d %-14s x%d %s -> %.17g (no row implies it: fixed, alias or dual)"
                            % (d["step"], d["name"], c["col"], key, float(new))
                        )
                        continue
                    move, row, a, allow, error, bound = best
                    print(
                        "step %2d %-14s x%d %s -> %.17g | exact bound of row %d %.17g | outward move "
                        "%.4g | rule allows %.4g (error bound %.3g / |a| %.3g) | cap 1e-7: %s | "
                        "inside the rule: %s"
                        % (
                            d["step"],
                            d["name"],
                            c["col"],
                            key,
                            float(new),
                            row,
                            float(bound),
                            float(move),
                            float(allow),
                            float(error),
                            float(abs(a)),
                            "ok"
                            if move <= CAP + 4 * U * abs(bound)
                            else "ABOVE",
                            "yes" if move <= allow else "NO",
                        )
                    )
        prev = d


main()
