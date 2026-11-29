# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact rational arithmetic for small MIPs: an LP by the simplex method with Bland's rule, a
branch and bound over it, readings of a model within a tolerance, violations of a point.

A model is a dict:
  cols: list of [lo, hi, is_int, cost]   (lo / hi are Fractions, or None for an infinite bound)
  rows: list of [entries (dict col -> Fraction), lo, hi]
  offset: Fraction
Every number of a model file is read as the double that the engine gets and then taken exactly.
"""

import math
from fractions import Fraction as F


def num(text):
    """A number of a model file as an exact Fraction of its double; None for an infinite one."""
    t = text.strip().lower()
    if t in ("inf", "+inf", "infinity"):
        return None
    if t in ("-inf", "-infinity"):
        return None
    v = float.fromhex(t) if "0x" in t else float(t)
    if math.isinf(v):
        return None
    return F(v)


def hexf(v):
    """A Fraction (or None with a sign) as a number the driver reads without rounding twice."""
    return float(v).hex()


def bound_text(v, sign):
    if v is None:
        return "inf" if sign > 0 else "-inf"
    return float(v).hex()


def copy_model(m):
    return {
        "cols": [list(c) for c in m["cols"]],
        "rows": [[dict(r[0]), r[1], r[2]] for r in m["rows"]],
        "offset": m["offset"],
    }


# ---- LP: min cost.x, rows lo <= a.x <= hi, bounds; exact ----


def lp(bounds, rows, cost):
    """Returns ("infeasible",), ("unbounded",) or ("optimal", value, x)."""
    n = len(bounds)
    # x[j] = const[j] + sum(sign * y[k])
    const = [F(0)] * n
    terms = [[] for _ in range(n)]
    ny = 0
    cons = []  # (dict y -> coef, sense, rhs); sense -1: <=, 0: =, 1: >=
    for j, (lo, hi) in enumerate(bounds):
        if lo is not None and hi is not None:
            if lo > hi:
                return ("infeasible",)
            const[j] = lo
            if lo < hi:
                terms[j].append((ny, 1))
                cons.append(({ny: F(1)}, -1, hi - lo))
                ny += 1
        elif lo is not None:
            const[j] = lo
            terms[j].append((ny, 1))
            ny += 1
        elif hi is not None:
            const[j] = hi
            terms[j].append((ny, -1))
            ny += 1
        else:
            terms[j].append((ny, 1))
            terms[j].append((ny + 1, -1))
            ny += 2
    for entries, lo, hi in rows:
        coef = {}
        c0 = F(0)
        for j, a in entries.items():
            if a == 0:
                continue
            c0 += a * const[j]
            for k, s in terms[j]:
                coef[k] = coef.get(k, F(0)) + a * s
        coef = {k: v for k, v in coef.items() if v != 0}
        if not coef:
            if (lo is not None and c0 < lo) or (hi is not None and c0 > hi):
                return ("infeasible",)
            continue
        if lo is not None and hi is not None and lo == hi:
            cons.append((coef, 0, lo - c0))
        else:
            if lo is not None and hi is not None and lo > hi:
                return ("infeasible",)
            if hi is not None:
                cons.append((coef, -1, hi - c0))
            if lo is not None:
                cons.append((coef, 1, lo - c0))
    cy = [F(0)] * ny
    c_const = F(0)
    for j in range(n):
        if cost[j] == 0:
            continue
        c_const += cost[j] * const[j]
        for k, s in terms[j]:
            cy[k] += cost[j] * s
    m = len(cons)
    # columns: y (ny), slack per inequality, artificial where needed
    nslack = sum(1 for c in cons if c[1] != 0)
    total = ny + nslack
    tab = []
    basis = []
    art = []
    s_at = ny
    need_art = []
    for coef, sense, rhs in cons:
        row = [F(0)] * total
        for k, v in coef.items():
            row[k] = v
        if sense != 0:
            row[s_at] = F(1) if sense < 0 else F(-1)
        if rhs < 0:
            row = [-v for v in row]
            rhs = -rhs
        if sense != 0 and row[s_at] == 1:
            basis.append(s_at)
            need_art.append(False)
        else:
            basis.append(None)
            need_art.append(True)
        if sense != 0:
            s_at += 1
        tab.append(row + [rhs])
    nart = sum(need_art)
    for i in range(m):
        tab[i] = tab[i][:-1] + [F(0)] * nart + [tab[i][-1]]
    a_at = total
    for i in range(m):
        if need_art[i]:
            tab[i][a_at] = F(1)
            basis[i] = a_at
            art.append(a_at)
            a_at += 1
    width = total + nart

    def pivot(i, j):
        p = tab[i][j]
        tab[i] = [v / p for v in tab[i]]
        ri = tab[i]
        for r in range(len(tab)):
            if r != i and tab[r][j] != 0:
                f = tab[r][j]
                tab[r] = [a - f * b for a, b in zip(tab[r], ri)]
        basis[i] = j

    def run(c, allowed):
        while True:
            enter = None
            for j in range(allowed):
                if j in basis:
                    continue
                r = c[j] - sum(
                    c[basis[i]] * tab[i][j]
                    for i in range(len(tab))
                    if tab[i][j] != 0
                )
                if r < 0:
                    enter = j
                    break
            if enter is None:
                return "optimal"
            leave, best = None, None
            for i in range(len(tab)):
                if tab[i][enter] > 0:
                    ratio = tab[i][-1] / tab[i][enter]
                    if (
                        best is None
                        or ratio < best
                        or (ratio == best and basis[i] < basis[leave])
                    ):
                        best, leave = ratio, i
            if leave is None:
                return "unbounded"
            pivot(leave, enter)

    if nart:
        c1 = [F(0)] * total + [F(1)] * nart
        run(c1, width)
        if sum(tab[i][-1] for i in range(len(tab)) if basis[i] >= total) != 0:
            return ("infeasible",)
        i = 0
        while i < len(tab):
            if basis[i] >= total:
                j = next((j for j in range(total) if tab[i][j] != 0), None)
                if j is None:
                    del tab[i]
                    del basis[i]
                    continue
                pivot(i, j)
            i += 1
    c2 = cy + [F(0)] * (width - ny)
    if run(c2, total) == "unbounded":
        return ("unbounded",)
    y = [F(0)] * width
    for i in range(len(tab)):
        y[basis[i]] = tab[i][-1]
    x = [const[j] + sum(s * y[k] for k, s in terms[j]) for j in range(n)]
    value = c_const + sum(cy[k] * y[k] for k in range(ny))
    return ("optimal", value, x)


# ---- MIP by branch and bound ----


def solve(m, cost=None, node_limit=4000):
    """("infeasible",), ("unbounded",), ("limit",) or ("optimal", value with offset, x)."""
    cols, rows = m["cols"], m["rows"]
    cost = [c[3] for c in cols] if cost is None else cost
    root = []
    for lo, hi, is_int, _ in cols:
        if is_int:
            lo = None if lo is None else F(math.ceil(lo))
            hi = None if hi is None else F(math.floor(hi))
        root.append((lo, hi))
    best = None
    stack = [root]
    nodes = 0
    while stack:
        bounds = stack.pop()
        nodes += 1
        if nodes > node_limit:
            return ("limit",)
        r = lp(bounds, rows, cost)
        if r[0] == "infeasible":
            continue
        if r[0] == "unbounded":
            return ("unbounded",)
        value, x = r[1], r[2]
        if best is not None and value >= best[0]:
            continue
        branch = None
        for j, c in enumerate(cols):
            if c[2] and x[j].denominator != 1:
                branch = j
                break
        if branch is None:
            best = (value, x)
            continue
        fl = F(math.floor(x[branch]))
        lo, hi = bounds[branch]
        down = list(bounds)
        down[branch] = (lo, fl)
        up = list(bounds)
        up[branch] = (fl + 1, hi)
        if x[branch] - fl > F(1, 2):
            stack.append(down)
            stack.append(up)
        else:
            stack.append(up)
            stack.append(down)
    if best is None:
        return ("infeasible",)
    return ("optimal", best[0] + m["offset"], best[1])


# ---- readings within a tolerance ----


def relaxed(m, tol):
    """Every side and every bound moved outward by tol (an integer bound is then rounded)."""
    r = copy_model(m)
    for c in r["cols"]:
        if c[0] is not None:
            c[0] -= tol
        if c[1] is not None:
            c[1] += tol
    for row in r["rows"]:
        if row[1] is not None:
            row[1] -= tol
        if row[2] is not None:
            row[2] += tol
    return r


def tightened(m, tol):
    """Every side of an inequality and every bound of a continuous column moved inward by tol;
    equations and integer bounds stay. A range narrower than 2 tol stays as it is.
    """
    r = copy_model(m)
    for c in r["cols"]:
        if c[2]:
            continue
        if c[0] is not None and c[1] is not None and c[1] - c[0] <= 2 * tol:
            continue
        if c[0] is not None:
            c[0] += tol
        if c[1] is not None:
            c[1] -= tol
    for row in r["rows"]:
        if (
            row[1] is not None
            and row[2] is not None
            and row[2] - row[1] <= 2 * tol
        ):
            continue
        if row[1] is not None:
            row[1] += tol
        if row[2] is not None:
            row[2] -= tol
    return r


def witness(m, x, tol):
    """The reading within tol that keeps the point x and cuts the most: every side and every
    bound of a continuous column is moved to the value of x there, by at most tol either way
    (inward where x has slack, outward where x is off). Integer bounds stay.
    """

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    r = copy_model(m)
    for j, c in enumerate(r["cols"]):
        if c[2]:
            continue
        if c[0] is not None:
            c[0] = clamp(x[j], c[0] - tol, c[0] + tol)
        if c[1] is not None:
            c[1] = clamp(x[j], c[1] - tol, c[1] + tol)
    for row in r["rows"]:
        act = sum(a * x[j] for j, a in row[0].items())
        if row[1] is not None:
            row[1] = clamp(act, row[1] - tol, row[1] + tol)
        if row[2] is not None:
            row[2] = clamp(act, row[2] - tol, row[2] + tol)
    return r


# ---- points ----


def violations(m, x):
    """(largest row violation, its row, largest bound violation, its column, largest distance of
    an integer column from an integer), exact.
    """
    row_v, row_i = F(0), -1
    for i, (entries, lo, hi) in enumerate(m["rows"]):
        act = sum(a * x[j] for j, a in entries.items())
        v = F(0)
        if lo is not None and act < lo:
            v = lo - act
        if hi is not None and act > hi:
            v = max(v, act - hi)
        if v > row_v:
            row_v, row_i = v, i
    col_v, col_j, int_v = F(0), -1, F(0)
    for j, (lo, hi, is_int, _) in enumerate(m["cols"]):
        v = F(0)
        if lo is not None and x[j] < lo:
            v = lo - x[j]
        if hi is not None and x[j] > hi:
            v = max(v, x[j] - hi)
        if v > col_v:
            col_v, col_j = v, j
        if is_int:
            int_v = max(int_v, abs(x[j] - round(x[j])))
    return row_v, row_i, col_v, col_j, int_v


def objective(m, x):
    return m["offset"] + sum(c[3] * x[j] for j, c in enumerate(m["cols"]))


# ---- model files ----


def load_rows_first(path):
    """Rows first: "nrows ncols offset", per row "lower upper n (col value)*", per column
    "lower upper cost type" (the attack on the seed triage, the triage).
    """
    w = open(path).read().split()
    nrows, ncols, offset = int(w[0]), int(w[1]), num(w[2])
    at = 3
    rows = []
    for _ in range(nrows):
        lo, hi, n = num(w[at]), num(w[at + 1]), int(w[at + 2])
        at += 3
        entries = {}
        for _ in range(n):
            entries[int(w[at])] = num(w[at + 1])
            at += 2
        rows.append([entries, lo, hi])
    cols = []
    for _ in range(ncols):
        cols.append(
            [num(w[at]), num(w[at + 1]), w[at + 3] != "0", num(w[at + 2])]
        )
        at += 4
    return {"cols": cols, "rows": rows, "offset": offset}


def load_cols_first(path):
    """Columns first: "ncols nrows", per column "lower upper integer cost", per row "lower
    upper n (col value)*" (the attack on the parallel rows, the attack on the merge).
    """
    w = open(path).read().split()
    ncols, nrows = int(w[0]), int(w[1])
    at = 2
    cols = []
    for _ in range(ncols):
        cols.append(
            [num(w[at]), num(w[at + 1]), w[at + 2] != "0", num(w[at + 3])]
        )
        at += 4
    rows = []
    for _ in range(nrows):
        lo, hi, n = num(w[at]), num(w[at + 1]), int(w[at + 2])
        at += 3
        entries = {}
        for _ in range(n):
            entries[int(w[at])] = num(w[at + 1])
            at += 2
        rows.append([entries, lo, hi])
    return {"cols": cols, "rows": rows, "offset": F(0)}


def load_tagged(text):
    """M/C/R lines (the reviews of the switches and of simple probing, rp_driver gen)."""
    cols, rows, offset = [], [], F(0)
    for line in text.splitlines():
        w = line.split()
        if not w or w[0].startswith("#"):
            continue
        if w[0] == "M":
            offset = num(w[4]) if len(w) > 4 else F(0)
        elif w[0] == "C":
            cols.append([num(w[1]), num(w[2]), w[3] != "0", num(w[4])])
        elif w[0] == "R":
            n = int(w[3])
            rows.append(
                [
                    {int(w[4 + 2 * k]): num(w[5 + 2 * k]) for k in range(n)},
                    num(w[1]),
                    num(w[2]),
                ]
            )
    return {"cols": cols, "rows": rows, "offset": offset}


def write_tagged(ident, m):
    out = [
        "M %s %d %d %s"
        % (ident, len(m["cols"]), len(m["rows"]), float(m["offset"]).hex())
    ]
    for lo, hi, is_int, cost in m["cols"]:
        out.append(
            "C %s %s %d %s"
            % (
                bound_text(lo, -1),
                bound_text(hi, 1),
                1 if is_int else 0,
                float(cost).hex(),
            )
        )
    for entries, lo, hi in m["rows"]:
        items = " ".join(
            "%d %s" % (j, float(a).hex()) for j, a in sorted(entries.items())
        )
        out.append(
            "R %s %s %d %s"
            % (bound_text(lo, -1), bound_text(hi, 1), len(entries), items)
        )
    return out


def same_as_doubles(m):
    """Every number of the model is a double (a model built from Fractions must be)."""
    vals = [m["offset"]]
    for c in m["cols"]:
        vals += [c[0], c[1], c[3]]
    for entries, lo, hi in m["rows"]:
        vals += [lo, hi] + list(entries.values())
    return all(v is None or F(float(v)) == v for v in vals)
