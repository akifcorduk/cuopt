# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reviewer's own exact MIP solver (rationals), independent of tools/numeric/exact.py.

A model is (cols, rows, offset): cols = [(lower, upper, integer, cost)], rows =
[(lower, upper, [(col, value)])], all numbers Python floats (the doubles) or +-inf.
solve() gives ('optimal', value, x) | ('infeasible',) | ('unbounded',).
Method: two-phase tableau simplex with Bland's rule in Fractions on the standard form
(shifted / mirrored / split columns, one slack per inequality, one artificial per row), depth
first branch and bound on it; enumerate() fixes every integer column at every value of its box
and solves the rest as an LP (for small boxes), as a second method.
"""

import itertools
import math
from fractions import Fraction as F

INF = float("inf")


def fr(v):
    return F(v)  # exact value of the double


def lp(nc, lower, upper, cost, rows, offset=F(0)):
    """Minimise cost x + offset; rows (L, U, {j: a}), None for an infinite side or bound."""
    # x_j = base_j + sum sign * y_k
    ny = 0
    expr = []  # per column: (base, [(k, sign)])
    cons = []  # (dict over y, sense, rhs)
    for j in range(nc):
        lo, up = lower[j], upper[j]
        if lo is not None:
            expr.append((lo, [(ny, 1)]))
            if up is not None:
                if up < lo:
                    return ("infeasible",)
                cons.append(({ny: F(1)}, "<=", up - lo))
            ny += 1
        elif up is not None:
            expr.append((up, [(ny, -1)]))
            ny += 1
        else:
            expr.append((F(0), [(ny, 1), (ny + 1, -1)]))
            ny += 2
    for L, U, ent in rows:
        co = {}
        const = F(0)
        for j, a in ent.items():
            base, parts = expr[j]
            const += a * base
            for k, s in parts:
                co[k] = co.get(k, F(0)) + a * s
        if L is not None and U is not None and L == U:
            cons.append((co, "=", L - const))
        else:
            if L is not None and U is not None and L > U:
                return ("infeasible",)
            if L is not None:
                cons.append((co, ">=", L - const))
            if U is not None:
                cons.append((co, "<=", U - const))
    cy = [F(0)] * ny
    c0 = offset
    for j in range(nc):
        base, parts = expr[j]
        c0 += cost[j] * base
        for k, s in parts:
            cy[k] += cost[j] * s
    m = len(cons)
    nslack = sum(1 for c in cons if c[1] != "=")
    n = ny + nslack + m  # y, slacks, artificials
    T = [[F(0)] * (n + 1) for _ in range(m)]
    sk = ny
    for i, (co, sense, rhs) in enumerate(cons):
        for k, v in co.items():
            T[i][k] = v
        if sense == "<=":
            T[i][sk] = F(1)
            sk += 1
        elif sense == ">=":
            T[i][sk] = F(-1)
            sk += 1
        T[i][n] = rhs
        if rhs < 0:
            T[i] = [-v for v in T[i]]
        T[i][ny + nslack + i] = F(1)
    basis = [ny + nslack + i for i in range(m)]
    nart0 = ny + nslack

    def pivot(r, c):
        p = T[r][c]
        T[r] = [v / p for v in T[r]]
        for i in range(m):
            if i != r and T[i][c] != 0:
                f = T[i][c]
                Ti, Tr = T[i], T[r]
                T[i] = [a - f * b for a, b in zip(Ti, Tr)]
        basis[r] = c

    def run(obj, allowed):
        # obj: cost vector length n; returns 'opt' or 'unb'
        while True:
            # reduced costs d_j = c_j - c_B B^-1 A_j
            cb = [obj[b] for b in basis]
            enter = -1
            for j in range(allowed):
                if j in basis:
                    continue
                d = obj[j] - sum(
                    cb[i] * T[i][j]
                    for i in range(m)
                    if cb[i] != 0 and T[i][j] != 0
                )
                if d < 0:
                    enter = j
                    break
            if enter < 0:
                return "opt"
            best = None
            leave = -1
            for i in range(m):
                if T[i][enter] > 0:
                    ratio = T[i][n] / T[i][enter]
                    if (
                        best is None
                        or ratio < best
                        or (ratio == best and basis[i] < basis[leave])
                    ):
                        best = ratio
                        leave = i
            if leave < 0:
                return "unb"
            pivot(leave, enter)

    obj1 = [F(0)] * nart0 + [F(1)] * m
    run(obj1, n)
    if sum(T[i][n] for i in range(m) if basis[i] >= nart0) != 0:
        return ("infeasible",)
    # drive artificials out
    i = 0
    while i < m:
        if basis[i] >= nart0:
            c = next((j for j in range(nart0) if T[i][j] != 0), -1)
            if c < 0:
                del T[i]
                del basis[i]
                m -= 1
                continue
            pivot(i, c)
        i += 1
    obj2 = cy + [F(0)] * (nslack + len(cons))
    if run(obj2, nart0) == "unb":
        return ("unbounded",)
    y = [F(0)] * n
    for i in range(m):
        y[basis[i]] = T[i][n]
    x = []
    for j in range(nc):
        base, parts = expr[j]
        x.append(base + sum(s * y[k] for k, s in parts))
    val = offset + sum(cost[j] * x[j] for j in range(nc))
    return ("optimal", val, x)


def prep(model, relax=F(0), tighten_int=False):
    cols, rows = model[0], model[1]
    offset = fr(model[2]) if len(model) > 2 else F(0)
    nc = len(cols)

    def lo(v):
        return None if v == -INF else fr(v) - relax

    def up(v):
        return None if v == INF else fr(v) + relax

    lower = [lo(c[0]) for c in cols]
    upper = [up(c[1]) for c in cols]
    integer = [bool(c[2]) for c in cols]
    cost = [fr(c[3]) for c in cols]
    rws = []
    for L, U, ent in rows:
        d = {}
        for j, a in ent:
            d[j] = d.get(j, F(0)) + fr(a)
        rws.append((lo(L), up(U), d))
    return nc, lower, upper, integer, cost, rws, offset


def bb(nc, lower, upper, integer, cost, rows, offset, node_limit=200000):
    best = [None, None]
    nodes = [0]

    def feasible_mip(lw, upp):
        zero = [F(0)] * nc
        stack = [(lw, upp)]
        cnt = 0
        while stack:
            l2, u2 = stack.pop()
            cnt += 1
            if cnt > node_limit:
                raise RuntimeError("node limit (feasibility)")
            r = lp(nc, l2, u2, zero, rows)
            if r[0] != "optimal":
                continue
            x = r[2]
            if cnt <= 50:
                l3, u3 = list(l2), list(u2)
                for j in range(nc):
                    if integer[j]:
                        v = F(math.floor(x[j] + F(1, 2)))
                        if l3[j] is not None and v < l3[j]:
                            v = l3[j]
                        if u3[j] is not None and v > u3[j]:
                            v = u3[j]
                        l3[j] = u3[j] = v
                if lp(nc, l3, u3, zero, rows)[0] == "optimal":
                    return True
            j = next(
                (j for j in range(nc) if integer[j] and x[j].denominator != 1),
                -1,
            )
            if j < 0:
                return True
            f = math.floor(x[j])
            a, b = list(l2), list(u2)
            b2 = list(u2)
            b2[j] = F(f)
            a2 = list(l2)
            a2[j] = F(f + 1)
            stack.append((a2, b))
            stack.append((a, b2))
        return False

    # an integer column has integer bounds
    lower, upper = list(lower), list(upper)
    for j in range(nc):
        if integer[j]:
            if lower[j] is not None:
                lower[j] = F(math.ceil(lower[j]))
            if upper[j] is not None:
                upper[j] = F(math.floor(upper[j]))

    def rounded(lw, upp, x):
        # the integer columns at the nearest integers of x, the rest an LP
        l2, u2 = list(lw), list(upp)
        for j in range(nc):
            if integer[j]:
                v = F(math.floor(x[j] + F(1, 2)))
                if l2[j] is not None and v < l2[j]:
                    v = l2[j]
                if u2[j] is not None and v > u2[j]:
                    v = u2[j]
                l2[j] = u2[j] = v
        r = lp(nc, l2, u2, cost, rows, offset)
        return r if r[0] == "optimal" else None

    stack = [(lower, upper)]
    while stack:
        lw, upp = stack.pop()
        nodes[0] += 1
        if nodes[0] > node_limit:
            raise RuntimeError("node limit")
        r = lp(nc, lw, upp, cost, rows, offset)
        if r[0] == "optimal" and nodes[0] <= 50:
            h = rounded(lw, upp, r[2])
            if h is not None and (best[0] is None or h[1] < best[0]):
                best = [h[1], h[2]]
        if r[0] == "infeasible":
            continue
        if r[0] == "unbounded":
            if feasible_mip(lw, upp):
                return ("unbounded",)
            continue
        val, x = r[1], r[2]
        if best[0] is not None and val >= best[0]:
            continue
        j = next(
            (j for j in range(nc) if integer[j] and x[j].denominator != 1), -1
        )
        if j < 0:
            best = [val, x]
            continue
        f = math.floor(x[j])
        a2 = list(lw)
        a2[j] = F(f + 1)
        b2 = list(upp)
        b2[j] = F(f)
        stack.append((a2, upp))
        stack.append((lw, b2))
    if best[0] is None:
        return ("infeasible",)
    return ("optimal", best[0], best[1])


def solve(model, relax=F(0), node_limit=200000):
    nc, lower, upper, integer, cost, rows, offset = prep(model, relax)
    return bb(nc, lower, upper, integer, cost, rows, offset, node_limit)


def box_size(model, relax=F(0)):
    nc, lower, upper, integer, cost, rows, offset = prep(model, relax)
    size = 1
    for j in range(nc):
        if integer[j]:
            if lower[j] is None or upper[j] is None:
                return None
            size *= max(0, math.floor(upper[j]) - math.ceil(lower[j]) + 1)
            if size > 10**7:
                return None
    return size


def enumerate_solve(model, relax=F(0)):
    """Every integer column at every value of its box, the rest an LP."""
    nc, lower, upper, integer, cost, rows, offset = prep(model, relax)
    ints = [j for j in range(nc) if integer[j]]
    ranges = [
        range(math.ceil(lower[j]), math.floor(upper[j]) + 1) for j in ints
    ]
    best = None
    unbounded = False
    for vals in itertools.product(*ranges):
        lw, upp = list(lower), list(upper)
        for j, v in zip(ints, vals):
            lw[j] = upp[j] = F(v)
        r = lp(nc, lw, upp, cost, rows, offset)
        if r[0] == "unbounded":
            unbounded = True
        elif r[0] == "optimal":
            if best is None or r[1] < best[0]:
                best = (r[1], r[2])
    if unbounded:
        return ("unbounded",)
    if best is None:
        return ("infeasible",)
    return ("optimal", best[0], best[1])


def violations(model, x):
    """Largest row and bound violation of the rational point x, exactly."""
    nc, lower, upper, integer, cost, rows, offset = prep(model)
    rv = F(0)
    for L, U, d in rows:
        act = sum(a * x[j] for j, a in d.items())
        if L is not None:
            rv = max(rv, L - act)
        if U is not None:
            rv = max(rv, act - U)
    bv = F(0)
    for j in range(nc):
        if lower[j] is not None:
            bv = max(bv, lower[j] - x[j])
        if upper[j] is not None:
            bv = max(bv, x[j] - upper[j])
    iv = F(0)
    for j in range(nc):
        if integer[j]:
            iv = max(iv, abs(x[j] - round(x[j])))
    return rv, bv, iv


def objective(model, x):
    nc, lower, upper, integer, cost, rows, offset = prep(model)
    return offset + sum(cost[j] * x[j] for j in range(nc))
