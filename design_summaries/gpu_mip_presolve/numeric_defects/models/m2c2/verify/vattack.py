#!/usr/bin/env python3
"""vattack.py <family> <count> <seed> [optspec]   -> lines for vbatch on stdout

Own attack on the subtraction path at the DEFAULT options (not the triage's attack.cpp).
Every model is built around a planted point, so it is feasible, and is written as the doubles that
presolve() gets (all values are integers or dyadic fractions: exact).

  E   = sE * (a . x = bE)                       equation, no singleton column; x0 continuous
  T_j = t_j * m_j * (a . x) + c_j . s_j  {=, >=, <=, range}  consistent with the planted point + delta_j

Families:
  A  singleton coefficients scaled with the row (as --singletons does) and unscaled small integers;
     1-2 targets, 1-3 integer singleton columns each; big factors with b small, and small factors
     (3/7, 5/11, ...) with b up to 1e7; all sign patterns.
  B  singleton coefficients that row tightening has to scale: pairs/triples of k/512, k/1000-like
     dyadic neighbours of 1 (511/512, 513/512, 1023/1024 ...), and k/8, k/64; bounds that keep the
     row from being forcing.
  D  three and four parallel rows: a second equation that is merged first, two or three targets,
     ranges, one target an equation with singleton columns.
  E2 equation targets with exactly two integer singleton columns (the doubleton equations read the row
     in the round of the subtraction), coefficients 1/-1, 1/2, 2/3, scaled and unscaled, with costs.
"""
import random
import sys
from fractions import Fraction as F

family, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
spec = sys.argv[4] if len(sys.argv) > 4 else "default"
rng = random.Random(seed)
INF = float("inf")
LIMIT = 10**8

BIG = [3, 7, 11, 100, 1000, 12345, 65537, 99991, 262144, 524288, 786433, 999983, 999999, 1000003,
       1048576, 1234567, 2097151, 3000017, 4166666]
SMALL = [3, 5, 6, 7, 9, 10, 11, 13, 14, 17, 19, 23, 29, 31, 37, 41, 49, 97, 101, 127]


def num(v):
    if v == INF:
        return "inf"
    if v == -INF:
        return "-inf"
    v = F(v)
    f = float(v)
    assert F(f) == v, v
    return f.hex() if f != int(f) or abs(f) >= 2**53 else str(int(f))


def pick_pair():
    """(t, e, bmag): row factor of the target, of the equation, and the size of b."""
    r = rng.random()
    if r < 0.45:
        e = rng.choice(BIG[6:])
        t = rng.choice(BIG) if rng.random() < 0.5 else rng.randint(1, e)
        return t, e, rng.choice([1, 2, 8, 24, 24, 24, 50, 96])
    if r < 0.8:
        e = rng.choice(SMALL)
        t = rng.choice(SMALL) if rng.random() < 0.5 else rng.randint(1, e)
        return t, e, rng.choice([10**5, 10**6, 3 * 10**6, 10**7, 2**23, 7654321])
    e = rng.randint(2, 5000000)
    t = rng.randint(1, e)
    return t, e, rng.choice([1, 24, 1000, 10**5])


def model(k):
    ncore = rng.choice([2, 2, 2, 3])
    a = [rng.choice([-5, -3, -2, -1, 1, 2, 3, 5]) for _ in range(ncore)]
    cols = []  # (lower, upper, cost, type)
    point = []
    # x0: continuous line column
    r = rng.random()
    x0 = rng.randint(-20, 20)
    if r < 0.5:
        cols.append((-INF, INF, 0, 0))
    elif r < 0.75:
        cols.append((x0 - rng.randint(0, 3), INF, rng.choice([0, 0, 1, 2]), 0))
    else:
        cols.append((-INF, x0 + rng.randint(0, 3), rng.choice([0, 0, -1, -2]), 0))
    point.append(None)  # set below
    for j in range(1, ncore):
        lo = rng.randint(-3, 3)
        up = lo + rng.randint(1, 2)
        cols.append((lo, up, rng.randint(-3, 3), 1))
        point.append(rng.randint(lo, up))
    t, e, bmag = pick_pair()
    # b: a0 * x0 + sum a_j x_j with x0 chosen for the size
    rest = sum(a[j] * point[j] for j in range(1, ncore))
    sign = rng.choice([1, -1])
    # the side of the equation at most 1e8: b at most 1e8 / e
    bmag = min(bmag * rng.randint(1, 4), max(1, (LIMIT - 1000) // e))
    if rng.random() < 0.3:
        bmag = max(1, (LIMIT - 1000) // e - rng.randint(0, 50))
    x0 = (sign * bmag - rest) // a[0]
    if cols[0][0] != -INF:
        cols[0] = (x0 - rng.randint(0, 3), INF, cols[0][2], 0)
    if cols[0][1] != INF:
        cols[0] = (-INF, x0 + rng.randint(0, 3), cols[0][2], 0)
    point[0] = x0
    bE = a[0] * x0 + rest
    rows = []  # (lower, upper, [(col, value)])
    rows.append((e * bE, e * bE, [(j, e * a[j]) for j in range(ncore)]))
    ntargets = 1 if family in ("A", "B", "E2") and rng.random() < 0.7 else rng.choice([2, 2, 3])
    if family == "D" and rng.random() < 0.6:
        # a second equation without singleton column, merged into E first (another factor)
        e2 = rng.choice(BIG + SMALL)
        rows.append((e2 * bE, e2 * bE, [(j, e2 * a[j]) for j in range(ncore)]))
    for q in range(ntargets):
        if q > 0:
            t = rng.choice(BIG + SMALL) if rng.random() < 0.5 else rng.randint(1, max(2, e))
        m = rng.choice([1, 1, 1, 2, 3, -1, -2])
        if family == "E2":
            nsing = 2
        elif family == "B":
            nsing = rng.choice([2, 2, 3])
        else:
            nsing = rng.choice([1, 1, 1, 2, 3])
        ent = [(j, t * m * a[j]) for j in range(ncore)]
        act = F(t * m * bE)
        if family == "B":
            den = rng.choice([512, 512, 1024, 256, 64, 8, 1000])
            if den == 1000:
                den = 512
            mult = rng.choice([1, 1, 1, t]) if abs(t) < 2**20 else 1
            cs = [F(rng.choice([den - 1, den + 1, den - 3, den + 5, 2 * den - 1, den // 2 + 1]), den) * mult *
                  rng.choice([1, -1]) for _ in range(nsing)]
        elif family == "E2":
            pair = rng.choice([(1, -1), (1, 1), (1, 2), (2, 3), (1, -3), (3, -2), (2, -2)])
            mult = rng.choice([1, 1, t])
            cs = [F(pair[0] * mult), F(pair[1] * mult)]
        else:
            mult = rng.choice([1, t, t])
            cs = [F(rng.choice([-3, -2, -1, 1, 2, 3]) * mult) for _ in range(nsing)]
        for c in cs:
            wide = rng.random() < (0.8 if family == "B" else 0.3)
            lo = rng.randint(-3, 0) if wide else rng.randint(-2, 2)
            up = lo + (rng.randint(2, 3) if wide else rng.randint(1, 2))
            val = rng.randint(lo, up)
            if rng.random() < 0.7 and lo <= 0 <= up:
                val = 0
            cols.append((lo, up, rng.choice([0, 0, 1, -1, 2, -3, 3]), 1))
            point.append(val)
            ent.append((len(cols) - 1, c))
            act += c * val
        kind = "eq" if family == "E2" else rng.choice(["eq", "eq", "eq", "ge", "le", "range"])
        unit = abs(cs[0]) if cs else 1
        delta = rng.choice([0, 0, 0, 1, -1, 2]) * unit
        if kind == "eq":
            rows.append((act, act, ent))
        elif kind == "ge":
            rows.append((act - delta, INF, ent))
        elif kind == "le":
            rows.append((-INF, act + delta, ent))
        else:
            rows.append((act - delta, act + rng.choice([0, 1, 2]) * unit, ent))
    if rng.random() < 0.15 and ncore >= 3:
        # a row over two integer core columns, not parallel to the cores
        ent = [(1, 1), (2, rng.choice([1, -1, 2]))]
        actv = point[1] + ent[1][1] * point[2]
        rows.append((-INF, actv + rng.randint(0, 2), ent))
    for lo, up, ent in rows:
        for v in (lo, up):
            assert abs(v) == INF or abs(v) <= LIMIT, "size"
    order = list(range(len(rows)))
    rng.shuffle(order)
    tok = [str(len(rows)), str(len(cols)), "0"]
    for i in order:
        lo, up, ent = rows[i]
        tok += [num(lo), num(up), str(len(ent))]
        for j, v in ent:
            tok += [str(j), num(v)]
    for lo, up, cost, typ in cols:
        tok += [num(lo), num(up), num(cost), str(typ)]
    return " ".join(tok)


out = sys.stdout
for k in range(count):
    try:
        out.write("%s%d_%d %s %s\n" % (family, seed, k, spec, model(k)))
    except (AssertionError, OverflowError):
        continue
