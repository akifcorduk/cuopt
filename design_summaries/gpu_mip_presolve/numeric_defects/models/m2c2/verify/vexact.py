#!/usr/bin/env python3
"""vexact.py: own exact judge for the attack models (Fractions on the doubles the engine gets).

Model class: integer columns with finite bounds (enumerated), at most one continuous column per
model that takes part in rows (solved per assignment as an interval), any number of continuous
columns that are in no row (each at its best bound).

  solve(model, relax=0)   -> ("optimal", value, point) | ("infeasible",) | ("unbounded",) | ("skip", why)
     relax: every row side and every continuous bound moved outward by this much (integer columns
     stay integer inside their bounds moved outward and rounded inward).
  judge(base, engine line of vbatch with dump) -> verdict string

Verdicts of judge():
  exact                      reduced optimum == base optimum within 1e-9 (or both infeasible)
  objective_off <d>          both optimal, reduced optimum differs by d (1e-9 < |d|)
  WRONG infeasible           the engine says infeasible, the model has a point (exact)
  reduced_infeasible tol     reduced model infeasible in exact terms, feasible with sides relaxed by 1e-6
  WRONG reduced_infeasible   reduced model infeasible even with sides relaxed by 1e-6, the model has a point
  other                      anything else (statuses listed)
"""
from fractions import Fraction as F
from itertools import product
import math

INF = float("inf")


def val(t):
    if t in ("inf", "+inf"):
        return INF
    if t == "-inf":
        return -INF
    x = float.fromhex(t) if "0x" in t else float(t)
    return F(x)


def parse_tokens(tok):
    nr, nc, off = int(tok[0]), int(tok[1]), val(tok[2])
    at = 3
    rows = []
    for _ in range(nr):
        lo, up, n = val(tok[at]), val(tok[at + 1]), int(tok[at + 2])
        ent = [(int(tok[at + 3 + 2 * k]), val(tok[at + 4 + 2 * k])) for k in range(n)]
        rows.append((lo, up, ent))
        at += 3 + 2 * n
    cols = []
    for _ in range(nc):
        cols.append((val(tok[at]), val(tok[at + 1]), val(tok[at + 2]), int(tok[at + 3])))
        at += 4
    assert at == len(tok)
    return dict(rows=rows, cols=cols, offset=off)


def parse_reduced(line):
    """The reduced model of a vbatch line with dump, or None."""
    parts = line.split(" || ")
    rows, cols, off, colmap = [], [], None, {}
    for p in parts[1:]:
        t = p.split()
        if t[0] == "C":
            colmap[int(t[1][1:])] = len(cols)
            cols.append((val(t[2]), val(t[3]), val(t[4]), int(t[5])))
        elif t[0] == "O":
            off = val(t[1])
    for p in parts[1:]:
        t = p.split()
        if t[0] == "R":
            lo, up, n = val(t[2]), val(t[3]), int(t[4])
            ent = [(colmap[int(t[5 + 2 * k])], val(t[6 + 2 * k])) for k in range(n)]
            rows.append((lo, up, ent))
    if off is None:
        return None
    return dict(rows=rows, cols=cols, offset=off)


def solve(m, relax=0, limit=4000):
    rows, cols = m["rows"], m["cols"]
    relax = F(relax)
    used = set(j for _, _, ent in rows for j, _ in ent)
    ints = [j for j, c in enumerate(cols) if c[3] == 1]
    conts = [j for j, c in enumerate(cols) if c[3] == 0]
    in_rows = [j for j in conts if j in used]
    if len(in_rows) > 1:
        return ("skip", "several continuous columns in rows")
    xc = in_rows[0] if in_rows else None
    const = m["offset"]
    # continuous columns in no row
    for j in conts:
        if j in used:
            continue
        lo, up, cost, _ = cols[j]
        lo = lo if lo == -INF else lo - relax
        up = up if up == INF else up + relax
        if lo > up:
            return ("infeasible",)
        if cost > 0:
            if lo == -INF:
                return ("unbounded-if-feasible",)
            const += cost * lo
        elif cost < 0:
            if up == INF:
                return ("unbounded-if-feasible",)
            const += cost * up
    ranges = []
    n = 1
    for j in ints:
        lo, up = cols[j][0], cols[j][1]
        if lo == -INF or up == INF:
            return ("skip", "integer column without finite bounds")
        lo, up = math.ceil(lo - relax), math.floor(up + relax)
        if lo > up:
            return ("infeasible",)
        ranges.append(range(lo, up + 1))
        n *= up - lo + 1
        if n > limit:
            return ("skip", "too many assignments")
    best = None
    unbounded = False
    for assign in product(*ranges):
        x = dict(zip(ints, assign))
        lo_c, up_c = -INF, INF
        if xc is not None:
            lo_c = cols[xc][0] if cols[xc][0] == -INF else cols[xc][0] - relax
            up_c = cols[xc][1] if cols[xc][1] == INF else cols[xc][1] + relax
        ok = True
        for lo, up, ent in rows:
            rest = F(0)
            ac = F(0)
            for j, a in ent:
                if j == xc:
                    ac += a
                else:
                    rest += a * x[j]
            lo_r = lo if lo == -INF else lo - relax
            up_r = up if up == INF else up + relax
            if ac == 0:
                if rest < lo_r or rest > up_r:
                    ok = False
                    break
            else:
                l2 = -INF if lo_r == -INF else (lo_r - rest) / ac
                u2 = INF if up_r == INF else (up_r - rest) / ac
                if ac < 0:
                    l2, u2 = (-INF if u2 == INF else u2), (INF if l2 == -INF else l2)
                if l2 > lo_c:
                    lo_c = l2
                if u2 < up_c:
                    up_c = u2
                if lo_c > up_c:
                    ok = False
                    break
        if not ok:
            continue
        obj = const + sum(cols[j][2] * x[j] for j in ints)
        xcv = None
        if xc is not None:
            cost = cols[xc][2]
            if cost > 0:
                if lo_c == -INF:
                    unbounded = True
                    continue
                xcv = lo_c
            elif cost < 0:
                if up_c == INF:
                    unbounded = True
                    continue
                xcv = up_c
            else:
                xcv = lo_c if lo_c != -INF else (up_c if up_c != INF else F(0))
            obj += cost * xcv
        if best is None or obj < best[0]:
            best = (obj, x, xcv)
    if unbounded:
        return ("unbounded",)
    if best is None:
        return ("infeasible",)
    return ("optimal", best[0], best[1], best[2])


def judge(base, line, base_solution=None):
    b = base_solution or solve(base)
    head = line.split(" || ")[0].split()
    status = head[1]
    if b[0] == "skip":
        return "skip base: " + b[1]
    if status == "infeasible":
        if b[0] == "infeasible":
            return "exact"
        # right only when the model relaxed by 1e-6 has no point
        return "WRONG infeasible (the model has a point; exact optimum %s)" % (float(b[1]) if b[0] == "optimal" else b[0])
    red = parse_reduced(line)
    if red is None:
        return "other: status %s without a reduced model" % status
    r = solve(red)
    if r[0] == "skip":
        return "skip reduced: " + r[1]
    if b[0] == "optimal" and r[0] == "optimal":
        d = r[1] - b[1]
        if abs(d) <= F(1, 10**9):
            return "exact"
        return "objective_off %.6g (reduced %.17g, base %.17g)" % (float(d), float(r[1]), float(b[1]))
    if b[0] == r[0]:
        return "exact"
    if b[0] == "optimal" and r[0] == "infeasible":
        r6 = solve(red, relax=F(1, 10**6))
        if r6[0] == "optimal":
            return "reduced_infeasible tol (feasible with sides relaxed by 1e-6, optimum then %.17g, base %.17g)" % (
                float(r6[1]), float(b[1]))
        return "WRONG reduced_infeasible (also with sides relaxed by 1e-6: %s)" % r6[0]
    return "other: base %s, reduced %s" % (b[0], r[0])


if __name__ == "__main__":
    import sys
    # vexact.py <vbatch input> <vbatch output with dump> [ids...]: judge the lines
    inp = {l.split(" ", 1)[0]: l.rstrip("\n") for l in open(sys.argv[1])}
    out = {l.split(" ", 1)[0]: l.rstrip("\n") for l in open(sys.argv[2])}
    ids = sys.argv[3:] or list(out)
    for k in ids:
        base = parse_tokens(inp[k].split(" ", 2)[2].split())
        print(k, "|", judge(base, out[k]), "|", out[k].split(" || ")[0])
