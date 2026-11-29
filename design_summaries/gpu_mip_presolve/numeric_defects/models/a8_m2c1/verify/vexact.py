"""Verifier's exact arithmetic (own code, Python fractions). Recomputes every double of the failing
run from the model and compares with the doubles of my own trace (out/trace_fail.txt), and solves
every stored model exactly by enumeration."""
import itertools, math, re, sys
from fractions import Fraction as F

u = F(1, 2**53)
INF = None

def fl(x):
    """Round a Fraction to the nearest double (ties to even), as a Fraction."""
    return F(float(x)) if not isinstance(x, float) else F(x)

def hx(x):
    return float(x).hex()

# ---------- exact solver: integer columns enumerated, at most one continuous column per model ------
def solve(cols, rows, offset, shift_rows=None, shift_bounds=None):
    """cols: [lo, hi, is_int, cost]; rows: [dict col->coef, lo, hi]. Returns (value, x) or None.
    Fractions throughout. Continuous columns: handled when each row has at most one and they do not
    interact (true for every model here): interval per continuous column, best end by cost."""
    n = len(cols)
    ints = [j for j in range(n) if cols[j][2]]
    conts = [j for j in range(n) if not cols[j][2]]
    best = None
    ranges = []
    for j in ints:
        lo, hi = cols[j][0], cols[j][1]
        ranges.append(range(math.ceil(lo), math.floor(hi) + 1))
    for vals in itertools.product(*ranges):
        x = [None] * n
        for j, v in zip(ints, vals):
            x[j] = F(v)
        box = {j: [cols[j][0], cols[j][1]] for j in conts}
        ok = True
        for ent, lo, hi in rows:
            cs = [j for j in ent if j in box and ent[j] != 0]
            assert len(cs) <= 1
            fixed = sum(a * x[j] for j, a in ent.items() if j not in box)
            if not cs:
                if (lo is not None and fixed < lo) or (hi is not None and fixed > hi):
                    ok = False
                    break
                continue
            j = cs[0]
            a = ent[j]
            l = None if lo is None else (lo - fixed) / a
            h = None if hi is None else (hi - fixed) / a
            if a < 0:
                l, h = h, l
            if l is not None and (box[j][0] is None or l > box[j][0]):
                box[j][0] = l
            if h is not None and (box[j][1] is None or h < box[j][1]):
                box[j][1] = h
        if not ok:
            continue
        val = offset + sum(cols[j][3] * x[j] for j in ints)
        for j in conts:
            l, h = box[j]
            if l is not None and h is not None and l > h:
                ok = False
                break
            c = cols[j][3]
            if c > 0:
                assert l is not None
                x[j] = l
            elif c < 0:
                assert h is not None
                x[j] = h
            else:
                x[j] = l if l is not None else (h if h is not None else F(0))
            val += c * x[j]
        if not ok:
            continue
        if best is None or val < best[0]:
            best = (val, x)
    return best

def show(title, res):
    if res is None:
        print("  %-58s infeasible" % title)
    else:
        print("  %-58s optimum %s at (%s)" % (title, res[0], ", ".join(str(v) if v.denominator < 10**6 else "%.17g" % float(v) for v in res[1])))

def reading(cols, rows, tol, mode, point=None):
    """relaxed / tightened / witness readings as defined in the design material's judge."""
    c2 = [list(c) for c in cols]
    r2 = [[dict(r[0]), r[1], r[2]] for r in rows]
    if mode == "relaxed":
        for c in c2:
            if c[0] is not None: c[0] -= tol
            if c[1] is not None: c[1] += tol
            if c[2]:
                c[0] = F(math.ceil(c[0])); c[1] = F(math.floor(c[1]))
        for r in r2:
            if r[1] is not None: r[1] -= tol
            if r[2] is not None: r[2] += tol
    elif mode == "tightened":
        for c in c2:
            if c[2]: continue
            if c[0] is not None and c[1] is not None and c[1] - c[0] <= 2 * tol: continue
            if c[0] is not None: c[0] += tol
            if c[1] is not None: c[1] -= tol
        for r in r2:
            if r[1] is not None and r[2] is not None and r[2] - r[1] <= 2 * tol: continue
            if r[1] is not None: r[1] += tol
            if r[2] is not None: r[2] -= tol
    elif mode == "witness":
        cl = lambda v, lo, hi: max(lo, min(hi, v))
        for j, c in enumerate(c2):
            if c[2]: continue
            if c[0] is not None: c[0] = cl(point[j], c[0] - tol, c[0] + tol)
            if c[1] is not None: c[1] = cl(point[j], c[1] - tol, c[1] + tol)
        for r in r2:
            act = sum(a * point[j] for j, a in r[0].items())
            if r[1] is not None: r[1] = cl(act, r[1] - tol, r[1] + tol)
            if r[2] is not None: r[2] = cl(act, r[2] - tol, r[2] + tol)
    return c2, r2

if __name__ == "__main__":
    U = F(float(sys.argv[1])) if len(sys.argv) > 1 else F(3e19)
    tol = F(1, 10**6)
    # ---------- the model of seed 7000272996995 ----------
    cols = [[F(0), F(1), True, F(2)], [F(0), F(1), True, F(-1)], [F(0), F(1), True, F(4)],
            [None, U, False, F(0)], [F(0), F(1), True, F(0)]]
    rows = [[{0: F(4), 1: F(4), 3: F(-4)}, None, F(0)],
            [{1: F(-1), 2: F(-4), 3: F(3), 4: F(4)}, F(-2), F(-2)]]
    print("A. The model, exactly")
    base = solve(cols, rows, F(0))
    show("exact", base)
    show("relaxed by 1e-6", solve(*reading(cols, rows, tol, "relaxed"), F(0)))
    show("tightened by 1e-6", solve(*reading(cols, rows, tol, "tightened"), F(0)))
    eng = [F(0), F(0), F(1), F(0.66666666666666663), F(0)]
    viol1 = sum(a * eng[j] for j, a in rows[1][0].items()) - rows[1][1]
    print("  engine's point (0,0,1,fl(2/3),0): row 1 off by %.3g, row 0 activity %.17g" % (float(viol1), float(sum(a * eng[j] for j, a in rows[0][0].items()))))
    show("witness reading of the engine's point (judge's rule)", solve(*reading(cols, rows, tol, "witness", eng), F(0)))
    for e in (F(1, 10**6), F(2)**-52, F(1, 10**30)):
        r2 = [[dict(rows[0][0]), None, -e], rows[1]]
        show("row 0 read as <= -%.3g" % float(e), solve(cols, r2, F(0)))

    print("\nB. The steps, doubles recomputed and their exact values")
    # round 1: records x3 >= 0 (row 0: x3 >= x0 + x1 >= 0), x3 <= 1 (row 1); dual fixing x0 = 0 (cost 2 > 0, row 0 '<=' with +4: no down lock)
    # explicit: x3 in [0, 1]; row 1 max activity = 0 + 0 + 3*1 + 4*1 = 7, max_term stays 3*U
    max_term = 3 * U
    print("  3 * U = %.6g; counted as infinite: %s" % (float(max_term), max_term > F(10)**20))
    # round 3 on row 1 (upper side, min activity -1*1 - 4*1 + 3*0 + 0 = -5): x2 >= (side - rest)/a
    # x2: rest = -5 - (-4*1) = -1 ; (-2 - (-1)) / -4 = 1/4 lower  -> ceil -> 1 ; x4: rest = -5 ; (-2+5)/4 = 3/4 upper -> 0
    print("  x2 >= %s -> 1; x4 <= %s -> 0 (exact, integer rounding of 1/4 and 3/4)" % (F(-2 + 1, -4), F(-2 + 5, 4)))
    # lower side with max activity after x2 = 1, x4 = 0: 0 - 4 + 3 + 0 = -1; rest for x3 = -4
    cand_exact = F(-2 + 4, 3)
    cand = fl(F(2) / 3)  # dd_residual(-2, (-8, 4)) = 2 exactly, then / 3 rounded
    updates = 11
    err = fl(fl(fl(F(updates) * u) * u) * fl(max_term))  # activity_error: updates * u * u * max_term in doubles
    slack = fl(fl(fl(fl(4 * u) * cand)) + fl(err / 3))
    L = fl(cand - slack)
    print("  candidate x3 >= %s = %s (exact %s, diff %.3g)" % (hx(cand), "%.17g" % float(cand), cand_exact, float(cand_exact - cand)))
    print("  error bound %.6g (true error of the stored sum: 0); slack %.6g; bound L = %s = %.17g" % (float(err), float(slack), hx(L), float(L)))
    d = F(2, 3) - L
    print("  d = 2/3 - L = %s = %.6g  (outward: the bound is weaker than the row gives, valid)" % (d, float(d)))
    st1 = [[F(0), F(0), True, F(2)], [F(0), F(1), True, F(-1)], [F(1), F(1), True, F(4)], [L, F(1), False, F(0)], [F(0), F(0), True, F(0)]]
    show("stored model after round-3 propagation", solve(st1, rows, F(0)))
    # strengthening of row 0 (x0 fixed at 0): max activity = 4*1 - 4*L ; d0 = M - side
    M = fl(4 - 4 * L)
    exactM = 4 - 4 * L
    print("  strengthen row 0: magnitude %s = %.17g; exact 4 - 4L = 4/3 + 4d: %s" % (hx(M), float(M), M == exactM == F(4, 3) + 4 * d))
    side = fl(F(0) - 4 + M)
    print("  new side %s = %.17g; exact -4L = -8/3 + 4d: %s" % (hx(side), float(side), side == -4 * L == F(-8, 3) + 4 * d))
    rows2 = [[{0: F(4), 1: M, 3: F(-4)}, None, side], rows[1]]
    show("stored model after strengthening", solve(st1, rows2, F(0)))
    # check validity of the strengthened row against the old one over x1 in {0,1}, x3 in [L,1]
    for x1 in (0, 1):
        old = "x3 >= %s" % F(x1)
        new = (M * x1 - side) / 4
        print("    x1 = %d: old row: %s (with the bound: x3 >= %.17g); new row: x3 >= %.17g" % (x1, old, float(max(F(x1), L)), float(new)))
    # doubleton row 1 after rebuild: -x1 + 3 x3 = 2 -> x3 = s x1 + o
    s = fl(F(1) / 3); o = fl(F(2) / 3)
    print("  map: s = %s (1/3 - %.3g), o = %s (2/3 - %.3g)" % (hx(s), float(F(1, 3) - s), hx(o), float(F(2, 3) - o)))
    moved = fl(-4 * s)
    c = fl(M + moved)
    t = fl(side + 4 * o)   # shift_row_sides(row, a=-4, offset=o): side - a*o
    print("  c = M - 4 s = %s = %.17g (double op exact: %s)" % (hx(c), float(c), c == M - 4 * s))
    print("  t = side + 4 o = %s = %.17g (double op exact: %s)" % (hx(t), float(t), t == side + 4 * o))
    print("  exact with the equation's map (1/3, 2/3): coefficient = side = 4d = %.17g" % float(4 * d))
    print("  c - 4d = %s (= 4/3 * 2^-54: %s); t - 4d = %s (= -4/3 * 2^-53: %s); c - t = 2^%d" % (c - 4 * d, c - 4 * d == F(4, 3) * F(2)**-54, t - 4 * d, t - 4 * d == -F(4, 3) * F(2)**-53, round(math.log2(float(c - t)))))
    canc = F(1, 10**12) * (abs(M) + abs(moved))
    print("  cancellation test: |c| = %.3g <= %.3g ? %s" % (float(c), float(canc), abs(c) <= canc))
    st3 = [[F(0), F(1), True, F(-1)]]
    show("stored model after the substitution (c x1 <= t), offset 4", solve(st3, [[{0: c}, None, t]], F(4)))
    show("the same with the equation's exact map (4d x1 <= 4d)", solve(st3, [[{0: 4 * d}, None, 4 * d]], F(4)))
    show("the stored row relaxed by 1e-6 (c x1 <= t + 1e-6)", solve(st3, [[{0: c}, None, t + tol]], F(4)))
    print("  x1 = 1 violates the stored row by c - t = %.3g (row units); as a bound: x1 <= t/c = %s = %.17g, 1 - t/c = %.6g" % (float(c - t), t / c, float(t / c), float(1 - t / c)))
    q = fl(t / c)
    asked = fl(q + fl(fl(4 * u) * q))
    print("  propagation: candidate %s = %.17g; asked %.17g; floor(asked + 1e-6) = %d" % (hx(q), float(q), float(asked), math.floor(float(asked) + 1e-6)))
    print("  window of a residue c' with rounding 2^-52 that the integer rounding turns into 0: 2^-52 / c' > 1e-6 <=> c' < %.3g; kept by the cancellation test: c' > %.3g" % (float(F(2)**-52 / tol), float(canc)))
    # the engine's map as an exact statement about row 1
    print("  3 (s + o) - 3 = %.3g: the row 1 that the stored map stands for, at x1 = 1" % float(3 * (s + o) - 3))
    print("  fl(s + o) = %s: the postsolve of x1 = 1 would give x3 = %s" % (hx(fl(s + o)), fl(s + o)))
