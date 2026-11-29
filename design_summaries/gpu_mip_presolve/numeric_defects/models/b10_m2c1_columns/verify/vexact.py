#!/usr/bin/env python3
"""Verifier's own exact arithmetic (fractions) for seed 7000268437029. No file of the triage is read.
Doubles are Python floats (IEEE binary64, round to nearest even); Fraction(float) is exact."""
from fractions import Fraction as F
from itertools import product
import math

INF = float('inf')
def fl(q):            # correctly rounded double of a rational
    return float(q)   # Fraction.__float__ rounds to nearest even (CPython: exact integer division)
def hx(x): return float(x).hex()

# ---- the model the presolve gets (scaled), as rationals
row_scale = [262144, 1, 1000003, 3, 1, 1]
rows = [  # (lower, upper, {col: coef}) of the base model
 (-INF, 3,  {1: 2, 2: 2, 4: 2}),
 (4, 4,     {0: 3, 2: 3, 5: 1}),
 (4, 4,     {0: 3, 2: 3, 6: -3}),
 (3, INF,   {0: 3, 2: 3}),
 (11, 11,   {2: -1, 3: -1}),
 (-3, INF,  {1: -2, 2: -2, 7: -1}),
]
col_lower = [-INF, -INF, -11, 0, 0, 0, 0, 0]
col_upper = [INF, 9, -8, 1, 1, 1, 1, 1]
cost = [-2, -2, 1, -3, -3, -2, -3, 0]
col_type = [0, 1, 1, 1, 1, 1, 1, 1]

def scaled(rows, row_scale):
    out = []
    for (lo, up, cs), f in zip(rows, row_scale):
        out.append((lo * f if lo != -INF else lo, up * f if up != INF else up, {j: a * f for j, a in cs.items()}))
    return out

def solve_exact(rows, relax=F(0), enum_cols=(2, 3, 4, 5, 6, 7), line_cols=(0, 1)):
    """Exact optimum by enumeration of the bounded integer columns; each line column is an interval.
    Every row is relaxed by `relax` on each finite side (in the units of the row)."""
    best = None
    ranges = [range(int(col_lower[j]), int(col_upper[j]) + 1) for j in enum_cols]
    feasible = 0
    for vals in product(*ranges):
        x = dict(zip(enum_cols, vals))
        lo = {j: (F(col_lower[j]) if col_lower[j] != -INF else None) for j in line_cols}
        up = {j: (F(col_upper[j]) if col_upper[j] != INF else None) for j in line_cols}
        ok = True
        for (rl, ru, cs) in rows:
            act = sum(F(a) * x[j] for j, a in cs.items() if j in x)
            lines = [j for j in cs if j in line_cols]
            assert len(lines) <= 1
            l = None if rl == -INF else F(rl) - relax - act
            u = None if ru == INF else F(ru) + relax - act
            if not lines:
                if (l is not None and l > 0) or (u is not None and u < 0): ok = False; break
                continue
            j = lines[0]; a = F(cs[j])
            a_lo = None if (l if a > 0 else u) is None else (l if a > 0 else u) / a
            a_up = None if (u if a > 0 else l) is None else (u if a > 0 else l) / a
            if a_lo is not None and (lo[j] is None or a_lo > lo[j]): lo[j] = a_lo
            if a_up is not None and (up[j] is None or a_up < up[j]): up[j] = a_up
        if not ok: continue
        obj = sum(F(cost[j]) * v for j, v in x.items())
        for j in line_cols:
            l, u = lo[j], up[j]
            if col_type[j] == 1:
                l = None if l is None else F(math.ceil(l)); u = None if u is None else F(math.floor(u))
            if l is not None and u is not None and l > u: ok = False; break
            c = cost[j]
            v = u if c < 0 else l
            if v is None and c != 0: ok = 'unbounded'; break
            if v is None: v = l if l is not None else (u if u is not None else F(0))
            x[j] = v; obj += F(c) * v
        if ok is not True:
            if ok == 'unbounded': return 'unbounded', None
            continue
        feasible += 1
        if best is None or obj < best[0]: best = (obj, dict(x))
    return ('optimal', best, feasible) if best else ('infeasible', None, 0)

M = scaled(rows, row_scale)
print("== 1. the model, exact")
for name, mod in (("base model", rows), ("model the presolve gets", M)):
    r = solve_exact(mod)
    print(f"  {name}: {r[0]}, optimum {r[1][0]} = {float(r[1][0])!r}, feasible assignments {r[2]}, x = {[str(r[1][1][j]) for j in range(8)]}")
    assert r[1][0] == F(-170, 3)

print("== 2. round 1 before the doubleton rule, exact integers")
# forcing row r4: -x2 - x3 = 11, largest activity 11 + 0 = 11
assert -col_lower[2] - col_lower[3] == 11
x2, x3 = -11, 0
# r5 smallest activity with x2 = -11: -2*9 + 22 - 1 = 3 >= -3 ; r0 largest activity 524288 * (9 - 11 + 1)
assert -2 * 9 - 2 * x2 - 1 == 3 and 524288 * (9 + x2 + 1) == -524288 <= 786432
# singleton row r3: 9 x0 + 9 x2 >= 9
assert F(9 - 9 * x2, 9) == 12
# sides after the fixed term of x2 moved
r1_side = 4 - 3 * x2; r2_side = 4000012 - 3000009 * x2
assert (r1_side, r2_side) == (37, 37000111)
offset0 = cost[2] * x2 + cost[3] * x3 + cost[1] * 9 + cost[4] * 1 + cost[7] * 0
assert offset0 == -32
print("  r1: 3 x0 + x5 = 37 ; r2: 3000009 x0 - 3000009 x6 = 37000111 ; offset", offset0)

print("== 3. the doubleton map x0 = scale * x5 + offset (alias_forest.cpp read_edge: -parent/child, rhs/child)")
scale = -1.0 / 3.0
offset = 37.0 / 3.0
print("  scale ", repr(scale), hx(scale), " double - exact =", F(scale) - F(-1, 3), "=", float(F(scale) - F(-1, 3)))
print("  offset", repr(offset), hx(offset), " double - exact =", F(offset) - F(37, 3), "=", float(F(offset) - F(37, 3)))
assert scale == float.fromhex('-0x1.5555555555555p-2') and offset == float.fromhex('0x1.8aaaaaaaaaaabp+3')
assert F(scale) - F(-1, 3) == F(1, 3 * 2**54) and F(offset) - F(37, 3) == F(1, 3 * 2**49)

print("== 4. bounds of x0 to the root x5 (alias_apply.hpp transfer_bounds)")
upper = (12.0 - offset) / scale
print("  (12 - offset) / scale =", repr(upper), "; exact (12 - 37/3)/(-1/3) =", F(12 - F(37, 3)) / F(-1, 3))
slack = 1e-6 / max(1.0, abs(scale)); err = 4 * 2.0**-53
print("  floor(upper + slack + 4u|upper|) =", math.floor(upper + slack + err * abs(upper)))
assert math.floor(upper + slack + err * abs(upper)) == 1

print("== 5. substitution into r2 (a = 3000009)")
a = 3000009.0
moved = a * scale
print("  a * scale =", repr(moved), "exact a * fl(-1/3) =", float(F(a) * F(scale)), "exact a * (-1/3) =", F(a) * F(-1, 3))
assert moved == -1000003.0
exact_shift = F(37000111) - F(a) * F(offset)       # what side - a * offset is for the stored offset
print("  37000111 - a * offset(double), exact =", exact_shift, "=", repr(float(exact_shift)), hx(float(exact_shift)))
assert exact_shift == F(-1000003, 2**49) and F(float(exact_shift)) == exact_shift   # representable: no further rounding
assert float(exact_shift) == float.fromhex('-0x1.e8486p-30')
print("  with the exact offset 37/3 the side is", F(37000111) - F(a) * F(37, 3))
print("  residue = a * (offset - 37/3) =", F(a) * (F(offset) - F(37, 3)), "; in tolerances:", float(-exact_shift / F(1, 10**6)))
print("  in the units of the base row (factor 1000003):", float(-exact_shift / 1000003))

print("== 6. cost and offset")
c5 = -2.0 + (-2.0) * scale
print("  cost of x5 =", repr(c5), hx(c5), "exact", F(-2) + F(-2) * F(-1, 3))
off_exact_stored = F(-32) + F(-2) * F(offset)
print("  offset = -32 - 2 * offset(double) =", repr(float(off_exact_stored)), hx(float(off_exact_stored)), "exact -170/3; difference", float(F(float(off_exact_stored)) - F(-170, 3)))

print("== 7. the reduced model: -1000003 x5 - 3000009 x6 = s, s =", float(exact_shift), ", x5, x6 binary")
s = exact_shift
for x5, x6 in product((0, 1), (0, 1)):
    act = F(-1000003) * x5 + F(-3000009) * x6
    print(f"  ({x5}, {x6}): activity {act}, |activity - side| = {float(abs(act - s))!r}")
need = min(abs(F(-1000003) * x5 + F(-3000009) * x6 - s) for x5, x6 in product((0, 1), (0, 1)))
print("  exact reading: infeasible (no integer point). Smallest relaxation of the row with a point:", need, "=", repr(float(need)))
for eps in (F(1, 10**6), F(1, 10**8), F(1, 10**9)):
    pts = [(x5, x6) for x5, x6 in product((0, 1), (0, 1)) if abs(F(-1000003) * x5 + F(-3000009) * x6 - s) <= eps]
    obj = [float(F(c5) * p[0] + F(-3) * p[1] + F(float(off_exact_stored))) for p in pts]
    print(f"  relaxed by {float(eps):g}: points {pts}, objective {obj}")
print("  oracle (tests/oracle.cpp solve): side no integer -> slack 1e-9 * max(1, sum|a x|, |side|) = 1e-9 at (0,0); 0 > s + 1e-9 :", 0 > float(s) + 1e-9)

print("== 8. the reduced point (0, 0) postsolved: x0 = scale * 0 + offset")
x = [scale * 0 + offset, 9, -11, 0, 1, 0, 0, 0]
worst = 0
for i, (lo, up, cs) in enumerate(M):
    act = sum(F(aa) * F(x[j]) for j, aa in cs.items())
    v = max(F(0), (F(lo) - act) if lo != -INF else F(0), (act - F(up)) if up != INF else F(0))
    worst = max(worst, v)
    print(f"  row {i}: activity - nearest side: violation {float(v)!r}  (in tolerances of 1e-6: {float(v) * 1e6:.4g})")
obj = sum(F(c) * F(v) for c, v in zip(cost, x))
print("  objective", repr(float(obj)), "exact difference to -170/3:", float(obj - F(-170, 3)))
print("  the two doubles around 37/3 in row 2 (3000009 x0 = 37000111):")
for cand in (offset, math.nextafter(offset, 0.0)):
    print("    x0 =", repr(cand), "residual", float(abs(F(3000009) * F(cand) - 37000111)))

print("== 9. the residue for another row factor f: side = 37 f - 3 f * offset = -f * 2^-49 (exact, before rounding)")
for f in (1, 256, 262144, 562949, 562950, 999999, 1000003, 2**20, 562949953, 562949954, 10**9 + 7):
    e = F(37 * f) - F(3 * f) * F(offset)
    assert e == F(-f, 2**49)
    print(f"  f = {f}: {float(e)!r}  oracle 1e-9: {'fail' if abs(e) > F(1, 10**9) else 'pass'}; engine 1e-6: {'beyond' if abs(e) > F(1, 10**6) else 'within'}")

print("== 10. F9 as written (map in double-double, one exact fold, rounded once)")
lo_part = math.fma(-offset, 3.0, 37.0) / 3.0 if hasattr(math, 'fma') else float((F(37) - F(offset) * 3) / 3)
print("  offset_low = fl((37 - 3 * offset) / 3) =", repr(lo_part), hx(lo_part))
dd = F(offset) + F(lo_part)
print("  offset + offset_low - 37/3 =", dd - F(37, 3), "=", float(dd - F(37, 3)))
e = F(37000111) - F(a) * dd
print("  37000111 - a * (offset + offset_low), exact =", e, "=", repr(float(e)))
print("  the prototype's form: side after the shift minus fl(a * offset_low) =", F(float(exact_shift)) - F(a * lo_part), " (a * offset_low =", repr(a * lo_part), ")")

print("== 11. the reading of the model within the tolerance that has the postsolved point (sides of rows 1, 2 moved to its activity)")
Mw = [list(r) for r in M]
xs = [offset, 9, -11, 0, 1, 0, 0, 0]
moved = []
for i in (1, 2):
    act = sum(F(aa) * F(xs[j]) for j, aa in M[i][2].items())
    moved.append((i, float(act - F(M[i][0]))))
    Mw[i] = (act, act, M[i][2])
# solve_exact takes sides as given: pass Fractions
def solve_w(rows):
    best = None
    for vals in product(*[range(int(col_lower[j]), int(col_upper[j]) + 1) for j in (2, 3, 4, 5, 6, 7)]):
        x = dict(zip((2, 3, 4, 5, 6, 7), vals))
        lo = {0: None, 1: None}; up = {0: None, 1: F(9)}
        ok = True
        for (rl, ru, cs) in rows:
            act = sum(F(a) * x[j] for j, a in cs.items() if j in x)
            lines = [j for j in cs if j in (0, 1)]
            l = None if rl == -INF else F(rl) - act
            u = None if ru == INF else F(ru) - act
            if not lines:
                if (l is not None and l > 0) or (u is not None and u < 0): ok = False; break
                continue
            j = lines[0]; a = F(cs[j])
            a_lo = None if (l if a > 0 else u) is None else (l if a > 0 else u) / a
            a_up = None if (u if a > 0 else l) is None else (u if a > 0 else l) / a
            if a_lo is not None and (lo[j] is None or a_lo > lo[j]): lo[j] = a_lo
            if a_up is not None and (up[j] is None or a_up < up[j]): up[j] = a_up
        if not ok: continue
        if lo[1] is not None: lo[1] = F(math.ceil(lo[1]))
        up[1] = F(math.floor(up[1]))
        if any(lo[j] is not None and up[j] is not None and lo[j] > up[j] for j in (0, 1)): continue
        x[0] = up[0]; x[1] = up[1]          # both costs are negative
        obj = sum(F(cost[j]) * F(v) for j, v in x.items())
        if best is None or obj < best[0]: best = (obj, dict(x))
    return best
w = solve_w(Mw)
print("  sides moved by", moved, "(row units)")
print("  optimum of that reading:", float(w[0]), "at x0 =", float(w[1][0]), "x5, x6 =", w[1][5], w[1][6], "; equals the postsolved point:", [F(v) for v in xs] == [w[1][j] for j in range(8)])
print("  its objective minus the engine's reduced offset -56.666666666666671 (as a double):", float(w[0] - F(-56.666666666666671)))
