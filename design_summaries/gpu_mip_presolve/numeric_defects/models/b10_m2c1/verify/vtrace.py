#!/usr/bin/env python3
"""Verifier's own re-derivation of the path of seed 7000069906455 in doubles and in rationals.

The double operations are those read in the engine sources of 20f600536:
  alias_forest.cpp read_edge:   scale = -parent/child, offset = rhs/child
  state_ops.cpp shifted_side:   dd_residual(side, two_prod(a, b))
  alias_apply.hpp substitute:   moved = a*scale; sum = old + moved
  implied.hpp candidate:        dd_residual(side, rest)/a
  rules_bounds.cpp:             round_lower_integer = ceil(l - 1e-6), round_upper_integer = floor(u + 1e-6)
  state_storage.cpp:            a side loses the terms of fixed columns by dd_residual(side, sum)
"""
from fractions import Fraction as F
import math
import sys

def fl(x):
    """Correctly rounded double of a rational (Python's int/int division rounds correctly)."""
    x = F(x)
    return x.numerator / x.denominator

def two_sum(a, b):
    s = a + b
    z = s - a
    e = (a - (s - z)) + (b - z)
    return s, e

def two_prod(a, b):
    p = a * b
    e = fl(F(a) * F(b) - F(p))      # fma(a, b, -p), exact
    return p, e

def dd_residual(side, hi, lo):
    d, e = two_sum(side, -hi)
    return d + (e - lo)

def shifted_side(side, a, b):
    hi, lo = two_prod(a, b)
    return dd_residual(side, hi, lo)

def dd_add_product(s, a, b):
    p, pe = two_prod(a, b)
    t, se = two_sum(s[0], p)
    return (t, s[1] + (se + pe))

def dd_sub_product(s, a, b):
    p, pe = two_prod(a, b)
    t, se = two_sum(s[0], -p)
    return (t, s[1] + (se - pe))

def show(name, d, exact=None):
    line = f"{name} = {d!r} ({float(d).hex()})"
    if exact is not None:
        diff = F(d) - F(exact)
        line += f" | exact {exact} | double - exact = {diff} = {float(diff):.6e}"
    print(line)

p2 = lambda k: F(2) ** k

print("== model (row 1 carries the factor 1000003)")
f = 1000003
# r0: -3 x1 + 3 x2 + 3 x3 + 3 x4 >= -12 ; r1: f*(3 x1 - 3 x2 - 3 x3 - 3 x4 >= 12)
# r2: 3 x1 + x2 + 11 x4 = 26 ; r3: 3 x1 + 3 x2 + 12 x4 = 27
print("row 1 coefficients", 3 * f, "side", 12 * f, "both exact doubles:", float(3 * f) == 3 * f, float(12 * f) == 12 * f)

print("\n== exact solution of the base model")
sols = []
for x3 in range(-1, 3):
    for x4 in range(0, 2):
        x2 = 0
        # r2 and r3 fix x1: 3 x1 = 26 - 11 x4 and 3 x1 = 27 - 12 x4
        a = F(26 - 11 * x4 - x2, 3)
        b = F(27 - 12 * x4 - 3 * x2, 3)
        if a != b:
            continue
        x1 = a
        if x1 > 9:
            continue
        if -3 * x1 + 3 * x2 + 3 * x3 + 3 * x4 >= -12 and 3 * x1 - 3 * x2 - 3 * x3 - 3 * x4 >= 12:
            sols.append((x1, x2, x3, x4))
print("feasible (x1, x2, x3, x4):", sols, "-> objective 1 + x0 - x3 - 3 x4 with x0 = -1e22:",
      [1 + F(-10**22) - s[2] - 3 * s[3] for s in sols])

print("\n== doubleton equation r2 (x2 = 0 fixed at the start): 3 x1 + 11 x4 = 26, root x4 (integer), child x1")
s = -11.0 / 3.0
o = 26.0 / 3.0
show("scale ", s, F(-11, 3))
show("offset", o, F(26, 3))
print("3 * (26/3 - offset) =", 3 * (F(26, 3) - F(o)), "= 2^-49:", 3 * (F(26, 3) - F(o)) == p2(-49))
print("-3 * (-11/3 - scale) =", -3 * (F(-11, 3) - F(s)), "; 2^-51 =", p2(-51), "; equal up to sign:", abs(3 * (F(-11, 3) - F(s))) == p2(-51))

print("\n== transfer of the bound x1 <= 9 to x4")
lower = (9.0 - o) / s
slack = 1e-6 / max(1.0, abs(s))
err = 4.0 * 2.0 ** -53
print("candidate lower of x4:", lower, "exact", (F(9) - F(26, 3)) / F(-11, 3), "-> ceil:", math.ceil(lower - slack - err * abs(lower)))

print("\n== substitution into r0, r1, r3")
rows = {
    0: dict(a=-3.0, root=3.0, lower=-12.0, upper=math.inf, exact_coef=F(14), exact_side=F(14)),
    1: dict(a=3.0 * f, root=-3.0 * f, lower=12.0 * f, upper=math.inf, exact_coef=F(-14000042), exact_side=F(-14000042)),
    3: dict(a=3.0, root=12.0, lower=27.0, upper=27.0, exact_coef=F(1), exact_side=F(1)),
}
state = {}
for r, d in rows.items():
    a = d["a"]
    moved = a * s
    coef = d["root"] + moved
    stored_map_coef = F(d["root"]) + F(a) * F(s)
    lo = shifted_side(d["lower"], a, o)
    stored_map_side = F(d["lower"]) - F(a) * F(o)
    print(f"row {r}: a = {a}")
    show("  coefficient of x4", coef, d["exact_coef"])
    print("    with the stored map applied exactly:", stored_map_coef, "=", float(stored_map_coef - d["exact_coef"]), "off the model")
    show("  lower side", lo, d["exact_side"])
    print("    with the stored map applied exactly:", float(stored_map_side - d["exact_side"]), "off the model; own rounding of the double:",
          float(F(lo) - stored_map_side))
    up = math.inf
    if math.isfinite(d["upper"]):
        up = shifted_side(d["upper"], a, o)
        show("  upper side", up, d["exact_side"])
    state[r] = dict(coef=coef, lower=lo, upper=up)

print("\nresidue of row 1: 1000003 * 2^-49 =", float(f * p2(-49)), "; 2^-29 =", float(p2(-29)),
      "; side - (-14000042) =", F(state[1]["lower"]) + 14000042, "== 2^-29:", F(state[1]["lower"]) + 14000042 == p2(-29))
print("ulp of a double next to 14000042:", math.ulp(14000042.0), "= 2^-29:", math.ulp(14000042.0) == 2.0 ** -29)

print("\n== exact reading of the stored rows after the substitution (x3 in -1..2, x4 in 0..1)")
c0 = (F(3.0), F(state[0]["coef"]), F(state[0]["lower"]))
c1 = (F(-3.0 * f), F(state[1]["coef"]), F(state[1]["lower"]))
c3 = (F(state[3]["coef"]), F(state[3]["lower"]))
best = None
for x3 in range(-1, 3):
    for x4 in range(0, 2):
        v0 = max(F(0), c0[2] - (c0[0] * x3 + c0[1] * x4))
        v1 = max(F(0), c1[2] - (c1[0] * x3 + c1[1] * x4))
        v3 = abs(c3[0] * x4 - c3[1])
        worst = max(v0, v1, v3)
        if best is None or worst < best[0]:
            best = (worst, x3, x4, v0, v1, v3)
print("smallest largest row violation over the integer points:", float(best[0]), "at (x3, x4) =", best[1:3],
      "violations r0, r1, r3:", [float(v) for v in best[3:]])
print("  == 2^-29:", best[0] == p2(-29), "; tolerance 1e-6 is", float(F(1, 10**6) / best[0]), "times that")
print("  in the units of the base row of row 1 (divide by 1000003):", float(best[0] / f))

print("\n== round 2, bound propagation on the stored rows (x3 in [-1, 2], x4 in [0, 1])")
# r0: 3 x3 + 14 x4 >= L0.  lower side with the maximum activity.
L0 = state[0]["lower"]
# candidate for x3 (a = 3 > 0, lower side -> lower bound): rest = max activity without x3 = 14 * 1
rest = dd_add_product((0.0, 0.0), 14.0, 1.0)
cand = dd_residual(L0, rest[0], rest[1]) / 3.0
show("r0 -> x3 lower candidate", cand, (F(14) - 14) / 3)
x3_lower = math.ceil(cand - 1e-6)
print("   rounded:", x3_lower, "-> x3 >= 0 (was -1)")
# candidate for x4 from r0 with x3 at its upper bound 2: rest = 3*2
rest = dd_add_product((0.0, 0.0), 3.0, 2.0)
cand = dd_residual(L0, rest[0], rest[1]) / 14.0
show("r0 -> x4 lower candidate", cand, F(14 - 6, 14))
print("   rounded:", math.ceil(cand - 1e-6), "= upper bound 1 -> x4 fixed at 1")
# r1: -3000009 x3 - 14000042 x4 >= L1: lower side with the max activity; x3 has a < 0 -> upper bound of x3.
L1 = state[1]["lower"]
# max activity without x3: -14000042 * x4 with x4 fixed at 1 (max activity bound of a negative coefficient is the lower bound = 1)
rest = dd_add_product((0.0, 0.0), -14000042.0, 1.0)
cand = dd_residual(L1, rest[0], rest[1]) / (-3.0 * f)
show("r1 -> x3 upper candidate", cand, F(0))
x3_upper = math.floor(cand + 1e-6)
print("   rounded:", x3_upper, "= lower bound -> x3 fixed at 0")
# r3: x4 = 1 + 2^-49 : candidate lower/upper for x4
cand = state[3]["lower"] / state[3]["coef"]
print("r3 -> x4 candidates:", cand, "ceil(c - 1e-6) =", math.ceil(cand - 1e-6), "floor(c + 1e-6) =", math.floor(cand + 1e-6))

print("\n== the terms of the fixed columns x3 = 0, x4 = 1 leave the sides")
final = {}
for r in (0, 1, 3):
    a3 = {0: 3.0, 1: -3.0 * f, 3: None}[r]
    s_ = (0.0, 0.0)
    if a3 is not None:
        s_ = dd_add_product(s_, a3, -0.0)
    s_ = dd_add_product(s_, state[r]["coef"], 1.0)
    lo = dd_residual(state[r]["lower"], s_[0], s_[1])
    final[r] = lo
    show(f"row {r} lower side", lo, F(0))
print("row 0: 0 >= -2^-49:", F(final[0]) == -p2(-49), "; row 1: 0 >= 2^-29:", F(final[1]) == p2(-29),
      "; row 3: 0 = 2^-49:", F(final[3]) == p2(-49))

print("\n== size of the defect")
viol = max(F(0), F(final[1]))
print("every point of the reduced model misses row 1 by", float(viol), "(the row has no entries)")
print("  tolerance 1e-6 / violation =", float(F(1, 10**6) / viol))
print("  oracle allowance for a row without a line column: 1e-9 * max(1, terms, |side|) = 1e-9 ->",
      "violated" if 0.0 < final[1] - 1e-9 * max(1.0, 0.0, abs(final[1])) else "accepted")
print("  row 3 (0 = 2^-49): missed by", float(F(final[3])), "; row 0 holds")

print("\n== postsolve of the reduced point x0 = -1e22")
x4 = 1.0
x1 = s * x4 + o
show("x1 = scale * 1 + offset", x1, F(5))
print("   exact value of the stored map at 1:", F(s) + F(o), "= 5 -", 5 - (F(s) + F(o)))
x = [F(-10**22), F(x1), F(0), F(0), F(1)]
r0 = -3 * x[1] + 3 * x[2] + 3 * x[3] + 3 * x[4]
r1 = f * (3 * x[1] - 3 * x[2] - 3 * x[3] - 3 * x[4])
r2 = 3 * x[1] + x[2] + 11 * x[4]
r3 = 3 * x[1] + 3 * x[2] + 12 * x[4]
print("  rows of the model at the postsolved point:", r0, ">= -12;", r1, ">=", 12 * f, ";", r2, "= 26;", r3, "= 27")
obj = 1 + x[0] - x[3] - 3 * x[4]
print("  objective, exact:", obj, "; reduced objective offset -2 + x0 =", -2 + x[0])
