"""exact_trace.py: the steps of the engine on the model of seed 7000272996995 (profile binary,
--columns, variant 5) in rational arithmetic next to the doubles of the trace
(trace_failing_run.txt). Every double is reproduced with Python floats (IEEE doubles, same
operations as the source lines named) and compared with the value the trace printed; next to it
stands the exact value for the model (Fractions).
"""
import math
import sys
from fractions import Fraction as F

sys.path.insert(0, "judge")
import exact as X

u = 2.0 ** -53


def two_sum(a, b):
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def show(name, value, exact=None, note=""):
    line = "  %-34s %-26r %-24s" % (name, value, float(value).hex())
    if exact is not None:
        line += " exact %s = %.20g" % (exact, float(exact))
        line += " | double - exact = %.6g" % float(F(value) - exact)
    if note:
        line += "  " + note
    print(line)


print("MODEL (exact): min 2 x0 - x1 + 4 x2;  row0: 4 x0 + 4 x1 - 4 x3 <= 0;  row1: -x1 - 4 x2 + 3 x3 + 4 x4 = -2;")
print("  x0, x1, x2, x4 binary; x3 continuous, x3 <= 3e19 (no lower bound)")
print()
print("STEP 1 (round 1, bound propagation, records only): x3 >= 0 from row 0 (min of x0 + x1), x3 <= 1 from row 1")
print("  exact: row0 gives x3 >= x0 + x1 >= 0; row1 gives 3 x3 = -2 + x1 + 4 x2 - 4 x4 <= 3. Both exact.")
print("STEP 2 (round 1, dual fixing): x0 = 0 (cost 2 > 0, no row holds it from below). Exact: every optimal point has x0 = 0.")
print("STEP 3 (make_explicit): x3 in [0, 1] explicit. The maximum activity of row 1 loses the term 3 * 3e19 = 9e19")
print("  and gets 3 * 1; the stored sum is exact (hi 3, lo 4 = 7), but max_term of that side stays 9e19.")
show("9e19 = 3 * 3e19", 3.0 * 3e19, F(3) * F(3e19))
print("STEP 4 (round 3, bound propagation on row 1): x2 >= (1 - (-2))/... exact: -4 x2 <= -2 - min(-x1 + 3 x3 + 4 x4) = -1,")
print("  x2 >= 1/4, rounded up: x2 = 1 (exact). Then 4 x4 <= 2 + x1 - 3 x3 <= 3, x4 <= 3/4: x4 = 0 (exact).")
print("STEP 5 (same call, row 1, lower side -2 with the maximum activity): the lower bound of x3.")
side = -2.0
# max activity of row 1 after x2 = 1, x4 = 0: -1*0 - 4*1 + 3*1 + 4*0 = -1 (stored hi -5, lo 4)
rest = -1.0 - 3.0 * 1.0  # without the own term 3 * upper(x3) = 3
residual = side - rest
cand = residual / 3.0
show("candidate 2/3", cand, F(2, 3))
updates = 11  # 10 updates of the side + 1 for the own term taken out (implied.hpp:99-107)
error = updates * u * u * 9e19
show("error bound of the rest", error, None, "= 11 * 2^-106 * 9e19 (activity_error, max_term 9e19); the true error of the stored sum is 0")
slack = 4.0 * u * abs(cand) + (error + 0.0 + 0.0) / 3.0
show("candidate_slack", slack, None, "= 4 u |2/3| + error / 3 (implied.hpp:169-181)")
L = cand - slack
show("lower bound of x3 written", L, F(2, 3))
assert L == float.fromhex("0x1.555555554c635p-1"), L.hex()
delta = F(2, 3) - F(L)
print("  delta = 2/3 - L = %.17g (exact rational %s)" % (float(delta), delta))
print("  A weaker bound than the row gives: valid for every point of the model. No point is lost here.")
print("  With the row rules on, row 1 is summed again before this call (rules_rows.cpp:178): the error bound is")
err2 = 5 * u * u * 4.0
L2 = cand - (4.0 * u * abs(cand) + err2 / 3.0)
show("  lower bound at the defaults", L2, F(2, 3))
print()
print("STEP 6 (round 3, row tightening, coefficient strengthening of row 0: 4 x1 - 4 x3 <= 0 over x3 >= L):")
M = 4.0 * 1.0 - 4.0 * L  # max activity, exact in doubles
show("max activity M = 4 - 4 L", M, F(4) - 4 * F(L))
a1 = M  # magnitude = d + error, error 3.45e-31 is below the rounding of d
b1 = (0.0 - 4.0 * 1.0) + a1 * 1.0
show("new coefficient of x1", a1, F(4, 3) + 4 * delta)
show("new upper side", b1, -F(8, 3) + 4 * delta)
assert a1 == float.fromhex("0x1.5555555567396p+0") and b1 == float.fromhex("-0x1.555555554c635p+1")
print("  exact for the bound L: (4/3 + 4 delta) x1 - 4 x3 <= -8/3 + 4 delta. At x1 = 1 it says x3 >= 1 (as row 0 did),")
print("  at x1 = 0 it says x3 >= L. Valid for every point of the model. With the bound 2/3 it would be 4/3 x1 - 4 x3 <= -8/3.")
print()
print("STEP 7 (round 3, doubleton equation row 1: -x1 + 3 x3 = 2): x3 = s x1 + o, substituted into row 0")
s = -(-1.0) / 3.0
o = 2.0 / 3.0
show("scale s", s, F(1, 3))
show("offset o", o, F(2, 3))
c = a1 + (-4.0) * s
t = b1 - (-4.0) * o
show("coefficient of x1 left", c, 4 * delta, "(alias_apply.hpp:158-164)")
show("upper side left", t, 4 * delta, "(shift_row_sides)")
assert c == float.fromhex("0x1.1e41p-36") and t == float.fromhex("0x1.1e4p-36")
assert F(c) == F(a1) - 4 * F(s) and F(t) == F(b1) + 4 * F(o)
print("  both doubles are the exact results for the ROUNDED map (no rounding in the two operations):")
print("    c = 4 delta + (4/3) 2^-54  : %s" % (F(c) - 4 * delta == F(4, 3) * F(2) ** -54))
print("    t = 4 delta - (4/3) 2^-53  : %s" % (F(t) - 4 * delta == -F(4, 3) * F(2) ** -53))
print("    c - t = 2^-52              : %s (%.3g)" % (F(c) - F(t) == F(2) ** -52, float(F(c) - F(t))))
print("  cancellation test (tol.cancellation 1e-12): |c| = %.4g against 1e-12 * (|a'| + |4 s|) = %.4g: kept" % (c, 1e-12 * (abs(a1) + abs(4.0 * s))))
print("  EXACT READING of the model: with the map of the equation, x3 = x1/3 + 2/3, the row is 4 delta x1 <= 4 delta,")
print("    that is x1 <= 1: nothing is cut. The engine's row is c x1 <= t with c > t: it excludes x1 = 1.")
print("    In the units of the row x1 = 1 is off by c - t = %.3g (1e-6 is the tolerance): rounding of the map." % float(F(c) - F(t)))
print("  FIRST STEP WHOSE RESULT NO EXACT READING GIVES: this row (it is the exact row only for the rounded map,")
print("    and the rounded map is not the equation: at x1 = 1 it gives x3 = 1 - 2^-54).")
print("  transfer of the bounds of x3 to x1 (alias_apply.hpp:90-100):")
lo = (L - o) / s
hi = (1.0 - o) / s
show("    lower of x1 from L", lo, (F(L) - F(2, 3)) / F(1, 3), "ceil(lo - 1e-6 - ...) = 0: no change")
show("    upper of x1 from 1", hi, F(1), "floor(hi + 1e-6 + ...) = 1: no change")
print()
print("STEP 8 (round 4, bound propagation on row 0: c x1 <= t, x1 integer in [0, 1]):")
cand1 = (t - 0.0) / c
show("candidate upper bound of x1", cand1, F(t) / F(c))
print("    exact for the model: 4 delta / (4 delta) = 1")
rounded = math.floor(cand1 + 4.0 * u * abs(cand1) + 1e-6)
print("    round_upper_integer: floor(%.17g + 4u|.| + 1e-6) = %d  -> x1 <= 0, x1 fixed at 0 (numerics.hpp:140, rules_bounds.cpp:36-49)" % (cand1, rounded))
print("    1 - candidate = %.6g in the units of the column (tolerance there 1e-6); in the units of the row: %.3g" % (1.0 - cand1, float(F(c) - F(t))))
print("  THE LOST POINT: x1 = 1 (with x3 = 1, x2 = 1, x0 = x4 = 0, objective 3) is cut by this fixing.")
print()

# ---- the judge ----
INF = None
m = {
    "cols": [[F(0), F(1), True, F(2)], [F(0), F(1), True, F(-1)], [F(0), F(1), True, F(4)], [INF, F(3e19), False, F(0)], [F(0), F(1), True, F(0)]],
    "rows": [[{0: F(4), 1: F(4), 3: F(-4)}, INF, F(0)], [{1: F(-1), 2: F(-4), 3: F(3), 4: F(4)}, F(-2), F(-2)]],
    "offset": F(0),
}
TOL = F(1, 10**6)


def brief(r):
    return "optimal %.17g at %s" % (float(r[1]), [float(v) for v in r[2]]) if r[0] == "optimal" else r[0]


base = X.solve(m)
rel = X.solve(X.relaxed(m, TOL))
tight = X.solve(X.tightened(m, TOL))
print("JUDGE (exact.py of the material, rational branch and bound)")
print("  exact model:          %s" % brief(base))
print("  relaxed by 1e-6:      %s" % brief(rel))
print("  tightened by 1e-6:    %s" % brief(tight))
xe = [F(0), F(0), F(1), F(o), F(0)]  # the engine's postsolved optimum (driver output)
rv, ri, cv, cj, iv = X.violations(m, xe)
print("  engine's point (0, 0, 1, fl(2/3), 0): objective %s, row violation %.3g (row %d), bound violation %.3g" % (X.objective(m, xe), float(rv), ri, float(cv)))
w = X.solve(X.witness(m, xe, TOL))
print("  witness reading of the engine's point (sides moved to its activities by at most 1e-6): %s" % brief(w))
wm = X.witness(m, xe, TOL)
print("    its rows: row0 upper %.17g, row1 [%.17g, %.17g]; x3 upper %.17g" % (float(wm["rows"][0][2]), float(wm["rows"][1][1]), float(wm["rows"][1][2]), float(wm["cols"][3][1])))
xb = [F(0), F(1), F(1), F(1), F(0)]
rv, ri, cv, cj, iv = X.violations(m, xb)
print("  base optimum (0, 1, 1, 1, 0): objective %s, row violation %s, bound violation %s; slack of row 0: %s, row 1 is an equation" % (X.objective(m, xb), rv, cv, F(0) - (4 * xb[0] + 4 * xb[1] - 4 * xb[3])))
# the smallest inward move of row 0 that loses the point
print("  a reading that loses it must move a side inward: row 0 '<= 0' read as '<= -e' with e > 0 gives (8/3)(x1 - 1) <= -e.")
for e in (F(1, 10**6), F(2) ** -52, F(1, 10**30)):
    r = copy = X.copy_model(m)
    r["rows"][0][2] = -e
    print("    row 0 upper side -%.3g: %s" % (float(e), brief(X.solve(r))))
# the reduced model before the fixing: one row c x1 <= t, x1 binary, cost -1, offset 4
red = {"cols": [[F(0), F(1), True, F(-1)]], "rows": [[{0: F(c)}, INF, F(t)]], "offset": F(4)}
print("  the engine's model before step 8 (c x1 <= t, x1 binary, cost -1, offset 4):")
print("    exact: %s | relaxed by 1e-6: %s" % (brief(X.solve(red)), brief(X.solve(X.relaxed(red, TOL)))))
print("    x1 = 1 violates its row by %.3g (within 1e-6 in the units of the row by a factor of %.3g)" % (float(F(c) - F(t)), float(TOL / (F(c) - F(t)))))

# ---- the stored model after each step, solved exactly, relaxed by 1e-6 and tightened by 1e-6 ----
print()
print("STORED MODEL AFTER EACH STEP (columns x0..x4 of the model; exact | relaxed by 1e-6)")


def stored(name, sm):
    print("  %-58s %s | %s" % (name, brief(X.solve(sm)), brief(X.solve(X.relaxed(sm, TOL)))))


def fixed(v):
    return [F(v), F(v), True, None]


def with_costs(cols):
    for j, c in enumerate(cols):
        c[3] = m["cols"][j][3]
    return cols


row0 = [{0: F(4), 1: F(4), 3: F(-4)}, INF, F(0)]
row1 = [{1: F(-1), 2: F(-4), 3: F(3), 4: F(4)}, F(-2), F(-2)]
s3 = {"cols": with_costs([fixed(0), [F(0), F(1), True, None], [F(0), F(1), True, None], [F(0), F(1), False, None], [F(0), F(1), True, None]]), "rows": [row0, row1], "offset": F(0)}
stored("after step 3 (x0 = 0, x3 in [0, 1])", s3)
s5 = {"cols": with_costs([fixed(0), [F(0), F(1), True, None], fixed(1), [F(L), F(1), False, None], fixed(0)]), "rows": [row0, row1], "offset": F(0)}
stored("after step 5 (x2 = 1, x4 = 0, x3 >= L)", s5)
row0s = [{0: F(4), 1: F(a1), 3: F(-4)}, INF, F(b1)]
s6 = {"cols": s5["cols"], "rows": [row0s, row1], "offset": F(0)}
stored("after step 6 (row 0 strengthened)", s6)
s7 = {"cols": [[F(0), F(1), True, F(-1)]], "rows": [[{0: F(c)}, INF, F(t)]], "offset": F(4)}
stored("after step 7 (x3 substituted; only x1 left)", s7)
s7x = {"cols": [[F(0), F(1), True, F(-1)]], "rows": [[{0: 4 * delta}, INF, 4 * delta]], "offset": F(4)}
stored("  the same with the map of the equation (exact)", s7x)
cdd = float(4 * delta)
s7d = {"cols": [[F(0), F(1), True, F(-1)]], "rows": [[{0: F(cdd)}, INF, F(cdd)]], "offset": F(4)}
stored("  the same with both numbers rounded once (%r)" % cdd, s7d)
s8 = {"cols": [[F(0), F(0), True, F(-1)]], "rows": [[{0: F(c)}, INF, F(t)]], "offset": F(4)}
stored("after step 8 (x1 = 0)", s8)
print("  the engine's row after step 7 is the exact row of the model whose row 1 reads -x1 - 4 x2 + 3 x3 + 4 x4 = -2 with")
print("  the map x3 = s x1 + o: at x1 = 1 that equation is off by 3 (s + o) - 3 = %.3g in the units of row 1." % float(3 * (F(s) + F(o)) - 3))
