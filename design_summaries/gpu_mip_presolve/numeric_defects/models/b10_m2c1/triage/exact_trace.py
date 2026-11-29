#!/usr/bin/env python3
"""exact_trace.py: the decisive doubles of the two traces next to their exact values.

Every step of the engine that the trace build printed (out/m2c1.trace.txt, out/b10.trace.txt) is
recomputed twice: with the engine's own double operations (two_prod, dd_residual, as in
include/gprs/numerics.hpp and src/state_ops.cpp), which must give the double of the trace (the
hexadecimal literals below are copied from the trace and asserted), and in rational arithmetic
from the data of the model. The exact solver is judge/exact.py, a copy of
numeric_defects/design/material/repro/tools/exact.py.

  python3 exact_trace.py
"""
import math, os, sys
from fractions import Fraction as F

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "judge"))
sys.dont_write_bytecode = True
import exact  # noqa: E402

TOL = F(1, 10**6)


def fl(q):
    """Nearest double of a rational (round to nearest even), as float."""
    return float(q)


def two_prod(a, b):
    p = a * b
    return p, float(F(a) * F(b) - F(p))


def two_sum(a, b):
    s = a + b
    return s, float(F(a) + F(b) - F(s))


def dd_residual(side, hi, lo):
    d, error = two_sum(side, -hi)
    return d + (error - lo)


def shifted_side(side, a, b):
    hi, lo = two_prod(a, b)
    return dd_residual(side, hi, lo)


def show(name, double, exact_value, unit=None):
    d = F(double)
    line = "  %-46s double %-24s (%s)  exact %s" % (name, repr(double), double.hex(), frac(exact_value))
    diff = d - exact_value
    line += "   double - exact = %s" % sci(diff)
    if unit is not None:
        line += " = %s of the tolerance 1e-6 in %s" % (sci(abs(diff) / TOL), unit)
    print(line)


def frac(q):
    q = F(q)
    if q.denominator == 1:
        return str(q.numerator)
    return "%d/%d (%.17g)" % (q.numerator, q.denominator, float(q))


def sci(q):
    q = F(q)
    if q == 0:
        return "0"
    # as a power of two times an odd rational when that is short
    n, d = q.numerator, q.denominator
    e = 0
    while n % 2 == 0:
        n //= 2
        e += 1
    while d % 2 == 0:
        d //= 2
        e -= 1
    if abs(n) < 10**8 and d < 10**8:
        core = ("%d" % n) if d == 1 else "%d/%d" % (n, d)
        return "%s * 2^%d (%.6g)" % (core, e, float(q)) if e != 0 else "%s (%.6g)" % (core, float(q))
    return "%.17g" % float(q)


def check(double, hexadecimal, what):
    if double != float.fromhex(hexadecimal):
        raise SystemExit("MISMATCH with the trace: %s: emulated %s, trace %s" % (what, double.hex(), hexadecimal))


def min_max_violation(rows, boxes):
    """Smallest largest row violation over the integer points of the boxes; rows are
    (entries {col: coef}, lower or None, upper or None), all exact."""
    import itertools
    best = None
    for point in itertools.product(*[range(lo, hi + 1) for lo, hi in boxes]):
        worst = F(0)
        for entries, lower, upper in rows:
            act = sum(a * point[j] for j, a in entries.items())
            if lower is not None and act < lower:
                worst = max(worst, lower - act)
            if upper is not None and act > upper:
                worst = max(worst, act - upper)
        if best is None or worst < best[0]:
            best = (worst, point)
    return best


# =====================================================================================
print("=" * 100)
print("m2c1: profile parallel_scale, seed 7000069906455 (out/m2c1.trace.txt)")
print("=" * 100)
m = exact.load_rows_first(os.path.join(here, "out", "m2c1.model.txt"))
r = exact.solve(m)
print("The model in exact arithmetic (judge/exact.py): %s, optimum %s at x = %s" % (r[0], frac(r[1]), [frac(v) for v in r[2]]))
exact_opt = r[1]

print("\nRound 1, doubleton: edge r2 after the fixed x2 = 0 left: 3 x1 + 11 x4 = 26; child x1 (continuous), root x4 (integer)")
s_d = -11.0 / 3.0
o_d = 26.0 / 3.0
check(s_d, "-0x1.d555555555555p+1", "scale")
check(o_d, "0x1.1555555555555p+3", "offset")
s, o = F(-11, 3), F(26, 3)
show("scale  = -11/3", s_d, s)
show("offset = 26/3", o_d, o)
print("  3 * (26/3 - offset) = %s; 3 * (scale + 11/3) = %s" % (sci(3 * (o - F(o_d))), sci(3 * (F(s_d) - s))))

rows = {  # row: (coefficient of x1, old coefficient of x4, lower, upper, row unit)
    "r0": (-3.0, 3.0, -12.0, None, "row 0 (scale 1)"),
    "r1": (3000009.0, -3000009.0, 12000036.0, None, "row 1 (scale 1,000,003)"),
    "r3": (3.0, 12.0, 27.0, 27.0, "row 3 (scale 1)"),
}
trace_side = {"r0": "0x1.bffffffffffffp+3", "r1": "-0x1.ab3f53fffffffp+23", "r3": "0x1.0000000000008p+0"}
trace_coef = {"r0": "0x1.cp+3", "r1": "-0x1.ab3f54p+23", "r3": "0x1p+0"}
stored = {}
for name, (a, old, lower, upper, unit) in rows.items():
    side = lower
    moved = a * s_d
    coef = old + moved
    new_side = shifted_side(side, a, o_d)
    check(coef, trace_coef[name], name + " coefficient")
    check(new_side, trace_side[name], name + " side")
    exact_coef = F(old) + F(a) * s           # the model read exactly
    exact_side = F(side) - F(a) * o
    map_coef = F(old) + F(a) * F(s_d)        # the stored map applied without rounding
    map_side = F(side) - F(a) * F(o_d)
    print("  %s: substitute x1 (coefficient %g)" % (name, a))
    show("    coefficient of x4, model exact", coef, exact_coef)
    show("    coefficient of x4, stored map exact", coef, map_coef)
    show("    side, model exact", new_side, exact_side, unit)
    show("    side, stored map exact", new_side, map_side, unit)
    stored[name] = (coef, new_side, upper is not None)

print("\nThe stored model after this step, read exactly (columns x3 in {-1..2}, x4 in {0, 1}):")
after = [
    ({0: F(3), 1: F(stored["r0"][0])}, F(stored["r0"][1]), None),
    ({0: F(-3000009), 1: F(stored["r1"][0])}, F(stored["r1"][1]), None),
    ({1: F(stored["r3"][0])}, F(stored["r3"][1]), F(stored["r3"][1])),
]
t, point = min_max_violation(after, [(-1, 2), (0, 1)])
print("  r0: 3 x3 + 14 x4 >= 14 - 2^-49;  r1: -3000009 x3 - 14000042 x4 >= -14000042 + 2^-29;  r3: x4 = 1 + 2^-49")
print("  smallest largest row violation over its integer points: %s at (x3, x4) = %s  -> no exact point; a point within %s of the tolerance"
      % (sci(t), point, sci(t / TOL)))
model_after = [
    ({0: F(3), 1: F(14)}, F(14), None),
    ({0: F(-3000009), 1: F(-14000042)}, F(-14000042), None),
    ({1: F(1)}, F(1), F(1)),
]
t0, point0 = min_max_violation(model_after, [(-1, 2), (0, 1)])
print("  the same rows from the exact map (14, -14000042, 1): violation %s at %s" % (sci(t0), point0))

print("\nRound 2, bound propagation on the stored rows (candidate = (side - rest) / a, then the integer rounding with 1e-6)")
side0, side1 = stored["r0"][1], stored["r1"][1]
# r0 lower side, x3 >=: rest = 14 * upper(x4) = 14
c = dd_residual(side0, 14.0, 0.0) / 3.0
check(c, "-0x1.5555555555555p-51", "candidate x3 >=")
show("r0: x3 >= (side - 14) / 3", c, F(0))
print("      rounded: x3 >= ceil(candidate - rounding - 1e-6) = %d (the exact reading gives x3 >= 0)" % math.ceil(c - 4 * 2.0**-53 * abs(c) - 1e-6))
# r0 lower side, x4 >=: rest = 3 * upper(x3) = 6
c = dd_residual(side0, 6.0, 0.0) / 14.0
check(c, "0x1.2492492492491p-1", "candidate x4 >=")
show("r0: x4 >= (side - 6) / 14", c, F(8, 14))
print("      rounded: x4 >= %d = its upper bound: x4 is fixed at 1 (the exact reading: 4/7 -> 1)" % math.ceil(c - 4 * 2.0**-53 * abs(c) - 1e-6))
# r1 lower side, x3 <=: rest = -14000042 * 1 (x4 fixed)
c = dd_residual(side1, -14000042.0, 0.0) / -3000009.0
check(c, "-0x1.65e9b1b0d0f22p-51", "candidate x3 <=")
show("r1: x3 <= (side + 14000042) / -3000009", c, F(0))
print("      rounded: x3 <= floor(candidate + rounding + 1e-6) = %d = its lower bound: x3 is fixed at 0 (the exact reading gives x3 <= 0)"
      % math.floor(c + 4 * 2.0**-53 * abs(c) + 1e-6))

print("\nRebuild after the cascade of round 2: the terms of the fixed columns x3 = 0, x4 = 1 leave the sides")
final = {}
for name, fixed, hexadecimal, unit, exact_value in (
        ("r0", 14.0, "-0x1p-49", "row 0 (scale 1)", F(0)),
        ("r1", -14000042.0, "0x1p-29", "row 1 (scale 1,000,003)", F(0)),
        ("r3", 1.0, "0x1p-49", "row 3 (scale 1)", F(0))):
    v = dd_residual(stored[name][1], fixed, 0.0)
    check(v, hexadecimal, name + " rebuilt side")
    show("%s: side - fixed terms (%g)" % (name, fixed), v, exact_value, unit)
    final[name] = v

print("\nThe reduced model: three rows without entries, one column x0 without entries")
reduced = exact.load_rows_first(os.path.join(here, "out", "m2c1.reduced.txt"))
worst = F(0)
for i, (entries, lower, upper) in enumerate(reduced["rows"]):
    v = F(0)
    if lower is not None and 0 < lower:
        v = lower
    if upper is not None and 0 > upper:
        v = max(v, -upper)
    worst = max(worst, v)
    print("  reduced row %d: %s <= 0 <= %s: violated by %s (every point: the row has no entry)"
          % (i, "-inf" if lower is None else sci(lower), "inf" if upper is None else sci(upper), sci(v)))
print("  smallest largest violation over all points: %s = %.17g; tolerance / violation = %.6g"
      % (sci(worst), float(worst), float(TOL / worst)))
print("  in the units of the base row (row 1 = 1,000,003 * base row): %.6g" % float(worst / 1000003))
print("  exact solver on the reduced model as stored: %s" % (exact.solve(reduced)[0],))
rel = exact.solve(exact.relaxed(reduced, TOL))
print("  exact solver on the reduced model with every side and bound moved outward by 1e-6: %s, optimum %s (x0 = -1e22 - 1e-6 there)"
      % (rel[0], frac(rel[1])))
# the reduced model without its rows: what a reader that accepts the three rows optimises
free = exact.copy_model(reduced)
free["rows"] = []
opt = exact.solve(free)
print("  reduced model with the three rows accepted (1.86e-9 < 1e-6): %s, optimum %s; model optimum %s; equal: %s"
      % (opt[0], frac(opt[1]), frac(exact_opt), opt[1] == exact_opt))

print("\nPostsolve of the reduced optimum x0 = -1e22 (records: x3 = 0, x4 = 1, x1 = scale * x4 + offset, x2 = 0)")
x4 = 1.0
x1 = s_d * x4 + o_d
print("  x1 = fl(scale * 1 + offset) = %r (%s); exact value of scale + offset = %s" % (x1, x1.hex(), frac(F(s_d) + F(o_d))))
x = [F(-1e22), F(x1), F(0), F(0), F(1)]
rv, ri, cv, cj, iv = exact.violations(m, x)
print("  postsolved point (-1e22, %r, 0, 0, 1) in the model, exact: row violation %s, bound violation %s, integrality %s, objective %s"
      % (x1, sci(rv), sci(cv), sci(iv), frac(exact.objective(m, x))))

# =====================================================================================
print()
print("=" * 100)
print("B10: profile parallel_scale, seed 163040003575 (out/b10.trace.txt)")
print("=" * 100)
b = exact.load_rows_first(os.path.join(here, "out", "b10.model.txt"))
rb = exact.solve(b)
print("The model in exact arithmetic: %s, optimum %s at x = %s" % (rb[0], frac(rb[1]), [frac(v) for v in rb[2]]))
print("\nStart step and rebuild: x0 = 0, x4 = -2, x5 = 10 fixed; the term 2 * 10 leaves: sides -26, -26000078, -26 (exact)")
print("Round 1, doubleton: edge r2: x1 + 3 x3 = -26; child x3 (continuous), root x1 (integer)")
s_d = -1.0 / 3.0
o_d = -26.0 / 3.0
check(s_d, "-0x1.5555555555555p-2", "scale")
check(o_d, "-0x1.1555555555555p+3", "offset")
show("scale  = -1/3", s_d, F(-1, 3))
show("offset = -26/3", o_d, F(-26, 3))
for name, a, old, side, hexadecimal, unit in (
        ("r0", 3.0, 1.0, -26.0, "-0x1p-49", "row 0 (scale 1)"),
        ("r1", 3000009.0, 1000003.0, -26000078.0, "-0x1.e8486p-30", "row 1 (scale 1,000,003)")):
    moved = a * s_d
    coef = old + moved
    new_side = shifted_side(side, a, o_d)
    check(new_side, hexadecimal, name + " side")
    assert coef == 0.0
    print("  %s: substitute x3 (coefficient %g)" % (name, a))
    show("    coefficient of x1, model exact", coef, F(old) + F(a) * F(-1, 3))
    show("    coefficient of x1, stored map exact", coef, F(old) + F(a) * F(s_d))
    show("    side, model exact", new_side, F(side) - F(a) * F(-26, 3), unit)
    show("    side, stored map exact", new_side, F(side) - F(a) * F(o_d), unit)
print("\nThe reduced model: -2 x6 = -2^-49 and -1000003 x7 = -1000003 * 2^-49 with x6 in {-1, 0, 1}, x7 in {0, 1}")
redb = exact.load_rows_first(os.path.join(here, "out", "b10.reduced.txt"))
rows_b = [(entries, lower, upper) for entries, lower, upper in redb["rows"]]
boxes = [(int(c[0]), int(c[1])) for c in redb["cols"]]
t, point = min_max_violation(rows_b, boxes)
print("  smallest largest row violation over its integer points: %s = %.17g at %s; tolerance / violation = %.6g"
      % (sci(t), float(t), point, float(TOL / t)))
print("  exact solver on the reduced model as stored: %s" % (exact.solve(redb)[0],))
relb = exact.solve(exact.relaxed(redb, TOL))
print("  exact solver on the reduced model relaxed by 1e-6: %s, optimum %s; model optimum %s" % (relb[0], frac(relb[1]), frac(rb[1])))
