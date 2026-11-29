#!/usr/bin/env python3
"""exact_trace.py: the run of campaign seed 7100182910335 (m2c2, profile parallel_scale,
--singletons --switches, variant 5, drawn switch growth_ratio_continuous) step by step.

Every double that decides something is recomputed with the engine's double operations (two_prod,
two_sum, dd_residual of include/gprs/numerics.hpp; shifted_side of src/state_ops.cpp:160-165),
written with Python Fractions of doubles, ASSERTED against the value that the trace build
printed (out/seed.trace.txt, build/trace: instrument.py + instrument2.py), and shown next to the
value of exact rational arithmetic on the model.

    python3 exact_trace.py            (from the triage directory)
"""
import os
import re
import sys
from fractions import Fraction as F

here = os.path.dirname(os.path.abspath(__file__))
trace = open(os.path.join(here, "out", "seed.trace.txt")).read()
U = F(1, 2**53)


def fl(q):
    """The double nearest to a rational (round to nearest even), as a Fraction."""
    q = F(q)
    return F(float(q)) if q.denominator & (q.denominator - 1) else F(float(q))


def div(a, b):
    """fl(a / b) of two doubles: Python's Fraction -> float conversion rounds correctly."""
    q = F(a) / F(b)
    return F(q.numerator / q.denominator)   # int / int true division is correctly rounded


def frac(q):
    q = F(q)
    return str(q.numerator) if q.denominator == 1 else "%d/%d" % (q.numerator, q.denominator)


def hx(q):
    return float(q).hex()


def two_prod(a, b):
    p = fl(F(a) * F(b))
    return p, F(a) * F(b) - p            # the fma residual is exact


def two_sum(a, b):
    s = fl(F(a) + F(b))
    return s, F(a) + F(b) - s            # exact for doubles


def dd_residual(side, hi, lo):
    d, e = two_sum(side, -hi)
    return fl(d + fl(e - lo)), d, e


def in_trace(text):
    assert text in trace, "not in the trace: " + text
    return True


def c_hex(q):
    """%a of C for a double (Python's float.hex pads the mantissa; C does not)."""
    v = float(q)
    if v == 0:
        return "0x0p+0"
    s = v.hex()                                  # [-]0x1.xxxxxxxxxxxxxp[+-]e
    m = re.match(r"(-?)0x1\.([0-9a-f]{13})p([+-]\d+)", s)
    sign, mant, e = m.group(1), m.group(2).rstrip("0"), m.group(3)
    return "%s0x1%sp%s" % (sign, "." + mant if mant else "", e)


def c_g(q):
    return "%.17g" % float(q)


def D(q):
    return "%s (%s)" % (c_g(q), c_hex(q))


print("== 1. the model that presolve() gets (oracle::make_case: base row times its factor, exact here)")
base = {
    0: (F(12), {0: -3, 2: 3, 4: 2, 6: -3}),
    1: (F(-12), {0: 3, 2: -3, 4: -2, 7: 1}),
    6: (F(-12), {0: 3, 2: -3, 4: -2}),
}
factor_of = {0: 524288, 1: 1, 6: 999999}
model = {}
for r, (side, entries) in base.items():
    s = factor_of[r]
    model[r] = (side * s, {j: F(a) * s for j, a in entries.items()})
    assert all(fl(v) == v for v in model[r][1].values()) and fl(model[r][0]) == model[r][0]
    print("  r%d = %d * (%s = %s)  ->  side %s, entries %s" % (
        r, s, " ".join("%+d x%d" % (a, j) for j, a in sorted(entries.items())), frac(side),
        frac(model[r][0]), " ".join("%+d x%d" % (v, j) for j, v in sorted(model[r][1].items()))))
print("  x2 is an integer column with the bounds [12, 12]; x0 continuous in [-1, inf); x4 integer in [-0.5, 2];")
print("  x6 integer in [-1, 0] (singleton column of r0), x7 integer in [-2, 0] (singleton column of r1)")

print("== 2. start step and first rebuild: x2 = 12 is fixed, its terms leave the sides (state_storage.cpp, move_fixed_terms)")
x2 = F(12)
sides = {}
for r in (0, 1, 6):
    fixed = model[r][1][2] * x2
    sides[r] = model[r][0] - fixed
    assert fl(sides[r]) == sides[r]
    in_trace("move_fixed_terms r%d: side %s less fixed terms (hi %s lo 0 (0x0p+0)) = %s" % (r, D(model[r][0]), D(fixed), D(sides[r])))
    print("  r%d: side %s - (%s * 12 = %s) = %s   (exact, asserted against the trace)" % (
        r, frac(model[r][0]), frac(model[r][1][2]), frac(fixed), frac(sides[r])))
core = {r: {j: v for j, v in model[r][1].items() if j in (0, 4)} for r in (0, 1, 6)}

for target, rnd in ((0, 1), (1, 2)):
    eq = 6
    print("== %d. round %d, parallel rows: r%d -= factor * r%d (rules_parallel_rows.cpp, subtract, lines 684-803)" % (3 if target == 0 else 4, rnd, target, eq))
    tf, ef = core[target][0], core[eq][0]
    f_exact = tf / ef
    f = div(tf, ef)
    in_trace("subtract: target r%d -= factor * equation r%d; factor = target.first %s / equation.first %s = %s" % (target, eq, D(tf), D(ef), D(f)))
    eps = f - f_exact
    print("  factor (line 701) = fl(%s / %s) = %s = %s" % (frac(tf), frac(ef), repr(float(f)), hx(f)))
    print("    exact factor %s; stored - exact = %s = %.6g = %.4f * 2^-53 * |factor|" % (
        frac(f_exact), frac(eps), float(eps), float(eps / (U * abs(f_exact)))))
    # the cores: exact cross products (core_drift, lines 364-396)
    for j in (0, 4):
        cross = core[target][j] * ef - core[eq][j] * tf
        assert cross == 0
        in_trace("core_drift r%d x%d: removed %s * kept_first %s - kept %s * removed_first %s: difference of the mantissa products 0x0p+0" % (
            (target if target == 0 else eq), j,
            D(core[target][j]) if target == 0 else D(core[target][j]), D(ef), D(core[eq][j]), D(tf)))
    in_trace("subtract: core_drift 0 (0x0p+0) (limit 9.9999999999999995e-08 (0x1.ad7f29abcaf48p-24)), skew 0 (0x0p+0)")
    print("  the cores: target entry * equation.first - equation entry * target.first = 0 for x0 and x4 in exact arithmetic")
    print("    (core_drift, lines 364-396, reads the two products without rounding: drift 0, asserted): the cores are exact multiples")
    print("  the core entries of the target are deleted without a computation (delete_entry, lines 795-797):")
    for j in (0, 4):
        left_rounded = core[target][j] - f * core[eq][j]
        left_exact = core[target][j] - f_exact * core[eq][j]
        assert left_exact == 0
        print("    x%d: %s - factor * %s  =  %s = %.6g with the stored factor   |   0 with the exact factor" % (
            j, frac(core[target][j]), frac(core[eq][j]), frac(left_rounded), float(left_rounded)))
    rhs = sides[eq]
    side = sides[target]
    hi, lo = two_prod(f, rhs)
    new, d, e = dd_residual(side, hi, lo)
    in_trace("shifted_side: side %s - a %s * b %s: product hi %s lo %s; two_sum(side, -hi) = %s error %s; result %s" % (
        D(side), D(f), D(rhs), D(hi), D(lo), D(d), D(e), D(new)))
    exact_with_stored = side - f * rhs
    exact_with_exact = side - f_exact * rhs
    assert hi + lo == f * rhs and new == exact_with_stored and exact_with_exact == 0
    assert new == -eps * rhs
    print("  side shift (state_ops.cpp shifted_side 160-165, shift_row_sides 419-437; called at rules_parallel_rows.cpp:799):")
    print("    rhs of the equation = %s; side of the target = %s" % (frac(rhs), frac(side)))
    print("    two_prod(factor, rhs) = hi %s lo %s; hi + lo = factor * rhs exactly (asserted)" % (repr(float(hi)), repr(float(lo))))
    print("    new side = side - (hi + lo) = %s = %s: NO rounding in the product, none in the difference (asserted: new side == side - stored factor * rhs as rationals)" % (repr(float(new)), hx(new)))
    print("    = -(stored factor - exact factor) * rhs = %s  (asserted)" % frac(-eps * rhs))
    print("    with the exact factor %s: side - factor * rhs = %s" % (frac(f_exact), frac(exact_with_exact)))
    plain = fl(side - fl(f * rhs))
    print("    (a plain double product would give side - fl(factor * rhs) = %s: also no zero)" % repr(float(plain)))
    # the image form of the merge (image_of, lines 424-472): product first, then the quotient
    prod = rhs * tf
    assert fl(prod) == prod
    quot = prod / ef
    print("    product first: rhs * target.first = %s (a double), / equation.first = %s (a double: %s): side - that = %s" % (
        frac(prod), frac(quot), fl(quot) == quot, frac(side - quot)))
    sc = model[target][1][6 if target == 0 else 7]
    col = 6 if target == 0 else 7
    print("  the row that stays: %s <= %s x%d <= %s; in exact arithmetic 0 <= %s x%d <= 0" % (
        repr(float(new)), frac(sc), col, repr(float(new)), frac(sc), col))
    print("    the row needs x%d = %s = %.6g; x%d is an integer column: no integer value, and at x%d = 0 the row is off by %.17g" % (
        col, frac(new / sc), float(new / sc), col, col, float(abs(new))))
    print("    the oracle's row tolerance is 1e-9: %s" % ("beyond it -> the reduced model is infeasible for the oracle" if abs(new) > F(1, 10**9) else "within it"))
    print("    the row with the stored factor as an exact combination: %s x0 %s x4 %+d x%d = %s, which the model's points with x%d = 0 meet (8 * %s = %s)" % (
        "%+.6g" % float(core[target][0] - f * core[eq][0]), "%+.6g" % float(core[target][4] - f * core[eq][4]), sc, col,
        "%.6g" % float(new), col, "%.6g" % float(core[target][0] - f * core[eq][0]), "%.6g" % float(8 * (core[target][0] - f * core[eq][0]))))
    assert 8 * (core[target][0] - f * core[eq][0]) == new

print("== 5. after the rounds: r6 leaves with the free singleton column x0 (singleton_cols), x4 = 0 by dual fixing;")
print("   the row rules are off, so the two singleton rows stay and are extracted:")
for line in ("r0: -1.2111538438830394e-09 (-0x1.4ceb6p-30) <= -1572864 (-0x1.8p+20) x6 <= -1.2111538438830394e-09 (-0x1.4ceb6p-30)",
             "r1: 2.3100926282559192e-15 (0x1.4ceb6p-49) <= +1 (0x1p+0) x7 <= 2.3100926282559192e-15 (0x1.4ceb6p-49)"):
    in_trace(line)
    print("  " + line)
print("== the residue as a formula of the model")
s0, s6 = F(524288), F(999999)
b = F(24)   # base right-hand side of the equation less its fixed term: -12 - (-3 * 12)
ft = F(-3) * s0 / (F(3) * s6)
res = -(div(F(-3) * s0, F(3) * s6) - ft) * (s6 * b)
print("  residue(r0) = -(fl(-s0/s6) + s0/s6) * s6 * 24 with s0 = 524288, s6 = 999999: %s = %.17g" % (frac(res), float(res)))
assert float(res) == -1.2111538438830394e-09
res1 = -(div(F(3), F(3) * s6) - 1 / s6) * (s6 * b)
print("  residue(r1) = -(fl(1/s6) - 1/s6) * s6 * 24: %s = %.17g" % (frac(res1), float(res1)))
assert float(res1) == 2.3100926282559192e-15
print("  bound: |residue| <= 2^-53 * |exact factor * rhs| = 2^-53 * |side of the target less its fixed terms| = %.6g for r0" % float(U * abs(ft * s6 * b)))
print("all assertions passed")
