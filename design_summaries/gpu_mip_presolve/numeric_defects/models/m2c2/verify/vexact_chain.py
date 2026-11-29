#!/usr/bin/env python3
"""Own exact recomputation of the chain of seed 7100182910335 (Fractions; doubles by Python floats,
which are IEEE binary64 with round-to-nearest-even; fma by exact rational rounding)."""
from fractions import Fraction as F
import math

def fl(q):
    """Correctly rounded double of a rational (round to nearest even)."""
    return float(q)  # Fraction.__float__ = int/int true division: correctly rounded

def two_prod(a, b):
    p = a * b
    e = fl(F(a) * F(b) - F(p))  # exact: the error of a product is a double
    assert F(p) + F(e) == F(a) * F(b)
    return p, e

def two_sum(a, b):
    s = a + b
    z = s - a
    e = (a - (s - z)) + (b - z)
    assert F(s) + F(e) == F(a) + F(b)
    return s, e

def dd_residual(side, hi, lo):
    d, err = two_sum(side, -hi)
    return d + (err - lo)

def shifted_side(side, a, b):
    hi, lo = two_prod(a, b)
    return dd_residual(side, hi, lo), hi, lo

out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    out.append(s); print(s)

# the model rows (integers)
sT, sE = 524288, 999999
r0 = {0: -3 * sT, 2: 3 * sT, 4: 2 * sT, 6: -3 * sT}; b0 = 12 * sT
r6 = {0: 3 * sE, 2: -3 * sE, 4: -2 * sE}; b6 = -12 * sE
r1 = {0: 3, 2: -3, 4: -2, 7: 1}; b1 = -12
assert (r0[0], r0[4], r0[6], b0) == (-1572864, 1048576, -1572864, 6291456)
assert (r6[0], r6[4], b6) == (2999997, -1999998, -11999988)
# fixed x2 = 12 leaves the sides
side0 = b0 - r0[2] * 12; side6 = b6 - r6[2] * 12; side1 = b1 - r1[2] * 12
say("sides after the fixed term of x2 = 12 left: r0", side0, "r1", side1, "r6", side6)
assert (side0, side1, side6) == (-12582912, 24, 23999976)

# compare(): ratio = other.first / s.self.first with the scattered row 6 and other 0 (6 > 0: scattered is not smaller)
ratio = float(r6[0]) / float(r0[0])
say("compare ratio", repr(ratio), ratio.hex())
for col in (0, 4):
    a, b = float(r0[col]), float(r6[col])
    off = abs(b - ratio * a)
    say("  col", col, "off", off, "limit", 1e-9 * abs(b))
    assert off == 0.0

# subtract(): factor
factor = float(r0[0]) / float(r6[0])
f_exact = F(r0[0], r6[0])
say("factor", repr(factor), factor.hex(), "exact", f_exact)
assert f_exact == F(-524288, 999999)
d = F(factor) - f_exact
say("stored - exact =", d, "=", float(d), "| in units of 2^-53 |f|:", float(abs(d) / (F(1, 2**53) * abs(f_exact))))
rhs = float(side6)
say("|factor*rhs| =", abs(factor * rhs), "limit 1e8")
# core_drift: T entry * E.first - E entry * T.first
for col in (0, 4):
    assert F(r0[col]) * r6[0] - F(r6[col]) * r0[0] == 0
say("cross products of the cores: 0 for x0 and x4 (exact)")
# what the stored factor would leave of the core in exact arithmetic
for col in (0, 4):
    left = F(r0[col]) - F(factor) * r6[col]
    say("  exact T - stored factor * E on col", col, "=", left, "=", float(left))
# the side
new0, hi, lo = shifted_side(float(side0), factor, rhs)
say("two_prod hi", repr(hi), hi.hex(), "lo", repr(lo), lo.hex())
s, e = two_sum(float(side0), -hi)
say("two_sum(side, -hi) =", repr(s), s.hex(), "error", e)
say("new side of r0 =", repr(new0), new0.hex(), "=", F(new0))
assert F(new0) == F(side0) - F(factor) * F(rhs), "the shift is not exact"
assert F(new0) == -(F(factor) - f_exact) * F(rhs)
say("  == side - stored factor * rhs exactly, == -(stored - exact) * rhs; exact factor gives", F(side0) - f_exact * side6)
# product first
pf = F(rhs) * r0[0] / r6[0]
say("product first: rhs * T.first / E.first =", pf, "; side - that =", F(side0) - pf)
# bound 2^-53 |f rhs|
say("|residue| / (2^-53 |f*rhs|) =", float(abs(F(new0)) / (F(1, 2**53) * abs(f_exact * side6))))
# consistency of the row with the stored factor read exactly at x0 = 8, x4 = 0, x6 = 0
lhs = (F(r0[0]) - F(factor) * r6[0]) * 8 + (F(r0[4]) - F(factor) * r6[4]) * 0 + F(r0[6]) * 0
say("exact combination with the stored factor at (x0, x4, x6) = (8, 0, 0):", lhs, "side", F(new0), "equal", lhs == F(new0))

# r1 in round 2
factor1 = float(r1[0]) / float(r6[0])
new1, hi1, lo1 = shifted_side(float(side1), factor1, rhs)
say("r1: factor", repr(factor1), factor1.hex(), "new side", repr(new1), new1.hex(), "=", F(new1))
assert F(new1) == F(side1) - F(factor1) * F(rhs)
assert F(side1) - F(r1[0], r6[0]) * side6 == 0
# oracle: -1572864 x6 = new0
say("x6 needed:", float(F(new0) / r0[6]), "; violation at x6 = 0:", abs(new0), "> 1e-9:", abs(new0) > 1e-9)
# without the rebuild: side stays 6291456 with the fixed term in the entries
nb, _, _ = shifted_side(float(b0), factor, rhs)
say("without the rebuild: new side", repr(nb), "exact difference", float(F(b0) - F(factor) * F(rhs) - 18874368), "| equals 18874368:", nb == 18874368.0)
open(__file__.replace("vexact_chain.py", "out/vexact_chain.txt"), "w").write("\n".join(out) + "\n")
print("all assertions passed")
