#!/usr/bin/env python3
"""Formula alone (Fractions): residue(s0, s1) = -(fl(f) - f) * 24 * s1 with f = -s0/s1 (min_3col with row
factors s0 on the target and s1 on the equation, b = 24). First s0 with |residue| > 1e-9, counts."""
from fractions import Fraction as F
import sys
lim = F(1, 10**9)
def residue(s0, s1, b=24):
    f = float(-3 * s0) / float(3 * s1)
    return -(F(f) + F(s0, s1)) * b * s1
for s1 in (999999, 1000003, 4166666):
    first = None; count = 0; largest = 0; n = 0
    for s0 in range(1, s1 + 1):
        r = abs(residue(s0, s1))
        if r > lim:
            count += 1
            if first is None: first = s0
        if r > largest: largest = r; arg = s0
    from_ = 375300
    cnt2 = sum(1 for s0 in range(from_, s1 + 1) if abs(residue(s0, s1)) > lim)
    print("s1", s1, "first s0 with |residue| > 1e-9:", first, "| count over s0 = 1..s1:", count, "| over s0 =", from_, "..s1:", cnt2, "of", s1 - from_ + 1,
          "| largest", float(largest), "at s0", arg)
# below which s0 it is impossible for b = 24: 2^-53 * 24 * s0 < 1e-9
import math
print("2^-53 * 24 * s0 < 1e-9 for s0 <", 1e-9 * 2**53 / 24)
# the seed's pair and the reverse sign
print("seed pair residue", float(residue(524288, 999999)))
# s1 = 1048576 (power of two): residue 0 for every s0
print("s1 = 1048576: nonzero residues for s0 = 1..1048576:", sum(1 for s0 in range(1, 1048577, 7) if residue(s0, 1048576) != 0), "(every 7th s0)")
