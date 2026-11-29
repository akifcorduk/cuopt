#!/usr/bin/env python3
"""vscan_default.py <vbatch>: the decimal minimal model at the DEFAULT options over the size of the sides
and the factor p/q:  T: p x0 + p x1 + c x2 + c x3 = p b,  E: q x0 + q x1 = q b  (x0 free continuous, x1 in [0,1],
x2, x3 integer in [-1,1]).  The point (b, 0, 0, 0) meets both rows exactly, so 'infeasible' is wrong.
Prints, per (p/q, c): the smallest b of the list at which the engine says infeasible, and the residue there."""
import subprocess, sys
from fractions import Fraction as F
vb = sys.argv[1]
bs = [10**5, 10**6, 3 * 10**6, 5 * 10**6, 7 * 10**6, 8 * 10**6, 9 * 10**6, 9100000, 9500000, 10**7, 12 * 10**6, 15 * 10**6, 2 * 10**7, 25 * 10**6, 3 * 10**7, 33 * 10**6]
for (p, q) in [(2, 3), (3, 7), (5, 7), (14, 41), (1, 3), (6, 7), (1, 2)]:
    for cname, c in [("0.999", 0.999), ("1.999", 1.999), ("0.125 (scale 8)", 0.125), ("1.25 (scale 4)", 1.25), ("0.99 (scale 100)", 0.99),
                     ("1023/512", 1023 / 512), ("0.001 (scale 1000)", 0.001), ("3 (integer)", 3.0)]:
        lines = []
        use = [b for b in bs if q * b <= 10**8]
        for b in use:
            t = "2 4 0 %d %d 4 0 %d 1 %d 2 %s 3 %s %d %d 2 0 %d 1 %d -inf inf 0 0 0 1 0 1 -1 1 -1 1 -1 1 -1 1" % (
                p * b, p * b, p, p, c.hex(), c.hex(), q * b, q * b, q, q)
            lines.append("b%d default %s" % (b, t))
        out = subprocess.run([vb], input="\n".join(lines) + "\n", capture_output=True, text=True).stdout.splitlines()
        res = []
        for b, l in zip(use, out):
            st = l.split()[1]
            f = float(p) / float(q)
            residue = float(F(p * b) - F(f) * F(q * b))
            res.append((b, st, residue))
        bad = [r for r in res if r[1] == "infeasible"]
        print("p/q %2d/%-2d c %-18s infeasible at %2d of %2d sizes%s" % (
            p, q, cname, len(bad), len(res),
            "" if not bad else "; smallest b %d (sides %d and %d, residue %.3g); largest passing b %s" % (
                bad[0][0], p * bad[0][0], q * bad[0][0], bad[0][2], max([r[0] for r in res if r[1] != "infeasible" and r[0] < bad[0][0]], default="-"))))
