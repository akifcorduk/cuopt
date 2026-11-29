#!/usr/bin/env python3
"""scan_factor.py <tri_driver>

The minimal model min_3col (r0 = s0 * (-3 x0 + 2 x1 - 3 x2 = -24), r1 = s1 * (3 x0 - 2 x1 = 24);
x0 free, x1 integer in [0, 2], x2 integer in [-1, 0]) over the factors s0 and s1 of both rows,
1 to 1e9 and beyond: the oracle's verdict and the side of the kept row under the options of the
failing run and at the defaults, next to the residue that the formula gives in exact arithmetic:
    residue = -(fl(f) - f) * rhs,  f = (-3 s0) / (3 s1),  rhs = 24 s1
(the step is made only for |f| <= 1 and for sizes up to tol.feasibility / tol.side_error = 1e8).
"""
import re, subprocess, sys, os
from fractions import Fraction as F

driver = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
model = os.path.join(here, "models", "min_3col.txt")
S = "7100182910335"
values = [1, 3, 1000, 12345, 65537, 262144, 300000, 375000, 375300, 400000, 524288, 600000, 999999, 1000003, 1048576, 2097152,
          4000000, 4166666, 4166667, 4200000, 10000000, 100000000, 1000000000, 1000000007, 1099511627776]


def fl_div(a, b):
    q = F(a) / F(b)
    return F(q.numerator / q.denominator)


def run(s0, s1, edits):
    out = subprocess.run([driver, "run", "--model", model, "--row-scale", "0", str(s0), "--row-scale", "1", str(s1)] + edits,
                         capture_output=True, text=True).stdout
    verdict = [l for l in out.splitlines() if l.startswith("ORACLE")][0][8:]
    status = re.search(r"RESULT: status (\S+),", out).group(1)
    rows = re.findall(r"\(model row (\d+)\): (\S+) \(\S+\) <=(.*?)<= (\S+) \(", out)
    additions = re.findall(r"row (\d+) -= (\S+) \((\S+)\) \* row (\d+)", out)
    return status, verdict, rows, additions


print("%-13s %-13s | %-24s %-10s | %-76s | %-30s | %s" % ("s0", "s1", "formula residue of r0", "/ 2^-53|24 s0|", "options of the failing run: status, oracle, kept row of r0", "defaults", "note"))
worst = 0
fails = []
passing = [0.]
default_fails = 0
for s0 in values:
    for s1 in values:
        f = F(-3 * s0, 3 * s1)
        note = ""
        res = None
        if abs(f) <= 1:
            flf = fl_div(-3 * s0, 3 * s1)
            res = -(flf - f) * 24 * s1
            if 24 * s0 * 1e-14 > 1e-6 or 24 * s1 * 1e-14 > 1e-6:
                note = "beyond the size limit (24 s0 or 24 s1 above 1e8): no step expected"
        else:
            note = "|f| > 1: no step expected"
        st, v, rows, adds = run(s0, s1, ["--variant", S, "--draw", S])
        std, vd, rowsd, addsd = run(s0, s1, ["--defaults"])
        kept = [r for r in rows if r[0] == "0"]
        side = kept[0][1] if kept and adds else ("no subtraction" if not adds else "row 0 gone")
        if kept and adds and res is not None:
            assert float(kept[0][1]) == float(res), (s0, s1, kept, float(res))
            worst = max(worst, abs(float(res)))
        default_fails += "FAIL" in vd
        if "FAIL" not in v and kept and adds and res is not None:
            passing.append(abs(float(res)))
        if "FAIL" in v:
            fails.append((s0, s1, float(res) if res is not None else None, st))
        print("%-13d %-13d | %-24s %-10s | %-18s %-34s %-22s | %-30s | %s" % (
            s0, s1, "%.17g" % float(res) if res is not None else "-",
            "%.3f" % float(abs(res) / (F(1, 2**53) * 24 * s0)) if res is not None else "-",
            st, v[:34], side, std + " " + vd[:16], note))
print("largest |residue| of a step that was made: %.6g" % worst)
kind = [f for f in fails if f[3] == "reduced"]
other = [f for f in fails if f[3] != "reduced"]
print("oracle failures under the options of the failing run: %d" % len(fails))
print("  with a subtraction and the message 'the reduced model is infeasible': %d; smallest s0 among them %d; smallest |residue| among them %.6g; largest |residue| that passes %.6g" % (
    len(kind), min(f[0] for f in kind), min(abs(f[2]) for f in kind), max(passing)))
print("  status unchanged (no reduction at all; the oracle's own point check at a row factor of 1e9 or more): %d, of them with both factors below 1e9: %d" % (
    len(other), sum(1 for f in other if f[0] < 10**9 and f[1] < 10**9)))
print("oracle failures at the defaults: %d" % default_fails)

# The formula alone, every s0 up to s1, for row factors of the profile: where the residue passes 1e-9.
print("formula scan (exact arithmetic, no engine): smallest s0 with |residue| > 1e-9, and the share of s0 in [375300, s1] with it")
for s1 in (999999, 1000003, 1048576, 4166666):
    first, n, total = None, 0, 0
    for s0 in range(370000, s1 + 1):
        f = F(-s0, s1)
        res = -(fl_div(-3 * s0, 3 * s1) - f) * 24 * s1
        if s0 >= 375300:
            total += 1
        if abs(res) > F(1, 10**9):
            n += 1
            if first is None:
                first = (s0, float(res))
    print("  s1 = %d: first s0 = %s (residue %s); %d of %d values of s0 from 375300 on" % (s1, first[0] if first else None, first[1] if first else None, n, total))
print("  bound: |residue| <= 2^-53 * 24 * s0, above 1e-9 only for s0 >= %d; the size limit 24 * s1 <= 1e8 gives |residue| <= %.4g" % (
    int(F(1, 10**9) / (F(1, 2**53) * 24)) + 1, float(F(1, 2**53) * 10**8)))
