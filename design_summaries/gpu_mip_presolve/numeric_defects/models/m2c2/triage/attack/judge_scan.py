#!/usr/bin/env python3
"""judge_scan.py <gprs_numeric> <judge.py>

Models around the path of seed 7100182910335 that the campaign's oracle cannot decide (a
continuous column in the core AND a continuous singleton column in the target), through the
exact judge at the default options and with the four families of variant 5 off:
  r0 = m * s0 * (3 x0 - 2 x1) + c * x2 [+ c3 * x3]   (=, <=, >=, range)   side = m * s0 * B (+ c * v)
  r1 = s1 * (3 x0 - 2 x1 = B)
x0 continuous (free or in [-1, inf)), x1 integer in [1, 4]; x2 (and x3) continuous or integer,
free or in a box whose end is the exact value, with a cost of either sign.
Prints the verdicts as a table and every result that is not exact.
"""
import collections, itertools, os, random, subprocess, sys
from fractions import Fraction as F

gn, judge = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "judge_scan")
rnd = random.Random(7)


def fl_div(a, b):
    q = F(a) / F(b)
    return F(q.numerator / q.denominator)


def residue(m, s0, s1, B):
    f = F(3 * m * s0, 3 * s1)
    return -(fl_div(3 * m * s0, 3 * s1) - f) * B * s1


pairs = []   # (m, s0, s1, B): large residues of both signs, sizes within 1e8
cands = []
for m, s0 in ((1, 524288), (1, 600000), (100347, 1), (1000, 1000), (3, 1000003), (500002, 1), (1, 2083333)):
    for _ in range(4000):
        s1 = rnd.randint(m * s0 + 1, min(2 * m * s0 + 5, 4166666) if m * s0 < 2083333 else 4166666)
        B = rnd.choice([24, 100, 99, 12, 7])
        if B * s1 > 10**8 or B * m * s0 > 10**8 or m * s0 > s1:
            continue
        cands.append((abs(residue(m, s0, s1, B)), m, s0, s1, B))
    cands.sort(reverse=True)
    best = cands[:2]
    pairs += [(c[1], c[2], c[3], c[4]) for c in best]
    cands = []

cols2 = [("cont free", "-inf inf 0"), ("cont box, value at the lower end", "0 5 0"), ("cont box, value at the upper end", "-5 0 0"),
         ("cont box, value inside", "-5 5 0"), ("int box, value at the lower end", "0 2 1"), ("int box, value at the upper end", "-1 0 1"),
         ("int wide", "-1000000 1000000 1")]
kinds = ["eq", "le", "ge", "range"]
n = 0
count = collections.Counter()
lines = []
for (m, s0, s1, B) in pairs:
    r = residue(m, s0, s1, B)
    for (cname, cdef), cost, kind, x0 in itertools.product(cols2, (3, -3), kinds, ("-inf inf 0 0", "-1 inf 0 0")):
        if rnd.random() > 0.35:
            continue
        c = rnd.choice([1, 1, 3, -1, -2])
        c2 = c * s0 if rnd.random() < 0.5 else c      # the singleton coefficient with or without the row factor
        if abs(3 * m * s0 / (3 * s1)) / abs(c2) > 1000:
            c2 = c * s0
        side = m * s0 * B
        lo, hi = {"eq": (side, side), "le": ("-inf", side), "ge": (side, "inf"), "range": (side - 2 * abs(c2), side)}[kind]
        n += 1
        name = "s%03d" % n
        text = "\n".join([
            "# id: scan %s: m %d s0 %d s1 %d B %d, x2 %s, coefficient %d, cost %d, target %s; residue %.6g, in the column %.6g" % (
                name, m, s0, s1, B, cname, c2, cost, kind, float(r), float(r / c2)),
            "# class: scan",
            "M %s 3 2 0" % name, "C %s" % x0, "C 1 4 1 0", "C %s %d" % (cdef, cost),
            "R %s %s 3 0 %d 1 %d 2 %d" % (lo, hi, 3 * m * s0, -2 * m * s0, c2),
            "R %d %d 2 0 %d 1 %d" % (B * s1, B * s1, 3 * s1, -2 * s1),
            "O four_off off row_rules,propagation,tightening,doubleton"]) + "\n"
        path = os.path.join(out, name + ".txt")
        open(path, "w").write(text)
        res = subprocess.run([sys.executable, judge, "model", gn, path, "--sets", "default,four_off"], capture_output=True, text=True).stdout
        head = text.splitlines()[0][6:]
        for l in res.splitlines():
            w = l.split()
            if len(w) > 2 and w[0] in ("default", "four_off"):
                count[(w[0], w[1])] += 1
                if w[1] != "exact":
                    lines.append("%-9s %-5s | %s\n      %s" % (w[0], w[1], head, " ".join(w[2:])))
            elif l.strip().startswith("-") and lines and w:
                lines[-1] += "\n      " + l.strip()
print("models %d (pairs of factors: %s)" % (n, pairs))
for k in sorted(count):
    print("  %-9s %-5s %d" % (k[0], k[1], count[k]))
print("results that are not exact:")
for l in lines:
    if l.startswith("default"):
        print(l)
print("(the results with the four families off that are not exact: %d, not listed)" % sum(1 for l in lines if l.startswith("four_off")))
