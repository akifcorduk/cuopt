#!/usr/bin/env python3
"""vmin_default.py <vbatch>: hand-style minimal models at the DEFAULT options.
  T: p x0 + p x1 + c1 x2 + c2 x3  (=  or <=)  p * b + shift
  E: q x0 + q x1 = q * b
x0 continuous free, x1 integer in [0, 1], x2, x3 integer in [lo, up].
Engine and control (VSHIFT=1) on each; the own exact judge on those that differ."""
import itertools, os, subprocess, sys, collections
from fractions import Fraction as F
import vexact
vb = sys.argv[1]
pairs = [(2, 3), (3, 7), (5, 7), (5, 11), (14, 41), (1, 3)]
bs = [2 * 10**6, 5 * 10**6, 10**7, 2 * 10**7 + 2, 3 * 10**7 + 1]
coefs = {"1023/512": (F(1023, 512), F(1023, 512)), "511/512,513/512": (F(511, 512), F(513, 512)),
         "0.999,0.999": (0.999, 0.999), "1.999,1.999": (1.999, 1.999), "0.999,1.001": (0.999, 1.001),
         "1.25,1.25": (1.25, 1.25), "0.01,0.01": (0.01, 0.01), "1.01,1.01": (1.01, 1.01), "0.125,0.375": (0.125, 0.375),
         "2.5,3.5": (2.5, 3.5), "1.001,2.003": (1.001, 2.003), "3,3 (integers)": (3, 3), "1,-1 (integers)": (1, -1),
         "0.001,0.001": (0.001, 0.001), "0.5,0.5": (0.5, 0.5), "127/128,129/128": (F(127, 128), F(129, 128))}
lines, meta = [], []
def tok(v):
    f = float(v)
    return "inf" if f == float("inf") else "-inf" if f == float("-inf") else (str(int(f)) if f == int(f) and abs(f) < 2**53 else f.hex())
for (p, q), b, (cname, (c1, c2)), kind, (lo, up) in itertools.product(pairs, bs, coefs.items(), ["eq", "le", "ge"], [(-1, 1), (0, 2)]):
    if q * b > 10**8:
        continue
    # consistent at x2 = x3 = 0 (eq) or with the side on the value at (x2, x3) = (up, 0) for an inequality
    extra = 0 if kind == "eq" else float(c1) * (up if kind == "le" else lo)
    side = p * b + extra
    if float(side) != side:
        pass
    lowT, upT = (side, side) if kind == "eq" else ((-float("inf"), side) if kind == "le" else (side, float("inf")))
    t = ["2", "4", "0", tok(lowT), tok(upT), "4", "0", tok(p), "1", tok(p), "2", tok(c1), "3", tok(c2),
         tok(q * b), tok(q * b), "2", "0", tok(q), "1", tok(q),
         "-inf", "inf", "0", "0", "0", "1", "0", "1", tok(lo), tok(up), "-1", "1", tok(lo), tok(up), "-1", "1"]
    meta.append((p, q, b, cname, kind, lo, up))
    lines.append("m%d default,dump %s" % (len(lines), " ".join(t)))
text = "\n".join(lines) + "\n"
def run(env):
    e = dict(os.environ); e.update(env)
    return subprocess.run([vb], input=text, capture_output=True, text=True, env=e).stdout.splitlines()
E, C = run({}), run({"VSHIFT": "1"})
tot = collections.Counter(); by = collections.defaultdict(collections.Counter); ex = {}
for k, (le, lc) in enumerate(zip(E, C)):
    base = vexact.parse_tokens(lines[k].split(" ", 2)[2].split())
    b = vexact.solve(base)
    ve, vc = vexact.judge(base, le, b), vexact.judge(base, lc, b)
    key = ve.split(" (")[0] if not ve.startswith("objective_off") else ("objective_off <= 1e-6" if abs(float(ve.split()[1])) <= 1e-6 else "LOST OPTIMUM")
    keyc = vc.split(" (")[0] if not vc.startswith("objective_off") else ("objective_off <= 1e-6" if abs(float(vc.split()[1])) <= 1e-6 else "LOST OPTIMUM")
    tot[(key, keyc)] += 1
    by[meta[k][3]][key] += 1
    if key != "exact" and (meta[k][3], key) not in ex:
        ex[(meta[k][3], key)] = (meta[k], ve, lines[k])
print("models", len(lines), "at the default options; (engine verdict, control verdict): count")
for kv, n in sorted(tot.items(), key=lambda x: -x[1]):
    print("  ", kv, n)
print("per singleton coefficients (engine):")
for c, cnt in by.items():
    print("   %-18s %s" % (c, dict(cnt)))
print("examples:")
for (c, key), (m, ve, line) in ex.items():
    print("   %-18s %-26s p/q %d/%d b %d %s bounds [%d,%d] | %s" % (c, key, m[0], m[1], m[2], m[4], m[5], m[6], ve[:90]))
    print("       ", line.split(" ", 2)[2])
