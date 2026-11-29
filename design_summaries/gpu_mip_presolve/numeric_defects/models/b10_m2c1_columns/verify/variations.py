#!/usr/bin/env python3
"""Bounds, sides and scales of the seed's model replaced by other values. One driver process at a time."""
import sys, re
from vlib import *
drv = sys.argv[1]
base = Case("models/seed.txt")
INF = float('inf')
sets = {"failing": FAILING, "defaults": [], "defaults-row_rules": ["--off", "row_rules"]}
def show(title, c):
    line = f"{title:<58}"
    for name, opt in sets.items():
        st, v, orc, out = run(drv, c, opt, full=True)
        side = ""
        if name == "failing" and "REDUCED" in out:
            red = out.split("REDUCED")[1].split("ROW_ORIGIN")[0]
            rs = re.findall(r"^  row \d+: (\S+) \(\S+\) <=.*<= (\S+) \(", red, re.M)
            side = " " + ";".join(f"{a}..{b}" for a, b in rs)
        line += f" | {name}: {st} {v}{side}" + ("" if v == "ok" else f" [{orc[6:60]}]")
    print(line)

print("## the infinite bounds of x0 (free, continuous) and x1 (integer, lower -inf) replaced")
show("as drawn", base)
for lo, up in ((-1000., 1000.), (0., 13.), (12., 12.5), (-1e19, 1e19), (-1e22, 1e22), (-INF, 13.), (12.333333333333334, INF), (12.333333333333332, 12.333333333333336), (12.5, INF)):
    c = base.copy(); c.col_lower[0], c.col_upper[0] = lo, up; show(f"x0 in [{lo!r}, {up!r}]", c)
for lo in (-100., -1e19, -1e22, 0., 9.):
    c = base.copy(); c.col_lower[1] = lo; show(f"x1 lower {lo!r}", c)
c = base.copy(); c.col_type[0] = 1; show("x0 integer (the model is then infeasible)", c)
c = base.copy(); c.col_type[5] = 0; show("x5 continuous", c)
c = base.copy(); c.col_type[6] = 0; show("x6 continuous", c)
c = base.copy(); c.col_type[5] = 0; c.col_type[6] = 0; show("x5 and x6 continuous", c)

print("## the common side s of base rows 1 and 2 (3 x0 + 3 x2 + x5 = s, 3 x0 + 3 x2 - 3 x6 = s; as drawn s = 4)")
from fractions import Fraction as F
for s in range(-6, 13):
    c = base.copy(); c.row_lower[1] = c.row_upper[1] = float(s); c.row_lower[2] = c.row_upper[2] = float(s)
    off = (s + 33) / 3.0
    res = F(1000003 * (s + 33)) - F(3000009) * F(off)
    show(f"s = {s:3d}: offset {(s + 33)}/3 -> exact residue {float(res):.3e}", c)

print("## the factors of the other rows replaced (base row 1, the equation of the alias, and rows 0, 3)")
for k, f in ((1, 3.), (1, 1024.), (1, 1000003.), (1, 999999.), (0, 1.), (3, 1.), (3, 1000003.)):
    c = base.copy(); c.row_scale[k] = f; show(f"row factor of base row {k} = {f:g}", c)
c = base.copy(); c.row_scale = [1.] * 6; show("all row factors 1", c)
c = base.copy(); c.row_scale[1] = 1000003.; c.row_scale[2] = 1.; show("factors of rows 1 and 2 exchanged", c)
