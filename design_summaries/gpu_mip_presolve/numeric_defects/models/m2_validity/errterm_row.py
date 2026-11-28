"""The error bound of an activity as an allowance of the forcing row of Stage 1 (base engine).

errterm_row.py <driver> [F] [g] [c]

  A:  x1 + x2 + F f1 - F f2 <= g       f1 = f2 = 1 (fixed by their bounds), x in [0, 1]
  B1: c x1 + c z >= c (1 + g / 2)       z in [0, 2]
  B2: c x1 - c z >= -c
  min x2.
A allows x1 + x2 <= g; B1 + B2 need x1 >= g / 4.
"""

import sys
from fractions import Fraction as F

import exactlib as X
import spx


def build(big, g, c):
    side = spx.d(F(g))
    b1 = spx.d(F(c) * (1 + F(g) / 2))
    cols = [
        [F(0), F(1), False, F(0)],
        [F(0), F(1), False, F(1)],
        [F(1), F(1), False, F(0)],
        [F(1), F(1), False, F(0)],
        [F(0), F(2), False, F(0)],
    ]
    rows = [
        [{0: F(1), 1: F(1), 2: F(big), 3: F(-big)}, None, side],
        [{0: F(c), 4: F(c)}, b1, None],
        [{0: F(c), 4: F(-c)}, F(-c), None],
    ]
    return {"cols": cols, "rows": rows, "offset": F(0)}


def main():
    driver = sys.argv[1]
    big = float(sys.argv[2]) if len(sys.argv) > 2 else 1e19
    g = float(sys.argv[3]) if len(sys.argv) > 3 else 5e-13
    c = float(sys.argv[4]) if len(sys.argv) > 4 else 5e7
    m = build(big, g, c)
    spx.show(m)
    base = X.solve(m)
    print("exact optimum of the model:", base[0], float(base[1]) if base[0] == "optimal" else "", [float(v) for v in base[2]] if base[0] == "optimal" else "")
    res = spx.engine(driver, {1: m})[1]
    for r in res:
        line = "%-8s %-16s fp %d" % (r["set"], r["status"], r["fp"])
        if r["model"] is not None:
            red = X.solve(r["model"])
            line += " | reduced: %d cols %d rows, exact optimum %s %s" % (
                len(r["model"]["cols"]),
                len(r["model"]["rows"]),
                red[0],
                float(red[1]) if red[0] == "optimal" else "",
            )
            rel = X.solve(spx.relaxed(r["model"], F(1, 10**6)))
            line += " | relaxed by 1e-6: %s %s" % (rel[0], float(rel[1]) if rel[0] == "optimal" else "")
        print(line)


main()
