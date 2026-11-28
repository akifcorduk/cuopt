"""The error bound of an activity as an allowance of the forcing test: two fixed columns with
terms of +F and -F leave the activity exact and its error bound at about n * 1.2e-32 * F.

errterm.py <driver> [F] [g] [c]

  A:  2 p + x1 + x2 + F f1 - F f2 = 2 + g     f1 = f2 = 1 (fixed by their bounds), x in [0, 1]
  B1: c x1 + c z + w >= c (1 + g / 2)          z in [0, 2], w in [0, 0] ... (w keeps rows long)
  B2: c x1 - c z     >= -c
  min -p.
With p = 1 the row A needs x1 + x2 = g, and B1 + B2 give x1 >= g / 4.
"""

import sys
from fractions import Fraction as F

import exactlib as X
import spx


def build(big, g, c):
    side = spx.d(F(2) + F(g))
    b1 = spx.d(F(c) * (1 + F(g) / 2))
    cols = [
        [F(0), F(1), True, F(-1)],
        [F(0), F(1), False, F(0)],
        [F(0), F(1), False, F(0)],
        [F(1), F(1), False, F(0)],
        [F(1), F(1), False, F(0)],
        [F(0), F(2), False, F(0)],
    ]
    rows = [
        [{0: F(2), 1: F(1), 2: F(1), 3: F(big), 4: F(-big)}, side, side],
        [{1: F(c), 5: F(c)}, b1, None],
        [{1: F(c), 5: F(-c)}, F(-c), None],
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
        line = "%-8s %-16s fp %d sp %d probing aliases %d" % (r["set"], r["status"], r["fp"], r["sp"], r["pa"])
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
            line += " | structure %s" % ("silent" if r["sc"][0] else r["sc"][1])
        print(line)


main()
