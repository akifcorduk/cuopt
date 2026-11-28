"""A continuous column with a small term next to one with a large term: the rounding allowance
of the forcing test is taken in units of the sum of the terms.

bigterm.py <driver> [k ulps] [c]

  A:  ap p + 100 x1 + 100 x2 = b      ap = b = 4e7 + 100, x1 in [0, 4e5 + k ulp], x2 in [0, 1]
  B1: c x2 + c z <= c (2 - k ulp)     z in [0, 2]
  B2: c x2 - c z <= 0
  min p.
With p = 0 the row A needs x1 + x2 = 4e5 + 1, so x2 >= 1 - k ulp, and B1 + B2 give
x2 <= 1 - k ulp / 2.
"""

import math
import sys
from fractions import Fraction as F

import exactlib as X
import spx


def build(k, c, mirror=False):
    ulp = F(math.ulp(4e5))
    u1 = F(4e5) + k * ulp
    assert spx.is_double(u1)
    ap = F(4e7 + 100)
    b = F(4e7 + 100)
    side = spx.d(c * (2 - k * ulp))
    cols = [
        [F(0), F(1), True, F(1)],
        [F(0), u1, False, F(0)],
        [F(0), F(1), False, F(0)],
        [F(0), F(2), False, F(0)],
    ]
    rows = [
        [{0: ap, 1: F(100), 2: F(100)}, b, b],
        [{2: F(c), 3: F(c)}, None, side],
        [{2: F(c), 3: F(-c)}, None, F(0)],
    ]
    return {"cols": cols, "rows": rows, "offset": F(0)}


def main():
    driver = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    c = float(sys.argv[3]) if len(sys.argv) > 3 else 1e7
    m = build(k, c)
    spx.show(m)
    base = X.solve(m)
    print("exact optimum of the model:", base[0], float(base[1]) if base[0] == "optimal" else "", [float(v) for v in base[2]] if base[0] == "optimal" else "")
    if base[0] == "optimal":
        print("  exact violation of that point:", float(spx.violation(m, base[2])))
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
            for delta in (F(1, 10**6), F(1, 10**4)):
                rel = X.solve(spx.relaxed(r["model"], delta))
                line += " | relaxed by %g: %s %s" % (float(delta), rel[0], float(rel[1]) if rel[0] == "optimal" else "")
            line += " | structure %s" % ("silent" if r["sc"][0] else r["sc"][1])
        print(line)
        for a in r["aliases"]:
            print("     alias col %d = %s * col %d + %s (row %d, origin %d)" % (a["col"], float(a["scale"]), a["rep"], float(a["offset"]), a["row"], a["origin"]))


main()
