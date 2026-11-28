"""The same hazard in the forcing row of Stage 1 (the base engine): no binary.

bigterm_row.py <driver> [k ulps] [c]

  A:  100 x1 + 100 x2 >= 4e7 + 100    x1 in [0, 4e5 + k ulp], x2 in [0, 1]
  B1: c x2 + c z <= c (2 - k ulp)     z in [0, 2]
  B2: c x2 - c z <= 0
  min x1.
The maximum activity of A is its side plus 100 k ulp: rounding of the term of x1, and
k ulp(4e5) for x2. A needs x2 >= 1 - k ulp, B1 + B2 give x2 <= 1 - k ulp / 2.
"""

import math
import sys
from fractions import Fraction as F

import exactlib as X
import spx


def build(k, c):
    ulp = F(math.ulp(4e5))
    u1 = F(4e5) + k * ulp
    b = F(4e7 + 100)
    side = spx.d(c * (2 - k * ulp))
    cols = [
        [F(0), u1, False, F(1)],
        [F(0), F(1), False, F(0)],
        [F(0), F(2), False, F(0)],
    ]
    rows = [
        [{0: F(100), 1: F(100)}, b, None],
        [{1: F(c), 2: F(c)}, None, side],
        [{1: F(c), 2: F(-c)}, None, F(0)],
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
            line += " | structure %s" % ("silent" if r["sc"][0] else r["sc"][1])
        print(line)


main()
