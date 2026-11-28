"""one.py <driver> <model file> [option set]: one model through the engine, with the reduced
model, the alias records and the exact verdicts.

Model file: python literals, one per line:
  col lo hi int cost
  row lo hi  j a  j a ...
(inf / -inf for an infinite bound or side).
"""

import sys
from fractions import Fraction as F

import exactlib as X
import spx


def number(s):
    if s in ("inf", "-inf"):
        return None
    return F(float(eval(s)))


def read(path):
    cols, rows = [], []
    for line in open(path):
        w = line.split()
        if not w or w[0].startswith("#"):
            continue
        if w[0] == "col":
            cols.append([number(w[1]), number(w[2]), w[3] == "1", number(w[4])])
        elif w[0] == "row":
            entries = {int(w[k]): number(w[k + 1]) for k in range(3, len(w), 2)}
            rows.append([entries, number(w[1]), number(w[2])])
    return {"cols": cols, "rows": rows, "offset": F(0)}


def main():
    driver, path = sys.argv[1], sys.argv[2]
    only = sys.argv[3] if len(sys.argv) > 3 else None
    m = read(path)
    spx.show(m)
    base = X.solve(m)
    print("exact optimum:", base[0], float(base[1]) if base[0] == "optimal" else "", [float(v) for v in base[2]] if base[0] == "optimal" else "")
    for delta in (F(1, 10**6), F(2, 10**6)):
        rel = X.solve(spx.relaxed(m, delta))
        print("  relaxed by %g: %s %s" % (float(delta), rel[0], float(rel[1]) if rel[0] == "optimal" else ""))
    for r in spx.engine(driver, {1: m}, only)[1]:
        print("%-8s %-16s fp %d sp %d probing aliases %d (without a row %d) doubleton aliases %d" % (r["set"], r["status"], r["fp"], r["sp"], r["pa"], r["pn"], r["da"]))
        if r["model"] is None:
            continue
        red = X.solve(r["model"])
        print("   reduced exact optimum: %s %s | structure %s" % (red[0], float(red[1]) if red[0] == "optimal" else "", "silent" if r["sc"][0] else r["sc"][1]))
        for delta in (F(1, 10**6), F(2, 10**6)):
            rel = X.solve(spx.relaxed(r["model"], delta))
            print("     relaxed by %g: %s %s" % (float(delta), rel[0], float(rel[1]) if rel[0] == "optimal" else ""))
        if only:
            print("   reduced model (original column indices %s):" % r["origin"])
            spx.show(r["model"])
        for a in r["aliases"]:
            print("     col %d = %r * col %d + %r (row %d, origin %d)" % (a["col"], float(a["scale"]), a["rep"], float(a["offset"]), a["row"], a["origin"]))


main()
