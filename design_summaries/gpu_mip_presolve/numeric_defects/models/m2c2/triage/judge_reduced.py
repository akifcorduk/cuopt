#!/usr/bin/env python3
"""judge_reduced.py <model file> <reduced model file>...

The model that presolve() got and reduced models of it (tri_driver --write-model / --write-reduced,
hexadecimal doubles), each solved in exact rational arithmetic (judge/exact.py, a copy of
numeric_defects/design/material/repro/tools/exact.py): as the doubles say, and with every side
and bound moved outward by 1e-6 and by 1e-9.
"""
import os
import sys
from fractions import Fraction as F

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "judge"))
import exact as X  # noqa: E402


def brief(r):
    return "%s %.17g" % (r[0], float(r[1])) if r[0] == "optimal" else r[0]


m = X.load_rows_first(sys.argv[1])
base = X.solve(m)
print("model %s: exact %s | relaxed 1e-6 %s" % (os.path.basename(sys.argv[1]), brief(base), brief(X.solve(X.relaxed(m, F(1, 10**6))))))
for path in sys.argv[2:]:
    red = X.load_rows_first(path)
    r = X.solve(red)
    line = "reduced %-44s exact %s | relaxed 1e-9 %s | relaxed 1e-6 %s" % (
        os.path.basename(path) + ":", brief(r), brief(X.solve(X.relaxed(red, F(1, 10**9)))), brief(X.solve(X.relaxed(red, F(1, 10**6)))))
    if r[0] == "optimal" and base[0] == "optimal":
        line += " | exact reduced optimum - exact optimum = %.3g" % float(r[1] - base[1])
    print(line)
    for i, (entries, lo, hi) in enumerate(red["rows"]):
        print("    row %d: %s <= %s <= %s" % (i, "-inf" if lo is None else "%.17g" % float(lo),
                                              " ".join("%+.17g y%d" % (float(a), j) for j, a in sorted(entries.items())) or "(empty)",
                                              "inf" if hi is None else "%.17g" % float(hi)))
