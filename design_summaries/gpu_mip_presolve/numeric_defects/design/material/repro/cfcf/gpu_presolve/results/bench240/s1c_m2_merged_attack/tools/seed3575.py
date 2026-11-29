# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""seed3575.py <driver>...: the model of the campaign failure of profile parallel_scale, seed
163040003575 with --probing --singletons (the merged tool is the only one that draws it),
through the exact driver of the simple-probing review built against each engine.

  base rows (all = -6):  -3 x0 + x1 + 3 x3 + 2 x5 - 2 x6
                         -3 x0 + x1 + 3 x3 + 2 x5 - x7      times 1000003
                         -3 x0 + x1 + 3 x3 + 2 x5
  x0 integer [0, 0.5], x1 integer [0, 2], x2 integer [0, 2], x3 continuous (-inf, -8],
  x4 fixed -2, x5 fixed 10, x6 integer [-1, 1], x7 integer [0, 1]; costs 0 -2 -3 0 3 2 3 0.
Prints, per engine and option set, the status and the exact optimum of the reduced model
against that of the model.
"""

import sys
from fractions import Fraction as F

import exactlib as X
import spx


def model():
    scale = [1, 1000003, 1]
    cols = [
        [F(0), F(1, 2), True, F(0)],
        [F(0), F(2), True, F(-2)],
        [F(0), F(2), True, F(-3)],
        [None, F(-8), False, F(0)],
        [F(-2), F(-2), False, F(3)],
        [F(10), F(10), True, F(2)],
        [F(-1), F(1), True, F(3)],
        [F(0), F(1), True, F(0)],
    ]
    base = [
        ({0: -3, 1: 1, 3: 3, 5: 2, 6: -2}, -6),
        ({0: -3, 1: 1, 3: 3, 5: 2, 7: -1}, -6),
        ({0: -3, 1: 1, 3: 3, 5: 2}, -6),
    ]
    rows = []
    for (entries, side), s in zip(base, scale):
        rows.append(
            [
                {j: F(a * s) for j, a in entries.items()},
                F(side * s),
                F(side * s),
            ]
        )
    return {"cols": cols, "rows": rows, "offset": F(0)}


def main():
    m = model()
    base = X.solve(m)
    print(
        "exact: %s %s"
        % (base[0], float(base[1]) if base[0] == "optimal" else "")
    )
    if base[0] == "optimal":
        print("  point %s" % [float(v) for v in base[2]])
    for driver in sys.argv[1:]:
        print("== %s" % driver.split("/")[-1])
        for r in spx.engine(driver, {1: m})[1]:
            line = "  %-9s %-16s" % (r["set"], r["status"])
            if r["model"] is not None:
                red = X.solve(r["model"])
                line += " reduced %d cols %d rows: exact %s %s%s" % (
                    len(r["model"]["cols"]),
                    len(r["model"]["rows"]),
                    red[0],
                    float(red[1]) if red[0] == "optimal" else "",
                    ""
                    if red[0] == base[0]
                    and (red[0] != "optimal" or red[1] == base[1])
                    else "   <-- DIFFERS",
                )
                rel = X.solve(spx.relaxed(r["model"], F(1, 10**6)))
                line += " | rows read with 1e-6: %s %s" % (
                    rel[0],
                    float(rel[1]) if rel[0] == "optimal" else "",
                )
                line += " | aliases %s" % [
                    (a["col"], a["rep"], float(a["scale"]), float(a["offset"]))
                    for a in r["aliases"]
                ]
            print(line[:330])


main()
