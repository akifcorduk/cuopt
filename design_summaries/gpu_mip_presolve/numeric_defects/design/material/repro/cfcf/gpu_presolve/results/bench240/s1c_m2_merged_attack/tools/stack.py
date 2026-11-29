# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""stack.py <driver> [d] [e] [ratio] [option set]...

A row that simple probing and the parallel rows both want, with both allowances used on it.

  E:  2 p + x1 + x2 = 2          p binary, cost 1; x1 continuous in [0, 1 - d]; x2 binary
  E2: r (2 p + x1 + x2) >= r (2 + e)

With p = 0 the row E needs x1 + x2 = 2, above the bounds: no exact point, and with x1 = 1 - d,
x2 = 1 the row E is off by d and E2 by d + e. With p = 1, x1 = x2 = 0: E holds and E2 is off
by e. For d, e <= 1e-6 < d + e the model accepts only p = 1 (optimum 1 for min p): the point
p = 0 violates E2 by d + e.
The parallel rows remove E2 into E (sides that cross by e, within the share of the tolerance);
simple probing then takes E with the gap d (x1 = (1 - d) (1 - p), x2 = 1 - p) and deletes it.
Printed per option set: the status, what simple probing did, the exact optimum of the reduced
model, and the exact violation of the model at the postsolved optimal point of the reduced
model.
"""

import sys
from fractions import Fraction as F

import exactlib as X
import spx


def build(d, e, r):
    d, e, r = F(d), F(e), F(r)
    ub = spx.d(1 - d)
    cols = [
        [F(0), F(1), True, F(1)],
        [F(0), ub, False, F(0)],
        [F(0), F(1), True, F(0)],
    ]
    rows = [
        [{0: F(2), 1: F(1), 2: F(1)}, F(2), F(2)],
        [{0: 2 * r, 1: r, 2: r}, spx.d(r * (2 + e)), None],
    ]
    return {"cols": cols, "rows": rows, "offset": F(0)}


def main():
    driver = sys.argv[1]
    d = float(sys.argv[2]) if len(sys.argv) > 2 else 9.5e-7
    e = float(sys.argv[3]) if len(sys.argv) > 3 else 8e-7
    r = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    only = set(sys.argv[5:])
    m = build(d, e, r)
    spx.show(m)
    base = X.solve(m)
    rel = X.solve(spx.relaxed(m, F(1, 10**6)))
    print(
        "exact optimum of the model: %s %s; with every side and continuous bound relaxed by 1e-6: %s %s"
        % (
            base[0],
            float(base[1]) if base[0] == "optimal" else "",
            rel[0],
            float(rel[1]) if rel[0] == "optimal" else "",
        )
    )
    first = spx.engine(driver, {1: m})[1]
    points = {1: {"Q": [], "P": []}}
    for r_ in first:
        if r_["model"] is not None:
            red = X.solve(r_["model"])
            if red[0] == "optimal":
                points[1]["Q"].append((r_["set"], red[2]))
    second = {
        r_["set"]: r_ for r_ in spx.engine(driver, {1: m}, points=points)[1]
    }
    for r_ in first:
        name = r_["set"]
        if only and name not in only:
            continue
        line = "%-9s %-16s sp findings %d aliases %d" % (
            name,
            r_["status"],
            r_["sp"],
            r_["pa"],
        )
        if r_["model"] is not None:
            red = X.solve(r_["model"])
            line += " | reduced %d cols %d rows, exact optimum %s %s" % (
                len(r_["model"]["cols"]),
                len(r_["model"]["rows"]),
                red[0],
                float(red[1]) if red[0] == "optimal" else "",
            )
            for x in second[name]["ps"]:
                v = spx.violation(m, x)
                line += (
                    " | postsolved optimal point %s violates the model by %.4g%s"
                    % (
                        [float(t) for t in x],
                        float(v),
                        "  WRONG (above 1e-6)" if v > F(1, 10**6) else "",
                    )
                )
            line += " | structure %s" % ("silent" if r_["sc"][0] else "FAILS")
        print(line)


main()
