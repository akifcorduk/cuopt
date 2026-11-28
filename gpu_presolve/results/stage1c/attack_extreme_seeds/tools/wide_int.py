# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact check of a traced model with one wide integer column and narrow other columns.

  python3 -I wide_int.py <trace.jsonl> <wide column>

Per step: the largest and smallest integer value of the wide column over all assignments of the
other (narrow integer) columns, in exact rational arithmetic on the stored rows and bounds.
Own script of the attack.
"""

import itertools
import json
import math
import sys
from fractions import Fraction as F

INF = float("inf")


def num(s):
    return INF if s == "inf" else -INF if s == "-inf" else F(float.fromhex(s))


def span(d, wide):
    cols = {c["col"]: c for c in d["cols"]}
    fixed = {j: num(c["lower"]) for j, c in cols.items() if c["status"] == 1}
    if cols[wide]["status"] != 0:
        return "wide column not live (status %d, value %s)" % (
            cols[wide]["status"],
            float(num(cols[wide]["lower"])),
        )
    others = [j for j, c in cols.items() if c["status"] == 0 and j != wide]
    ranges = [
        range(
            math.ceil(num(cols[j]["lower"])),
            math.floor(num(cols[j]["upper"])) + 1,
        )
        for j in others
    ]
    best_hi, best_lo = None, None
    for values in itertools.product(*ranges):
        x = dict(zip(others, values))
        lo, up = num(cols[wide]["lower"]), num(cols[wide]["upper"])
        ok = True
        for r in d["rows"]:
            rest, a = F(0), F(0)
            for j, v in r["entries"]:
                v = num(v)
                if j == wide:
                    a = v
                elif j in fixed:
                    rest += v * fixed[j]
                else:
                    rest += v * x[j]
            rl, ru = num(r["lower"]), num(r["upper"])
            if a == 0:
                ok = ok and rl <= rest <= ru
                continue
            ends = [
                (s - rest) / a if abs(s) != INF else (s if a > 0 else -s)
                for s in (rl, ru)
            ]
            if a < 0:
                ends.reverse()
            lo, up = max(lo, ends[0]), min(up, ends[1])
        if not ok:
            continue
        t_hi, t_lo = math.floor(up), math.ceil(lo)
        if t_lo > t_hi:
            continue
        best_hi = t_hi if best_hi is None else max(best_hi, t_hi)
        best_lo = t_lo if best_lo is None else min(best_lo, t_lo)
    return "integer values of x%d: %s .. %s" % (wide, best_lo, best_hi)


def main():
    wide = int(sys.argv[2])
    for line in open(sys.argv[1]):
        d = json.loads(line)
        if "result" in d:
            print(d)
            continue
        print(
            "step %2d %-16s findings %2d rows %d | %s"
            % (
                d["step"],
                d["name"],
                d["findings"],
                len(d["rows"]),
                span(d, wide),
            )
        )


main()
