#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tests_moves.py <logs dir>: the lines of gprs_tests of the five exports (release build, the
second run of each build log), test by test: what each test is on M1, M3, the merged tree and
the hold tip. Prints the tests that pass somewhere before and are pending or gone later.
"""

import os
import sys

logs = sys.argv[1]


def outcomes(name):
    lines = (
        open(os.path.join(logs, "build_%s.log" % name))
        .read()
        .split("== release: built")[1]
        .splitlines()
    )
    out = {}
    for line in lines:
        w = line.split()
        # not the line "pending by milestone: ..."
        if (
            len(w) >= 2
            and w[0] in ("pass", "FAIL", "pending")
            and w[1] != "by"
        ):
            out[w[1]] = w[0]
    return out


r = {n: outcomes(n) for n in ("base", "m1", "m3", "merged", "hold")}
for n, o in r.items():
    print(
        "%-6s %d tests: pass %d, FAIL %d, pending %d"
        % (
            n,
            len(o),
            sum(v == "pass" for v in o.values()),
            sum(v == "FAIL" for v in o.values()),
            sum(v == "pending" for v in o.values()),
        )
    )
for before, after in (("m1", "merged"), ("m3", "merged"), ("merged", "hold")):
    a, b = r[before], r[after]
    gone = sorted(t for t in a if t not in b)
    worse = sorted(t for t in a if a[t] == "pass" and b.get(t) == "pending")
    better = sorted(t for t in a if a[t] == "pending" and b.get(t) == "pass")
    new = (
        sorted(
            t
            for t in b
            if t not in a and t not in r["m1"] and t not in r["m3"]
        )
        if after == "merged"
        else sorted(t for t in b if t not in a)
    )
    print(
        "== %s -> %s: gone %d %s; pass -> pending %d %s; pending -> pass %d %s; new %d (pending %d): %s"
        % (
            before,
            after,
            len(gone),
            gone,
            len(worse),
            worse,
            len(better),
            better,
            len(new),
            sum(b[t] == "pending" for t in new),
            ["%s(%s)" % (t, b[t]) for t in new],
        )
    )
