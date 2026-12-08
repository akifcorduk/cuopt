# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seconds of hybrid step 9 from the timed passes of hybrid_step4_run.py.

Usage: step9_table.py <time dir>

Sides: a0 and a (CPU tool of the new build without and with the rule), p (the build that
step 8 was timed with, full hybrid), r0 and r (the new build, full hybrid, without and with
the rule). Seconds of a run: result_t::seconds (the phase plus the engine where the phase
ran). Per instance and side the fastest pass counts.
"""

import json
import pathlib
import sys

SIDES = ("a0", "a", "p", "r0", "r")
CLASSES = (
    ("below 1e5", 0, 1e5),
    ("1e5 to 1e6", 1e5, 1e6),
    ("1e6 to 1e7", 1e6, 1e7),
    ("from 1e7", 1e7, float("inf")),
    ("from 1e6", 1e6, float("inf")),
)


def seconds(report):
    """Return the seconds of a run: phase and engine where the phase ran."""
    d = report.get("device_rounds") or {}
    if d.get("ran"):
        return d["seconds"] + d["engine_seconds"]
    return report["seconds"]


def line(label, count, sums):
    """Print one line of sums with the three ratios."""

    def ratio(x, y):
        return "%.3f" % (sums[x] / sums[y]) if sums.get(y) else "-"

    print(
        "%-18s %4d  %s | r/r0 %s  r0/p %s  a/a0 %s  a/r %s"
        % (
            label,
            count,
            "  ".join("%s %8.3f" % (s, sums.get(s, 0.0)) for s in SIDES),
            ratio("r", "r0"),
            ratio("r0", "p"),
            ratio("a", "a0"),
            ratio("a", "r"),
        )
    )


def main():
    root = pathlib.Path(sys.argv[1])
    best = {}
    nnz = {}
    passes = set()
    failed = 0
    for path in sorted(root.glob("pass*/*/*.json")):
        name, side = path.name[:-5].rsplit(".", 1)
        report = json.load(open(path))
        passes.add(path.parent.parent.name)
        if report.get("exit_code") != 0 or "seconds" not in report:
            failed += 1
            continue
        k = (path.parent.name, name, side)
        t = seconds(report)
        best[k] = min(best.get(k, t), t)
        nnz[(path.parent.name, name)] = (report.get("original") or {}).get(
            "nnz", 0
        )
    print(
        "passes %s; runs that failed %d" % (", ".join(sorted(passes)), failed)
    )
    for set_name in ("nine", "dev", "bench"):
        names = sorted(n for (s, n) in nnz if s == set_name)
        full = [
            n for n in names if all((set_name, n, sd) in best for sd in SIDES)
        ]
        if not full:
            continue
        sums = {sd: sum(best[(set_name, n, sd)] for n in full) for sd in SIDES}
        line(set_name, len(full), sums)
        if set_name != "bench":
            continue
        for label, low, high in CLASSES:
            part = [n for n in full if low <= nnz[(set_name, n)] < high]
            sums = {
                sd: sum(best[(set_name, n, sd)] for n in part) for sd in SIDES
            }
            line("bench " + label, len(part), sums)


if __name__ == "__main__":
    main()
