# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seconds of the device sides by size class, and where locked is the slower one.

Usage: step7_classes.py <time dir> [<set> ...]   (default sets: bench dev)

Per instance and side the fastest pass (STEP7_PASSES as in step7_table.py).
"""

import json
import os
import pathlib
import sys


def seconds(report):
    """Return the seconds of a run: phase and engine where the phase ran."""
    d = report.get("device_rounds") or {}
    if d.get("ran"):
        return d["seconds"] + d["engine_seconds"]
    return report["seconds"]


def main():
    root = pathlib.Path(sys.argv[1])
    sets = sys.argv[2:] or ["bench", "dev"]
    only = os.environ.get("STEP7_PASSES", "").split(",")
    best = {}
    nnz = {}
    threads = {}
    for path in sorted(root.glob("pass*/*/*.json")):
        if only != [""] and path.parent.parent.name not in only:
            continue
        name, side = path.name[:-5].rsplit(".", 1)
        report = json.load(open(path))
        key = (path.parent.name, name, side)
        value = seconds(report)
        if key not in best or value < best[key]:
            best[key] = value
        nnz[(path.parent.name, name)] = report["original"]["nnz"]
        if side == "e2":
            threads[(path.parent.name, name)] = (
                report.get("transfer") or {}
            ).get("threads", 0)
    sides = ["a", "a2", "e0", "e0t", "e1", "e2", "e3"]
    classes = [
        ("below 1e5", 0, 1e5),
        ("1e5 to 1e6", 1e5, 1e6),
        ("1e6 to 1e7", 1e6, 1e7),
        ("from 1e7", 1e7, 1e30),
    ]
    for set_name in sets:
        names = sorted(n for (s, n) in nnz if s == set_name)
        print("== %s (%d)" % (set_name, len(names)))
        print(
            "%-12s %4s %6s" % ("nonzeros", "n", "helpers")
            + "".join("%9s" % s for s in sides)
            + "   e2 slower than e0 (n, seconds)   than e1"
        )
        for label, low, high in classes:
            part = [n for n in names if low <= nnz[(set_name, n)] < high]
            if not part:
                continue
            line = "%-12s %4d %6d" % (
                label,
                len(part),
                sum(1 for n in part if threads.get((set_name, n), 0) > 0),
            )
            for side in sides:
                line += " %8.3f" % sum(best[(set_name, n, side)] for n in part)
            for other in ("e0", "e1"):
                worse = [
                    best[(set_name, n, "e2")] - best[(set_name, n, other)]
                    for n in part
                    if best[(set_name, n, "e2")] > best[(set_name, n, other)]
                ]
                line += "   %3d %6.3f" % (len(worse), sum(worse))
            print(line)
        worst = sorted(
            names,
            key=lambda n: best[(set_name, n, "e0")]
            - best[(set_name, n, "e2")],
        )[:5]
        for n in worst:
            print(
                "  largest loss of e2 against e0: %-28s nnz %9d  e0 %.4f  e1 %.4f  e2 %.4f"
                % (
                    n[:28],
                    nnz[(set_name, n)],
                    best[(set_name, n, "e0")],
                    best[(set_name, n, "e1")],
                    best[(set_name, n, "e2")],
                )
            )


main()
