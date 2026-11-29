# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timing_table.py <out dir of timing.sh> [key]

Summed smallest seconds per size class of the 240, base against mine, over the passes
of each side. key: seconds (default) or a key of seconds_outside_rules, e.g. state.
"""

import json
import sys
from pathlib import Path

CLASSES = [
    ("below 5e4", 0, 5e4),
    ("5e4 to 1e5", 5e4, 1e5),
    ("1e5 to 2e5", 1e5, 2e5),
    ("2e5 to 1e6", 2e5, 1e6),
    ("1e6 to 1e7", 1e6, 1e7),
    ("from 1e7", 1e7, float("inf")),
]


def main():
    out = Path(sys.argv[1])
    key = sys.argv[2] if len(sys.argv) > 2 else "seconds"
    best = {"base": {}, "mine": {}}
    nnz = {}
    passes = {"base": 0, "mine": 0}
    hashes = {}
    for d in sorted(out.glob("pass*_*")):
        if not d.is_dir():
            continue
        side = d.name.split("_")[1]
        summary = json.load(open(d / "summary.json"))
        if summary["failures"]:
            print("failures in", d)
        passes[side] += 1
        for row in summary["instances"]:
            name = row["name"]
            nnz[name] = row["nnz"]
            value = row["seconds"]
            if key != "seconds":
                value = row["seconds_outside_rules"][key]
            best[side][name] = min(best[side].get(name, float("inf")), value)
            hashes.setdefault(name, set()).add(row["hash"])
    differ = [n for n, h in hashes.items() if len(h) != 1]
    print(
        "%s; passes: base %d, mine %d; instances %d; hashes differ on %d"
        % (key, passes["base"], passes["mine"], len(nnz), len(differ))
    )
    print(
        "%-12s %5s %10s %10s %7s" % ("class", "n", "base s", "mine s", "ratio")
    )
    total = [0.0, 0.0]
    for label, lo, hi in CLASSES:
        names = [n for n in nnz if lo <= nnz[n] < hi]
        b = sum(best["base"][n] for n in names)
        m = sum(best["mine"][n] for n in names)
        total[0] += b
        total[1] += m
        ratio = m / b if b > 0 else float("nan")
        print(
            "%-12s %5d %10.4f %10.4f %7.4f" % (label, len(names), b, m, ratio)
        )
    print(
        "%-12s %5d %10.4f %10.4f %7.4f"
        % ("all", len(nnz), total[0], total[1], total[1] / total[0])
    )
    worst = sorted(
        nnz,
        key=lambda n: best["mine"][n] - best["base"][n],
        reverse=True,
    )[:5]
    for n in worst:
        print(
            "  largest loss: %s nnz %d base %.4f mine %.4f"
            % (n, nnz[n], best["base"][n], best["mine"][n])
        )


main()
