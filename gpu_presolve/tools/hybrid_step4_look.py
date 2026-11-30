# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One line per instance and side of a run of hybrid_step4_run.py.

Usage: hybrid_step4_look.py <out dir of the run> [<min nnz>]

Per instance: the seconds of every side (the smallest of its passes), and
for a side with the device phase what the phase did. Then the sums per set.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    """Print the lines."""
    root = Path(sys.argv[1])
    min_nnz = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    runs = defaultdict(dict)
    sides = []
    for path in sorted(root.glob("pass*/*/*.json")):
        name, side = path.name[: -len(".json")].rsplit(".", 1)
        with open(path) as f:
            report = json.load(f)
        if report.get("exit_code") != 0 or "seconds" not in report:
            print("no result: %s" % path)
            continue
        key = (path.parent.name, name)
        if side not in sides:
            sides.append(side)
        old = runs[key].get(side)
        if old is None or report["seconds"] < old["seconds"]:
            runs[key][side] = report
    sums = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    for (set_name, name), by_side in sorted(runs.items()):
        if len(by_side) != len(sides):
            continue
        first = by_side[sides[0]]
        if first["original"]["nnz"] < min_nnz:
            continue
        counts[set_name] += 1
        cells = []
        for side in sides:
            r = by_side[side]
            sums[set_name][side] += r["seconds"]
            cell = "%s %.3f" % (side, r["seconds"])
            d = r.get("device_rounds") or {}
            if d.get("ran"):
                cell += (
                    " [%s r%d ph %.3f dl %.3f cmp %.3f, -rows %d -cols %d -nnz %d, %s]"
                    % (
                        "kept" if d["kept"] else d["dropped"],
                        d["rounds"],
                        d["seconds"],
                        d["download"],
                        d["compose"],
                        d["removed"]["rows"],
                        d["removed"]["cols"],
                        d["removed"]["nnz"],
                        " ".join(
                            "%s %d" % (k[:4], v)
                            for k, v in d["findings"].items()
                            if v
                        ),
                    )
                )
            reduced = r["reduced"]
            cell += " (%d %d %d)" % (
                reduced["rows"],
                reduced["cols"],
                reduced["nnz"],
            )
            cells.append(cell)
        print(
            "%s/%s nnz %d: %s"
            % (set_name, name, first["original"]["nnz"], "; ".join(cells))
        )
    for set_name in sorted(sums):
        print(
            "SUM %s (%d): %s"
            % (
                set_name,
                counts[set_name],
                ", ".join("%s %.3f" % (s, sums[set_name][s]) for s in sides),
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
