# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the sides of an equality pass with their base side.

Usage: step7_equal.py <out dir of hybrid_step4_run.py>

A side whose name ends in _full is compared with base_full, one that ends
in _part with base_part: status, reduced sizes, hash and exit code.
"""

import json
import pathlib
import sys


def key(report):
    """Return what must be equal between two runs of one instance."""
    return (
        report.get("status"),
        json.dumps(report.get("reduced"), sort_keys=True),
        report.get("hash"),
        report.get("exit_code"),
    )


def main():
    root = pathlib.Path(sys.argv[1])
    runs = {}
    for path in sorted(root.glob("pass1/*/*.json")):
        name, side = path.name[:-5].rsplit(".", 1)
        runs[(path.parent.name, name, side)] = json.load(open(path))
    sides = sorted(
        {side for (_, _, side) in runs if not side.startswith("base_")}
    )
    for side in sides:
        base = "base_full" if "_full" in side else "base_part"
        same = total = 0
        modes = {}
        for (set_name, name, s), report in sorted(runs.items()):
            if s != side:
                continue
            total += 1
            other = runs.get((set_name, name, base))
            if other is not None and key(report) == key(other):
                same += 1
            else:
                print(
                    "DIFF",
                    side,
                    set_name,
                    name,
                    key(report),
                    other and key(other),
                )
            mode = (report.get("transfer") or {}).get("mode")
            modes[mode] = modes.get(mode, 0) + 1
        print(
            "EQUAL %-24s %d of %d against %s (status, reduced sizes, hash, exit code); "
            "transfer modes of the runs %s"
            % (side, same, total, base, sorted(modes.items(), key=str))
        )
    hashed = sum(
        1
        for r in runs.values()
        if r.get("hash") not in (None, "0000000000000000")
    )
    print("runs %d, with a hash %d" % (len(runs), hashed))


main()
