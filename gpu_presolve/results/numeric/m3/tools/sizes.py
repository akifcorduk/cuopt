# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate G2 of a milestone of the numerical repair on two runs of run_engine.py.

Usage: sizes.py <run of the base> <run of the engine>

Prints what G2 asks of the instance dumps: the statuses that changed, the
fixed points of both runs, the sums of reduced rows, columns and nonzeros,
the sum of the guard counter band_refused of the engine, and every
instance whose reduced-model hash differs, with its sizes in both runs
and its counter. The exit code is 0: the gate is read from the lines.
"""

import json
import sys
from pathlib import Path


def load(path):
    """Return the instances of a run by name."""
    path = Path(path)
    if path.is_dir():
        path = path / "summary.json"
    with open(path) as f:
        return {row["name"]: row for row in json.load(f)["instances"]}


def counter(row):
    """Return the guard counter of an instance; 0 for an engine without it."""
    return row.get("column_counts", {}).get("band_refused", 0)


def main():
    """Print the lines of the gate."""
    a, b = load(sys.argv[1]), load(sys.argv[2])
    names = sorted(set(a) & set(b))
    status = [n for n in names if a[n]["status"] != b[n]["status"]]
    hashes = [n for n in names if a[n]["hash"] != b[n]["hash"]]
    sums = []
    for run in (a, b):
        sums.append(
            [
                sum(run[n]["reduced"][k] for n in names)
                for k in ("rows", "cols", "nnz")
            ]
        )
    fixed = [
        sum(1 for n in names if run[n].get("fixed_point")) for run in (a, b)
    ]
    print(
        "sizes: %d instances; status changed %d; hash differs %d; fixed "
        "points %d | %d; reduced rows %d | %d, columns %d | %d, nonzeros "
        "%d | %d (difference %+d); band_refused %d on %d instances"
        % (
            len(names),
            len(status),
            len(hashes),
            fixed[0],
            fixed[1],
            sums[0][0],
            sums[1][0],
            sums[0][1],
            sums[1][1],
            sums[0][2],
            sums[1][2],
            sums[1][2] - sums[0][2],
            sum(counter(b[n]) for n in names),
            sum(1 for n in names if counter(b[n])),
        )
    )
    for n in status:
        print("  status %s: %s | %s" % (n, a[n]["status"], b[n]["status"]))
    for n in hashes:
        ra, rb = a[n]["reduced"], b[n]["reduced"]
        print(
            "  hash %s: rows %d | %d, columns %d | %d, nonzeros %d | %d, "
            "band_refused %d, fixed point %s | %s"
            % (
                n,
                ra["rows"],
                rb["rows"],
                ra["cols"],
                rb["cols"],
                ra["nnz"],
                rb["nnz"],
                counter(b[n]),
                a[n].get("fixed_point"),
                b[n].get("fixed_point"),
            )
        )
    for n in names:
        if counter(b[n]) and n not in hashes:
            print("  band_refused %s: %d, hash equal" % (n, counter(b[n])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
