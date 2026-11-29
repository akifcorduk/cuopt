# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steps of the batch run by size of their list (milestone M0, task "prototype-node").

Reads the step files of tools/m0_pn_steps.py and prints, per file, size class
of the instance (nonzeros of the input model) and family: the steps, the
steps whose list has fewer than 100 and fewer than 1,000 rows or columns, and
the share of the work units and of the host seconds of the family in them.
Then the instances with the most steps.

    m0_pn_steps_tail.py <steps_<set>.csv>...
"""

import csv
import sys
from collections import defaultdict

CLASSES = [
    (0, 5e4, "below 5e4"),
    (5e4, 1e5, "5e4 to 1e5"),
    (1e5, 2e5, "1e5 to 2e5"),
    (2e5, 1e6, "2e5 to 1e6"),
    (1e6, 1e7, "1e6 to 1e7"),
    (1e7, float("inf"), "above 1e7"),
]
FAMILIES = [
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "singleton_cols",
]


def size_class(nnz):
    """Return the name of the size class of a model."""
    for low, high, name in CLASSES:
        if low <= nnz < high:
            return name
    return CLASSES[-1][2]


def main():
    """Print the tables."""
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        rows = list(csv.DictReader(open(path, newline="")))
        instances = defaultdict(set)
        cells = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0, 0.0, 0, 0.0])
        per_instance = defaultdict(int)
        for r in rows:
            name = size_class(int(r["nnz"]))
            instances[name].add(r["instance"])
            instances["all"].add(r["instance"])
            per_instance[r["instance"]] += 1
            if r["family"] not in FAMILIES:
                continue
            work, seconds, listed = (
                int(r["work"]),
                float(r["seconds"]),
                int(r["listed"]),
            )
            for key in ((name, r["family"]), ("all", r["family"])):
                c = cells[key]
                c[0] += 1
                c[3] += work
                c[4] += seconds
                if listed < 100:
                    c[1] += 1
                    c[5] += work
                    c[6] += seconds
                if listed < 1000:
                    c[2] += 1
                    c[7] += work
                    c[8] += seconds
        print(
            "%s: %d steps of %d instances"
            % (path, len(rows), len(instances["all"]))
        )
        print(
            "%-12s %4s %-15s %7s %16s %10s | list below 100: %7s %7s %7s | below 1,000: %7s %7s %7s"
            % (
                "class",
                "inst",
                "family",
                "steps",
                "work",
                "seconds",
                "steps",
                "work",
                "seconds",
                "steps",
                "work",
                "seconds",
            )
        )
        for _, _, name in CLASSES + [(0, 0, "all")]:
            if name not in instances:
                continue
            for family in FAMILIES:
                c = cells.get((name, family))
                if not c:
                    continue
                print(
                    "%-12s %4d %-15s %7d %16d %10.4f |                 %7d %6.1f%% %6.1f%% |              %7d %6.1f%% %6.1f%%"
                    % (
                        name,
                        len(instances[name]),
                        family,
                        c[0],
                        c[3],
                        c[4],
                        c[1],
                        100.0 * c[5] / max(c[3], 1),
                        100.0 * c[6] / c[4] if c[4] > 0 else 0.0,
                        c[2],
                        100.0 * c[7] / max(c[3], 1),
                        100.0 * c[8] / c[4] if c[4] > 0 else 0.0,
                    )
                )
        most = sorted(per_instance.items(), key=lambda kv: -kv[1])[:8]
        print("most steps: " + ", ".join("%s %d" % kv for kv in most))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
