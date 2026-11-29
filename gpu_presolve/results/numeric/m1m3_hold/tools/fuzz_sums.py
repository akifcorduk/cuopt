# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sums over the flag sets of the runs of fuzz_hold.sh, per side.

Usage: fuzz_sums.py <out dir of fuzz_hold.sh> [<side> ...]

Per side (default: base and new) and flag set: the models, the oracle
failures, the structure failures, the second presolves of a fixed point
and those that changed, read from the part files; then the sums over the
flag sets that the side ran, and the smallest ratio new over base of the
findings of a family.
"""

import glob
import os
import sys
from collections import Counter

SETS = [
    "plain",
    "columns",
    "singletons",
    "probing_switches",
    "skew",
    "skew_singletons",
    "skew_kept",
    "probing_wide",
    "skew_columns",
]


def read(path):
    """Return the totals and the findings of one run."""
    totals, findings = Counter(), Counter()
    for part in sorted(glob.glob(os.path.join(path, "part.*.txt"))):
        with open(part) as f:
            for line in f:
                w = line.split()
                if not w:
                    continue
                if w[0] == "models":
                    totals["models"] += int(w[1])
                    totals["oracle"] += int(w[7])
                    for i in range(14, len(w) - 1, 2):
                        findings[w[i]] += int(w[i + 1])
                elif w[0] == "structure":
                    totals["structure"] += int(w[4])
                elif w[0] == "crush":
                    totals["second"] += int(w[12])
                    totals["changed"] += int(w[14])
    return totals, findings


def main():
    """Print the sums and return 0."""
    out = sys.argv[1]
    sides = sys.argv[2:] or ["base", "new"]
    found = {}
    for side in sides:
        total = Counter()
        ran = 0
        for name in SETS:
            path = os.path.join(out, "%s_%s" % (side, name))
            if not os.path.isdir(path):
                continue
            ran += 1
            totals, findings = read(path)
            found[(side, name)] = findings
            total.update(totals)
            print(
                "%s %s: models %d, oracle failures %d, structure failures %d, "
                "second presolves %d, changed %d"
                % (
                    side,
                    name,
                    totals["models"],
                    totals["oracle"],
                    totals["structure"],
                    totals["second"],
                    totals["changed"],
                )
            )
        print(
            "%s, %d flag sets: models %d, oracle failures %d, structure "
            "failures %d, second presolves %d, changed %d"
            % (
                side,
                ran,
                total["models"],
                total["oracle"],
                total["structure"],
                total["second"],
                total["changed"],
            )
        )
    lowest = None
    for name in SETS:
        a, b = found.get(("base", name)), found.get(("new", name))
        if not a or not b:
            continue
        for family, n in a.items():
            if n:
                ratio = b[family] / n
                if lowest is None or ratio < lowest[0]:
                    lowest = (ratio, family, name, n, b[family])
    if lowest:
        print(
            "smallest ratio new over base of the findings of a family: %.4f "
            "(%s under %s, %d -> %d)" % lowest
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
