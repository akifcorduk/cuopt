# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two tables of the exact judge (judge.py catalogue, judge_dir.py).

Usage: table_compare.py <base .tsv> <new .tsv> [--wrong] [--set <name>]

Prints the verdicts of both tables as a matrix, every result that is exact
or tol in the first table and WRONG in the second, and with --wrong every
result that is WRONG in the second table (--set: of that option set only).
The exit code is 1 when a result turns from exact or tol to WRONG.
"""

import sys
from collections import Counter


def load(path):
    """Return the rows of a table by (id, set)."""
    rows = {}
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            w = line.rstrip("\n").split("\t")
            w += [""] * (len(head) - len(w))
            rows[(w[0], w[1])] = dict(zip(head, w))
    return rows


def brief(r):
    """Return the result of a row in a few words."""
    return "%s %s | reduced %s: %s | row %s bound %s" % (
        r["verdict"],
        r["status"],
        r["reduced"],
        r["reduced exact"],
        r["worst row"],
        r["worst bound"],
    )


def main():
    """Print the comparison and return the exit code."""
    argv = sys.argv[1:]
    wrong = "--wrong" in argv
    if wrong:
        argv.remove("--wrong")
    only = None
    if "--set" in argv:
        i = argv.index("--set")
        only = argv[i + 1]
        del argv[i : i + 2]
    a, b = load(argv[0]), load(argv[1])
    matrix = Counter()
    worse = []
    for key, ra in a.items():
        rb = b.get(key)
        if rb is None:
            continue
        matrix[(ra["verdict"], rb["verdict"])] += 1
        if ra["verdict"] != "WRONG" and rb["verdict"] == "WRONG":
            worse.append(key)
    print(
        "verdicts first -> second: "
        + ", ".join(
            "%s -> %s %d" % (k[0], k[1], n) for k, n in sorted(matrix.items())
        )
    )
    print(
        "%d results right in the first table and WRONG in the second"
        % len(worse)
    )
    for key in worse:
        print("  %s | %s" % key)
        print("      first:  " + brief(a[key]))
        print("      second: " + brief(b[key]))
    if wrong:
        print("WRONG in the second table:")
        for key, rb in b.items():
            if rb["verdict"] != "WRONG" or (only and key[1] != only):
                continue
            print(
                "  %s | %s: %s  (first: %s)"
                % (key[0], key[1], brief(rb), brief(a[key]))
            )
    return 1 if worse else 0


if __name__ == "__main__":
    sys.exit(main())
