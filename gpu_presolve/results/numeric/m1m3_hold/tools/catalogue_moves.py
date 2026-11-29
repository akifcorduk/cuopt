# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The verdicts of two tables of the judge: counts, moves, results turned wrong.

Usage: catalogue_moves.py <table a.tsv> <table b.tsv>

The tables are those of tools/numeric/judge.py catalogue. Prints, for each
table, the verdicts over all results and at the default options; the
number of results per move of the verdict from a to b; and every result
that is exact or tol in a and WRONG in b, with its two lines.
The exit code is 1 when a result of a is missing in b or the other way.
"""

import sys
from collections import Counter


def load(path):
    """Return the results of a table by (id, set)."""
    rows = {}
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            w = line.rstrip("\n").split("\t")
            w += [""] * (len(head) - len(w))
            rows[(w[0], w[1])] = dict(zip(head, w))
    return rows


def counts(rows):
    """Return the verdict counts of a table as text."""
    every = Counter(r["verdict"] for r in rows.values())
    default = Counter(
        r["verdict"] for (_, name), r in rows.items() if name == "default"
    )
    return (
        "%d results: exact %d, tol %d, WRONG %d | at the defaults: exact %d, "
        "tol %d, WRONG %d"
        % (
            len(rows),
            every["exact"],
            every["tol"],
            every["WRONG"],
            default["exact"],
            default["tol"],
            default["WRONG"],
        )
    )


def brief(row):
    """Return a result as short text."""
    return "%s %s, reduced %s (%s), row %s, bound %s" % (
        row["verdict"],
        row["status"],
        row["reduced"],
        row["reduced exact"],
        row["worst row"],
        row["worst bound"],
    )


def main():
    """Print the tables and return the exit code."""
    a, b = load(sys.argv[1]), load(sys.argv[2])
    print("a: %s" % counts(a))
    print("b: %s" % counts(b))
    moves = Counter()
    turned = []
    for key in a:
        if key not in b:
            continue
        x, y = a[key]["verdict"], b[key]["verdict"]
        if x != y:
            moves[(x, y)] += 1
            if y == "WRONG":
                turned.append(key)
    print(
        "verdicts that change from a to b: %d%s"
        % (
            sum(moves.values()),
            "".join(
                "; %s -> %s %d" % (x, y, n)
                for (x, y), n in sorted(moves.items())
            ),
        )
    )
    print("exact or tol in a and WRONG in b: %d" % len(turned))
    for key in turned:
        print("  %s | %s" % key)
        print("    a: %s" % brief(a[key]))
        print("    b: %s" % brief(b[key]))
    missing = len(set(a) ^ set(b))
    if missing:
        print("%d results in one table only" % missing)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
