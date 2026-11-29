# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The verdicts of four tables of the judge side by side: base, M1, M3, merged.

Usage: catalogue_four.py <base.tsv> <m1.tsv> <m3.tsv> <merged.tsv>
                         [--defaults]

The tables are those of tools/numeric/judge.py catalogue. Prints the
verdicts of each table (all results, and the default options alone), the
changes of the verdict from the base to the merged engine by pair, every
result that goes from exact or tol to WRONG, and the interactions: the
results of the merged engine that neither branch alone explains. A branch
"moves" a result when its line (status, verdict, reduced model, exact
value of the reduced model, worst row and bound, notes) differs from the
base's. Expected of the merged engine: the base's line where neither
branch moves it, and the line of the one branch that does. Listed:
  - neither branch moves the result and the merged engine does;
  - one branch moves it and the merged engine has another line than that
    branch (with the verdicts; "worse" when the merged verdict is WRONG
    and that of the branch is not);
  - both branches move it: the four lines.
"""

import sys
from collections import Counter

KEYS = [
    "status",
    "verdict",
    "reduced",
    "reduced exact",
    "worst row",
    "worst bound",
    "structure silent",
    "notes",
]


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


def line(row):
    """Return the compared fields of a result."""
    return tuple(row[k] for k in KEYS)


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
    """Print the tables side by side."""
    defaults = "--defaults" in sys.argv
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    names = ["base", "M1", "M3", "merged"]
    tables = [load(p) for p in paths]
    keys = [k for k in tables[0] if all(k in t for t in tables)]
    if defaults:
        keys = [k for k in keys if k[1] == "default"]
    print(
        "%d results in all four tables%s"
        % (len(keys), " (default options)" if defaults else "")
    )
    for name, table in zip(names, tables):
        all_sets = Counter(table[k]["verdict"] for k in keys)
        default = Counter(
            table[k]["verdict"] for k in keys if k[1] == "default"
        )
        print(
            "  %-6s exact %d, tol %d, WRONG %d; at the default options %d, "
            "%d, %d"
            % (
                name,
                all_sets["exact"],
                all_sets["tol"],
                all_sets["WRONG"],
                default["exact"],
                default["tol"],
                default["WRONG"],
            )
        )
    base, m1, m3, merged = tables
    pairs = Counter(
        (base[k]["verdict"], merged[k]["verdict"])
        for k in keys
        if base[k]["verdict"] != merged[k]["verdict"]
    )
    print(
        "verdicts that change from the base to the merged engine: %d (%s)"
        % (
            sum(pairs.values()),
            ", ".join(
                "%s -> %s %d" % (a, b, n)
                for (a, b), n in sorted(pairs.items())
            ),
        )
    )
    worse = [
        k
        for k in keys
        if base[k]["verdict"] != "WRONG" and merged[k]["verdict"] == "WRONG"
    ]
    print("from exact or tol to WRONG: %d" % len(worse))
    for k in worse:
        print(
            "  %s | %s: base %s; M1 %s; M3 %s; merged %s"
            % (
                k[0],
                k[1],
                base[k]["verdict"],
                m1[k]["verdict"],
                m3[k]["verdict"],
                brief(merged[k]),
            )
        )
    neither, one, both = [], [], []
    moved = Counter()
    for k in keys:
        b, a, c, d = line(base[k]), line(m1[k]), line(m3[k]), line(merged[k])
        moves1, moves3 = a != b, c != b
        moved[(moves1, moves3)] += 1
        if not moves1 and not moves3:
            if d != b:
                neither.append(k)
        elif moves1 and moves3:
            both.append(k)
        else:
            expected = a if moves1 else c
            if d != expected:
                one.append((k, "M1" if moves1 else "M3"))
    print(
        "results that M1 alone moves: %d, M3 alone: %d, both: %d, neither: %d"
        % (
            moved[(True, False)],
            moved[(False, True)],
            moved[(True, True)],
            moved[(False, False)],
        )
    )
    print(
        "interactions: neither branch moves it and the merged engine does: "
        "%d; one branch moves it and the merged engine has another line: %d; "
        "both branches move it: %d" % (len(neither), len(one), len(both))
    )
    for k in neither:
        print("  neither | %s | %s: base %s" % (k[0], k[1], brief(base[k])))
        print("      merged %s" % brief(merged[k]))
    for k, who in one:
        branch = m1[k] if who == "M1" else m3[k]
        tag = (
            "worse"
            if merged[k]["verdict"] == "WRONG" and branch["verdict"] != "WRONG"
            else "better"
            if branch["verdict"] == "WRONG" and merged[k]["verdict"] != "WRONG"
            else "same verdict"
        )
        print(
            "  %s moves it, merged differs (%s) | %s | %s: base %s"
            % (who, tag, k[0], k[1], brief(base[k]))
        )
        print("      %s %s" % (who, brief(branch)))
        print("      merged %s" % brief(merged[k]))
    for k in both:
        print(
            "  both move it | %s | %s: base %s" % (k[0], k[1], brief(base[k]))
        )
        print("      M1 %s" % brief(m1[k]))
        print("      M3 %s" % brief(m3[k]))
        print("      merged %s" % brief(merged[k]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
