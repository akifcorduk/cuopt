# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize what changes between two tables of the exact judge.

Usage: catalogue_changes.py <before.tsv> <after.tsv> [--defaults]

The tables are those of tools/numeric/judge.py catalogue. Prints the
verdicts of both, the number of results per change of verdict, every
result whose verdict gets worse (exact to tol or WRONG, tol to WRONG), and
per model the sets whose verdict changes. With --defaults only the set
default. The exit code is 1 when a result goes from exact or tol to WRONG.
"""

import sys
from collections import Counter, OrderedDict

ORDER = {"exact": 0, "tol": 1, "WRONG": 2}


def load(path):
    """Return the lines of a table by model and set."""
    rows = OrderedDict()
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            w = line.rstrip("\n").split("\t")
            row = dict(zip(head, w))
            rows[(row["id"], row["set"])] = row
    return rows


def main():
    """Print the summary and return the exit code."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    defaults = "--defaults" in sys.argv
    before, after = load(args[0]), load(args[1])
    keys = [k for k in before if not defaults or k[1] == "default"]
    for name, table in (("before", before), ("after", after)):
        count = Counter(table[k]["verdict"] for k in keys if k in table)
        print(
            "%s: %d results: exact %d, tol %d, WRONG %d"
            % (
                name,
                sum(count.values()),
                count["exact"],
                count["tol"],
                count["WRONG"],
            )
        )
    moves = Counter()
    worse, by_model = [], OrderedDict()
    other = 0
    for k in keys:
        if k not in after:
            print("%s | %s: not in the second table" % k)
            continue
        a, b = before[k], after[k]
        if a["verdict"] != b["verdict"]:
            moves[(a["verdict"], b["verdict"])] += 1
            by_model.setdefault(k[0], []).append(
                "%s %s->%s" % (k[1], a["verdict"], b["verdict"])
            )
            if ORDER[b["verdict"]] > ORDER[a["verdict"]]:
                worse.append((k, a, b))
        elif a != b:
            other += 1
    for (x, y), n in sorted(
        moves.items(), key=lambda m: (ORDER[m[0][0]], ORDER[m[0][1]])
    ):
        print("%s -> %s: %d" % (x, y, n))
    print(
        "same verdict, another line (status, reduced model, violations or notes): %d"
        % other
    )
    print("results whose verdict gets worse: %d" % len(worse))
    for k, a, b in worse:
        print(
            "  %s | %s: %s -> %s; status %s -> %s; reduced %s: %s -> %s: %s; "
            "worst row %s -> %s; notes: %s"
            % (
                k[0],
                k[1],
                a["verdict"],
                b["verdict"],
                a["status"],
                b["status"],
                a["reduced"],
                a["reduced exact"],
                b["reduced"],
                b["reduced exact"],
                a["worst row"],
                b["worst row"],
                b.get("notes", ""),
            )
        )
    print("models with a changed verdict: %d" % len(by_model))
    for model, sets in by_model.items():
        print("  %s: %s" % (model, ", ".join(sets)))
    return 1 if any(b["verdict"] == "WRONG" for _, _, b in worse) else 0


if __name__ == "__main__":
    sys.exit(main())
