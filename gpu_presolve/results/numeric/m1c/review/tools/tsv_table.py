# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The verdicts of the .tsv files of judge_batch.py as tables.

Usage: tsv_table.py [--by-model <set>] <title>=<file.tsv> ...

For each file: the verdicts per option set. With --by-model <set>: the
results of that set that are not exact, per model (the id up to "_p", the
order number that perm_models.py adds).
"""

import sys


def main():
    """Print the tables."""
    args = sys.argv[1:]
    by_model = None
    if args and args[0] == "--by-model":
        by_model = args[1]
        args = args[2:]
    for arg in args:
        title, path = arg.split("=", 1)
        counts = {}
        models = {}
        sets = []
        ids = set()
        for line in open(path):
            w = line.rstrip("\n").split("\t")
            ids.add(w[0])
            if w[1] not in sets:
                sets.append(w[1])
            counts[(w[1], w[3])] = counts.get((w[1], w[3]), 0) + 1
            if w[1] == by_model and w[3] != "exact":
                key = (w[0].split("_p")[0], w[3])
                models[key] = models.get(key, 0) + 1
        print("== %s: %d models" % (title, len(ids)))
        for name in sets:
            print(
                "%-22s exact %7d  tol %7d  WRONG %7d"
                % (
                    name,
                    counts.get((name, "exact"), 0),
                    counts.get((name, "tol"), 0),
                    counts.get((name, "WRONG"), 0),
                )
            )
        for (model, verdict), n in sorted(models.items()):
            print("   %s, %s: %d %s" % (by_model, model, n, verdict))
        print()


if __name__ == "__main__":
    main()
