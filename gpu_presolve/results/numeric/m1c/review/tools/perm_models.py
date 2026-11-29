# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write a model file of the judge in its row and column orders.

Usage: perm_models.py <limit> <seed> <model file> ... > models

For each tagged model file (M/C/R lines): every order of its rows times
every order of its columns, or, when there are more than <limit> of them,
<limit> orders drawn at random (the identity first). Each model is written
with the id <name>_p<k> and ended by a line E, as judge_batch.py reads
them. The O lines of a file are not copied.
"""

import itertools
import random
import sys


def load(path):
    """Return the name, the columns and the rows of a model file."""
    name, cols, rows = None, [], []
    for line in open(path):
        w = line.split()
        if not w or w[0].startswith("#"):
            continue
        if w[0] == "M":
            name = w[1]
        elif w[0] == "C":
            cols.append(w[1:5])
        elif w[0] == "R":
            n = int(w[3])
            rows.append(
                (
                    w[1],
                    w[2],
                    [(int(w[4 + 2 * k]), w[5 + 2 * k]) for k in range(n)],
                )
            )
    return name, cols, rows


def write(name, cols, rows, row_order, col_order, out):
    """Write the model with row k = rows[row_order[k]] and column col_order[j] for j."""
    place = {old: new for new, old in enumerate(col_order)}
    out.write("M %s %d %d 0\n" % (name, len(cols), len(rows)))
    for old in col_order:
        out.write("C %s\n" % " ".join(cols[old]))
    for k in row_order:
        lower, upper, entries = rows[k]
        moved = sorted((place[j], v) for j, v in entries)
        out.write(
            "R %s %s %d %s\n"
            % (lower, upper, len(moved), " ".join("%d %s" % e for e in moved))
        )
    out.write("E\n")


def main():
    """Write the orders of every file."""
    limit, seed = int(sys.argv[1]), int(sys.argv[2])
    rng = random.Random(seed)
    for path in sys.argv[3:]:
        name, cols, rows = load(path)
        nrows, ncols = len(rows), len(cols)
        total = 1
        for k in range(2, nrows + 1):
            total *= k
        for k in range(2, ncols + 1):
            total *= k
        orders = []
        if total <= limit:
            for r in itertools.permutations(range(nrows)):
                for c in itertools.permutations(range(ncols)):
                    orders.append((list(r), list(c)))
        else:
            orders.append((list(range(nrows)), list(range(ncols))))
            while len(orders) < limit:
                r = list(range(nrows))
                c = list(range(ncols))
                rng.shuffle(r)
                rng.shuffle(c)
                orders.append((r, c))
        for k, (r, c) in enumerate(orders):
            write("%s_p%d" % (name, k), cols, rows, r, c, sys.stdout)
        sys.stderr.write("%s: %d of %d orders\n" % (name, len(orders), total))


if __name__ == "__main__":
    main()
