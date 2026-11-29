# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write models of the attack generator as tagged models (M/C/R lines, E).

Usage: attack_to_tagged.py <attack file> [<id> ...] > models

The lines of numeric_defects/models/m2c2/verify/vattack.py (id, option word,
rows, columns, offset, the rows, the columns as lower upper cost type) with
the ids given, or all of them, in the form that subdrv.cpp and
judge_batch.py read.
"""

import sys


def main():
    """Convert the lines."""
    wanted = set(sys.argv[2:])
    for line in open(sys.argv[1]):
        w = line.split()
        if not w or (wanted and w[0] not in wanted):
            continue
        nrows, ncols = int(w[2]), int(w[3])
        k = 5
        rows = []
        for _ in range(nrows):
            lower, upper, n = w[k], w[k + 1], int(w[k + 2])
            k += 3
            entries = []
            for _ in range(n):
                entries.append((int(w[k]), w[k + 1]))
                k += 2
            rows.append((lower, upper, sorted(entries)))
        cols = []
        for _ in range(ncols):
            cols.append((w[k], w[k + 1], w[k + 3], w[k + 2]))
            k += 4
        print("M %s %d %d 0" % (w[0], ncols, nrows))
        for c in cols:
            print("C %s %s %s %s" % c)
        for lower, upper, entries in rows:
            print(
                "R %s %s %d %s"
                % (
                    lower,
                    upper,
                    len(entries),
                    " ".join("%d %s" % e for e in entries),
                )
            )
        print("E")


if __name__ == "__main__":
    main()
