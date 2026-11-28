# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two CSV files cell by cell, without the columns that hold seconds.

Milestone M0 of the Stage 1 GPU plan (scratch). For the tables of
analysis/gpu_s1_measure: every count has to agree between two runs of the
instrumented engine, the seconds do not. A column is left out when its name
contains "sec", "time" or one of the words of --skip (comma separated).

    m0_csv_compare.py <a.csv> <b.csv> [--skip word,word]

Prints one line: rows, columns, columns left out, cells that differ and the
columns they are in. Exit code 1 when a cell or the shape differs.
"""

import argparse
import csv
import sys


def main():
    """Compare the two files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--skip", default="")
    args = parser.parse_args()
    words = ["sec", "time"] + [w for w in args.skip.split(",") if w]
    with open(args.a, newline="") as f:
        a = list(csv.reader(f))
    with open(args.b, newline="") as f:
        b = list(csv.reader(f))
    head = a[0]
    skip = {i for i, h in enumerate(head) if any(w in h for w in words)}
    shape = a[0] == b[0] and len(a) == len(b)
    cells = 0
    columns = {}
    for row_a, row_b in zip(a[1:], b[1:]):
        for i, (x, y) in enumerate(zip(row_a, row_b)):
            if i not in skip and x != y:
                cells += 1
                columns[head[i]] = columns.get(head[i], 0) + 1
    print(
        "%s: %d rows, %d columns (%d with seconds left out), %s%d cells differ %s"
        % (
            args.a.split("/")[-1],
            len(a) - 1,
            len(head),
            len(skip),
            "" if shape else "the shape differs (%d rows), " % (len(b) - 1),
            cells,
            columns or "",
        )
    )
    return 0 if shape and cells == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
