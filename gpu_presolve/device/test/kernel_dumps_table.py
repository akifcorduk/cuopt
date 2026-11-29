#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sums the launch times of the kernel variants in the instance lines of `fold_test --dumps`
# by size class of the nonzeros. For orientation only: smallest of the launches of a variant per
# instance, launch and wait for the stream, one process for many instances.
import re
import sys

classes = [
    (0, 1e5, "< 1e5"),
    (1e5, 1e6, "1e5..1e6"),
    (1e6, 1e7, "1e6..1e7"),
    (1e7, 1e12, ">= 1e7"),
]
names = [
    "groups/atomic",
    "groups/tree",
    "threads/atomic",
    "threads/tree",
    "groups/atomic/in_fold",
    "groups/tree/in_fold",
    "threads/atomic/in_fold",
    "threads/tree/in_fold",
]
seen = {}
for path in sys.argv[1:]:
    for line in open(path):
        if not line.startswith("ok  "):
            continue
        m = re.match(
            r"ok   (\S+): (\d+) rows \((\d+) above 64 entries\), (\d+) columns, (\d+) nonzeros",
            line,
        )
        name, rows, heavy, cols, nnz = (
            m.group(1),
            int(m.group(2)),
            int(m.group(3)),
            int(m.group(4)),
            int(m.group(5)),
        )
        t = {}
        t["singletons"] = float(
            re.search(r"singletons ([0-9.]+),", line).group(1)
        )
        t["fills"] = float(re.search(r"fills ([0-9.]+),", line).group(1))
        tail = line[line.index(", fold ") + 7 :].split()
        for k in range(0, len(tail), 2):
            t[tail[k]] = float(tail[k + 1])
        seen[name] = (nnz, rows, heavy, t)

print(
    "instances: %d (an instance that is in several sets is counted once)"
    % len(seen)
)
for lo, hi, label in classes:
    rows = [v for v in seen.values() if lo <= v[0] < hi]
    if not rows:
        continue
    print(
        "\nnonzeros %s: %d instances, %d nonzeros in all"
        % (label, len(rows), sum(v[0] for v in rows))
    )
    base = sum(v[3]["groups/atomic"] for v in rows)
    for n in names:
        total = sum(v[3][n] for v in rows)
        fastest = sum(
            1
            for v in rows
            if v[3][n] <= min(v[3][x] for x in names[:4]) and n in names[:4]
        )
        print(
            "  fold %-24s sum %9.3f ms  (%.2f of groups/atomic)%s"
            % (
                n,
                total,
                total / base,
                ("  fastest of the four without in_fold on %d" % fastest)
                if n in names[:4]
                else "",
            )
        )
    s = sum(v[3]["singletons"] for v in rows)
    f = sum(v[3]["fills"] for v in rows)
    extra = sum(
        v[3]["groups/atomic/in_fold"] - v[3]["groups/atomic"] for v in rows
    )
    print(
        "  singletons column_map sum %.3f ms; in_fold costs the fold %.3f ms more; fills sum %.3f ms"
        % (s, extra, f)
    )
