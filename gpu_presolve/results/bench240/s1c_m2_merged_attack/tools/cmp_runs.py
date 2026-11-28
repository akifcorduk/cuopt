#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cmp_runs.py <summary a> <summary b> [--ignore <path prefix>]... [--show <n>]

Compares two run summaries instance by instance in every field that both report (recursively),
except times. Prints, per differing path, the instances that differ, and per instance the paths.
A sparse dictionary (a reduced summary drops zero entries) is read with 0 for a missing key when
the other side has the key and both sides are dictionaries of numbers.
"""

import json
import sys
from collections import defaultdict

TIME_KEYS = {
    "seconds",
    "all_seconds",
    "runs",
    "seconds_outside_rules",
    "wall_seconds",
    "load_average",
    "end_load_average",
    "start_time",
    "end_time",
    "host",
}
SPARSE = {
    "columns",
    "col_from_rows",
    "column_counts",
    "left",
    "probing",
    "second",
}


def load(path):
    d = json.load(open(path))
    rows = d["instances"]
    if isinstance(rows, dict):
        rows = list(rows.values())
    return d, {r["name"]: r for r in rows}


def walk(a, b, path, out, sparse=False):
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) & set(b)
        if sparse:
            keys = set(a) | set(b)
        for k in sorted(keys):
            if k in TIME_KEYS:
                continue
            if sparse and (k not in a or k not in b):
                va, vb = a.get(k, 0), b.get(k, 0)
                if isinstance(va, dict) or isinstance(vb, dict):
                    walk(
                        va if isinstance(va, dict) else {},
                        vb if isinstance(vb, dict) else {},
                        path + "/" + k,
                        out,
                        True,
                    )
                elif va != vb:
                    out.append((path + "/" + k, va, vb))
                continue
            walk(a[k], b[k], path + "/" + k, out, sparse or k in SPARSE)
    elif isinstance(a, list) and isinstance(b, list):
        if a != b:
            out.append(
                (
                    path,
                    a if len(str(a)) < 80 else "list",
                    b if len(str(b)) < 80 else "list",
                )
            )
    else:
        if a != b:
            out.append((path, a, b))


def main():
    args = sys.argv[1:]
    ignore = []
    show = 6
    files = []
    i = 0
    while i < len(args):
        if args[i] == "--ignore":
            ignore.append(args[i + 1])
            i += 2
        elif args[i] == "--show":
            show = int(args[i + 1])
            i += 2
        else:
            files.append(args[i])
            i += 1
    da, a = load(files[0])
    db, b = load(files[1])
    names = sorted(set(a) & set(b))
    only = sorted(set(a) ^ set(b))
    by_path = defaultdict(list)
    differing = set()
    fields = set()
    for n in names:
        out = []
        walk(a[n], b[n], "", out)
        common = []
        walk_keys(a[n], b[n], "", common)
        fields |= set(common)
        for p, va, vb in out:
            if any(p.startswith(x) for x in ignore):
                continue
            by_path[p].append((n, va, vb))
            differing.add(n)
    print(
        "instances in both %d, in one only %d; fields compared %d; instances that differ %d%s"
        % (
            len(names),
            len(only),
            len(fields),
            len(differing),
            (" (ignored: " + ", ".join(ignore) + ")") if ignore else "",
        )
    )
    for p in sorted(by_path):
        rows = by_path[p]
        print("  %s: %d instances" % (p, len(rows)))
        for n, va, vb in rows[:show]:
            print("      %s: %s | %s" % (n, va, vb))
    return 0


def walk_keys(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) & set(b):
            if k in TIME_KEYS:
                continue
            walk_keys(a[k], b[k], path + "/" + k, out)
    else:
        out.append(path)


if __name__ == "__main__":
    sys.exit(main())
