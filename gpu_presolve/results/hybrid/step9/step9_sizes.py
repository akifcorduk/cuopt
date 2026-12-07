# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reduced sizes per instance of the equality pass of hybrid step 9, next to the reference.

Usage: step9_sizes.py <out dir of hybrid_step4_run.py> <csv> <reference csv> ...

The reference is the HiGHS Stage 1 run of an instance: a line of a reference csv with "name"
and "nnz_after" (results/hybrid/combined/highs/*_plain.csv; some have "rows_after",
"cols_after" and "status" as well). Writes one line per instance to the csv and prints, per
set and side, the sums and how many instances keep fewer, as many and more nonzeros than the
reference, with every instance that keeps more.
"""

import csv
import json
import pathlib
import sys

SETS = ("nine", "dev", "bench")
SIDES = ("cpu_base", "cpu_off", "cpu_on", "base", "off", "on")
KEYS = ("rows", "cols", "nnz")


def triple(sizes):
    """Return rows, columns and nonzeros of a size record (0 where it has none)."""
    sizes = sizes or {}
    return [sizes.get(k) or 0 for k in KEYS]


def references(paths):
    """Return per instance the status and the reduced sizes of its reference run."""
    out = {}
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rows = row.get("rows_after", "")
                cols = row.get("cols_after", "")
                out[row["name"]] = [
                    row.get("status", ""),
                    int(rows) if rows else "",
                    int(cols) if cols else "",
                    int(row["nnz_after"]),
                ]
    return out


def main():
    root = pathlib.Path(sys.argv[1])
    refs = references(sys.argv[3:])
    runs = {}
    for path in sorted(root.glob("pass1/*/*.json")):
        name, side = path.name[:-5].rsplit(".", 1)
        runs[(path.parent.name, name, side)] = json.load(open(path))
    names = sorted(
        {(s, n) for (s, n, _) in runs}, key=lambda t: (SETS.index(t[0]), t[1])
    )
    header = [
        "set",
        "instance",
        "rows",
        "cols",
        "nnz",
        "ref_status",
        "ref_rows",
        "ref_cols",
    ]
    header += ["ref_nnz"]
    for side in SIDES:
        header += (
            [side + "_status"]
            + [side + "_" + k for k in KEYS]
            + [side + "_hash"]
        )
    lines = []
    for set_name, name in names:
        first = next(
            runs[(set_name, name, sd)]
            for sd in SIDES
            if (set_name, name, sd) in runs
        )
        line = [set_name, name] + triple(first.get("original"))
        line += refs.get(name, ["", "", "", ""])
        for side in SIDES:
            report = runs.get((set_name, name, side))
            if report is None:
                line += ["", "", "", "", ""]
            else:
                line += [report.get("status")] + triple(report.get("reduced"))
                line += [report.get("hash")]
        lines.append(line)
    with open(sys.argv[2], "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(lines)
    print("%d instances, %s" % (len(lines), sys.argv[2]))

    col = {h: k for k, h in enumerate(header)}
    for set_name in SETS:
        rows = [ln for ln in lines if ln[0] == set_name]
        if not rows:
            continue
        with_ref = [ln for ln in rows if ln[col["ref_nnz"]] != ""]
        total = sum(ln[col["nnz"]] for ln in rows)
        ref_sum = sum(ln[col["ref_nnz"]] for ln in with_ref)
        ref_in = sum(ln[col["nnz"]] for ln in with_ref)
        print(
            "\n== %s: %d instances, %d nonzeros; reference on %d of them: %d of %d left "
            "(%.2f%% removed)"
            % (
                set_name,
                len(rows),
                total,
                len(with_ref),
                ref_sum,
                ref_in,
                100.0 * (ref_in - ref_sum) / ref_in if ref_in else 0.0,
            )
        )
        for side in SIDES:
            have = [ln for ln in rows if ln[col[side + "_nnz"]] != ""]
            if not have:
                continue
            left = sum(ln[col[side + "_nnz"]] for ln in have)
            both = [ln for ln in have if ln[col["ref_nnz"]] != ""]
            fewer = [
                ln
                for ln in both
                if ln[col[side + "_nnz"]] < ln[col["ref_nnz"]]
            ]
            more = [
                ln
                for ln in both
                if ln[col[side + "_nnz"]] > ln[col["ref_nnz"]]
            ]
            print(
                "%-9s %d left (%.2f%% removed); against the reference: fewer on %d, the "
                "same on %d, more on %d"
                % (
                    side,
                    left,
                    100.0 * (total - left) / total if total else 0.0,
                    len(fewer),
                    len(both) - len(fewer) - len(more),
                    len(more),
                )
            )
            for ln in more:
                print(
                    "          more: %-28s %d against %d (%+d)"
                    % (
                        ln[1],
                        ln[col[side + "_nnz"]],
                        ln[col["ref_nnz"]],
                        ln[col[side + "_nnz"]] - ln[col["ref_nnz"]],
                    )
                )


if __name__ == "__main__":
    main()
