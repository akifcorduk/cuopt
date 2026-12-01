# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the parallel rows of the host engine did in the runs of one side.

Usage: step8_before.py <out dir of hybrid_step4_run.py> <side>

Per instance, from the fastest pass of the side: the seconds of the rule,
its calls, its work (entries read: two per entry of a row that gets a
key, one or two per entry of a row that is compared), its findings split
into merges and subtractions, the rows and nonzeros it removed, and the
parallel rows of the device phase where the run has them. The nine in
full, the other sets as totals with their largest instances.
"""

import json
import pathlib
import sys


def seconds(report):
    """Return the seconds of a run: phase and engine where the phase ran."""
    d = report.get("device_rounds") or {}
    if d.get("ran"):
        return d["seconds"] + d["engine_seconds"]
    return report["seconds"]


def load(root, side):
    """Return {(set, name): report of the fastest pass of the side}."""
    best = {}
    for path in sorted(pathlib.Path(root).glob("pass*/*/*.%s.json" % side)):
        report = json.load(open(path))
        if "seconds" not in report:
            continue
        key = (path.parent.name, path.name[:-5].rsplit(".", 1)[0])
        if key not in best or seconds(report) < seconds(best[key]):
            best[key] = report
    return best


def row(name, report):
    """Return the line of one instance."""
    rule = report["rules"]["parallel_rows"]
    counts = report.get("parallel_rows") or {}
    d = report.get("device_rounds") or {}
    model = d.get("model") or {}
    engine_nnz = (
        model.get("nnz") if d.get("kept") else report["original"]["nnz"]
    )
    return (
        "%-28s %10d %10d %8.3f %5d %12d %6.2f %9d %9d %9d %10d %9d %8.3f"
        % (
            name[:28],
            report["original"]["nnz"],
            engine_nnz,
            rule["seconds"],
            rule["calls"],
            rule["work"],
            rule["work"] / engine_nnz if engine_nnz else 0.0,
            counts.get("merges", 0),
            counts.get("subtractions", 0),
            rule["rows_removed"],
            rule["nnz_removed"],
            d.get("parallel_records", 0),
            (d.get("kernels") or {}).get("parallel_rows", 0.0),
        )
    )


HEAD = "%-28s %10s %10s %8s %5s %12s %6s %9s %9s %9s %10s %9s %8s" % (
    "instance",
    "nnz",
    "engine nnz",
    "seconds",
    "calls",
    "work",
    "/nnz",
    "merges",
    "subtract",
    "rows out",
    "nnz out",
    "dev rows",
    "dev sec",
)


def main():
    best = load(sys.argv[1], sys.argv[2])
    print(
        "The parallel rows of the host engine, side %s of %s (the fastest pass per "
        "instance). engine nnz: the nonzeros of the model that the engine got; work / nnz: "
        "the entries that the rule read per nonzero of that model; dev rows, dev sec: the "
        "rows that the device phase merged and the seconds of its sub-step."
        % (sys.argv[2], sys.argv[1])
    )
    for set_name in ("nine", "dev", "bench"):
        names = sorted(
            (n for (s, n) in best if s == set_name),
            key=lambda n: -best[(set_name, n)]["rules"]["parallel_rows"][
                "seconds"
            ],
        )
        if not names:
            continue
        reports = [best[(set_name, n)] for n in names]
        rules = [r["rules"]["parallel_rows"] for r in reports]
        counts = [r.get("parallel_rows") or {} for r in reports]
        print(
            "\n== %s (%d): rule seconds %.3f, merges %d, subtractions %d, rows removed %d, "
            "nonzeros removed %d, work %d; device sub-step: rows %d, seconds %.3f"
            % (
                set_name,
                len(names),
                sum(r["seconds"] for r in rules),
                sum(c.get("merges", 0) for c in counts),
                sum(c.get("subtractions", 0) for c in counts),
                sum(r["rows_removed"] for r in rules),
                sum(r["nnz_removed"] for r in rules),
                sum(r["work"] for r in rules),
                sum(
                    (r.get("device_rounds") or {}).get("parallel_records", 0)
                    for r in reports
                ),
                sum(
                    ((r.get("device_rounds") or {}).get("kernels") or {}).get(
                        "parallel_rows", 0.0
                    )
                    for r in reports
                ),
            )
        )
        print(HEAD)
        shown = names if set_name == "nine" else names[:15]
        for n in shown:
            print(row(n, best[(set_name, n)]))
        with_merges = sum(1 for c in counts if c.get("merges", 0) > 0)
        with_sub = sum(1 for c in counts if c.get("subtractions", 0) > 0)
        print(
            "instances with a merge of the host rule %d, with a subtraction %d"
            % (with_merges, with_sub)
        )


main()
