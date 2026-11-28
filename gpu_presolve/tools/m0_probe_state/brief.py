# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": one small table per reduced file.

Usage: brief.py <file of compare.py --reduced> [--modes a,b] [--names x,y]

Seconds are the smallest of the passes per instance, summed. Prints, with
the modes as columns: the seconds of the base and the ratio mode over base
per size class of the input nonzeros; the lowest and highest ratio of the
sums pass by pass over all instances; the ratio per family and part; the
named instances (base seconds and ratios); the probe counters that matter
(slots read by folds over the input nonzeros, mask words scanned over the
work, largest column store over the input nonzeros).
"""

import argparse
import json

CLASSES = (
    ("below 5e4", 0, 5e4),
    ("5e4 to 1e5", 5e4, 1e5),
    ("1e5 to 2e5", 1e5, 2e5),
    ("2e5 to 1e6", 2e5, 1e6),
    ("1e6 to 1e7", 1e6, 1e7),
    ("from 1e7", 1e7, float("inf")),
)
FAMILIES = (
    "row_rules",
    "propagation",
    "tightening",
    "dual_fixing",
    "parallel_rows",
    "doubleton",
    "singleton_cols",
)
OUTSIDE = ("state", "start", "storage", "finish", "hash")


def main():
    """Print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reduced")
    parser.add_argument("--modes")
    parser.add_argument("--names", default="")
    args = parser.parse_args()
    with open(args.reduced) as f:
        data = json.load(f)
    # The lines of compare.py's compact form, as the rows the tables use.
    probe_keys = data["columns"][12].split(": ")[1].split(", ")
    for rows in data["modes"].values():
        for name, v in rows.items():
            rows[name] = {
                "nnz": v[0],
                "by_pass": v[9],
                "seconds": sorted(v[9]),
                "outside": dict(zip(OUTSIDE, v[10])),
                "rules": {
                    f: {"seconds": v[11][k][4]} for k, f in enumerate(FAMILIES)
                },
                "load": v[13] if len(v) > 13 else [],
            }
            if v[12]:
                rows[name]["probe"] = dict(zip(probe_keys, v[12]))
    base = data["modes"][data["base"]]
    modes = [m for m in sorted(data["modes"]) if m != data["base"]]
    if args.modes:
        modes = [m for m in args.modes.split(",") if m in data["modes"]]
    names = [n for n in base if all(n in data["modes"][m] for m in modes)]
    passes = min(
        len(data["modes"][m][n]["by_pass"])
        for m in modes + [data["base"]]
        for n in names
    )
    # Every mode is read on the passes that all modes have: a mode with a pass more would get
    # the smaller of more runs. The seconds per family stay those of the fastest pass of all.
    extra = []
    for m in modes + [data["base"]]:
        for n in names:
            row = data["modes"][m][n]
            if len(row["by_pass"]) > passes and m == data["base"]:
                extra.append(
                    sum(row["by_pass"][passes:])
                    / (len(row["by_pass"]) - passes)
                )
            row["by_pass"] = row["by_pass"][:passes]
            row["seconds"] = sorted(row["by_pass"])
            row["load"] = row["load"][:passes]
    loads = [
        x
        for m in modes + [data["base"]]
        for n in names
        for x in data["modes"][m][n].get("load", [])
    ]
    if extra:
        print(
            "the base has passes that the other modes lack; their seconds over those of "
            "its first %d: %.3f (the same binary twice)"
            % (passes, sum(extra) / sum(base[n]["seconds"][0] for n in names))
        )
    print(
        "%s: %d instances, %d passes, base mode %s, load average %.1f to %.1f"
        % (
            data["set"],
            len(names),
            passes,
            data["base"],
            min(loads, default=0),
            max(loads, default=0),
        )
    )
    head = "%-14s %4s %9s" % ("", "n", "base s")
    print(head + "".join(" %11s" % m[:11] for m in modes))

    def line(label, inside):
        if not inside:
            return
        b = sum(base[n]["seconds"][0] for n in inside)
        cells = "".join(
            " %11.3f"
            % (sum(data["modes"][m][n]["seconds"][0] for n in inside) / b)
            for m in modes
        )
        print("%-14s %4d %9.3f%s" % (label, len(inside), b, cells))

    for label, low, high in CLASSES:
        line(label, [n for n in names if low <= base[n]["nnz"] < high])
    line("all", names)
    # A file of the first form of compare.py holds the seconds of an instance in ascending
    # order: the two lines are then over the fastest and the slowest run of every instance.
    in_order = "pass order" in data["columns"][9]
    for which, pick in (
        ("lowest pass", min) if in_order else ("fastest runs", lambda r: r[0]),
        ("highest pass", max)
        if in_order
        else ("slowest runs", lambda r: r[-1]),
    ):
        cells = ""
        for m in modes:
            ratios = [
                sum(data["modes"][m][n]["by_pass"][p] for n in names)
                / sum(base[n]["by_pass"][p] for n in names)
                for p in range(passes)
            ]
            cells += " %11.3f" % pick(ratios)
        print("%-14s %4s %9s%s" % (which, "", "", cells))
    print("per family and part, all classes:")
    for key in FAMILIES + OUTSIDE:

        def part(row, key=key):
            if key in FAMILIES:
                return row["rules"][key]["seconds"]
            return row["outside"][key]

        b = sum(part(base[n]) for n in names)
        cells = "".join(
            " %11.3f"
            % (sum(part(data["modes"][m][n]) for n in names) / b if b else 0)
            for m in modes
        )
        print("%-14s %4s %9.3f%s" % (key, "", b, cells))
    for name in filter(None, args.names.split(",")):
        if name not in base:
            continue
        b = base[name]["seconds"][0]
        cells = "".join(
            " %11.3f" % (data["modes"][m][name]["seconds"][0] / b)
            for m in modes
        )
        print("%-14s %4s %9.4f%s" % (name[:14], "", b, cells))
    nnz = sum(base[n]["nnz"] for n in names)
    print("counters over all instances (input nonzeros %d):" % nnz)
    for m in [data["base"]] + modes:
        rows = data["modes"][m]
        if not all("probe" in rows[n] for n in names):
            continue
        probe = [rows[n]["probe"] for n in names]
        store = max(
            (rows[n]["probe"]["peak_csc_slots"] / rows[n]["nnz"], n)
            for n in names
            if rows[n]["nnz"] > 0
        )
        print(
            "  %-11s fold slots / nnz %.3f, term updates / nnz %.3f, mask words "
            "scanned / nnz %.2f, largest column store %.3f of the input (%s)"
            % (
                m[:11],
                sum(p["fold_slots"] for p in probe) / nnz,
                sum(p["term_updates"] for p in probe) / nnz,
                sum(p["scanned_words"] for p in probe) / nnz,
                store[0],
                store[1],
            )
        )


if __name__ == "__main__":
    main()
