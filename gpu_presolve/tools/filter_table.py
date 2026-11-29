# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of a run of tools/filter_time.py.

Usage: filter_table.py <runs.jsonl> [--min-nnz N] [--csv file] [--title text]

Reductions: an instance is equal when status, hash and reduced sizes are the
same in every run of both modes; every other instance is listed with its
status, its reduced sizes and the findings per family in both modes.

Seconds: per instance and per item the smallest value over the passes, then
the sum over the instances with at least N input nonzeros (default 0). Per
family the seconds without ("off") and with the start filters ("on"), the
share of the off seconds that is gone, the seconds of the family's filter
and the share of its rows or columns on its start list; then the summed
seconds of the families, of the filters (with the sort of the parallel rows
inside them), of applying them, of the state build and of the engine.

--csv writes the minimum per instance: sizes, engine seconds, per family
seconds off and on, filter seconds, rows or columns listed.
"""

import argparse
import json
from collections import defaultdict

FAMILIES = (
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "simple_probing",
    "singleton_cols",
    "dual_cols",
    "parallel_cols",
)
COLUMN_FAMILIES = ("dual_fixing", "singleton_cols")
OUTSIDE = ("state", "start", "storage", "finish", "hash")


def load(path):
    """Return the runs by instance and mode."""
    runs = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            runs[row["instance"]][row["mode"]].append(row)
    return runs


def smallest(rows, read):
    """Return the smallest value that read gives over the runs."""
    return min(read(r) for r in rows)


def instance_table(name, modes):
    """Return the minima of one instance, or None when a run failed."""
    rows = modes["off"] + modes["on"]
    if any("error" in r for r in rows) or not modes["off"] or not modes["on"]:
        return None
    off, on = modes["off"], modes["on"]
    t = {"name": name, "original": off[0]["original"]}
    for mode, runs in (("off", off), ("on", on)):
        t[mode] = {
            "seconds": smallest(runs, lambda r: r["seconds"]),
            "rules": {
                f: smallest(runs, lambda r, f=f: r["rules"][f]["seconds"])
                for f in FAMILIES
            },
            "outside": {
                k: smallest(runs, lambda r, k=k: r["seconds_outside_rules"][k])
                for k in OUTSIDE
            },
        }
    t["filter"] = smallest(on, lambda r: r["filters"]["seconds"])
    t["sort"] = smallest(on, lambda r: r["filters"]["sort_seconds"])
    t["apply"] = smallest(on, lambda r: r["filters"]["apply_seconds"])
    t["filters"] = {}
    for family, stats in on[0]["filters"]["families"].items():
        t["filters"][family] = {
            "seconds": smallest(
                on, lambda r, f=family: r["filters"]["families"][f]["seconds"]
            ),
            "listed": stats["listed"],
        }
    return t


def signature(run):
    """Return what two runs of one instance must share."""
    reduced = run["reduced"]
    return (
        run["status"],
        run["hash"],
        reduced["rows"],
        reduced["cols"],
        reduced["nnz"],
    )


def reductions(runs):
    """Print the comparison of the reduced models."""
    equal, differing, failed = 0, [], []
    for name in sorted(runs):
        rows = runs[name]["off"] + runs[name]["on"]
        if any("error" in r for r in rows):
            failed.append(name)
        elif len({signature(r) for r in rows}) == 1:
            equal += 1
        else:
            differing.append(name)
    print(
        "reductions: %d instances, %d equal, %d differ, %d with a failed run"
        % (len(runs), equal, len(differing), len(failed))
    )
    for name in failed:
        errors = [
            r for r in runs[name]["off"] + runs[name]["on"] if "error" in r
        ]
        print("  failed %s: %s" % (name, errors[0]["error"][-200:].strip()))
    for name in differing:
        off, on = runs[name]["off"][0], runs[name]["on"][0]
        stable = (
            len({signature(r) for r in runs[name]["off"]}) == 1
            and len({signature(r) for r in runs[name]["on"]}) == 1
        )
        print(
            "  %s: off %s %d x %d, %d nnz | on %s %d x %d, %d nnz%s"
            % (
                name,
                off["status"],
                off["reduced"]["rows"],
                off["reduced"]["cols"],
                off["reduced"]["nnz"],
                on["status"],
                on["reduced"]["rows"],
                on["reduced"]["cols"],
                on["reduced"]["nnz"],
                "" if stable else " (not the same in every pass)",
            )
        )
        print(
            "    rounds %d | %d, fixed point %s | %s"
            % (
                off["rounds"],
                on["rounds"],
                off["fixed_point"],
                on["fixed_point"],
            )
        )
        for family in FAMILIES:
            a, b = off["rules"][family], on["rules"][family]
            if a["findings"] != b["findings"] or a["calls"] != b["calls"]:
                print(
                    "    %-15s findings %d | %d, calls %d | %d"
                    % (
                        family,
                        a["findings"],
                        b["findings"],
                        a["calls"],
                        b["calls"],
                    )
                )


def main():
    """Print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs")
    parser.add_argument("--min-nnz", type=int, default=0)
    parser.add_argument("--csv")
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    runs = load(args.runs)
    passes = max(len(m["off"]) for m in runs.values())
    print("%s: %s, up to %d passes" % (args.title, args.runs, passes))
    reductions(runs)

    tables = [instance_table(n, runs[n]) for n in sorted(runs)]
    tables = [t for t in tables if t is not None]
    chosen = [t for t in tables if t["original"]["nnz"] >= args.min_nnz]
    print(
        "seconds: %d instances with at least %d nonzeros, %d input nonzeros, "
        "minimum over the passes per instance, summed"
        % (
            len(chosen),
            args.min_nnz,
            sum(t["original"]["nnz"] for t in chosen),
        )
    )
    print(
        "%-15s %10s %10s %8s %10s %8s"
        % ("family", "off", "on", "gone %", "filter", "listed %")
    )
    total_off = total_on = total_filter = 0.0
    for family in FAMILIES:
        off = sum(t["off"]["rules"][family] for t in chosen)
        on = sum(t["on"]["rules"][family] for t in chosen)
        filt = sum(
            t["filters"].get(family, {}).get("seconds", 0.0) for t in chosen
        )
        listed = sum(
            t["filters"].get(family, {}).get("listed", 0) for t in chosen
        )
        has = any(family in t["filters"] for t in chosen)
        size = "cols" if family in COLUMN_FAMILIES else "rows"
        of = sum(t["original"][size] for t in chosen)
        total_off += off
        total_on += on
        total_filter += filt
        print(
            "%-15s %10.3f %10.3f %8.1f %10s %8s"
            % (
                family,
                off,
                on,
                100 * (1 - on / off) if off > 0 else 0.0,
                "%.3f" % filt if has else "-",
                "%.2f" % (100.0 * listed / of) if has and of else "-",
            )
        )
    print(
        "%-15s %10.3f %10.3f %8.1f %10.3f"
        % (
            "all families",
            total_off,
            total_on,
            100 * (1 - total_on / total_off) if total_off > 0 else 0.0,
            total_filter,
        )
    )
    filter_all = sum(t["filter"] for t in chosen)
    sort = sum(t["sort"] for t in chosen)
    apply = sum(t["apply"] for t in chosen)
    print(
        "filters %.3f (sort of the parallel-row keys in it %.3f), "
        "applying them %.3f" % (filter_all, sort, apply)
    )
    for key in OUTSIDE:
        print(
            "%-15s %10.3f %10.3f"
            % (
                key,
                sum(t["off"]["outside"][key] for t in chosen),
                sum(t["on"]["outside"][key] for t in chosen),
            )
        )
    engine_off = sum(t["off"]["seconds"] for t in chosen)
    engine_on = sum(t["on"]["seconds"] for t in chosen)
    print("%-15s %10.3f %10.3f" % ("engine", engine_off, engine_on))
    print(
        "engine on without its filter seconds (the part a device takes): %.3f, "
        "%.1f%% below off"
        % (
            engine_on - filter_all,
            100 * (1 - (engine_on - filter_all) / engine_off)
            if engine_off > 0
            else 0.0,
        )
    )

    if args.csv:
        with open(args.csv, "w") as f:
            head = [
                "instance",
                "rows",
                "cols",
                "nnz",
                "engine_off",
                "engine_on",
            ]
            head += ["state_off", "state_on", "filter", "filter_sort", "apply"]
            for family in FAMILIES:
                head += [family + "_off", family + "_on"]
            for family in FAMILIES[:8]:
                head += [family + "_filter", family + "_listed"]
            f.write(",".join(head) + "\n")
            for t in tables:
                o = t["original"]
                row = [t["name"], o["rows"], o["cols"], o["nnz"]]
                row += [
                    "%.6f" % t["off"]["seconds"],
                    "%.6f" % t["on"]["seconds"],
                ]
                row += [
                    "%.6f" % t["off"]["outside"]["state"],
                    "%.6f" % t["on"]["outside"]["state"],
                    "%.6f" % t["filter"],
                    "%.6f" % t["sort"],
                    "%.6f" % t["apply"],
                ]
                for family in FAMILIES:
                    row += [
                        "%.6f" % t["off"]["rules"][family],
                        "%.6f" % t["on"]["rules"][family],
                    ]
                for family in FAMILIES[:8]:
                    stats = t["filters"].get(family)
                    row += (
                        ["%.6f" % stats["seconds"], stats["listed"]]
                        if stats
                        else ["", ""]
                    )
                f.write(",".join(str(v) for v in row) + "\n")


if __name__ == "__main__":
    main()
