# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": compare the modes of run_modes.py.

Usage: compare.py <out dir of run_modes.py> [--base base] [--modes a,b]
                  [--stored <summary.json of tools/run_engine.py>]
                  [--reduced <file>] [--top N]

Per mode against the base mode: reduced-model hashes equal, every instance
that differs (input nonzeros, reduced sizes, rounds, fixed-point flag,
findings per family), seconds per size class of the input nonzeros and per
family (smallest of the passes per instance, summed), work, and the probe
counters. --stored compares the hashes of the base mode with a stored run.
--reduced writes one JSON with what the tables are made of.
"""

import argparse
import json
import sys
from pathlib import Path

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


def size_class(nnz):
    """Return the index of the size class of an instance."""
    for k, (_, low, high) in enumerate(CLASSES):
        if low <= nnz < high:
            return k
    return len(CLASSES) - 1


def load_mode(root, mode):
    """Return {name: [report per pass]} and {name: error} of a mode."""
    reports, errors = {}, {}
    for pass_dir in sorted((Path(root) / mode).glob("pass*")):
        for path in sorted(pass_dir.glob("*.json")):
            with open(path) as f:
                reports.setdefault(path.stem, []).append(json.load(f))
        for path in sorted(pass_dir.glob("*.err")):
            errors[path.stem] = path.read_text().splitlines()[0]
    return reports, errors


def best(reports):
    """Return the report with the smallest seconds."""
    return min(reports, key=lambda r: r["seconds"])


def row_of(name, reports):
    """Return what the tables keep of an instance in one mode."""
    b = best(reports)
    seconds = sorted(r["seconds"] for r in reports)
    row = {
        "name": name,
        "nnz": b["original"]["nnz"],
        "rows": b["original"]["rows"],
        "cols": b["original"]["cols"],
        "status": b["status"],
        "hash": b["hash"],
        "same_hash": len({r["hash"] for r in reports}) == 1,
        "reduced": b["reduced"],
        "rounds": b["rounds"],
        "rebuilds": b["rebuilds"],
        "fixed_point": b["fixed_point"],
        "seconds": seconds,
        "by_pass": [r["seconds"] for r in reports],
        "outside": {k: b["seconds_outside_rules"][k] for k in OUTSIDE},
        "rules": {
            f: {
                k: b["rules"][f][k]
                for k in ("calls", "work", "findings", "records", "seconds")
            }
            for f in FAMILIES
        },
        "load": [r.get("load_average", [0])[0] for r in reports],
    }
    if "probe" in b:
        row["probe"] = b["probe"]
    return row


def table(rows):
    """Return the seconds of a mode per size class and per family."""
    out = []
    for k, (label, _, _) in enumerate(CLASSES):
        inside = [r for r in rows.values() if size_class(r["nnz"]) == k]
        line = {
            "class": label,
            "instances": len(inside),
            "seconds": sum(r["seconds"][0] for r in inside),
            "largest": sum(r["seconds"][-1] for r in inside),
        }
        for f in FAMILIES:
            line[f] = sum(r["rules"][f]["seconds"] for r in inside)
        for o in OUTSIDE:
            line[o] = sum(r["outside"][o] for r in inside)
        out.append(line)
    return out


def print_times(base_rows, rows, mode):
    """Print the time tables of a mode against the base on common instances."""
    common = {n for n in rows if n in base_rows}
    a = table({n: base_rows[n] for n in common})
    b = table({n: rows[n] for n in common})
    print(
        "  seconds, smallest of the passes per instance, base -> %s (ratio)"
        % mode
    )
    print(
        "  %-11s %4s %9s %9s %6s  %s"
        % ("class", "n", "base", mode[:9], "ratio", "largest-pass ratio")
    )
    for x, y in zip(a, b):
        if x["instances"] == 0:
            continue
        print(
            "  %-11s %4d %9.3f %9.3f %6.3f  %6.3f"
            % (
                x["class"],
                x["instances"],
                x["seconds"],
                y["seconds"],
                y["seconds"] / x["seconds"] if x["seconds"] else 0,
                y["largest"] / x["largest"] if x["largest"] else 0,
            )
        )
    ta = sum(x["seconds"] for x in a)
    tb = sum(y["seconds"] for y in b)
    print(
        "  %-11s %4d %9.3f %9.3f %6.3f"
        % ("all", len(common), ta, tb, tb / ta if ta else 0)
    )
    # Pass by pass: the sum of the mode over the sum of the base in the same pass. With
    # interleaved runs the two sides of a pass saw the same load.
    passes = min(
        min(len(base_rows[n]["by_pass"]) for n in common),
        min(len(rows[n]["by_pass"]) for n in common),
    )
    if passes > 1:
        print("  ratio of the sums pass by pass (lowest, median, highest):")
        for k, (label, _, _) in enumerate(CLASSES + (("all", 0, 0),)):
            inside = [
                n
                for n in common
                if label == "all" or size_class(rows[n]["nnz"]) == k
            ]
            if not inside:
                continue
            ratios = sorted(
                sum(rows[n]["by_pass"][p] for n in inside)
                / sum(base_rows[n]["by_pass"][p] for n in inside)
                for p in range(passes)
            )
            print(
                "    %-11s %6.3f %6.3f %6.3f"
                % (label, ratios[0], ratios[len(ratios) // 2], ratios[-1])
            )
    print(
        "  per family and part, all classes, seconds of the fastest pass of each instance:"
    )
    for key in FAMILIES + OUTSIDE:
        sa = sum(x[key] for x in a)
        sb = sum(y[key] for y in b)
        print(
            "    %-15s %9.3f -> %9.3f (%.3f)"
            % (key, sa, sb, sb / sa if sa else 0)
        )
    print("  per family and class, ratio %s over base:" % mode)
    print(
        "    %-11s" % "class"
        + "".join(" %9s" % f[:9] for f in FAMILIES)
        + "   storage"
    )
    for x, y in zip(a, b):
        if x["instances"] == 0:
            continue
        cells = "".join(
            " %9.3f" % (y[f] / x[f] if x[f] > 0 else 0) for f in FAMILIES
        )
        cells += " %9.3f" % (
            y["storage"] / x["storage"] if x["storage"] > 0 else 0
        )
        print("    %-11s%s" % (x["class"], cells))


def main():
    """Print the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--base", default="base")
    parser.add_argument("--modes")
    parser.add_argument("--stored")
    parser.add_argument("--reduced")
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--set-name", default="")
    args = parser.parse_args()
    root = Path(args.root)
    modes = (
        args.modes.split(",")
        if args.modes
        else sorted(
            p.name
            for p in root.iterdir()
            if p.is_dir() and p.name != args.base
        )
    )
    base_reports, base_errors = load_mode(root, args.base)
    base_rows = {n: row_of(n, r) for n, r in base_reports.items()}
    reduced = {
        "set": args.set_name,
        "base": args.base,
        "modes": {args.base: base_rows},
    }
    print(
        "base mode %s: %d instances, %d without a report, %d passes"
        % (
            args.base,
            len(base_rows),
            len(base_errors),
            max((len(r) for r in base_reports.values()), default=0),
        )
    )
    if args.stored:
        with open(args.stored) as f:
            stored = {r["name"]: r for r in json.load(f)["instances"]}
        common = [n for n in base_rows if n in stored]
        same = [n for n in common if base_rows[n]["hash"] == stored[n]["hash"]]
        print(
            "base against the stored run %s: %d common, %d hashes equal, differ: %s"
            % (
                args.stored,
                len(common),
                len(same),
                sorted(set(common) - set(same)),
            )
        )
        # Everything but seconds that both hold: status, sizes, rounds, rebuilds, fixed
        # point, and calls, work, findings and records of every family.
        other = []
        for n in common:
            a, s = base_rows[n], stored[n]
            equal = all(
                a[k] == s[k]
                for k in (
                    "status",
                    "reduced",
                    "rounds",
                    "rebuilds",
                    "fixed_point",
                )
            )
            for f in FAMILIES:
                equal = equal and all(
                    a["rules"][f][k] == s["rules"][f][k]
                    for k in ("calls", "work", "findings", "records")
                )
            if not equal:
                other.append(n)
        print(
            "  status, sizes, rounds, rebuilds, fixed point, calls, work, findings and "
            "records of every family equal on %d of %d, differ: %s"
            % (len(common) - len(other), len(common), other)
        )
    for mode in modes:
        reports, errors = load_mode(root, mode)
        rows = {n: row_of(n, r) for n, r in reports.items()}
        reduced["modes"][mode] = rows
        common = sorted(n for n in rows if n in base_rows)
        differ = [n for n in common if rows[n]["hash"] != base_rows[n]["hash"]]
        unstable = [n for n in common if not rows[n]["same_hash"]]
        print()
        print(
            "mode %s: %d reports, %d without (%s); hash equal on %d of %d; "
            "hash not the same in every pass: %s"
            % (
                mode,
                len(rows),
                len(errors),
                ", ".join("%s: %s" % kv for kv in sorted(errors.items()))
                or "none",
                len(common) - len(differ),
                len(common),
                unstable or "none",
            )
        )
        for n in differ:
            a, b = base_rows[n], rows[n]
            print(
                "  differs: %s nnz %d status %s -> %s; reduced rows %d -> %d, cols %d -> %d, "
                "nnz %d -> %d; rounds %d -> %d; fixed point %s -> %s"
                % (
                    n,
                    a["nnz"],
                    a["status"],
                    b["status"],
                    a["reduced"]["rows"],
                    b["reduced"]["rows"],
                    a["reduced"]["cols"],
                    b["reduced"]["cols"],
                    a["reduced"]["nnz"],
                    b["reduced"]["nnz"],
                    a["rounds"],
                    b["rounds"],
                    a["fixed_point"],
                    b["fixed_point"],
                )
            )
            for f in FAMILIES:
                x, y = a["rules"][f], b["rules"][f]
                if any(
                    x[k] != y[k]
                    for k in ("calls", "work", "findings", "records")
                ):
                    print(
                        "    %-14s calls %d -> %d, findings %d -> %d, records %d -> %d, "
                        "work %d -> %d"
                        % (
                            f,
                            x["calls"],
                            y["calls"],
                            x["findings"],
                            y["findings"],
                            x["records"],
                            y["records"],
                            x["work"],
                            y["work"],
                        )
                    )
        same_hash = [n for n in common if n not in differ]
        other = [
            n
            for n in same_hash
            if any(
                base_rows[n]["rules"][f][k] != rows[n]["rules"][f][k]
                for f in FAMILIES
                for k in ("calls", "findings", "records")
            )
            or base_rows[n]["rounds"] != rows[n]["rounds"]
            or base_rows[n]["fixed_point"] != rows[n]["fixed_point"]
        ]
        print(
            "  equal hash but other calls, findings, records, rounds or fixed point: %d %s"
            % (len(other), other[:20])
        )
        work_a = {
            f: sum(base_rows[n]["rules"][f]["work"] for n in common)
            for f in FAMILIES
        }
        work_b = {
            f: sum(rows[n]["rules"][f]["work"] for n in common)
            for f in FAMILIES
        }
        print(
            "  rounds %d -> %d; fixed point %d -> %d; work %d -> %d (%.4f)"
            % (
                sum(base_rows[n]["rounds"] for n in common),
                sum(rows[n]["rounds"] for n in common),
                sum(base_rows[n]["fixed_point"] for n in common),
                sum(rows[n]["fixed_point"] for n in common),
                sum(work_a.values()),
                sum(work_b.values()),
                sum(work_b.values()) / max(1, sum(work_a.values())),
            )
        )
        print(
            "  work per family: "
            + ", ".join(
                "%s %.4f" % (f, work_b[f] / work_a[f] if work_a[f] else 0)
                for f in FAMILIES
            )
        )
        print_times(base_rows, rows, mode)
        slow = sorted(
            common,
            key=lambda n: rows[n]["seconds"][0] - base_rows[n]["seconds"][0],
            reverse=True,
        )[: args.top]
        print("  largest increase in seconds (base -> mode, ratio):")
        for n in slow:
            x, y = base_rows[n]["seconds"][0], rows[n]["seconds"][0]
            print(
                "    %-28s nnz %9d  %8.4f -> %8.4f (%.2f)"
                % (n, rows[n]["nnz"], x, y, y / x if x else 0)
            )
        if common and "probe" in rows[common[0]]:
            keys = [
                k
                for k in rows[common[0]]["probe"]
                if k not in ("activities", "lists", "row_sums", "storage")
            ]
            sums = {k: sum(rows[n]["probe"][k] for n in common) for k in keys}
            print(
                "  probe counters, summed: "
                + ", ".join("%s %d" % kv for kv in sums.items())
            )
            if "probe" in base_rows[common[0]]:
                sums = {
                    k: sum(base_rows[n]["probe"][k] for n in common)
                    for k in keys
                }
                print(
                    "  base counters, summed:  "
                    + ", ".join("%s %d" % kv for kv in sums.items())
                )
    if args.reduced:
        with open(args.reduced, "w") as f:
            f.write(compact(reduced))
    return 0


PROBE_KEYS = (
    "folds",
    "fold_slots",
    "lazy_folds",
    "lazy_fold_slots",
    "marks",
    "term_updates",
    "peak_csc_slots",
    "moved_columns",
    "scanned_words",
    "normalize_calls",
    "rows_compacted",
    "rows_sorted",
    "cols_sorted",
    "normalize_slots",
    "final_rows_unsorted",
    "final_rows_dead",
)


def compact(reduced):
    """Return the reduced results as JSON with one short line per instance and mode."""
    columns = (
        [
            "nnz",
            "status",
            "hash",
            "reduced rows",
            "reduced cols",
            "reduced nnz",
            "rounds",
        ]
        + ["rebuilds", "fixed_point", "seconds of every pass, in pass order"]
        + ["seconds outside the rules: " + ", ".join(OUTSIDE)]
        + [
            "per family (%s): calls, work, findings, records, seconds"
            % ", ".join(FAMILIES)
        ]
        + ["probe counters: " + ", ".join(PROBE_KEYS)]
        + ["load average (1 minute) after the run of every pass"]
    )
    lines = []
    for mode, rows in reduced["modes"].items():
        inner = []
        for name in sorted(rows):
            r = rows[name]
            values = [
                r["nnz"],
                r["status"],
                r["hash"],
                r["reduced"]["rows"],
                r["reduced"]["cols"],
                r["reduced"]["nnz"],
                r["rounds"],
                r["rebuilds"],
                int(r["fixed_point"]),
                [round(s, 6) for s in r["by_pass"]],
                [round(r["outside"][k], 6) for k in OUTSIDE],
                [
                    [
                        r["rules"][f]["calls"],
                        r["rules"][f]["work"],
                        r["rules"][f]["findings"],
                        r["rules"][f]["records"],
                        round(r["rules"][f]["seconds"], 6),
                    ]
                    for f in FAMILIES
                ],
                [r["probe"][k] for k in PROBE_KEYS] if "probe" in r else [],
                [round(x, 2) for x in r["load"]],
            ]
            inner.append(
                "  %s: %s"
                % (json.dumps(name), json.dumps(values, separators=(",", ":")))
            )
        lines.append(" %s: {\n%s\n }" % (json.dumps(mode), ",\n".join(inner)))
    head = json.dumps(
        {"set": reduced["set"], "base": reduced["base"], "columns": columns}
    )
    return '%s,\n "modes": {\n%s\n}}\n' % (head[:-1], ",\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
