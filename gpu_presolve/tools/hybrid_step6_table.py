# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of hybrid step 6 from the runs of hybrid_step6_run.py.

Usage:
  hybrid_step6_table.py time <time dir> <out dir> [--min-nnz <n>]
  hybrid_step6_table.py equal <reference dir> <new dir> <ref side>=<new side> ...

time: every side that <time dir> holds. Times are the smallest over the
passes per instance and side (the seconds of a run with the device phase
are the phase plus the engine); the split of a side is that of its fastest
pass. Writes tables.txt and timing.csv into <out dir>.
equal: per pair of sides the instances of both directories whose status,
reduced sizes and hash are equal in every pass that holds them.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
)
sys.path.insert(0, str(HERE))

import hybrid_step3_table as s3  # noqa: E402
import hybrid_step4_table as s4  # noqa: E402

SET_ORDER = ["nine", "dev", "bench"]
SET_NAMES = {"nine": "nine (9)", "dev": "dev (35)", "bench": "bench (240)"}
ITEMS = [
    ("device phase", "phase"),
    ("state build", "state"),
    ("  transfers", "transfers"),
    ("  host part", "host_part"),
    ("filter kernels", "filter_device"),
    ("filter download", "filter_download"),
    ("applying the filters", "filter_apply"),
    ("rules", "rules"),
    ("storage", "storage"),
    ("finish (output)", "finish"),
    ("other", "other"),
    ("total", "total"),
    ("release (no part of total)", "release"),
]
f3 = s3.f3


def load(directory):
    """Return {(set, instance, side): [report, ...]} of a run directory."""
    runs = defaultdict(list)
    for path in sorted(Path(directory).glob("pass*/*/*.json")):
        if path.name.endswith(".tool.json"):
            # The report of a run that is going on.
            continue
        name, side = path.name[: -len(".json")].rsplit(".", 1)
        with open(path) as f:
            runs[(path.parent.name, name, side)].append(json.load(f))
    return runs


def best(reports):
    """Return the items of the fastest run that ended well, or None."""
    done = [r for r in reports if s3.ok(r)]
    if not done:
        return None
    fastest = min(done, key=s4.total_seconds)
    items = s4.split(fastest)
    items["nnz"] = fastest["original"]["nnz"]
    return items


def time_tables(args):
    """Write the tables of the seconds."""
    runs = load(args.directory)
    sides = []
    for key in runs:
        if key[2] not in sides:
            sides.append(key[2])
    sides.sort()
    items = {key: best(reports) for key, reports in runs.items()}
    failed = sorted(k for k, v in items.items() if v is None)
    instances = defaultdict(set)
    for (set_name, name, side), value in items.items():
        if value is not None:
            instances[set_name].add(name)
    groups = []
    for set_name in SET_ORDER:
        names = sorted(
            n
            for n in instances[set_name]
            if all(items.get((set_name, n, s)) for s in sides)
        )
        if not names:
            continue
        groups.append((SET_NAMES[set_name], set_name, names))
        if set_name != "nine":
            large = [
                n
                for n in names
                if items[(set_name, n, sides[0])]["nnz"] >= args.min_nnz
            ]
            label = "%s from %.0e (%d)" % (set_name, args.min_nnz, len(large))
            groups.append((label, set_name, large))
    out = []
    table = s3.Table(["set"] + sides)
    for label, set_name, names in groups:
        row = [label]
        for side in sides:
            row.append(
                f3(sum(items[(set_name, n, side)]["total"] for n in names))
            )
        table.add(row)
    out.append(
        "totals (seconds, smallest of the passes per instance and side)"
    )
    out.append(table.text())
    for label, set_name, names in groups:
        table = s3.Table([label] + sides)
        for title, key in ITEMS:
            row = [title]
            for side in sides:
                row.append(
                    f3(
                        sum(
                            items[(set_name, n, side)].get(key, 0.0)
                            for n in names
                        )
                    )
                )
            table.add(row)
        out.append("")
        out.append("the split, " + label)
        out.append(table.text())
    for label, set_name, names in groups:
        if set_name != "nine":
            continue
        table = s3.Table(["instance", "nnz"] + sides)
        by_size = sorted(
            names, key=lambda n: -items[(set_name, n, sides[0])]["nnz"]
        )
        for n in by_size:
            row = [n, items[(set_name, n, sides[0])]["nnz"]]
            row += [f3(items[(set_name, n, s)]["total"]) for s in sides]
            table.add(row)
        out.append("")
        out.append("the nine per instance (seconds)")
        out.append(table.text())
        for key in ("finish", "host_part", "release"):
            table = s3.Table(["instance, " + key] + sides)
            for n in by_size:
                row = [n] + [f3(items[(set_name, n, s)][key]) for s in sides]
                table.add(row)
            out.append("")
            out.append(table.text())
    if failed:
        out.append("")
        out.append("without a run that ended well: %s" % failed)
    target = Path(args.out)
    target.mkdir(parents=True, exist_ok=True)
    (target / "tables.txt").write_text("\n".join(out) + "\n")
    keys = [key for _, key in ITEMS] + ["kernels", "dev_mem", "hash", "wall"]
    with open(target / "timing.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["set", "instance", "nnz", "side"] + keys)
        for (set_name, name, side), value in sorted(items.items()):
            if value is None:
                continue
            row = [set_name, name, value["nnz"], side]
            writer.writerow(row + ["%.6f" % value.get(k, 0.0) for k in keys])
    print("\n".join(out))
    return 0


def signatures(reports):
    """Return the set of signatures of the runs of one instance and side."""
    return {s3.signature(r) for r in reports}


def equal_counts(args):
    """Print, per pair of sides, how many instances have equal results."""
    reference = load(args.directory)
    new = load(args.out)
    code = 0
    for pair in args.pairs:
        ref_side, new_side = pair.split("=", 1)
        counts = defaultdict(lambda: [0, 0, []])
        for (set_name, name, side), reports in sorted(new.items()):
            if side != new_side:
                continue
            ours = signatures(reports)
            theirs = signatures(reference.get((set_name, name, ref_side), []))
            cell = counts[set_name]
            cell[0] += 1
            same = len(ours) == 1 and ours == theirs and None not in ours
            if same:
                cell[1] += 1
            else:
                cell[2].append(name)
                code = 1
        for set_name in SET_ORDER:
            if set_name not in counts:
                continue
            total, same, others = counts[set_name]
            print(
                "%s against %s, %s: %d of %d equal%s"
                % (
                    new_side,
                    ref_side,
                    set_name,
                    same,
                    total,
                    "" if not others else "; not equal: " + " ".join(others),
                )
            )
    return code


def main():
    """Run one of the two modes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["time", "equal"])
    parser.add_argument("directory")
    parser.add_argument("out")
    parser.add_argument("pairs", nargs="*")
    parser.add_argument("--min-nnz", type=float, default=1e6)
    args = parser.parse_args()
    if args.mode == "time":
        return time_tables(args)
    return equal_counts(args)


if __name__ == "__main__":
    sys.exit(main())
