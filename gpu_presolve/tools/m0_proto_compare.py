# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two runs of the engine: hashes, statuses, sizes and counts.

Milestone M0 of the Stage 1 GPU plan (scratch). Each side is a table of
m0_proto_run.py (.csv) or a summary.json of run_engine.py (a stored run).

    m0_proto_compare.py <base> <other> [--only-common] [--seconds]

Prints how many instances agree in status, hash, sizes and every count
(rounds, rebuilds, and calls, work, findings and records of every family),
the instances that differ with their sizes, the sums of work and findings
per family, and with --seconds the sums of seconds per family (both sides
must then come from one machine). Exit code 1 when anything but seconds
differs, 0 otherwise.
"""

import argparse
import csv
import json
import math
import sys

import m0_proto_run


def load(path):
    """Return {name: row} of a table or a stored summary."""
    rows = {}
    if path.endswith(".json"):
        with open(path) as f:
            summary = json.load(f)
        for inst in summary["instances"]:
            if "hash" in inst:
                rows[inst["name"]] = m0_proto_run.table_row(inst["name"], inst)
    else:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rows[row["name"]] = row
    return rows


def number(value):
    """Return a table value as a number where it is one."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def main():
    """Print the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("other")
    parser.add_argument("--only-common", action="store_true")
    parser.add_argument("--seconds", action="store_true")
    args = parser.parse_args()
    base = load(args.base)
    other = load(args.other)
    names = sorted(set(base) & set(other))
    print(
        "base %d instances, other %d, common %d"
        % (len(base), len(other), len(names))
    )
    missing = len(names) != len(base) or len(names) != len(other)
    if missing and not args.only_common:
        print("the sets differ: ", sorted(set(base) ^ set(other))[:20])

    counts = ["rounds", "rebuilds"]
    for family in m0_proto_run.FAMILIES:
        counts += ["%s_%s" % (family, c) for c in m0_proto_run.COUNTS]
    same = {"status": 0, "hash": 0, "sizes": 0, "counts": 0, "all": 0}
    differing = []
    for n in names:
        a, b = base[n], other[n]
        status = a["status"] == b["status"]
        same_hash = a["hash"] == b["hash"]
        sizes = all(
            number(a[k]) == number(b[k]) for k in ("rows", "cols", "nnz")
        )
        count = all(number(a[k]) == number(b[k]) for k in counts)
        same["status"] += status
        same["hash"] += same_hash
        same["sizes"] += sizes
        same["counts"] += count
        same["all"] += status and same_hash and sizes and count
        if not (status and same_hash and sizes):
            differing.append(n)
    print(
        "equal status %d, hash %d, sizes %d, every count %d, all of these %d of %d"
        % (
            same["status"],
            same["hash"],
            same["sizes"],
            same["counts"],
            same["all"],
            len(names),
        )
    )
    for key in ("rows", "cols", "nnz"):
        sa = sum(number(base[n][key]) for n in names)
        sb = sum(number(other[n][key]) for n in names)
        geo = math.exp(
            sum(
                math.log(
                    (number(other[n][key]) + 1) / (number(base[n][key]) + 1)
                )
                for n in names
            )
            / max(1, len(names))
        )
        larger = sum(
            number(other[n][key]) > number(base[n][key]) for n in names
        )
        smaller = sum(
            number(other[n][key]) < number(base[n][key]) for n in names
        )
        print(
            "%s: sum %d -> %d, geometric mean of the ratio %.6f, larger on %d, "
            "smaller on %d" % (key, sa, sb, geo, larger, smaller)
        )
    for n in differing:
        a, b = base[n], other[n]
        print(
            "  differs: %s status %s -> %s, rows %s -> %s, cols %s -> %s, nnz %s -> %s"
            % (
                n,
                a["status"],
                b["status"],
                a["rows"],
                b["rows"],
                a["cols"],
                b["cols"],
                a["nnz"],
                b["nnz"],
            )
        )
    print(
        "driver rounds: %d -> %d"
        % (
            sum(number(base[n]["rounds"]) for n in names),
            sum(number(other[n]["rounds"]) for n in names),
        )
    )
    total = [0, 0]
    for family in m0_proto_run.FAMILIES:
        line = "  %s:" % family
        for c in ("calls", "work", "findings"):
            sa = sum(number(base[n]["%s_%s" % (family, c)]) for n in names)
            sb = sum(number(other[n]["%s_%s" % (family, c)]) for n in names)
            line += " %s %d -> %d" % (c, sa, sb)
            if c == "work":
                line += " (%.4f)" % (sb / sa if sa else 1.0)
                total[0] += sa
                total[1] += sb
        if args.seconds:
            sa = sum(number(base[n]["%s_seconds" % family]) for n in names)
            sb = sum(number(other[n]["%s_seconds" % family]) for n in names)
            line += " seconds %.3f -> %.3f" % (sa, sb)
        print(line)
    print(
        "  all rule work %d -> %d (%.4f)"
        % (total[0], total[1], total[1] / total[0] if total[0] else 1.0)
    )
    if args.seconds:
        sa = sum(number(base[n]["seconds"]) for n in names)
        sb = sum(number(other[n]["seconds"]) for n in names)
        print("  engine seconds %.3f -> %.3f (%.3f)" % (sa, sb, sb / sa))
    for family in m0_proto_run.FAMILIES[:2]:
        keys = ["proto_%s_%s" % (family, c) for c in m0_proto_run.PROTO]
        if any(
            base[n][keys[0]] == "" or other[n][keys[0]] == "" for n in names
        ):
            continue
        line = "  prototype counters, %s:" % family
        for key, label in zip(keys, m0_proto_run.PROTO):
            va = [number(base[n][key]) for n in names]
            vb = [number(other[n][key]) for n in names]
            if label == "max_rounds":
                line += " %s %d -> %d" % (label, max(va), max(vb))
            else:
                line += " %s %d -> %d" % (label, sum(va), sum(vb))
        print(line)
    for key in ("kept_givers", "crossings_cut"):
        if all(other[n][key] != "" for n in names):
            print(
                "  %s (other): %d on %d instances"
                % (
                    key,
                    sum(number(other[n][key]) for n in names),
                    sum(number(other[n][key]) > 0 for n in names),
                )
            )
    return (
        0
        if same["all"] == len(names) and (args.only_common or not missing)
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
