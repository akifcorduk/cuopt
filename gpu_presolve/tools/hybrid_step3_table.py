# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of hybrid step 3 from the runs of hybrid_step3_run.py.

Usage:
  hybrid_step3_table.py <time dir> <out dir> [--check <check dir>]
      [--nohash <nohash dir>] [--step1-highs <highs.csv of step 1>]
      [--highs-nine <summary.csv>] [--min-nnz <n>]

<time dir> holds the sides cpu, cpu_huge and hybrid; <check dir> the sides
cpu_filters and hybrid_check (results only); <nohash dir> the three sides
run with --no-hash. Times are the smallest over the passes per instance
and side; the split of a side is that of its fastest pass.
Writes tables.txt, timing.csv, families.csv, correctness.csv.
"""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FAMILIES = [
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
]
SIDES = ["cpu", "cpu_huge", "hybrid"]
SET_NAMES = {
    "nine": "nine (9)",
    "dev": "dev (35)",
    "bench": "bench (240)",
}


def load(directory):
    """Return {(set, instance, side): [report per pass]}."""
    runs = defaultdict(list)
    for path in sorted(Path(directory).glob("pass*/*/*.json")):
        name, side = path.name[: -len(".json")].rsplit(".", 1)
        with open(path) as f:
            report = json.load(f)
        report["_pass"] = path.parent.parent.name
        runs[(path.parent.name, name, side)].append(report)
    return runs


def ok(report):
    """Whether a run ended with a report."""
    return report.get("exit_code") == 0 and "seconds" in report


def split(report):
    """Return the items of the seconds of one run."""
    out = report["seconds_outside_rules"]
    filters = report.get("filters", {})
    build = report.get("state_build", {})
    device = build.get("device") or {}
    items = {
        "total": report["seconds"],
        "state": out["state"],
        "kernels": out["state_device"],
        "transfers": out["state_upload"] + out["state_download"],
        "dev_mem": out["state_device_alloc"] + out["state_device_free"],
        "landing": out["state_landing"],
        "host_part": out["state_host"],
        "filter_device": filters.get("device_seconds", 0.0),
        "filter_download": filters.get("download_seconds", 0.0),
        "filter_host": 0.0,
        "filter_apply": filters.get("apply_seconds", 0.0),
        "start": out["start"],
        "storage": out["storage"],
        "finish": out["finish"],
        "hash": out["hash"],
        "context": device.get("context_seconds", 0.0),
        "warm_up": device.get("warm_up_seconds", 0.0),
        "wall": report["tool_wall_seconds"],
    }
    if filters.get("source") == "host":
        items["filter_host"] = filters.get("seconds", 0.0)
    if build.get("built_by") != "device":
        items["kernels"] = items["transfers"] = items["dev_mem"] = 0.0
        items["landing"] = 0.0
        items["host_part"] = out["state"]
    rules = 0.0
    for family in FAMILIES:
        items[family] = report["rules"][family]["seconds"]
        rules += items[family]
    items["rules"] = rules
    known = (
        items["state"]
        + items["filter_device"]
        + items["filter_download"]
        + items["filter_host"]
        + items["filter_apply"]
        + items["start"]
        + items["storage"]
        + items["finish"]
        + items["hash"]
        + rules
    )
    items["other"] = items["total"] - known
    items["no_hash"] = items["total"] - items["hash"]
    return items


def signature(report):
    """Return what two runs of one instance must share."""
    if not ok(report):
        return None
    r = report["reduced"]
    return (report["status"], r["rows"], r["cols"], r["nnz"], report["hash"])


class Table:
    """Rows of text columns, right aligned but for the first."""

    def __init__(self, header):
        self.rows = [header]

    def add(self, row):
        self.rows.append([str(c) for c in row])

    def text(self):
        widths = [
            max(len(r[k]) for r in self.rows) for k in range(len(self.rows[0]))
        ]
        lines = []
        for row in self.rows:
            cells = [row[0].ljust(widths[0])]
            cells += [row[k].rjust(widths[k]) for k in range(1, len(row))]
            lines.append("  ".join(cells).rstrip())
        return "\n".join(lines)


def f3(value):
    return "%.3f" % value


def ratio(a, b):
    return "%.2fx" % (a / b) if b > 0 else "-"


def main():
    """Write the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("time_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--check")
    parser.add_argument("--nohash")
    parser.add_argument("--step1-highs")
    parser.add_argument("--highs-nine")
    parser.add_argument("--min-nnz", type=int, default=1000000)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load(args.time_dir)
    text = []

    # The fastest pass of every instance and side, and the smallest hash-free time.
    best = {}
    no_hash = {}
    nnz = {}
    passes = defaultdict(int)
    for key, reports in runs.items():
        good = [r for r in reports if ok(r)]
        if not good:
            continue
        fastest = min(good, key=lambda r: r["seconds"])
        best[key] = split(fastest)
        best[key]["_report"] = fastest
        no_hash[key] = min(
            r["seconds"] - r["seconds_outside_rules"]["hash"] for r in good
        )
        nnz[key[:2]] = fastest["original"]["nnz"]
        passes[key[2]] = max(passes[key[2]], len(good))
    instances = defaultdict(list)
    for set_name, name in sorted(nnz, key=lambda k: -nnz[k]):
        if all((set_name, name, side) in best for side in SIDES):
            instances[set_name].append(name)
    groups = []
    for set_name in ["nine", "dev", "bench"]:
        names = instances.get(set_name, [])
        if not names:
            continue
        groups.append((SET_NAMES[set_name], set_name, names))
        large = [n for n in names if nnz[(set_name, n)] >= args.min_nnz]
        if 0 < len(large) < len(names):
            label = "%s from %.0e nnz (%d)" % (
                set_name,
                args.min_nnz,
                len(large),
            )
            groups.append((label, set_name, large))

    highs = defaultdict(dict)
    if args.step1_highs:
        with open(args.step1_highs) as f:
            for row in csv.DictReader(f):
                for column in [
                    "HiGHS-S1ref-this-node",
                    "HiGHS-S1ref-viking215",
                ]:
                    if row.get(column):
                        highs[column][(row["set"], row["instance"])] = float(
                            row[column]
                        )
    if args.highs_nine:
        with open(args.highs_nine) as f:
            for row in csv.DictReader(f):
                highs["HiGHS-S1ref-this-node"][("nine", row["name"])] = float(
                    row["presolve_seconds"]
                )

    def total(set_name, names, side, item):
        return sum(best[(set_name, n, side)][item] for n in names)

    def highs_sum(column, set_name, names):
        have = [n for n in names if (set_name, n) in highs[column]]
        if len(have) != len(names):
            return "-"
        return f3(sum(highs[column][(set_name, n)] for n in names))

    text.append(
        "Seconds of the engine (result_t::seconds), the smallest of the passes per instance "
        "and side (passes: %s). a = CPU tool at its defaults, b = CPU tool with --huge-pages, "
        "c = hybrid (device state build, device start filters, huge pages and untouched host "
        "arrays)." % ", ".join("%s %d" % (s, passes[s]) for s in SIDES)
    )
    for title, item in [
        ("with the hash of the reduced model", "total"),
        (
            "without the hash (seconds less the hash seconds of the same run)",
            "no_hash",
        ),
    ]:
        table = Table(
            [
                "set",
                "a CPU",
                "b CPU huge",
                "c hybrid",
                "c vs a",
                "c vs b",
                "HiGHS this node",
                "HiGHS viking215",
            ]
        )
        for label, set_name, names in groups:
            if item == "total":
                sums = [
                    total(set_name, names, side, "total") for side in SIDES
                ]
            else:
                sums = [
                    sum(no_hash[(set_name, n, side)] for n in names)
                    for side in SIDES
                ]
            table.add(
                [
                    label,
                    f3(sums[0]),
                    f3(sums[1]),
                    f3(sums[2]),
                    ratio(sums[0], sums[2]),
                    ratio(sums[1], sums[2]),
                    highs_sum("HiGHS-S1ref-this-node", set_name, names),
                    highs_sum("HiGHS-S1ref-viking215", set_name, names),
                ]
            )
        text.append("\n== top line, %s\n%s" % (title, table.text()))

    if args.nohash:
        measured = load(args.nohash)
        table = Table(
            [
                "set",
                "a CPU",
                "b CPU huge",
                "c hybrid",
                "c vs a",
                "c vs b",
                "passes",
            ]
        )
        for label, set_name, names in groups:
            sums = []
            count = 0
            for side in SIDES:
                values = []
                for n in names:
                    good = [
                        r
                        for r in measured.get((set_name, n, side), [])
                        if ok(r)
                    ]
                    if good:
                        values.append(min(r["seconds"] for r in good))
                        count = max(count, len(good))
                sums.append(sum(values) if len(values) == len(names) else None)
            if None in sums:
                continue
            table.add(
                [label]
                + [f3(s) for s in sums]
                + [ratio(sums[0], sums[2]), ratio(sums[1], sums[2]), count]
            )
        text.append(
            "\n== top line, run with --no-hash (measured)\n" + table.text()
        )

    items = [
        ("state", "state build"),
        ("kernels", "  kernels"),
        ("transfers", "  transfers"),
        ("dev_mem", "  device memory"),
        ("landing", "  landing"),
        ("host_part", "  host part"),
        ("filter_device", "filter kernels"),
        ("filter_download", "filter download"),
        ("filter_host", "filters on the host"),
        ("filter_apply", "applying the filters"),
        ("start", "start step"),
    ]
    items += [(family, family) for family in FAMILIES]
    items += [
        ("storage", "storage"),
        ("finish", "finish (output)"),
        ("hash", "hash"),
        ("other", "other"),
        ("total", "total"),
    ]
    for label, set_name, names in groups:
        table = Table(
            ["item", "a CPU", "b CPU huge", "c hybrid", "share of c"]
        )
        whole = total(set_name, names, "hybrid", "total")
        for item, item_label in items:
            sums = [total(set_name, names, side, item) for side in SIDES]
            table.add(
                [item_label]
                + [f3(s) for s in sums]
                + ["%.1f%%" % (100 * sums[2] / whole)]
            )
        text.append(
            "\n== split, %s (each side: its fastest pass per instance)\n%s"
            % (label, table.text())
        )

    for set_name in ["nine"]:
        names = instances.get(set_name, [])
        if not names:
            continue
        table = Table(
            [
                "instance",
                "nnz",
                "a CPU",
                "b CPU huge",
                "c hybrid",
                "c vs a",
                "c vs b",
                "c no hash",
                "HiGHS this node",
            ]
        )
        for n in names:
            a, b, c = [best[(set_name, n, side)]["total"] for side in SIDES]
            h = highs["HiGHS-S1ref-this-node"].get((set_name, n))
            table.add(
                [
                    n,
                    nnz[(set_name, n)],
                    f3(a),
                    f3(b),
                    f3(c),
                    ratio(a, c),
                    ratio(b, c),
                ]
                + [f3(no_hash[(set_name, n, "hybrid")]), f3(h) if h else "-"]
            )
        text.append(
            "\n== per instance, %s\n%s" % (SET_NAMES[set_name], table.text())
        )
        columns = [
            ("state", "state"),
            ("filter_device", "f.kern"),
            ("filter_download", "f.down"),
            ("filter_apply", "apply"),
            ("row_rules", "rows"),
            ("propagation", "propag"),
            ("tightening", "tight"),
            ("doubleton", "doubl"),
            ("parallel_rows", "par.rows"),
            ("dual_fixing", "dual fix"),
            ("simple_probing", "probing"),
            ("singleton_cols", "singl"),
            ("storage", "storage"),
            ("finish", "finish"),
            ("hash", "hash"),
            ("total", "total"),
        ]
        for side in ["hybrid", "cpu_huge"]:
            table = Table(["instance"] + [c[1] for c in columns])
            for n in names:
                s = best[(set_name, n, side)]
                table.add([n] + [f3(s[c[0]]) for c in columns])
            table.add(
                ["SUM"]
                + [f3(total(set_name, names, side, c[0])) for c in columns]
            )
            text.append(
                "\n== per instance, %s: what the side %s spends (seconds)\n%s"
                % (SET_NAMES[set_name], side, table.text())
            )
        table = Table(
            [
                "instance",
                "state",
                "kernels",
                "transfers",
                "dev mem",
                "landing",
                "host part",
            ]
        )
        for n in names:
            s = best[(set_name, n, "hybrid")]
            table.add(
                [n]
                + [
                    f3(s[k])
                    for k in [
                        "state",
                        "kernels",
                        "transfers",
                        "dev_mem",
                        "landing",
                        "host_part",
                    ]
                ]
            )
        text.append(
            "\n== per instance, %s: the state build of the hybrid\n%s"
            % (SET_NAMES[set_name], table.text())
        )
        # What the families of the hybrid still do: the lines of 0.05 s and more.
        table = Table(
            [
                "instance",
                "family",
                "seconds",
                "b CPU huge",
                "calls",
                "findings",
                "listed at the start",
                "of",
                "work of the first call",
            ]
        )
        for n in names:
            report = best[(set_name, n, "hybrid")]["_report"]
            listed = report["filters"]["families"]
            for family in FAMILIES:
                r = report["rules"][family]
                if r["seconds"] < 0.05:
                    continue
                columns = family in ("dual_fixing", "singleton_cols")
                size = report["original"]["cols" if columns else "rows"]
                share = (
                    "%.0f%%" % (100.0 * r["first_work"] / r["work"])
                    if r["work"] > 0
                    else "-"
                )
                table.add(
                    [
                        n,
                        family,
                        f3(r["seconds"]),
                        f3(best[(set_name, n, "cpu_huge")][family]),
                        r["calls"],
                        r["findings"],
                        listed.get(family, {}).get("listed", "-"),
                        size,
                        share,
                    ]
                )
        text.append(
            "\n== per instance, %s: the families of the hybrid from 0.05 s (listed at the "
            "start: rows, or columns for dual_fixing and singleton_cols, on the start list of "
            "the filter, of that many; work of the first call: its share of the work units of "
            "all calls of the family)\n%s"
            % (SET_NAMES[set_name], table.text())
        )

    lines = []
    for label, set_name, names in groups:
        context = [best[(set_name, n, "hybrid")]["context"] for n in names]
        warm = [best[(set_name, n, "hybrid")]["warm_up"] for n in names]
        beyond = {
            side: statistics.median(
                best[(set_name, n, side)]["wall"]
                - best[(set_name, n, side)]["total"]
                for n in names
            )
            for side in SIDES
        }
        once = statistics.median(context) + statistics.median(warm)
        a = total(set_name, names, "cpu", "total")
        b = total(set_name, names, "cpu_huge", "total")
        c = total(set_name, names, "hybrid", "total")
        per_instance = c + sum(context) + sum(warm)
        lines.append(
            "%s: context median %.3f s (%.3f to %.3f), warm-up median %.3f s; once per instance: "
            "hybrid %.3f s (%s vs a, %s vs b); once for the set: hybrid %.3f s (%s vs a, %s vs b); "
            "wall clock of the tool beyond the engine seconds, median: a %.3f, b %.3f, c %.3f s"
            % (
                label,
                statistics.median(context),
                min(context),
                max(context),
                statistics.median(warm),
                per_instance,
                ratio(a, per_instance),
                ratio(b, per_instance),
                c + once,
                ratio(a, c + once),
                ratio(b, c + once),
                beyond["cpu"],
                beyond["cpu_huge"],
                beyond["hybrid"],
            )
        )
    text.append(
        "\n== the one-off cost of a device process (in no figure above)\n"
        + "\n".join(lines)
    )

    # Where the hybrid is the slower side, and where its filter kernels take longest.
    lines = []
    for label, set_name, names in groups:
        slower = {}
        for side in ["cpu", "cpu_huge"]:
            worse = [
                n
                for n in names
                if best[(set_name, n, "hybrid")]["total"]
                > best[(set_name, n, side)]["total"]
            ]
            largest = max([nnz[(set_name, n)] for n in worse], default=0)
            slower[side] = "%d of %d (the largest has %d nonzeros)" % (
                len(worse),
                len(names),
                largest,
            )
        kernels = sorted(
            names,
            key=lambda n: -best[(set_name, n, "hybrid")]["filter_device"],
        )[:3]
        lines.append(
            "%s: hybrid slower than a on %s, slower than b on %s; longest filter kernels: %s"
            % (
                label,
                slower["cpu"],
                slower["cpu_huge"],
                ", ".join(
                    "%s %.3f s (%d nonzeros)"
                    % (
                        n,
                        best[(set_name, n, "hybrid")]["filter_device"],
                        nnz[(set_name, n)],
                    )
                    for n in kernels
                ),
            )
        )
    text.append("\n== where the hybrid loses\n" + "\n".join(lines))

    with open(out_dir / "timing.csv", "w", newline="") as f:
        writer = csv.writer(f)
        keys = [k for k in best[next(iter(best))] if not k.startswith("_")]
        writer.writerow(
            ["set", "instance", "nnz", "side", "passes", "no_hash_min"] + keys
        )
        for set_name in ["nine", "dev", "bench"]:
            for n in instances.get(set_name, []):
                for side in SIDES:
                    s = best[(set_name, n, side)]
                    good = len([r for r in runs[(set_name, n, side)] if ok(r)])
                    writer.writerow(
                        [set_name, n, nnz[(set_name, n)], side, good]
                        + ["%.6f" % no_hash[(set_name, n, side)]]
                        + ["%.6f" % s[k] for k in keys]
                    )
    with open(out_dir / "families.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "set",
                "instance",
                "side",
                "family",
                "seconds",
                "calls",
                "findings",
                "listed",
            ]
        )
        for (set_name, n, side), s in sorted(best.items()):
            report = s["_report"]
            listed = report.get("filters", {}).get("families", {})
            for family in FAMILIES:
                r = report["rules"][family]
                writer.writerow(
                    [
                        set_name,
                        n,
                        side,
                        family,
                        "%.6f" % r["seconds"],
                        r["calls"],
                        r["findings"],
                    ]
                    + [listed.get(family, {}).get("listed", "")]
                )

    # Correctness.
    rows = []
    summary = []
    check = load(args.check) if args.check else {}
    for set_name in ["nine", "dev", "bench"]:
        names = sorted(
            {k[1] for k in list(runs) + list(check) if k[0] == set_name}
        )
        if not names:
            continue
        count = defaultdict(int)
        differ_default = []
        differ_filters = []
        masks_differ = []
        not_device = []
        failed = []
        for n in names:
            reference = None
            for r in check.get((set_name, n, "cpu_filters"), []):
                reference = signature(r)
            default = None
            for r in runs.get((set_name, n, "cpu"), []):
                default = default or signature(r)
            for side, source in [("hybrid_check", check), ("hybrid", runs)]:
                for r in source.get((set_name, n, side), []):
                    count["runs " + side] += 1
                    sig = signature(r)
                    build = r.get("state_build", {})
                    filters = r.get("filters", {})
                    by_device = build.get("built_by") == "device"
                    from_device = filters.get("source") == "device"
                    row = [set_name, n, side, r["_pass"], r.get("exit_code")]
                    row += list(sig) if sig else ["", "", "", "", ""]
                    row += [
                        build.get("built_by"),
                        build.get("fallback"),
                        filters.get("source"),
                    ]
                    equal = ""
                    if side == "hybrid_check":
                        chk = filters.get("check")
                        equal = chk.get("equal") if chk else "no check"
                        count["checked"] += chk is not None
                        if chk is None or not chk.get("equal"):
                            masks_differ.append(
                                "%s (%s)" % (n, json.dumps(chk))
                            )
                    row += [
                        equal,
                        sig == reference if reference else "",
                        sig == default if default else "",
                    ]
                    rows.append(row)
                    if sig is None:
                        failed.append("%s %s %s" % (n, side, r["_pass"]))
                        continue
                    if not by_device or not from_device:
                        not_device.append(
                            "%s %s %s: built by %s (%s), filters %s"
                            % (
                                n,
                                side,
                                r["_pass"],
                                build.get("built_by"),
                                build.get("fallback"),
                                filters.get("source"),
                            )
                        )
                    if reference is not None:
                        count["compared with cpu_filters"] += 1
                        if sig != reference:
                            differ_filters.append(
                                "%s %s %s" % (n, side, r["_pass"])
                            )
                    if default is not None and side == "hybrid":
                        count["compared with cpu"] += 1
                        if sig != default and n not in differ_default:
                            differ_default.append(n)
            # The CPU tool with huge pages against the CPU tool at its defaults.
            for r in runs.get((set_name, n, "cpu_huge"), []):
                count["cpu_huge runs"] += 1
                count["cpu_huge equal to cpu"] += signature(r) == default
        summary.append(
            "%s: %d dumps\n"
            "  check pass (hybrid with --check-filters): %d runs, %d with the comparison of the masks and keys; "
            "masks or keys that differ from the host's: %d %s\n"
            "  hybrid against the CPU tool with --start-filters (status, rows, columns, nonzeros, hash): "
            "%d comparisons (check pass and timed passes), %d differ %s\n"
            "  hybrid of the timed passes against the CPU tool at its defaults: %d comparisons, "
            "instances that differ: %d %s\n"
            "  CPU tool with --huge-pages against the CPU tool at its defaults: %d of %d runs equal\n"
            "  runs whose state the device did not build or whose filters are not the device's: %d %s\n"
            "  runs without a result: %d %s"
            % (
                SET_NAMES[set_name],
                len(names),
                count["runs hybrid_check"],
                count["checked"],
                len(masks_differ),
                masks_differ[:20],
                count["compared with cpu_filters"],
                len(differ_filters),
                differ_filters[:20],
                count["compared with cpu"],
                len(differ_default),
                differ_default,
                count["cpu_huge equal to cpu"],
                count["cpu_huge runs"],
                len(not_device),
                not_device[:20],
                len(failed),
                failed[:20],
            )
        )
    with open(out_dir / "correctness.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "set",
                "instance",
                "side",
                "pass",
                "exit_code",
                "status",
                "rows",
                "cols",
                "nnz",
                "hash",
                "built_by",
                "fallback",
                "filter_source",
                "masks_equal",
                "equal_to_cpu_filters",
                "equal_to_cpu_default",
            ]
        )
        writer.writerows(rows)
    text.append("\n== results\n" + "\n".join(summary))

    report = "\n".join(text) + "\n"
    with open(out_dir / "tables.txt", "w") as f:
        f.write(report)
    sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
