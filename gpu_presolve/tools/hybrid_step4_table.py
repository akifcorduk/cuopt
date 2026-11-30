# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of hybrid step 4 from the runs of hybrid_step4_run.py.

Usage:
  hybrid_step4_table.py <time dir> <out dir> [--sizes <sizes dir>]
      [--step1-highs <highs.csv of step 1>] [--highs-nine <summary.csv>]
      [--min-nnz <n>]

<time dir> holds the sides cpu, cpu_huge, hybrid and rounds (the hybrid with
the device phase); <sizes dir> the sides cpu_filters and rounds (results
only). Times are the smallest over the passes per instance and side; the
split of a side is that of its fastest pass.
Writes tables.txt, timing.csv, sizes.csv, correctness.csv.
"""

import argparse
import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Beside hybrid_step3_table.py, or in the working directory when it is read from a pipe.
HERE = (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
)
sys.path.insert(0, str(HERE))

import hybrid_step3_table as s3  # noqa: E402

SIDES = ["cpu", "cpu_huge", "hybrid", "rounds"]
LETTER = {"cpu": "a CPU", "cpu_huge": "b CPU huge", "hybrid": "c hybrid"}
LETTER["rounds"] = "d hybrid+phase"
SET_NAMES = {"nine": "nine (9)", "dev": "dev (35)", "bench": "bench (240)"}
STEPS = [
    "start",
    "refresh",
    "rows",
    "forcing",
    "propagation",
    "tightening",
    "dual_fixing",
]
f3 = s3.f3


def split(report):
    """Return the items of the seconds of one run, the phase included."""
    items = s3.split(report)
    d = report.get("device_rounds") or {}
    kernels = d.get("kernels") or {}
    items["phase"] = d.get("seconds", 0.0)
    items["phase_upload"] = d.get("upload", 0.0)
    items["phase_alloc"] = d.get("alloc", 0.0)
    items["phase_kernels"] = sum(kernels.get(s, 0.0) for s in STEPS)
    for s in STEPS:
        items["phase_" + s] = kernels.get(s, 0.0)
    items["phase_compaction"] = d.get("compaction", 0.0)
    items["phase_download"] = d.get("download", 0.0)
    items["phase_compose"] = d.get("compose", 0.0)
    # The calls that allocate and free device memory are inside the compaction, the kernels
    # and the rest (the work arrays), so their line is no item of the sum.
    items["phase_other"] = items["phase"] - (
        items["phase_upload"]
        + items["phase_kernels"]
        + items["phase_compaction"]
        + items["phase_download"]
        + items["phase_compose"]
    )
    # The seconds of a run with the phase are its two parts, the phase (to the reduced model
    # on the host, and the composition) and the engine on that model. The tool that ran
    # reports the wall clock of the call instead, which also holds the release of the engine's
    # state (the key state_release), a time that result_t::seconds of the other sides leaves
    # out.
    known = items["total"] - items["other"]
    items["wall_total"] = items["total"]
    items["total"] = total_seconds(report)
    items["other"] = items["total"] - known - items["phase"]
    items["no_hash"] = items["total"] - items["hash"]
    items["release"] = report["seconds_outside_rules"].get(
        "state_release", 0.0
    )
    return items


def total_seconds(report):
    """Return the seconds of a run: phase and engine where the phase ran."""
    d = report.get("device_rounds") or {}
    if d.get("ran"):
        return d["seconds"] + d["engine_seconds"]
    return report["seconds"]


SPLIT_ROWS = [
    ("device phase", "phase"),
    ("  upload", "phase_upload"),
    ("  kernels", "phase_kernels"),
    ("    start", "phase_start"),
    ("    free sizes, activities", "phase_refresh"),
    ("    rows", "phase_rows"),
    ("    forcing rows", "phase_forcing"),
    ("    propagation", "phase_propagation"),
    ("    tightening", "phase_tightening"),
    ("    dual fixing", "phase_dual_fixing"),
    ("  compaction", "phase_compaction"),
    ("  download", "phase_download"),
    ("  composition", "phase_compose"),
    ("  rest", "phase_other"),
    ("  (device memory calls, inside)", "phase_alloc"),
    ("state build", "state"),
    ("  kernels", "kernels"),
    ("  transfers", "transfers"),
    ("  device memory", "dev_mem"),
    ("  host part", "host_part"),
    ("filter kernels", "filter_device"),
    ("filter download", "filter_download"),
    ("applying the filters", "filter_apply"),
    ("start step", "start"),
]
SPLIT_ROWS += [(family, family) for family in s3.FAMILIES]
SPLIT_ROWS += [
    ("storage", "storage"),
    ("finish (output)", "finish"),
    ("hash", "hash"),
    ("other", "other"),
    ("total", "total"),
]


def sizes_of(report):
    """Return rows, columns and nonzeros of the reduced model."""
    r = report["reduced"]
    return (r["rows"], r["cols"], r["nnz"])


def main():
    """Write the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("time_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--sizes")
    parser.add_argument("--step1-highs")
    parser.add_argument("--highs-nine")
    parser.add_argument("--min-nnz", type=int, default=1000000)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = s3.load(args.time_dir)
    sets = defaultdict(set)
    for set_name, name, _side in runs:
        sets[set_name].add(name)
    passes = {
        side: max(
            [len(v) for (_s, _n, sd), v in runs.items() if sd == side] or [0]
        )
        for side in SIDES
    }

    best = {}
    for key, reports in runs.items():
        good = [r for r in reports if s3.ok(r)]
        if good:
            best[key] = split(min(good, key=total_seconds))
            best[key]["_report"] = min(good, key=total_seconds)
    nnz = {}
    for (set_name, name, _side), reports in runs.items():
        for r in reports:
            if s3.ok(r):
                nnz[(set_name, name)] = r["original"]["nnz"]

    highs = defaultdict(dict)
    if args.step1_highs:
        with open(args.step1_highs) as f:
            for row in csv.DictReader(f):
                value = row.get("HiGHS-S1ref-this-node")
                if value not in (None, ""):
                    highs[row["set"]][row["instance"]] = float(value)
    if args.highs_nine:
        with open(args.highs_nine) as f:
            for row in csv.DictReader(f):
                for column in ("presolve_seconds", "seconds", "min_seconds"):
                    if row.get(column) not in (None, ""):
                        highs["nine"][row["name"]] = float(row[column])
                        break

    def groups():
        for set_name in ("nine", "dev", "bench"):
            names = sorted(sets.get(set_name, []))
            if not names:
                continue
            yield set_name, SET_NAMES[set_name], names
            large = [
                n for n in names if nnz.get((set_name, n), 0) >= args.min_nnz
            ]
            if len(large) != len(names):
                label = "%s from %.0e nnz (%d)" % (
                    set_name,
                    args.min_nnz,
                    len(large),
                )
                yield set_name, label, large

    def complete(set_name, names):
        return [
            n for n in names if all((set_name, n, s) in best for s in SIDES)
        ]

    def total(set_name, names, side, item):
        return sum(best[(set_name, n, side)][item] for n in names)

    def highs_sum(set_name, names):
        have = [n for n in names if n in highs[set_name]]
        if len(have) != len(names) or not names:
            return "-"
        return f3(sum(highs[set_name][n] for n in names))

    text = []
    text.append(
        "Seconds of the engine (result_t::seconds), the smallest of the "
        "passes per instance and side (passes: %s). a = CPU tool at its "
        "defaults, b = CPU tool with --huge-pages, c = hybrid of step 3 "
        "(device state build, device start filters), d = c with the device "
        "phase (--device-rounds); the seconds of d are those of the phase "
        "plus those of the engine on the model it left (the tool's own "
        "figure also holds the release of that engine's state, which no "
        "side counts)." % ", ".join("%s %d" % (s, passes[s]) for s in SIDES)
    )

    for title, item in (
        ("with the hash of the reduced model", "total"),
        ("without the hash (seconds less the hash seconds)", "no_hash"),
    ):
        table = s3.Table(
            [
                "set",
                "a CPU",
                "b CPU huge",
                "c hybrid",
                "d hybrid+phase",
                "d vs a",
                "d vs b",
                "d vs c",
                "HiGHS this node",
                "HiGHS / d",
            ]
        )
        for set_name, label, names in groups():
            names = complete(set_name, names)
            sums = [total(set_name, names, s, item) for s in SIDES]
            h = highs_sum(set_name, names)
            table.add(
                [label]
                + [f3(v) for v in sums]
                + [s3.ratio(sums[k], sums[3]) for k in range(3)]
                + [h, "-" if h == "-" else "%.1fx" % (float(h) / sums[3])]
            )
        text.append("\n== top line, %s\n%s" % (title, table.text()))

    # The split of d next to c.
    for set_name, label, names in groups():
        names = complete(set_name, names)
        table = s3.Table(
            ["item", "b CPU huge", "c hybrid", "d hybrid+phase", "share of d"]
        )
        whole = total(set_name, names, "rounds", "total")
        for row_label, item in SPLIT_ROWS:
            values = [
                total(set_name, names, s, item)
                for s in ("cpu_huge", "hybrid", "rounds")
            ]
            share = "%.1f%%" % (100.0 * values[2] / whole) if whole else "-"
            table.add([row_label] + [f3(v) for v in values] + [share])
        text.append("\n== split, %s\n%s" % (label, table.text()))

    # The nine per instance.
    for set_name in ("nine",):
        names = complete(set_name, sorted(sets.get(set_name, [])))
        names.sort(key=lambda n: -nnz[(set_name, n)])
        table = s3.Table(
            [
                "instance",
                "nnz",
                "a CPU",
                "b CPU huge",
                "c hybrid",
                "d hybrid+phase",
                "d vs a",
                "d vs c",
                "HiGHS",
                "phase",
                "rounds",
            ]
        )
        detail = s3.Table(
            [
                "instance",
                "phase",
                "rows removed",
                "cols removed",
                "nnz removed",
                "cols fixed",
                "bounds",
                "model rows",
                "model cols",
                "model nnz",
                "reduced rows",
                "reduced cols",
                "reduced nnz",
            ]
        )
        found = s3.Table(["instance"] + STEPS)
        spent = s3.Table(
            [
                "instance",
                "phase",
                "upload",
                "kernels",
                "compact",
                "download",
                "compose",
                "state",
                "filters",
                "rules",
                "storage",
                "finish",
                "hash",
                "total",
            ]
        )
        largest = []
        for n in names:
            b = {s: best[(set_name, n, s)] for s in SIDES}
            report = b["rounds"]["_report"]
            d = report["device_rounds"]
            state = "kept" if d["kept"] else d["dropped"]
            table.add(
                [
                    n,
                    nnz[(set_name, n)],
                    f3(b["cpu"]["total"]),
                    f3(b["cpu_huge"]["total"]),
                    f3(b["hybrid"]["total"]),
                    f3(b["rounds"]["total"]),
                    s3.ratio(b["cpu"]["total"], b["rounds"]["total"]),
                    s3.ratio(b["hybrid"]["total"], b["rounds"]["total"]),
                    f3(highs["nine"][n]) if n in highs["nine"] else "-",
                    state,
                    d["rounds"],
                ]
            )
            detail.add(
                [
                    n,
                    state,
                    d["removed"]["rows"],
                    d["removed"]["cols"],
                    d["removed"]["nnz"],
                    d["fixed_cols"],
                    d["bound_changes"],
                    d["model"]["rows"],
                    d["model"]["cols"],
                    d["model"]["nnz"],
                    report["reduced"]["rows"],
                    report["reduced"]["cols"],
                    report["reduced"]["nnz"],
                ]
            )
            found.add([n] + [d["findings"][s] for s in STEPS])
            r = b["rounds"]
            filters = (
                r["filter_device"] + r["filter_download"] + r["filter_apply"]
            )
            spent.add(
                [
                    n,
                    f3(r["phase"]),
                    f3(r["phase_upload"]),
                    f3(r["phase_kernels"]),
                    f3(r["phase_compaction"]),
                    f3(r["phase_download"]),
                    f3(r["phase_compose"]),
                    f3(r["state"]),
                    f3(filters),
                    f3(r["rules"]),
                    f3(r["storage"]),
                    f3(r["finish"]),
                    f3(r["hash"]),
                    f3(r["total"]),
                ]
            )
            parts = [
                (label.strip(), r[item])
                for label, item in SPLIT_ROWS
                if not label.startswith(" ") and item != "total"
            ]
            parts.sort(key=lambda p: -p[1])
            largest.append(
                "%s: %s"
                % (n, ", ".join("%s %s" % (p[0], f3(p[1])) for p in parts[:5]))
            )
        text.append("\n== per instance, nine (9)\n%s" % table.text())
        text.append(
            "\n== per instance, nine (9): what the device phase did (model = "
            "what the engine got)\n%s" % detail.text()
        )
        text.append(
            "\n== per instance, nine (9): findings of the device phase by "
            "sub-step\n%s" % found.text()
        )
        text.append(
            "\n== per instance, nine (9): what side d spends (seconds)\n%s"
            % spent.text()
        )
        text.append(
            "\n== per instance, nine (9): the largest items of d\n%s"
            % "\n".join(largest)
        )
        rules = s3.Table(["instance", "side"] + s3.FAMILIES)
        for n in names:
            for side in ("hybrid", "rounds"):
                rules.add(
                    [n, LETTER[side]]
                    + [f3(best[(set_name, n, side)][f]) for f in s3.FAMILIES]
                )
        text.append(
            "\n== per instance, nine (9): the host rules of c and d "
            "(seconds)\n%s" % rules.text()
        )

    # What the phase did on every set.
    lines = []
    for set_name, label, names in groups():
        names = complete(set_name, names)
        states = Counter()
        slower = []
        for n in names:
            d = best[(set_name, n, "rounds")]["_report"]["device_rounds"]
            states["kept" if d["kept"] else d["dropped"]] += 1
            c = best[(set_name, n, "hybrid")]["total"]
            dd = best[(set_name, n, "rounds")]["total"]
            if dd > c:
                slower.append((dd - c, n, nnz[(set_name, n)]))
        slower.sort(reverse=True)
        lines.append(
            "%s: phase %s; d slower than c on %d of %d (in sum %s s); the "
            "largest losses: %s"
            % (
                label,
                ", ".join("%s %d" % kv for kv in sorted(states.items())),
                len(slower),
                len(names),
                f3(sum(s[0] for s in slower)),
                "; ".join(
                    "%s +%s s (%d nnz)" % (s[1], f3(s[0]), s[2])
                    for s in slower[:5]
                )
                or "-",
            )
        )
    text.append("\n== the device phase by set\n%s" % "\n".join(lines))

    # The one-off cost of a device process.
    lines = []
    for set_name, label, names in groups():
        names = complete(set_name, names)
        context = [best[(set_name, n, "rounds")]["context"] for n in names]
        warm = [best[(set_name, n, "rounds")]["warm_up"] for n in names]
        if not context:
            continue
        lines.append(
            "%s: context median %s s, warm-up median %s s (in no figure "
            "above)"
            % (
                label,
                f3(statistics.median(context)),
                f3(statistics.median(warm)),
            )
        )
    text.append(
        "\n== the one-off cost of a device process\n%s" % "\n".join(lines)
    )

    # Results: determinism, statuses, sizes.
    lines = []
    rows_csv = []
    for set_name in ("nine", "dev", "bench"):
        names = sorted(sets.get(set_name, []))
        if not names:
            continue
        differ, missing, status_differ, fallback = [], [], [], []
        hybrid_differ = []
        for n in names:
            reports = runs.get((set_name, n, "rounds"), [])
            good = [r for r in reports if s3.ok(r)]
            if len(good) != len(reports) or not good:
                missing.append(n)
            signatures = {s3.signature(r) for r in good}
            if len(signatures) > 1:
                differ.append(n)
            cpu = [r for r in runs.get((set_name, n, "cpu"), []) if s3.ok(r)]
            if good and cpu and good[0]["status"] != cpu[0]["status"]:
                status_differ.append(
                    "%s (%s, CPU %s)"
                    % (n, good[0]["status"], cpu[0]["status"])
                )
            for r in good:
                if r["state_build"]["built_by"] != "device":
                    fallback.append(n)
                    break
            hyb = [
                r for r in runs.get((set_name, n, "hybrid"), []) if s3.ok(r)
            ]
            if len({s3.signature(r) for r in hyb}) > 1:
                hybrid_differ.append(n)
            for r in reports:
                d = r.get("device_rounds") or {}
                rows_csv.append(
                    [
                        set_name,
                        n,
                        r["_pass"],
                        r.get("status"),
                        (r.get("reduced") or {}).get("rows"),
                        (r.get("reduced") or {}).get("cols"),
                        (r.get("reduced") or {}).get("nnz"),
                        r.get("hash"),
                        d.get("kept"),
                        d.get("dropped"),
                        d.get("rounds"),
                        (r.get("state_build") or {}).get("built_by"),
                    ]
                )
        lines.append(
            "%s: %d dumps; side d: runs without a result %d %s; instances "
            "whose passes differ in status, sizes or hash %d %s; status other "
            "than the CPU tool's %d %s; states not built by the device %d %s; "
            "side c: instances whose passes differ %d %s"
            % (
                SET_NAMES[set_name],
                len(names),
                len(missing),
                missing[:8],
                len(differ),
                differ[:8],
                len(status_differ),
                status_differ[:8],
                len(fallback),
                fallback[:8],
                len(hybrid_differ),
                hybrid_differ[:8],
            )
        )
    text.append(
        "\n== results of the timed passes (determinism: every pass of side d "
        "is one run of the instance)\n%s" % "\n".join(lines)
    )
    with open(out_dir / "correctness.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "set",
                "instance",
                "pass",
                "status",
                "rows",
                "cols",
                "nnz",
                "hash",
                "phase_kept",
                "phase_dropped",
                "rounds",
                "state_built_by",
            ]
        )
        writer.writerows(rows_csv)

    # Reduced sizes against the CPU tool with --start-filters.
    if args.sizes:
        size_runs = s3.load(args.sizes)
        lines = []
        rows_csv = []
        more_all = []
        for set_name in ("nine", "dev", "bench"):
            names = sorted({n for (s, n, _side) in size_runs if s == set_name})
            sums = {"cpu_filters": [0, 0, 0], "rounds": [0, 0, 0]}
            compared = 0
            equal = less = more = 0
            status_differ = []
            for n in names:
                a = size_runs.get((set_name, n, "cpu_filters"), [])
                b = size_runs.get((set_name, n, "rounds"), [])
                if not a or not b or not s3.ok(a[0]) or not s3.ok(b[0]):
                    continue
                a, b = a[0], b[0]
                if a["status"] != b["status"]:
                    status_differ.append(
                        "%s (%s, CPU %s)" % (n, b["status"], a["status"])
                    )
                sa, sb = sizes_of(a), sizes_of(b)
                compared += 1
                for k in range(3):
                    sums["cpu_filters"][k] += sa[k]
                    sums["rounds"][k] += sb[k]
                equal += sa == sb
                less += sb[2] < sa[2]
                more += sb[2] > sa[2]
                d = b["device_rounds"]
                rows_csv.append(
                    [set_name, n, a["original"]["nnz"]]
                    + list(sa)
                    + list(sb)
                    + [
                        a["status"],
                        b["status"],
                        "kept" if d["kept"] else d["dropped"],
                        d["rounds"],
                        a["hash"] == b["hash"],
                    ]
                )
                if sb[2] > 1.005 * sa[2]:
                    more_all.append(
                        "%s/%s: %d against %d nonzeros (+%.2f%%), rows %d "
                        "against %d, columns %d against %d"
                        % (
                            set_name,
                            n,
                            sb[2],
                            sa[2],
                            100.0 * (sb[2] - sa[2]) / max(sa[2], 1),
                            sb[0],
                            sa[0],
                            sb[1],
                            sa[1],
                        )
                    )
            lines.append(
                "%s: %d compared; CPU tool with --start-filters rows %d "
                "columns %d nonzeros %d; d rows %d columns %d nonzeros %d "
                "(nonzeros %+.3f%%); instances with equal sizes %d, with fewer "
                "nonzeros in d %d, with more %d; status differs %d %s"
                % (
                    SET_NAMES[set_name],
                    compared,
                    sums["cpu_filters"][0],
                    sums["cpu_filters"][1],
                    sums["cpu_filters"][2],
                    sums["rounds"][0],
                    sums["rounds"][1],
                    sums["rounds"][2],
                    100.0
                    * (sums["rounds"][2] - sums["cpu_filters"][2])
                    / max(sums["cpu_filters"][2], 1),
                    equal,
                    less,
                    more,
                    len(status_differ),
                    status_differ[:8],
                )
            )
        text.append(
            "\n== reduced sizes of d against the CPU tool with "
            "--start-filters (one run each)\n%s" % "\n".join(lines)
        )
        text.append(
            "\n== instances where d keeps more than 0.5%% more nonzeros (%d)\n%s"
            % (len(more_all), "\n".join(more_all) or "none")
        )
        with open(out_dir / "sizes.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "set",
                    "instance",
                    "nnz",
                    "cpu_rows",
                    "cpu_cols",
                    "cpu_nnz",
                    "d_rows",
                    "d_cols",
                    "d_nnz",
                    "cpu_status",
                    "d_status",
                    "phase",
                    "rounds",
                    "hash_equal",
                ]
            )
            writer.writerows(rows_csv)

    with open(out_dir / "timing.csv", "w", newline="") as f:
        writer = csv.writer(f)
        items = [item for _label, item in SPLIT_ROWS] + ["no_hash", "context"]
        items += ["warm_up", "wall"]
        writer.writerow(["set", "instance", "nnz", "side"] + items)
        for (set_name, n, side), b in sorted(best.items()):
            writer.writerow(
                [set_name, n, nnz.get((set_name, n)), side]
                + ["%.6f" % b[item] for item in items]
            )

    with open(out_dir / "tables.txt", "w") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
