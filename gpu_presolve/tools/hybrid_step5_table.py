# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of hybrid step 5 from the runs of hybrid_step4_run.py.

Usage:
  hybrid_step5_table.py <time dir> <out dir> [--sizes <sizes dir>]
      [--sizes-forced <sizes dir with both shares 0>]
      [--det <dir of the passes with the hash>]
      [--highs <set>=<summary.csv of a HiGHS run> ...] [--min-nnz <n>]

<time dir> holds the sides cpu, cpu_huge, hybrid, rounds4 (the hybrid with
the device phase of step 4: the two new sub-steps off) and rounds (the
hybrid with everything), every side run with --no-hash; <sizes dir> the
sides cpu_filters and rounds (results only, with the hash); <det dir>
passes of rounds with the hash. Times are the smallest over the passes per
instance and side; the split of a side is that of its fastest pass. The
HiGHS seconds of an instance are the smallest of the summaries of its set
(presolve_seconds of baseline/run_baseline.py).
Writes tables.txt, timing.csv, sizes.csv, correctness.csv.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = (
    Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
)
sys.path.insert(0, str(HERE))

import hybrid_step3_table as s3  # noqa: E402
import hybrid_step4_table as s4  # noqa: E402

SIDES = ["cpu", "cpu_huge", "hybrid", "rounds4", "rounds"]
LETTER = {
    "cpu": "a CPU",
    "cpu_huge": "b CPU huge",
    "hybrid": "c hybrid",
    "rounds4": "d phase of step 4",
    "rounds": "e all",
}
SET_NAMES = s4.SET_NAMES
# The kernels of the phase by sub-step: those of step 4 and the two new ones.
s4.STEPS += ["doubleton", "singletons"]
STEPS = s4.STEPS
f3 = s3.f3
split = s4.split
total_seconds = s4.total_seconds
sizes_of = s4.sizes_of

SPLIT_ROWS = []
for label, item in s4.SPLIT_ROWS:
    SPLIT_ROWS.append((label, item))
    if item == "phase_dual_fixing":
        SPLIT_ROWS.append(("    doubleton equations", "phase_doubleton"))
        SPLIT_ROWS.append(("    singleton columns", "phase_singletons"))
SPLIT_ROWS = [r for r in SPLIT_ROWS if r[1] != "hash"]


def main():
    """Write the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("time_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--sizes")
    parser.add_argument("--sizes-forced")
    parser.add_argument("--det")
    parser.add_argument("--highs", action="append", default=[])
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
            fastest = min(good, key=total_seconds)
            best[key] = split(fastest)
            best[key]["_report"] = fastest
    nnz = {}
    for (set_name, name, _side), reports in runs.items():
        for r in reports:
            if s3.ok(r):
                nnz[(set_name, name)] = r["original"]["nnz"]

    highs = defaultdict(dict)
    highs_passes = Counter()
    for item in args.highs:
        set_name, path = item.split("=", 1)
        highs_passes[set_name] += 1
        with open(path) as f:
            for row in csv.DictReader(f):
                value = row.get("presolve_seconds")
                if value in (None, ""):
                    continue
                name = row["name"]
                old = highs[set_name].get(name)
                seconds = float(value)
                highs[set_name][name] = (
                    seconds if old is None else min(old, seconds)
                )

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
        "Seconds of the engine (result_t::seconds), every side run with "
        "--no-hash, the smallest of the passes per instance and side "
        "(passes: %s). a = CPU tool at its defaults, b = CPU tool with "
        "--huge-pages, c = hybrid of step 3 (device state build, device "
        "start filters), d = c with the device phase of step 4 "
        "(--device-rounds --no-device-doubleton --no-device-singleton-cols), "
        "e = c with the whole device phase (--device-rounds); the seconds "
        "of d and e are those of the phase plus those of the engine on the "
        "model it left." % ", ".join("%s %d" % (s, passes[s]) for s in SIDES)
    )

    table = s3.Table(
        [
            "set",
            "a CPU",
            "b CPU huge",
            "c hybrid",
            "d step 4",
            "e all",
            "e vs a",
            "e vs b",
            "e vs c",
            "e vs d",
            "HiGHS this node",
            "HiGHS / e",
        ]
    )
    for set_name, label, names in groups():
        names = complete(set_name, names)
        sums = [total(set_name, names, s, "total") for s in SIDES]
        h = highs_sum(set_name, names)
        table.add(
            [label]
            + [f3(v) for v in sums]
            + [s3.ratio(sums[k], sums[4]) for k in range(4)]
            + [h, "-" if h == "-" else "%.1fx" % (float(h) / sums[4])]
        )
    text.append("\n== top line (no side computes the hash)\n%s" % table.text())
    text.append(
        "HiGHS: the Stage 1 reference (build diag2, variant stage1c) on the "
        "node of the timed passes, presolve seconds, the smallest of the "
        "passes per instance (passes: %s)."
        % (
            ", ".join("%s %d" % kv for kv in sorted(highs_passes.items()))
            or "none"
        )
    )

    # The split of e next to b, c and d.
    for set_name, label, names in groups():
        names = complete(set_name, names)
        table = s3.Table(
            [
                "item",
                "b CPU huge",
                "c hybrid",
                "d step 4",
                "e all",
                "share of e",
            ]
        )
        whole = total(set_name, names, "rounds", "total")
        for row_label, item in SPLIT_ROWS:
            values = [
                total(set_name, names, s, item)
                for s in ("cpu_huge", "hybrid", "rounds4", "rounds")
            ]
            share = "%.1f%%" % (100.0 * values[3] / whole) if whole else "-"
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
                "d step 4",
                "e all",
                "e vs a",
                "e vs d",
                "HiGHS",
                "HiGHS / e",
                "phase",
                "rounds",
            ]
        )
        detail = s3.Table(
            [
                "instance",
                "rows removed",
                "cols fixed",
                "aliases",
                "cols by saved rows",
                "records of them",
                "nnz removed",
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
                "total",
            ]
        )
        largest = []
        for n in names:
            b = {s: best[(set_name, n, s)] for s in SIDES}
            report = b["rounds"]["_report"]
            d = report["device_rounds"]
            state = "kept" if d["kept"] else d["dropped"]
            h = highs["nine"].get(n)
            table.add(
                [
                    n,
                    nnz[(set_name, n)],
                    f3(b["cpu"]["total"]),
                    f3(b["cpu_huge"]["total"]),
                    f3(b["hybrid"]["total"]),
                    f3(b["rounds4"]["total"]),
                    f3(b["rounds"]["total"]),
                    s3.ratio(b["cpu"]["total"], b["rounds"]["total"]),
                    s3.ratio(b["rounds4"]["total"], b["rounds"]["total"]),
                    f3(h) if h is not None else "-",
                    "%.0fx" % (h / b["rounds"]["total"]) if h else "-",
                    state,
                    d["rounds"],
                ]
            )
            detail.add(
                [
                    n,
                    d["removed"]["rows"],
                    d["fixed_cols"],
                    d.get("aliases", 0),
                    d.get("from_rows_cols", 0),
                    d.get("from_rows_records", 0),
                    d["removed"]["nnz"],
                    d["model"]["rows"],
                    d["model"]["cols"],
                    d["model"]["nnz"],
                    report["reduced"]["rows"],
                    report["reduced"]["cols"],
                    report["reduced"]["nnz"],
                ]
            )
            found.add([n] + [d["findings"].get(s, 0) for s in STEPS])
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
            "\n== per instance, nine (9): what the device phase of e removed "
            "(model = what the engine got)\n%s" % detail.text()
        )
        text.append(
            "\n== per instance, nine (9): findings of the device phase of e "
            "by sub-step\n%s" % found.text()
        )
        text.append(
            "\n== per instance, nine (9): what side e spends (seconds)\n%s"
            % spent.text()
        )
        text.append(
            "\n== per instance, nine (9): the largest items of e\n%s"
            % "\n".join(largest)
        )
        rules = s3.Table(["instance", "side"] + s3.FAMILIES)
        for n in names:
            for side in ("rounds4", "rounds"):
                rules.add(
                    [n, LETTER[side]]
                    + [f3(best[(set_name, n, side)][f]) for f in s3.FAMILIES]
                )
        text.append(
            "\n== per instance, nine (9): the host rules of d and e "
            "(seconds)\n%s" % rules.text()
        )

    # What the phase did on every set.
    lines = []
    for set_name, label, names in groups():
        names = complete(set_name, names)
        states = Counter()
        slower_d, slower_c = [], []
        aliases = from_rows = fixed = 0
        for n in names:
            d = best[(set_name, n, "rounds")]["_report"]["device_rounds"]
            states["kept" if d["kept"] else d["dropped"]] += 1
            if d["kept"]:
                aliases += d.get("aliases", 0)
                from_rows += d.get("from_rows_cols", 0)
                fixed += d["fixed_cols"]
            e = best[(set_name, n, "rounds")]["total"]
            for other, slower in (("rounds4", slower_d), ("hybrid", slower_c)):
                o = best[(set_name, n, other)]["total"]
                if e > o:
                    slower.append((e - o, n, nnz[(set_name, n)]))
        slower_d.sort(reverse=True)
        slower_c.sort(reverse=True)
        lines.append(
            "%s: phase of e %s; columns fixed %d, by alias %d, by saved rows "
            "%d; e slower than d on %d of %d (in sum %s s; the largest: %s); "
            "e slower than c on %d (in sum %s s; the largest: %s)"
            % (
                label,
                ", ".join("%s %d" % kv for kv in sorted(states.items())),
                fixed,
                aliases,
                from_rows,
                len(slower_d),
                len(names),
                f3(sum(s[0] for s in slower_d)),
                "; ".join(
                    "%s +%s s (%d nnz)" % (s[1], f3(s[0]), s[2])
                    for s in slower_d[:4]
                )
                or "-",
                len(slower_c),
                f3(sum(s[0] for s in slower_c)),
                "; ".join(
                    "%s +%s s (%d nnz)" % (s[1], f3(s[0]), s[2])
                    for s in slower_c[:4]
                )
                or "-",
            )
        )
    text.append("\n== the device phase by set\n%s" % "\n".join(lines))

    # Results of the timed passes: statuses and sizes (they run without the hash).
    lines = []
    for set_name in ("nine", "dev", "bench"):
        names = sorted(sets.get(set_name, []))
        if not names:
            continue
        missing, differ, status_differ, fallback = [], [], [], []
        for n in names:
            for side in ("rounds4", "rounds"):
                reports = runs.get((set_name, n, side), [])
                good = [r for r in reports if s3.ok(r)]
                if len(good) != len(reports) or not good:
                    missing.append("%s/%s" % (n, side))
                if len({(r["status"],) + sizes_of(r) for r in good}) > 1:
                    differ.append("%s/%s" % (n, side))
                if side == "rounds":
                    for r in good:
                        if r["state_build"]["built_by"] != "device":
                            fallback.append(n)
                            break
            e = [r for r in runs.get((set_name, n, "rounds"), []) if s3.ok(r)]
            cpu = [r for r in runs.get((set_name, n, "cpu"), []) if s3.ok(r)]
            if e and cpu and e[0]["status"] != cpu[0]["status"]:
                status_differ.append(
                    "%s (%s, CPU %s)" % (n, e[0]["status"], cpu[0]["status"])
                )
        lines.append(
            "%s: %d dumps; sides d and e: runs without a result %d %s; "
            "instances whose passes differ in status or sizes %d %s; status "
            "of e other than the CPU tool's %d %s; states of e not built by "
            "the device %d %s"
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
            )
        )
    text.append("\n== results of the timed passes\n%s" % "\n".join(lines))

    # Determinism: the passes with the hash.
    if args.det:
        det = s3.load(args.det)
        lines = []
        rows_csv = []
        for set_name in ("nine", "dev", "bench"):
            names = sorted({n for (s, n, _side) in det if s == set_name})
            missing, differ = [], []
            states = Counter()
            runs_count = 0
            for n in names:
                reports = det.get((set_name, n, "rounds"), [])
                good = [r for r in reports if s3.ok(r)]
                runs_count += len(good)
                if len(good) != len(reports) or not good:
                    missing.append(n)
                if len({s3.signature(r) for r in good}) > 1:
                    differ.append(n)
                if good:
                    d = good[0]["device_rounds"]
                    states["kept" if d["kept"] else d["dropped"]] += 1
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
                            d.get("aliases"),
                            d.get("from_rows_cols"),
                            (r.get("state_build") or {}).get("built_by"),
                        ]
                    )
            lines.append(
                "%s: %d dumps, %d runs of e with the hash; runs without a "
                "result %d %s; instances whose passes differ in status, sizes "
                "or hash %d %s; phase %s"
                % (
                    SET_NAMES[set_name],
                    len(names),
                    runs_count,
                    len(missing),
                    missing[:8],
                    len(differ),
                    differ[:8],
                    ", ".join("%s %d" % kv for kv in sorted(states.items())),
                )
            )
        text.append(
            "\n== determinism of e (passes with the hash of the reduced "
            "model)\n%s" % "\n".join(lines)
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
                    "aliases",
                    "from_rows_cols",
                    "state_built_by",
                ]
            )
            writer.writerows(rows_csv)

    # Reduced sizes against the CPU tool with --start-filters: at the default shares of
    # the phase, and with both shares 0.
    for directory, shares, csv_name in (
        (args.sizes, "the default shares", "sizes.csv"),
        (args.sizes_forced, "both shares 0", "sizes_forced.csv"),
    ):
        if not directory:
            continue
        size_runs = s3.load(directory)
        lines = []
        rows_csv = []
        more_all = []
        for set_name in ("nine", "dev", "bench"):
            names = sorted({n for (s, n, _side) in size_runs if s == set_name})
            sums = {"cpu_filters": [0, 0, 0], "rounds": [0, 0, 0]}
            compared = 0
            equal = less = more = hash_equal = 0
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
                hash_equal += a["hash"] == b["hash"]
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
                        d.get("aliases", 0),
                        d.get("from_rows_cols", 0),
                        a["hash"] == b["hash"],
                    ]
                )
                if sb[2] > 1.005 * sa[2]:
                    more_all.append(
                        (
                            sb[2] - sa[2],
                            "%s/%s: %d against %d nonzeros (+%.2f%%, +%d), rows "
                            "%d against %d, columns %d against %d; phase %s, "
                            "aliases %d, columns by saved rows %d"
                            % (
                                set_name,
                                n,
                                sb[2],
                                sa[2],
                                100.0 * (sb[2] - sa[2]) / max(sa[2], 1),
                                sb[2] - sa[2],
                                sb[0],
                                sa[0],
                                sb[1],
                                sa[1],
                                "kept" if d["kept"] else d["dropped"],
                                d.get("aliases", 0),
                                d.get("from_rows_cols", 0),
                            ),
                        )
                    )
            lines.append(
                "%s: %d compared; CPU tool with --start-filters rows %d "
                "columns %d nonzeros %d; e rows %d columns %d nonzeros %d "
                "(nonzeros %+.3f%%); instances with equal sizes %d, with fewer "
                "nonzeros in e %d, with more %d; equal hash %d; status differs "
                "%d %s"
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
                    hash_equal,
                    len(status_differ),
                    status_differ[:8],
                )
            )
        more_all.sort(reverse=True)
        text.append(
            "\n== reduced sizes of e against the CPU tool with "
            "--start-filters, %s (one run each)\n%s"
            % (shares, "\n".join(lines))
        )
        text.append(
            "\n== instances where e keeps more than 0.5%% more nonzeros, %s "
            "(%d), the largest difference first\n%s"
            % (
                shares,
                len(more_all),
                "\n".join(m[1] for m in more_all) or "none",
            )
        )
        with open(out_dir / csv_name, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "set",
                    "instance",
                    "nnz",
                    "cpu_rows",
                    "cpu_cols",
                    "cpu_nnz",
                    "e_rows",
                    "e_cols",
                    "e_nnz",
                    "cpu_status",
                    "e_status",
                    "phase",
                    "rounds",
                    "aliases",
                    "from_rows_cols",
                    "hash_equal",
                ]
            )
            writer.writerows(rows_csv)

    with open(out_dir / "timing.csv", "w", newline="") as f:
        writer = csv.writer(f)
        items = [item for _label, item in SPLIT_ROWS] + ["context", "warm_up"]
        items += ["wall"]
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
