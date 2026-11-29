# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of the node runs of milestone M0, task "prototype-node".

Reads the result directory of tools/m0_pn_node.sh (time/<set>.runs.jsonl of
m0_pn_time.py, undo/<set>.undo.jsonl of m0_pn_undo.py, strength/<set>/*.json
of gprs_strength) and writes into the output directory:

    time_<set>_runs.csv        one line per timed run (every pass): the total
                               seconds, and on the testbed sets every part
    time_<set>_instances.csv   one line per instance: the smallest seconds of
                               every side, per part, HiGHS beside them
    time_tables.txt            the hash check against the stored runs, seconds
                               per size class, per family, per pass, the
                               instances against the HiGHS time rule
    reductions_<set>.csv       sizes, hash, rounds, fixed point, stopped and
                               limited calls, work and findings per family of
                               the position off and of the batch positions
    reductions_tables.txt      the instances whose reductions differ, with
                               their strength notes
    undo_<set>.csv, undo_tables.txt   crush and postsolve seconds, records
    strength_<set>.csv         one line per strength file; the files of the
                               instances whose hash differs go to strength/<set>

    m0_pn_tables.py <result dir> <out dir>

Seconds are those of the machine and the load that the files name. The
smallest over the passes is taken per instance and part; a sum over
instances is a sum of those minima. Sizes classes are by the nonzeros of the
input model.
"""

import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SETS = ["bench240", "bench240x", "dev31", "status4", "large9"]
SET_NAME = {
    "bench240": "the 240",
    "bench240x": "the 240, second series (the batch position taken apart)",
    "dev31": "the 31",
    "status4": "the four status instances",
    "large9": "the nine",
}
STORED = {
    "bench240": ["results/bench240/s1c_m1sw/release_all/summary.json"],
    "bench240x": ["results/bench240/s1c_m1sw/release_all/summary.json"],
    "dev31": ["results/stage1/host/s1c_m1sw/release_dev/summary.json"],
    "status4": ["results/stage1/host/s1c_m1sw/assert_status/summary.json"],
    "large9": ["results/stage1/host/s1c_m1sw/release_large/summary.json"],
}
ENGINE = ["base", "off", "b4", "b3", "b7", "b31", "s0", "s7"]
OUTSIDE = ["state", "start", "storage", "finish", "hash"]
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
PARTS = ["total"] + OUTSIDE + FAMILIES
CLASSES = [
    (0, 5e4, "below 5e4"),
    (5e4, 1e5, "5e4 to 1e5"),
    (1e5, 2e5, "1e5 to 2e5"),
    (2e5, 1e6, "2e5 to 1e6"),
    (1e6, 1e7, "1e6 to 1e7"),
    (1e7, float("inf"), "above 1e7"),
]
NAMED = [
    "unitcal_7",
    "momentum1",
    "neos-827175",
    "atlanta-ip",
    "irish-electricity",
    "snp-02-004-104",
    "neos-3555904-turama",
    "neos-5093327-huahum",
    "neos-2987310-joes",
    "neos-1122047",
]


def size_class(nnz):
    """Return the name of the size class of a model."""
    for low, high, name in CLASSES:
        if low <= nnz < high:
            return name
    return CLASSES[-1][2]


def parts_of(report):
    """Return the seconds of every part of a report."""
    values = {"total": report["seconds"]}
    values.update(report["seconds_outside_rules"])
    for rule, stats in report["rules"].items():
        values[rule] = stats["seconds"]
    return values


def counts_of(report):
    """Return what a comparison of two results looks at."""
    row = {
        "status": report["status"],
        "hash": report["hash"],
        "rows": report["reduced"]["rows"],
        "cols": report["reduced"]["cols"],
        "nnz": report["reduced"]["nnz"],
        "rounds": report["rounds"],
        "rebuilds": report["rebuilds"],
        "fixed_point": int(bool(report.get("fixed_point"))),
        "calls_stopped": report.get("column_counts", {}).get(
            "calls_stopped", 0
        ),
        "calls_limited": report.get("column_counts", {}).get(
            "calls_limited", 0
        ),
    }
    for family in FAMILIES:
        stats = report["rules"][family]
        for key in ("calls", "work", "findings", "records"):
            row["%s_%s" % (family, key)] = stats[key]
    return row


def load_runs(path):
    """Return the records of a file: {instance: {side: [record, ...]}} by pass."""
    runs = defaultdict(lambda: defaultdict(list))
    if not os.path.isfile(path):
        return runs
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            runs[r["instance"]][r["side"]].append(r)
    for sides in runs.values():
        for records in sides.values():
            records.sort(key=lambda r: r["pass"])
    return runs


def load_stored(set_name):
    """Return the stored result of the project branch per instance."""
    stored = {}
    for rel in STORED[set_name]:
        path = PROJECT_DIR / rel
        if path.is_file():
            with open(path) as f:
                for row in json.load(f)["instances"]:
                    if "hash" in row:
                        stored[row["name"]] = row
    return stored


STORED_HIGHS = {
    "bench240": {
        "h1": "results/bench240/highs_stage1c/summary.json",
        "hs": "results/bench240/highs_stock/summary.json",
    },
    "dev31": {
        "h1": "results/stage1/refs/stage1c",
        "hs": "results/stage0/stock",
    },
    "large9": {
        "h1": "results/stage1/refs/stage1c_large",
        "hs": "results/stage0/stock_large",
    },
}


def load_stored_highs(set_name, side):
    """Return status and sizes of the stored HiGHS reference per instance."""
    rel = STORED_HIGHS.get(set_name, {}).get(side)
    out = {}
    if not rel:
        return out
    path = PROJECT_DIR / rel
    if path.is_file():
        with open(path) as f:
            for row in json.load(f)["instances"]:
                out[row["name"]] = (
                    row.get("status"),
                    row.get("rows_after"),
                    row.get("cols_after"),
                    row.get("nnz_after"),
                    bool(row.get("reached_time_limit")),
                )
    elif path.is_dir():
        for file in glob.glob(str(path / "*.json")):
            if file.endswith(".run.json"):
                continue
            with open(file) as f:
                row = json.load(f)
            presolve = row.get("presolve") or {}
            presolved = row.get("presolved") or {}
            out[os.path.basename(file)[:-5]] = (
                presolve.get("status"),
                presolved.get("rows"),
                presolved.get("cols"),
                presolved.get("nnz"),
                bool(presolve.get("reached_time_limit")),
            )
    return out


def same(a, b, keys):
    """True when two count rows agree in the keys."""
    return all(a[k] == b[k] for k in keys)


class Table:
    """Lines of text with a heading."""

    def __init__(self):
        self.lines = []

    def add(self, text=""):
        self.lines.append(text)

    def write(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")


def machine_line(runs):
    """Return host, CPUs, load range and time span of the records."""
    records = [
        r for sides in runs.values() for rs in sides.values() for r in rs
    ]
    if not records:
        return "no records"
    hosts = sorted({r["host"] for r in records})
    loads = [r["load"][0] for r in records]
    return (
        "host %s, %s CPUs, load average (1 min) %.1f to %.1f, median %.1f, %s to %s"
        % (
            ", ".join(hosts),
            "/".join(sorted({str(r["cpus"]) for r in records})),
            min(loads),
            max(loads),
            statistics.median(loads),
            min(r["start"] for r in records),
            max(r["start"] for r in records),
        )
    )


def engine_minima(runs):
    """Return {instance: {side: {part: smallest seconds}}} and the passes per side."""
    minima = {}
    for instance, sides in runs.items():
        slot = {}
        for side in ENGINE:
            records = [r for r in sides.get(side, []) if "report" in r]
            if not records:
                continue
            best = {}
            for r in records:
                for part, value in parts_of(r["report"]).items():
                    best[part] = min(best.get(part, 1e30), value)
            best["passes"] = len(records)
            best["all"] = [r["report"]["seconds"] for r in records]
            best["work"] = {
                rule: stats["work"]
                for rule, stats in records[0]["report"]["rules"].items()
            }
            slot[side] = best
        minima[instance] = slot
    return minima


def highs_minima(runs):
    """Return {instance: {side: {...}}} of the HiGHS sides."""
    out = {}
    for instance, sides in runs.items():
        slot = {}
        for side in ("h1", "hs"):
            records = [
                r
                for r in sides.get(side, [])
                if r.get("presolve_seconds") is not None
            ]
            if not records:
                continue
            done = [r for r in records if not r.get("reached_time_limit")]
            use = done or records
            core = [
                r["core_seconds"]
                for r in use
                if r.get("core_seconds") is not None
            ]
            slot[side] = {
                "presolve": min(r["presolve_seconds"] for r in use),
                "core": min(core)
                if core
                else min(r["presolve_seconds"] for r in use),
                "limit": not done,
                "passes": len(records),
                "status": use[0].get("status"),
                "rows": use[0].get("rows"),
                "cols": use[0].get("cols"),
                "nnz": use[0].get("nnz"),
            }
        out[instance] = slot
    return out


def nnz_of(runs):
    """Return the nonzeros of the input model per instance."""
    out = {}
    for instance, sides in runs.items():
        for side in ENGINE:
            for r in sides.get(side, []):
                if "report" in r:
                    out[instance] = r["report"]["original"]["nnz"]
                    break
            if instance in out:
                break
    return out


def write_runs_csv(path, runs, parts):
    """Write one line per run: the seconds of the given parts, and those of HiGHS."""
    with open(path, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            ["instance", "pass", "side", "start", "load1"]
            + parts
            + [
                "highs_presolve",
                "highs_core",
                "highs_read",
                "highs_limit_reached",
                "wall",
            ]
        )
        for instance in sorted(runs):
            for side, records in sorted(runs[instance].items()):
                for r in records:
                    row = [
                        instance,
                        r["pass"],
                        side,
                        r["start"],
                        "%.1f" % r["load"][0],
                    ]
                    if "report" in r:
                        values = parts_of(r["report"])
                        row += ["%.6f" % values.get(p, 0.0) for p in parts] + [
                            "",
                            "",
                            "",
                            "",
                        ]
                    else:
                        row += [""] * len(parts)
                        row += [
                            "" if r.get(k) is None else "%.6f" % r[k]
                            for k in (
                                "presolve_seconds",
                                "core_seconds",
                                "read_seconds",
                            )
                        ]
                        row.append(int(bool(r.get("reached_time_limit"))))
                    row.append("%.3f" % r.get("wall", 0.0))
                    out.writerow(row)


def ratio(a, b):
    """Return a / b as text."""
    return "%.3f" % (a / b) if b > 0 else "-"


def time_tables(set_name, runs, table, out_dir):
    """Write the tables and the instance file of one set."""
    minima = engine_minima(runs)
    highs = highs_minima(runs)
    nnz = nnz_of(runs)
    names = sorted(nnz, key=lambda n: (nnz[n], n))
    sides = [s for s in ENGINE if any(s in minima[n] for n in names)]
    if not sides:
        return
    table.add("=" * 100)
    table.add(
        "%s (%d instances), node, measured. %s"
        % (SET_NAME[set_name], len(names), machine_line(runs))
    )
    passes = {
        s: sorted({minima[n][s]["passes"] for n in names if s in minima[n]})
        for s in sides
    }
    table.add(
        "passes per side: "
        + ", ".join("%s %s" % (s, passes[s]) for s in sides)
    )
    full = [n for n in names if all(s in minima[n] for s in sides)]
    table.add("")
    table.add(
        "T1. Seconds per size class: sum over the instances of the smallest total seconds of each "
        "side; ratio to base (the project branch's build) in brackets."
    )
    table.add(
        "%-12s %5s" % ("class", "n") + "".join("%20s" % s for s in sides)
    )
    for _, _, name in CLASSES + [(0, 0, "all")]:
        group = [
            n for n in full if name == "all" or size_class(nnz[n]) == name
        ]
        if not group:
            continue
        sums = {s: sum(minima[n][s]["total"] for n in group) for s in sides}
        table.add(
            "%-12s %5d" % (name, len(group))
            + "".join(
                "%12.4f (%s)" % (sums[s], ratio(sums[s], sums["base"]))
                for s in sides
            )
        )
    table.add("")
    table.add(
        "T2. The spread: sum of the total seconds of each pass over the instances (not a minimum), "
        "per side, and the ratio of the pass sums to base in the same pass."
    )
    n_pass = min(min(p) for p in passes.values())
    pass_sums = {s: [] for s in sides}
    for p in range(n_pass):
        for s in sides:
            pass_sums[s].append(sum(minima[n][s]["all"][p] for n in full))
    for s in sides:
        v = pass_sums[s]
        table.add(
            "%-6s" % s
            + "".join("%10.4f" % x for x in v)
            + "   smallest %.4f, largest %.4f (+%.1f%%)"
            % (min(v), max(v), 100 * (max(v) / min(v) - 1))
        )
    for s in sides[1:]:
        r = [pass_sums[s][p] / pass_sums["base"][p] for p in range(n_pass)]
        table.add(
            "%-6s over base per pass: " % s
            + " ".join("%.3f" % x for x in r)
            + "   (%.3f to %.3f)" % (min(r), max(r))
        )
    table.add("")
    table.add(
        "T3. Seconds per part and family: sum over all instances of the smallest seconds of the "
        "part; ratio to base in brackets."
    )
    table.add("%-16s" % "part" + "".join("%20s" % s for s in sides))
    for part in PARTS:
        sums = {
            s: sum(minima[n][s].get(part, 0.0) for n in full) for s in sides
        }
        table.add(
            "%-16s" % part
            + "".join(
                "%12.4f (%s)" % (sums[s], ratio(sums[s], sums["base"]))
                for s in sides
            )
        )
    table.add("")
    table.add(
        "T4. The same per size class, for the parts that take at least 2% of base in the class: "
        "base seconds, then the ratio of each other side to base."
    )
    for _, _, name in CLASSES:
        group = [n for n in full if size_class(nnz[n]) == name]
        if not group:
            continue
        total = sum(minima[n]["base"]["total"] for n in group)
        table.add(
            "  %s (%d instances, base %.4f s)" % (name, len(group), total)
        )
        table.add(
            "  %-16s %10s" % ("part", "base")
            + "".join("%9s" % s for s in sides[1:])
        )
        for part in PARTS[1:]:
            sums = {
                s: sum(minima[n][s].get(part, 0.0) for n in group)
                for s in sides
            }
            if sums["base"] < 0.02 * total:
                continue
            table.add(
                "  %-16s %10.4f" % (part, sums["base"])
                + "".join(
                    "%9s" % ratio(sums[s], sums["base"]) for s in sides[1:]
                )
            )
    table.add("")
    table.add(
        "T4b. Host nanoseconds per work unit of a family (sum of the smallest seconds over the "
        "sum of the work units of the first pass), all instances and those from 1e6 nonzeros."
    )
    for label, group in (
        ("all", full),
        ("from 1e6 nonzeros", [n for n in full if nnz[n] >= 1e6]),
    ):
        if not group:
            continue
        table.add("  %s (%d instances)" % (label, len(group)))
        table.add(
            "  %-16s" % "family"
            + "".join("%18s %8s" % (s + " work", "ns") for s in sides)
        )
        for family in FAMILIES:
            line = "  %-16s" % family
            for s in sides:
                work = sum(minima[n][s]["work"].get(family, 0) for n in group)
                seconds = sum(minima[n][s].get(family, 0.0) for n in group)
                line += "%18d %8s" % (
                    work,
                    "%.2f" % (1e9 * seconds / work) if work > 0 else "-",
                )
            table.add(line)
    # Instances.
    batch = [s for s in ("b4", "b3", "b7", "b31", "s7") if s in sides]
    with open(
        os.path.join(out_dir, "time_%s_instances.csv" % set_name),
        "w",
        newline="",
    ) as f:
        out = csv.writer(f, lineterminator="\n")
        head = ["instance", "nnz", "class"]
        for s in sides:
            head += ["%s_total" % s, "%s_largest" % s]
        for s in sides:
            head += ["%s_%s" % (s, p) for p in PARTS[1:]]
        head += [
            "h1_core",
            "h1_presolve",
            "h1_passes",
            "hs_core",
            "hs_presolve",
            "hs_limit_reached",
            "hs_passes",
        ]
        for s in sides:
            head += ["%s_over_h1" % s, "%s_over_h1_allowance" % s]
        for s in sides:
            head += ["%s_over_hs" % s]
        out.writerow(head)
        for n in names:
            row = [n, nnz[n], size_class(nnz[n])]
            for s in sides:
                m = minima[n].get(s)
                row += (
                    ["%.6f" % m["total"], "%.6f" % max(m["all"])]
                    if m
                    else ["", ""]
                )
            for s in sides:
                m = minima[n].get(s)
                row += ["%.6f" % m.get(p, 0.0) if m else "" for p in PARTS[1:]]
            h1 = highs.get(n, {}).get("h1")
            hs = highs.get(n, {}).get("hs")
            row += (
                ["%.6f" % h1["core"], "%.6f" % h1["presolve"], h1["passes"]]
                if h1
                else ["", "", ""]
            )
            row += (
                [
                    "%.6f" % hs["core"],
                    "%.6f" % hs["presolve"],
                    int(hs["limit"]),
                    hs["passes"],
                ]
                if hs
                else ["", "", "", ""]
            )
            for s in sides:
                m = minima[n].get(s)
                if m and h1:
                    row += [
                        "%.4f" % (m["total"] / h1["core"])
                        if h1["core"] > 0
                        else "",
                        "%.4f" % (m["total"] / (1.2 * h1["core"] + 0.02)),
                    ]
                else:
                    row += ["", ""]
            for s in sides:
                m = minima[n].get(s)
                row += (
                    ["%.4f" % (m["total"] / hs["core"])]
                    if m and hs and hs["core"] > 0
                    else [""]
                )
            out.writerow(row)
    table.add("")
    table.add(
        "T5. Instances of at least 10 ms (base) with the largest ratio of a batch side to base "
        "(smallest of the passes each)."
    )
    large = [n for n in full if minima[n]["base"]["total"] >= 0.01]
    for s in batch:
        ranked = sorted(
            large,
            key=lambda n: -minima[n][s]["total"] / minima[n]["base"]["total"],
        )
        above = sum(
            1
            for n in large
            if minima[n][s]["total"] > 1.10 * minima[n]["base"]["total"]
        )
        table.add(
            "  %s: %d of %d instances above 1.10 times base; the twelve largest:"
            % (s, above, len(large))
        )
        for n in ranked[:12]:
            table.add(
                "    %-28s %10d nnz  base %8.4f  %s %8.4f  ratio %.2f"
                % (
                    n,
                    nnz[n],
                    minima[n]["base"]["total"],
                    s,
                    minima[n][s]["total"],
                    minima[n][s]["total"] / minima[n]["base"]["total"],
                )
            )
    named = [n for n in NAMED if n in minima and "base" in minima[n]]
    if named:
        table.add("")
        table.add(
            "T6. The instances that amendment AM-33 names: smallest seconds and ratio to base."
        )
        table.add(
            "  %-24s %10s %9s" % ("instance", "nnz", "base")
            + "".join("%16s" % s for s in sides[1:])
        )
        for n in named:
            b = minima[n]["base"]["total"]
            table.add(
                "  %-24s %10d %9.4f" % (n, nnz[n], b)
                + "".join(
                    "%9.4f (%s)"
                    % (minima[n][s]["total"], ratio(minima[n][s]["total"], b))
                    for s in sides[1:]
                    if s in minima[n]
                )
            )
    # HiGHS.
    for side, label in (
        (
            "h1",
            "the HiGHS Stage 1 reference (build diag2 with the switch set of the time rule)",
        ),
        ("hs", "stock HiGHS, its whole presolve"),
    ):
        have = [n for n in names if side in highs.get(n, {})]
        if not have:
            continue
        table.add("")
        limited = [n for n in have if highs[n][side]["limit"]]
        reference = load_stored_highs(set_name, side)
        tested = [
            n
            for n in have
            if n in reference
            and not highs[n][side]["limit"]
            and not reference[n][4]
        ]
        agree = [
            n
            for n in tested
            if (
                highs[n][side]["status"],
                highs[n][side]["rows"],
                highs[n][side]["cols"],
                highs[n][side]["nnz"],
            )
            == reference[n][:4]
        ]
        table.add(
            "T7 %s. Against %s, timed in the same passes on this machine; HiGHS seconds are its "
            "core seconds (the presolve itself), the smallest of its runs. %d instances; %d of "
            "them reached the time limit of HiGHS in every run (HiGHS takes at least the limit)."
            % (side, label, len(have), len(limited))
        )
        sums = {
            s: sum(minima[n][s]["total"] for n in have if s in minima[n])
            for s in sides
        }
        table.add(
            "  sums over these instances: HiGHS %.2f s (a lower bound where the limit was reached)"
            % sum(highs[n][side]["core"] for n in have)
            + "".join(", %s %.3f" % (s, sums[s]) for s in sides)
        )
        table.add(
            "  the reduced models of HiGHS in these runs against the stored reference "
            "(status, rows, columns, nonzeros; runs at a time limit left out): %d of %d equal%s"
            % (
                len(agree),
                len(tested),
                "".join(" [%s differs]" % n for n in tested if n not in agree),
            )
        )
        for s in sides:
            slow_large = []
            above_small = []
            closest = []
            for n in have:
                if s not in minima[n]:
                    continue
                t = minima[n][s]["total"]
                h = highs[n][side]["core"]
                if nnz[n] >= 1e6:
                    if t >= h:
                        slow_large.append((n, t, h))
                    closest.append((t / h if h > 0 else 0.0, n, t, h))
                elif t > 1.2 * h + 0.02:
                    above_small.append((n, t, h))
            n_large = sum(1 for n in have if nnz[n] >= 1e6 and s in minima[n])
            n_small = sum(1 for n in have if nnz[n] < 1e6 and s in minima[n])
            table.add(
                "  %-5s from 1e6 nonzeros: %d of %d not faster than HiGHS%s; below 1e6: %d of %d "
                "above 1.2 t(HiGHS) + 0.02 s%s"
                % (
                    s,
                    len(slow_large),
                    n_large,
                    "".join(" [%s %.4f against %.4f]" % x for x in slow_large),
                    len(above_small),
                    n_small,
                    "".join(
                        " [%s %.4f against %.4f]" % x for x in above_small
                    ),
                )
            )
            closest.sort(reverse=True)
            if closest:
                table.add(
                    "        largest engine over HiGHS from 1e6 nonzeros: "
                    + ", ".join("%s %.2f" % (c[1], c[0]) for c in closest[:4])
                )
        tight = []
        for n in have:
            if nnz[n] >= 1e6 or "base" not in minima[n]:
                continue
            h = highs[n][side]["core"]
            allowance = 1.2 * h + 0.02
            tight.append(
                tuple(
                    [n, nnz[n], h]
                    + [
                        minima[n][s]["total"] / allowance
                        for s in sides
                        if s in minima[n]
                    ]
                )
            )
        tight.sort(key=lambda x: -max(x[3:]))
        table.add(
            "  below 1e6 nonzeros, the eight instances that use most of the allowance "
            "1.2 t(HiGHS) + 0.02 s (share used per side):"
        )
        table.add(
            "    %-28s %9s %9s" % ("instance", "nnz", "HiGHS")
            + "".join("%7s" % s for s in sides)
        )
        for x in tight[:8]:
            table.add(
                "    %-28s %9d %9.4f" % x[:3]
                + "".join("%7.2f" % v for v in x[3:])
            )


def hash_check(set_name, runs, table):
    """Compare the positions with the stored run and with each other."""
    stored = load_stored(set_name)
    keys = list(counts_of_stub())
    first = {}
    unstable = 0
    for instance, sides in runs.items():
        for side in ENGINE:
            reports = [
                counts_of(r["report"])
                for r in sides.get(side, [])
                if "report" in r
            ]
            if not reports:
                continue
            first.setdefault(side, {})[instance] = reports[0]
            unstable += sum(1 for c in reports[1:] if c != reports[0])
    table.add(
        "%s: %d runs whose result differs from the first pass of the same side (must be 0)"
        % (SET_NAME[set_name], unstable)
    )
    for side in ("base", "off", "s0"):
        rows = first.get(side, {})
        common = [n for n in rows if n in stored]
        if not common:
            continue
        ref = {n: counts_of(stored[n]) for n in common}
        eq = [
            sum(1 for n in common if same(rows[n], ref[n], k))
            for k in (["status"], ["hash"], ["rows", "cols", "nnz"], keys)
        ]
        table.add(
            "  %-4s against the stored run of the project branch: %d instances; equal in status %d, "
            "hash %d, sizes %d, every count %d"
            % ((side, len(common)) + tuple(eq))
        )
        for n in common:
            if not same(rows[n], ref[n], keys):
                table.add("      differs: %s" % n)
    pairs = [
        ("off", "base"),
        ("s0", "base"),
        ("b7", "off"),
        ("b31", "b7"),
        ("s7", "b7"),
        ("b4", "base"),
        ("b3", "base"),
        ("b7", "base"),
        ("b7", "b3"),
    ]
    for a, b in pairs:
        ra, rb = first.get(a, {}), first.get(b, {})
        common = [n for n in ra if n in rb]
        if not common:
            continue
        eq = [
            sum(1 for n in common if same(ra[n], rb[n], k))
            for k in (["status"], ["hash"], ["rows", "cols", "nnz"], keys)
        ]
        table.add(
            "  %-4s against %-4s: %d instances; equal in status %d, hash %d, sizes %d, every count %d"
            % ((a, b, len(common)) + tuple(eq))
        )
    return first


def counts_of_stub():
    """Return the keys of counts_of in order."""
    keys = [
        "status",
        "hash",
        "rows",
        "cols",
        "nnz",
        "rounds",
        "rebuilds",
        "fixed_point",
        "calls_stopped",
        "calls_limited",
    ]
    for family in FAMILIES:
        keys += [
            "%s_%s" % (family, k)
            for k in ("calls", "work", "findings", "records")
        ]
    return keys


def strength_note(path):
    """Return one line that says which of two reduced models is tighter."""
    if not os.path.isfile(path):
        return "no strength file"
    with open(path) as f:
        j = json.load(f)
    if not j.get("compared"):
        return "not compared (status %s / %s)" % (
            j["a"]["status"],
            j["b"]["status"],
        )
    c, r = j["columns"], j["rows"]
    ra, rb = j["rows_only_a_in_box_of_b"], j["rows_only_b_in_box_of_a"]
    parts = [
        "columns in both %d (only today %d, only batch %d)"
        % (c["both"], c["only_a"], c["only_b"]),
        "lower bound tighter today %d / batch %d"
        % (c["lower"]["a_tighter"], c["lower"]["b_tighter"]),
        "upper bound tighter today %d / batch %d"
        % (c["upper"]["a_tighter"], c["upper"]["b_tighter"]),
        "rows only today %d (%d redundant in the batch box, %d not, %d not tested), only batch %d "
        "(%d redundant in today's box, %d not, %d not tested)"
        % (
            r["only_a"],
            ra["redundant"],
            ra["not_redundant"],
            ra["not_tested"],
            r["only_b"],
            rb["redundant"],
            rb["not_redundant"],
            rb["not_tested"],
        ),
        "rows in both %d: equal entries %d, proportional %d, other coefficients %d (entries "
        "smaller today %d / batch %d), other columns %d"
        % (
            r["both"],
            r["same_entries"],
            r["proportional"],
            r["other_coefficients"],
            r["entries_smaller_in_a"],
            r["entries_smaller_in_b"],
            r["other_columns"],
        ),
        "sides of rows with equal entries tighter today %d / batch %d"
        % (
            r["lower"]["a_tighter"] + r["upper"]["a_tighter"],
            r["lower"]["b_tighter"] + r["upper"]["b_tighter"],
        ),
    ]
    today = (
        c["lower"]["a_tighter"]
        + c["upper"]["a_tighter"]
        + r["entries_smaller_in_a"]
        + r["lower"]["a_tighter"]
        + r["upper"]["a_tighter"]
        + rb["not_redundant"]
    )
    batch = (
        c["lower"]["b_tighter"]
        + c["upper"]["b_tighter"]
        + r["entries_smaller_in_b"]
        + r["lower"]["b_tighter"]
        + r["upper"]["b_tighter"]
        + ra["not_redundant"]
    )
    if today == 0 and batch == 0:
        verdict = "no bound, side or coefficient differs in strength"
    elif today == 0:
        verdict = "the batch model is the tighter one"
    elif batch == 0:
        verdict = "today's model is the tighter one"
    elif today > 10 * batch:
        verdict = (
            "today's model is tighter in most places, the batch model in some"
        )
    elif batch > 10 * today:
        verdict = "the batch model is tighter in most places, today's in some"
    else:
        verdict = "mixed"
    return verdict + ": " + "; ".join(parts)


def reductions(set_name, first, table, result_dir, out_dir):
    """Write the reductions of the batch positions against the position off."""
    off = first.get("off", {})
    if not off:
        return
    keys = counts_of_stub()
    sides = [s for s in ("off", "b7", "b31") if s in first]
    with open(
        os.path.join(out_dir, "reductions_%s.csv" % set_name), "w", newline=""
    ) as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            ["instance", "side", "same_hash_as_off", "same_counts_as_off"]
            + keys
        )
        for n in sorted(off):
            for s in sides:
                row = first[s].get(n)
                if row is None:
                    continue
                out.writerow(
                    [
                        n,
                        s,
                        int(row["hash"] == off[n]["hash"]),
                        int(row == off[n]),
                    ]
                    + [row[k] for k in keys]
                )
    table.add("=" * 100)
    table.add(
        "%s, node, measured (counts do not depend on the machine)."
        % SET_NAME[set_name]
    )
    for s in sides[1:]:
        rows = first[s]
        common = [n for n in rows if n in off]
        differ = [n for n in common if rows[n]["hash"] != off[n]["hash"]]
        table.add(
            "%s against off: %d instances, %d with another hash, %d with other sizes, %d with "
            "another count; rows %d -> %d, columns %d -> %d, nonzeros %d -> %d; rounds %d -> %d; "
            "fixed points %d -> %d; stopped calls %d -> %d; limited calls %d -> %d"
            % (
                s,
                len(common),
                len(differ),
                sum(
                    1
                    for n in common
                    if not same(rows[n], off[n], ["rows", "cols", "nnz"])
                ),
                sum(1 for n in common if rows[n] != off[n]),
                sum(off[n]["rows"] for n in common),
                sum(rows[n]["rows"] for n in common),
                sum(off[n]["cols"] for n in common),
                sum(rows[n]["cols"] for n in common),
                sum(off[n]["nnz"] for n in common),
                sum(rows[n]["nnz"] for n in common),
                sum(off[n]["rounds"] for n in common),
                sum(rows[n]["rounds"] for n in common),
                sum(off[n]["fixed_point"] for n in common),
                sum(rows[n]["fixed_point"] for n in common),
                sum(off[n]["calls_stopped"] for n in common),
                sum(rows[n]["calls_stopped"] for n in common),
                sum(off[n]["calls_limited"] for n in common),
                sum(rows[n]["calls_limited"] for n in common),
            )
        )
        for family in FAMILIES[:8]:
            table.add(
                "    %-16s calls %7d -> %7d   work %14d -> %14d (%s)   findings %10d -> %10d"
                % (
                    family,
                    sum(off[n][family + "_calls"] for n in common),
                    sum(rows[n][family + "_calls"] for n in common),
                    sum(off[n][family + "_work"] for n in common),
                    sum(rows[n][family + "_work"] for n in common),
                    ratio(
                        sum(rows[n][family + "_work"] for n in common),
                        sum(off[n][family + "_work"] for n in common),
                    ),
                    sum(off[n][family + "_findings"] for n in common),
                    sum(rows[n][family + "_findings"] for n in common),
                )
            )
        if s == "b31":
            other = first.get("b7", {})
            table.add(
                "    b31 against b7: %d of %d instances with another hash, %d with another count"
                % (
                    sum(
                        1
                        for n in common
                        if n in other and rows[n]["hash"] != other[n]["hash"]
                    ),
                    len(common),
                    sum(
                        1 for n in common if n in other and rows[n] != other[n]
                    ),
                )
            )
            continue
        for n in sorted(differ):
            a, b = off[n], rows[n]
            table.add(
                "  %s: rows %d -> %d, columns %d -> %d, nonzeros %d -> %d, rounds %d -> %d, fixed "
                "point %d -> %d, stopped calls %d -> %d, limited calls %d -> %d; findings of "
                "tightening %d -> %d, of propagation %d -> %d, of the row rules %d -> %d"
                % (
                    n,
                    a["rows"],
                    b["rows"],
                    a["cols"],
                    b["cols"],
                    a["nnz"],
                    b["nnz"],
                    a["rounds"],
                    b["rounds"],
                    a["fixed_point"],
                    b["fixed_point"],
                    a["calls_stopped"],
                    b["calls_stopped"],
                    a["calls_limited"],
                    b["calls_limited"],
                    a["tightening_findings"],
                    b["tightening_findings"],
                    a["propagation_findings"],
                    b["propagation_findings"],
                    a["row_rules_findings"],
                    b["row_rules_findings"],
                )
            )
            table.add(
                "      strength: "
                + strength_note(
                    os.path.join(
                        result_dir, "strength", set_name, "%s.0_7.json" % n
                    )
                )
            )
        changed = [
            n
            for n in common
            if rows[n]["hash"] == off[n]["hash"] and rows[n] != off[n]
        ]
        flags = [
            n
            for n in changed
            if not same(
                rows[n],
                off[n],
                ["rounds", "fixed_point", "calls_stopped", "calls_limited"],
            )
        ]
        table.add(
            "  equal hash and another count: %d instances; of them with other rounds, fixed-point "
            "flag, stopped or limited calls: %d%s"
            % (
                len(changed),
                len(flags),
                "".join(
                    " [%s rounds %d -> %d, fixed point %d -> %d, stopped %d -> %d, limited %d -> %d]"
                    % (
                        n,
                        off[n]["rounds"],
                        rows[n]["rounds"],
                        off[n]["fixed_point"],
                        rows[n]["fixed_point"],
                        off[n]["calls_stopped"],
                        rows[n]["calls_stopped"],
                        off[n]["calls_limited"],
                        rows[n]["calls_limited"],
                    )
                    for n in sorted(flags)
                ),
            )
        )


def undo_tables(result_dir, out_dir):
    """Write the tables of crush and postsolve seconds."""
    table = Table()
    table.add(
        "Crush and postsolve of one point next to the presolve (tools/gprs_undo_time, GPRS_BATCH "
        "unset). Seconds: the smallest over the passes and the five calls of a run. The first "
        "call of a run also pays for the pages of its output vector."
    )
    for set_name in ("bench240", "dev31", "large9"):
        path = os.path.join(result_dir, "undo", set_name + ".undo.jsonl")
        if not os.path.isfile(path):
            continue
        runs = defaultdict(list)
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "report" in r:
                    runs[r["instance"]].append(r)
        if not runs:
            continue
        records = [r for rs in runs.values() for r in rs]
        loads = [r["load"][0] for r in records]
        rows = []
        for n, rs in runs.items():
            rep = rs[0]["report"]
            row = {
                "instance": n,
                "nnz": rep["original"]["nnz"],
                "cols": rep["original"]["cols"],
                "reduced_cols": rep["reduced"]["cols"],
                "status": rep["status"],
                "passes": len(rs),
                "presolve": min(r["report"]["presolve_seconds"] for r in rs),
                "records": rep["records"]["all"],
                "saved_rows": rep["saved"]["rows"],
                "saved_entries": rep["saved"]["entries"],
                "stack_bytes": rep["stack_bytes"],
            }
            for k in (
                "fixed_col",
                "alias",
                "parallel_row",
                "row_addition",
                "defined",
                "interval",
                "forcing",
            ):
                row[k] = rep["records"][k]
            for point in ("synthetic", "solution 0"):
                tag = "synthetic" if point == "synthetic" else "solution"
                pts = [
                    p
                    for r in rs
                    for p in r["report"]["points"]
                    if p["point"] == point
                ]
                if not pts:
                    for k in (
                        "crush",
                        "crush_first",
                        "postsolve",
                        "postsolve_first",
                    ):
                        row["%s_%s" % (tag, k)] = None
                    continue
                row[tag + "_crush"] = min(p["crush_min"] for p in pts)
                row[tag + "_crush_first"] = min(p["crush_first"] for p in pts)
                row[tag + "_postsolve"] = min(p["postsolve_min"] for p in pts)
                row[tag + "_postsolve_first"] = min(
                    p["postsolve_first"] for p in pts
                )
                if tag == "solution":
                    row["solution_back_row_violation"] = pts[0][
                        "back_row_violation"
                    ]
                    row["solution_in_row_violation"] = pts[0][
                        "in_row_violation"
                    ]
                    row["solution_reduced_row_violation"] = pts[0][
                        "reduced_row_violation"
                    ]
            rows.append(row)
        rows.sort(key=lambda r: (r["nnz"], r["instance"]))
        keys = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(
            os.path.join(out_dir, "undo_%s.csv" % set_name), "w", newline=""
        ) as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(keys)
            for r in rows:
                out.writerow(
                    [
                        ""
                        if r.get(k) is None
                        else (
                            "%.9f" % r[k] if isinstance(r[k], float) else r[k]
                        )
                        for k in keys
                    ]
                )
        table.add("=" * 100)
        table.add(
            "%s (%d instances), node, measured: host %s, %s CPUs, load average (1 min) %.1f to "
            "%.1f, %s to %s"
            % (
                SET_NAME[set_name],
                len(rows),
                ", ".join(sorted({r["host"] for r in records})),
                "/".join(sorted({str(r["cpus"]) for r in records})),
                min(loads),
                max(loads),
                min(r["start"] for r in records),
                max(r["start"] for r in records),
            )
        )
        table.add(
            "%-12s %4s %10s %11s %11s %11s %11s %12s %14s %12s"
            % (
                "class",
                "n",
                "presolve",
                "crush",
                "postsolve",
                "crush sol",
                "postsol sol",
                "records",
                "saved entries",
                "stack MB",
            )
        )
        for _, _, name in CLASSES + [(0, 0, "all")]:
            group = [
                r
                for r in rows
                if name == "all" or size_class(r["nnz"]) == name
            ]
            if not group:
                continue
            with_solution = [
                r for r in group if r.get("solution_crush") is not None
            ]
            table.add(
                "%-12s %4d %10.4f %11.6f %11.6f %11.6f %11.6f %12d %14d %12.2f"
                % (
                    name,
                    len(group),
                    sum(r["presolve"] for r in group),
                    sum(r["synthetic_crush"] or 0 for r in group),
                    sum(r["synthetic_postsolve"] or 0 for r in group),
                    sum(r["solution_crush"] for r in with_solution),
                    sum(r["solution_postsolve"] for r in with_solution),
                    sum(r["records"] for r in group),
                    sum(r["saved_entries"] for r in group),
                    sum(r["stack_bytes"] for r in group) / 1e6,
                )
            )
        have = [r for r in rows if r.get("synthetic_postsolve") is not None]
        with_solution = [
            r for r in rows if r.get("solution_crush") is not None
        ]
        table.add(
            "instances with a point: %d synthetic, %d with a solution file (crush sol and postsol "
            "sol are sums over those)" % (len(have), len(with_solution))
        )
        share = sorted(
            (
                (r["synthetic_postsolve"] + r["synthetic_crush"])
                / r["presolve"],
                r,
            )
            for r in have
            if r["presolve"] > 0
        )
        if share:
            table.add(
                "crush + postsolve of the synthetic point over the presolve seconds: median %.4f, "
                "largest %.4f (%s)"
                % (
                    statistics.median(s for s, _ in share),
                    share[-1][0],
                    share[-1][1]["instance"],
                )
            )
        if with_solution:
            worst = max(
                r["solution_back_row_violation"] for r in with_solution
            )
            table.add(
                "solutions: largest row violation of the postsolved point %.3g (of the point as "
                "read %.3g)"
                % (
                    worst,
                    max(r["solution_in_row_violation"] for r in with_solution),
                )
            )
        table.add(
            "the ten instances with the largest postsolve seconds (synthetic point):"
        )
        table.add(
            "  %-26s %11s %10s %11s %11s %11s %11s %10s %12s"
            % (
                "instance",
                "nnz",
                "presolve",
                "crush",
                "postsolve",
                "crush sol",
                "postsol sol",
                "records",
                "saved entr.",
            )
        )
        for r in sorted(have, key=lambda r: -r["synthetic_postsolve"])[:10]:
            table.add(
                "  %-26s %11d %10.4f %11.6f %11.6f %11s %11s %10d %12d"
                % (
                    r["instance"],
                    r["nnz"],
                    r["presolve"],
                    r["synthetic_crush"],
                    r["synthetic_postsolve"],
                    "%.6f" % r["solution_crush"]
                    if r.get("solution_crush") is not None
                    else "-",
                    "%.6f" % r["solution_postsolve"]
                    if r.get("solution_postsolve") is not None
                    else "-",
                    r["records"],
                    r["saved_entries"],
                )
            )
    table.write(os.path.join(out_dir, "undo_tables.txt"))


def strength_files(result_dir, out_dir):
    """Write one line per strength file and copy the files of differing models."""
    for directory in sorted(
        glob.glob(os.path.join(result_dir, "strength", "*"))
    ):
        set_name = os.path.basename(directory)
        rows = []
        for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
            with open(path) as f:
                j = json.load(f)
            row = {
                "instance": j["instance"],
                "a": j["a"]["mode"],
                "b": j["b"]["mode"],
                "same_hash": int(j["same_hash"]),
                "compared": int(j["compared"]),
                "a_status": j["a"]["status"],
                "b_status": j["b"]["status"],
            }
            for side in ("a", "b"):
                for key in ("rows", "cols", "nnz", "rounds", "fixed_point"):
                    row["%s_%s" % (side, key)] = j[side][key]
            if j["compared"]:
                c, r = j["columns"], j["rows"]
                row.update(
                    {
                        "cols_both": c["both"],
                        "cols_only_a": c["only_a"],
                        "cols_only_b": c["only_b"],
                        "lower_a_tighter": c["lower"]["a_tighter"],
                        "lower_b_tighter": c["lower"]["b_tighter"],
                        "upper_a_tighter": c["upper"]["a_tighter"],
                        "upper_b_tighter": c["upper"]["b_tighter"],
                        "bounds_equal_other_bits": c["lower"][
                            "equal_other_bits"
                        ]
                        + c["upper"]["equal_other_bits"],
                        "cost_differs": c["cost_differs"],
                        "rows_both": r["both"],
                        "rows_only_a": r["only_a"],
                        "rows_only_b": r["only_b"],
                        "rows_same_entries": r["same_entries"],
                        "rows_proportional": r["proportional"],
                        "rows_other_coefficients": r["other_coefficients"],
                        "rows_other_columns": r["other_columns"],
                        "entries_smaller_in_a": r["entries_smaller_in_a"],
                        "entries_smaller_in_b": r["entries_smaller_in_b"],
                        "sides_a_tighter": r["lower"]["a_tighter"]
                        + r["upper"]["a_tighter"],
                        "sides_b_tighter": r["lower"]["b_tighter"]
                        + r["upper"]["b_tighter"],
                        "only_a_rows_redundant_in_b": j[
                            "rows_only_a_in_box_of_b"
                        ]["redundant"],
                        "only_a_rows_not_redundant_in_b": j[
                            "rows_only_a_in_box_of_b"
                        ]["not_redundant"],
                        "only_a_rows_not_tested": j["rows_only_a_in_box_of_b"][
                            "not_tested"
                        ],
                        "only_b_rows_redundant_in_a": j[
                            "rows_only_b_in_box_of_a"
                        ]["redundant"],
                        "only_b_rows_not_redundant_in_a": j[
                            "rows_only_b_in_box_of_a"
                        ]["not_redundant"],
                        "only_b_rows_not_tested": j["rows_only_b_in_box_of_a"][
                            "not_tested"
                        ],
                    }
                )
            rows.append(row)
            if not j["same_hash"]:
                target = os.path.join(out_dir, "strength", set_name)
                os.makedirs(target, exist_ok=True)
                with open(
                    os.path.join(target, os.path.basename(path)), "w"
                ) as f:
                    json.dump(j, f, indent=1)
                    f.write("\n")
        if not rows:
            continue
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with open(
            os.path.join(out_dir, "strength_%s.csv" % set_name),
            "w",
            newline="",
        ) as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(keys)
            for row in rows:
                out.writerow([row.get(k, "") for k in keys])


def main():
    """Write every table."""
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    result_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    times = Table()
    times.add(
        "Timed runs of milestone M0, task prototype-node (tools/m0_pn_time.py). Sides: base = the "
        "release build of the project branch (build/s1c_m1sw); off = the prototype branch, "
        "GPRS_BATCH unset; b7 = GPRS_BATCH=7 (batch rounds of the row rules and of propagation, "
        "ascending lists); b31 = with amendments AM-1 and AM-2; s0, s7 = the build of the task "
        "prototype at 7b0660504 (batch rounds in source files of their own), GPRS_BATCH unset and "
        "7. One process at a time, alternating passes, the order of the sides turning with every "
        "pass. Every figure is measured on the node named with its set; seconds of another "
        "machine are not used. CPUs: the container has 28; the first records of the "
        "240 name 224, the count of the machine (tools/m0_pn_time.py stored that until "
        "its commit 524828b55)."
    )
    checks = Table()
    checks.add(
        "H. Results of the timed runs against the stored runs of the project branch and against each other."
    )
    reduce_table = Table()
    reduce_table.add(
        "Reductions of the batch positions against the position off (GPRS_BATCH unset), from the "
        "first pass of the timed runs. A strength note compares the two reduced models through "
        "the original indices (tools/gprs_strength.cpp): 'today' is the position off, 'batch' is "
        "GPRS_BATCH=7."
    )
    for set_name in SETS:
        runs = load_runs(
            os.path.join(result_dir, "time", set_name + ".runs.jsonl")
        )
        if not runs:
            continue
        # Every part per run on the small sets; on the 240 the total only (the smallest
        # seconds of every part are in the instance file).
        write_runs_csv(
            os.path.join(out_dir, "time_%s_runs.csv" % set_name),
            runs,
            PARTS[:1] if set_name.startswith("bench240") else PARTS,
        )
        first = hash_check(set_name, runs, checks)
        time_tables(set_name, runs, times, out_dir)
        reductions(set_name, first, reduce_table, result_dir, out_dir)
    times.add("=" * 100)
    times.lines += checks.lines
    times.write(os.path.join(out_dir, "time_tables.txt"))
    reduce_table.write(os.path.join(out_dir, "reductions_tables.txt"))
    undo_tables(result_dir, out_dir)
    strength_files(result_dir, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
