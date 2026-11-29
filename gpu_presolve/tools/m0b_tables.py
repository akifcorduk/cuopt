# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of the timing run of the complete scratch batch engine (branch m0b/batch-time).

Reads the compact tables that tools/m0b_time.py and tools/m0b_cap.py write
beside their records (time/<set>.runs.csv, check/<set>.runs.csv,
cap/{probe,sweep,time}.runs.csv, each also as .csv.gz, and cap/strength.jsonl)
and the stored runs of the project tree, and writes into the output directory:

    time_<set>_instances.csv   one line per instance: the smallest seconds of every side
                               (total and every part), HiGHS beside them
    time_tables.txt            questions 1, 2, 3 and 7: seconds per size class, per pass,
                               per part, the instances against HiGHS
    reductions_<set>.csv       status, sizes, hash, fixed point, stopped and limited calls of
                               every engine side, the HiGHS sizes beside them
    reductions_tables.txt      questions 4 and 5
    cap_instances.csv, cap_sweep*.csv, cap_tables.txt    question 6

    m0b_tables.py <result dir> <out dir> [--stored <project dir with the stored runs>]

Seconds are those of the node and the load that the tables name. The smallest
over the passes is taken per instance, side and part; a sum over instances is
a sum of those minima. Size classes are by the nonzeros of the input model.
"""

import argparse
import csv
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SETS = ["bench240", "dev31", "large9", "status4", "bench240m", "dev31m", "large9m"]
SET_NAME = {
    "bench240": "the 240",
    "dev31": "the 31",
    "large9": "the nine",
    "status4": "the four status instances",
    "bench240m": "the 240, second series (mode 239 taken apart)",
    "dev31m": "the 31, second series (mode 239 taken apart)",
    "large9m": "the nine, second series (mode 239 taken apart)",
}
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
PARTS = ["seconds"] + ["s_" + p for p in OUTSIDE + FAMILIES]
ENGINE = ["P", "O", "B", "T", "B7", "F232", "F15", "F224"]
HIGHS = ["H1", "HA", "HS", "HSL"]
CLASSES = [
    (0, 5e4, "below 5e4"),
    (5e4, 1e5, "5e4 to 1e5"),
    (1e5, 2e5, "1e5 to 2e5"),
    (2e5, 1e6, "2e5 to 1e6"),
    (1e6, 1e7, "1e6 to 1e7"),
    (1e7, float("inf"), "from 1e7"),
]
STORED_ENGINE = {
    "P": {
        "bench240": "results/bench240/s1c_m1sw/release_all/summary.json",
        "dev31": "results/stage1/host/s1c_m1sw/release_dev/summary.json",
        "large9": "results/stage1/host/s1c_m1sw/release_large/summary.json",
        "status4": "results/stage1/host/s1c_m1sw/assert_status/summary.json",
    },
    "T": {
        "bench240": "results/bench240/s1c_m2c/release_all/summary.json",
        "dev31": "results/stage1/host/s1c_m2c/release_dev/summary.json",
        "large9": "results/stage1/host/s1c_m2c/release_large/summary.json",
        "status4": "results/stage1/host/s1c_m2c/assert_status/summary.json",
    },
}
STORED_HA = {
    "bench240": "results/bench240/highs_cheap_all/summary.json",
    "dev31": "results/stage1c/refs/cheap_dev/summary.json",
    "large9": "results/stage1c/refs/cheap_large/summary.json",
}
MAC_PROBE = "results/gpu_s1_m0/probe-families/mac/runs.csv"


def size_class(nnz):
    """Return the name of the size class of a model."""
    for low, high, name in CLASSES:
        if low <= nnz < high:
            return name
    return CLASSES[-1][2]


def read_table(path):
    """Return the lines of a compact table (.csv or .csv.gz), or []."""
    for candidate, opener in ((path, open), (str(path) + ".gz", gzip.open)):
        if os.path.isfile(candidate):
            with opener(candidate, "rt") as f:
                return list(csv.DictReader(f))
    return []


class Table:
    """Lines of text."""

    def __init__(self):
        self.lines = []

    def add(self, text=""):
        """Add a line."""
        self.lines.append(text)

    def write(self, path):
        """Write the lines."""
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")


def ratio(a, b):
    """Return a over b as text."""
    return "%.3f" % (a / b) if b > 0 else "-"


def load_set(root, kind, set_name):
    """Return {instance: {side: [line, ...]}} of a set."""
    runs = defaultdict(lambda: defaultdict(list))
    for row in read_table(Path(root) / kind / (set_name + ".runs.csv")):
        runs[row["instance"]][row["side"]].append(row)
    return runs


def engine_minima(runs):
    """Return {instance: {side: {part: smallest seconds, by_pass, passes, nnz0}}}."""
    out = {}
    for instance, sides in runs.items():
        slot = {}
        for side in ENGINE:
            rows = [r for r in sides.get(side, []) if r["seconds"]]
            if not rows:
                continue
            best = {p: min(float(r[p] or 0.0) for r in rows) for p in PARTS}
            best["by_pass"] = {int(r["pass"]): float(r["seconds"]) for r in rows}
            best["passes"] = len(rows)
            best["nnz0"] = int(rows[0]["nnz0"])
            best["hashes"] = sorted({r["hash"] for r in rows})
            best["row"] = rows[0]
            slot[side] = best
        out[instance] = slot
    return out


def highs_minima(runs):
    """Return {instance: {side: {...}}} of the HiGHS sides."""
    out = {}
    for instance, sides in runs.items():
        slot = {}
        for side in HIGHS:
            rows = [r for r in sides.get(side, []) if r["presolve_seconds"]]
            if not rows:
                continue
            done = [r for r in rows if r["reached_time_limit"] != "1"]
            use = done or rows
            core = [float(r["core_seconds"]) for r in use if r["core_seconds"]]
            presolve = min(float(r["presolve_seconds"]) for r in use)
            slot[side] = {
                "core": min(core) if core else presolve,
                "presolve": presolve,
                "read": min(float(r["read_seconds"]) for r in use if r["read_seconds"]),
                "limit": not done,
                "time_limit": use[0]["time_limit"],
                "passes": len(rows),
                "by_pass": {
                    int(r["pass"]): float(r["core_seconds"] or r["presolve_seconds"])
                    for r in rows
                },
                "status": use[0]["status"],
                "rows": int(use[0]["rows"]) if use[0]["rows"] else None,
                "cols": int(use[0]["cols"]) if use[0]["cols"] else None,
                "nnz": int(use[0]["nnz"]) if use[0]["nnz"] else None,
                "sizes": sorted({(r["rows"], r["cols"], r["nnz"]) for r in use}),
            }
        out[instance] = slot
    return out


def machine_line(runs):
    """Return what the lines say about the passes: count, load range, start and end."""
    rows = [r for sides in runs.values() for rs in sides.values() for r in rs]
    if not rows:
        return "no runs"
    loads = [float(r["load1"]) for r in rows if r["load1"]]
    errors = [r for r in rows if r["error"]]
    return "%d runs (%d with an error), 1-minute load %.2f to %.2f, %s to %s" % (
        len(rows),
        len(errors),
        min(loads),
        max(loads),
        min(r["start"] for r in rows),
        max(r["start"] for r in rows),
    )


def class_rows(names, nnz):
    """Return [(class name, instances)] of the classes that have instances, and all."""
    out = []
    for _, _, name in CLASSES:
        members = [n for n in names if size_class(nnz[n]) == name]
        if members:
            out.append((name, members))
    out.append(("all", list(names)))
    large = [n for n in names if nnz[n] >= 1e6]
    if large and len(large) != len(names):
        out.append(("from 1e6", large))
    return out


def pair_table(table, title, minima, names, nnz, a, b):
    """Side a over side b: class sums, the ratio per pass, counts above the lines, the largest."""
    both = [n for n in names if a in minima[n] and b in minima[n]]
    if not both:
        return
    table.add("")
    table.add("%s. %s over %s: sums of the smallest seconds per size class." % (title, a, b))
    passes = sorted(
        set.intersection(
            *[set(minima[n][a]["by_pass"]) & set(minima[n][b]["by_pass"]) for n in both]
        )
    )
    table.add(
        "  %-12s %5s %11s %11s %7s   %s"
        % ("class", "n", b, a, "ratio", "ratio of the sums of each pass: smallest to largest")
    )
    for name, members in class_rows(both, nnz):
        sa = sum(minima[n][a]["seconds"] for n in members)
        sb = sum(minima[n][b]["seconds"] for n in members)
        values = [
            sum(minima[n][a]["by_pass"][p] for n in members)
            / sum(minima[n][b]["by_pass"][p] for n in members)
            for p in passes
        ]
        table.add(
            "  %-12s %5d %11.4f %11.4f %7s   %s"
            % (
                name,
                len(members),
                sb,
                sa,
                ratio(sa, sb),
                "%.3f to %.3f" % (min(values), max(values)) if values else "-",
            )
        )
    per_pass = []
    for p in passes:
        sa = sum(minima[n][a]["by_pass"][p] for n in both)
        sb = sum(minima[n][b]["by_pass"][p] for n in both)
        per_pass.append((p, sb, sa))
    if per_pass:
        values = [sa / sb for _, sb, sa in per_pass]
        table.add(
            "  per pass (sums of the seconds of that pass): "
            + ", ".join("pass %d %.3f" % (p, sa / sb) for p, sb, sa in per_pass)
            + "; spread %.3f to %.3f" % (min(values), max(values))
        )
        large = [n for n in both if nnz[n] >= 1e6]
        if large and len(large) != len(both):
            values = [
                sum(minima[n][a]["by_pass"][p] for n in large)
                / sum(minima[n][b]["by_pass"][p] for n in large)
                for p in passes
            ]
            table.add(
                "  per pass from 1e6 nonzeros: "
                + ", ".join("%.3f" % v for v in values)
            )
    timed = [n for n in both if minima[n][b]["seconds"] >= 0.010]
    ratios = sorted(
        ((minima[n][a]["seconds"] / minima[n][b]["seconds"], n) for n in timed), reverse=True
    )
    table.add(
        "  instances of at least 10 ms in %s: %d; above 1.10: %d, above 1.25: %d, above 1.5: %d, "
        "above 2: %d; below 0.9: %d"
        % (
            b,
            len(timed),
            sum(1 for r, _ in ratios if r > 1.10),
            sum(1 for r, _ in ratios if r > 1.25),
            sum(1 for r, _ in ratios if r > 1.5),
            sum(1 for r, _ in ratios if r > 2.0),
            sum(1 for r, _ in ratios if r < 0.9),
        )
    )
    table.add("  the ten largest ratios (instances of at least 10 ms):")
    table.add("    %-28s %10s %10s %10s %7s" % ("instance", "nnz", b, a, "ratio"))
    for r, n in ratios[:10]:
        table.add(
            "    %-28s %10d %10.4f %10.4f %7.3f"
            % (n, nnz[n], minima[n][b]["seconds"], minima[n][a]["seconds"], r)
        )


def parts_table(table, title, minima, names, sides, pairs):
    """Sums of the smallest seconds per part of every side, and differences of pairs."""
    names = [n for n in names if all(s in minima[n] for s in sides)]
    if not names:
        return
    table.add("")
    table.add(
        "%s. Seconds per part (sum over %d instances of the smallest seconds of the part; the "
        "parts of an instance can come from different passes, so they do not add up to its "
        "total exactly)." % (title, len(names))
    )
    head = "  %-16s" % "part" + "".join("%10s" % s for s in sides)
    head += "".join("%12s" % ("%s-%s" % p) for p in pairs)
    head += "".join("%9s" % ("%s/%s" % p) for p in pairs)
    table.add(head)
    for part in PARTS:
        sums = {s: sum(minima[n][s][part] for n in names) for s in sides}
        line = "  %-16s" % ("total" if part == "seconds" else part[2:])
        line += "".join("%10.4f" % sums[s] for s in sides)
        line += "".join("%12.4f" % (sums[a] - sums[b]) for a, b in pairs)
        line += "".join("%9s" % ratio(sums[a], sums[b]) for a, b in pairs)
        table.add(line)


def highs_tables(table, set_name, minima, highs, names, nnz):
    """Question 3: the engine sides against HiGHS."""
    sides = [s for s in ("P", "O", "B", "T", "B7", "F232") if any(s in minima[n] for n in names)]
    for h, label in (
        ("H1", "the HiGHS Stage 1 reference (build diag2, switch set of the time rule)"),
        ("HA", "HiGHS with all its cheap rules (build diag2, switch set of highs_cheap_all)"),
        ("HS", "stock HiGHS, its whole presolve, with a time limit of 240 s (reading included)"),
        ("HSL", "stock HiGHS, its whole presolve, with a time limit of 3600 s"),
    ):
        have = [n for n in names if h in highs.get(n, {})]
        if not have:
            continue
        limited = [n for n in have if highs[n][h]["limit"]]
        table.add("")
        table.add(
            "T3 %s, %s. Against %s; HiGHS seconds are its core seconds (the presolve itself), "
            "the smallest of its runs in the same passes. %d instances, %d to %d runs each; %d "
            "reached the time limit of HiGHS in every run%s."
            % (
                h,
                SET_NAME[set_name],
                label,
                len(have),
                min(highs[n][h]["passes"] for n in have),
                max(highs[n][h]["passes"] for n in have),
                len(limited),
                " (%s): HiGHS takes at least that long" % ", ".join(limited) if limited else "",
            )
        )
        passes = sorted(set.intersection(*[set(highs[n][h]["by_pass"]) for n in have]))
        if len(passes) > 1:
            sums = [sum(highs[n][h]["by_pass"][p] for n in have) for p in passes]
            table.add(
                "  %s seconds per pass (sum): %s" % (h, ", ".join("%.2f" % v for v in sums))
            )
        table.add(
            "  %-12s %5s %10s" % ("class", "n", h)
            + "".join("%10s %7s" % (s, "/" + h) for s in sides)
        )
        for name, members in class_rows(have, nnz):
            sh = sum(highs[n][h]["core"] for n in members)
            line = "  %-12s %5d %10.3f" % (name, len(members), sh)
            for s in sides:
                use = [n for n in members if s in minima[n]]
                if len(use) != len(members):
                    line += "%10s %7s" % ("-", "-")
                    continue
                se = sum(minima[n][s]["seconds"] for n in use)
                line += "%10.3f %7s" % (se, ratio(se, sh))
            table.add(line)
        large = [n for n in have if nnz[n] >= 1e6]
        if large:
            table.add("  from 1e6 nonzeros (%d instances): the largest engine seconds over %s seconds" % (len(large), h))
            for s in sides:
                rs = sorted(
                    (
                        (minima[n][s]["seconds"] / highs[n][h]["core"], n)
                        for n in large
                        if s in minima[n] and highs[n][h]["core"] > 0
                    ),
                    reverse=True,
                )
                if not rs:
                    continue
                slow = [(r, n) for r, n in rs if r >= 1.0]
                table.add(
                    "    %-5s largest %.3f (%s), then %s; not faster than %s: %d%s"
                    % (
                        s,
                        rs[0][0],
                        rs[0][1],
                        ", ".join("%.3f (%s)" % x for x in rs[1:4]),
                        h,
                        len(slow),
                        " (%s)" % ", ".join("%s %.3f" % (n, r) for r, n in slow) if slow else "",
                    )
                )
        small = [n for n in have if nnz[n] < 1e6]
        if small and h == "H1":
            table.add(
                "  below 1e6 nonzeros (%d instances): the instances above the allowance "
                "1.2 t(H1) + 0.02 s, per side" % len(small)
            )
            for s in sides:
                over = sorted(
                    (
                        (
                            minima[n][s]["seconds"] / (1.2 * highs[n][h]["core"] + 0.02),
                            n,
                        )
                        for n in small
                        if s in minima[n]
                    ),
                    reverse=True,
                )
                above = [(r, n) for r, n in over if r > 1.0]
                table.add(
                    "    %-5s above the allowance: %d%s; largest share of the allowance %.3f (%s)"
                    % (
                        s,
                        len(above),
                        "".join(
                            "\n          %-24s nnz %8d  %s %.4f s, H1 %.4f s, %.2f times H1, %.2f of the allowance"
                            % (
                                n,
                                nnz[n],
                                s,
                                minima[n][s]["seconds"],
                                highs[n][h]["core"],
                                minima[n][s]["seconds"] / highs[n][h]["core"],
                                r,
                            )
                            for r, n in above
                        ),
                        over[0][0] if over else 0.0,
                        over[0][1] if over else "-",
                    )
                )
        if small and h in ("H1", "HA"):
            for s in sides:
                slow = sorted(
                    (
                        (minima[n][s]["seconds"] / highs[n][h]["core"], n)
                        for n in small
                        if s in minima[n]
                        and highs[n][h]["core"] > 0
                        and minima[n][s]["seconds"] >= highs[n][h]["core"]
                    ),
                    reverse=True,
                )
                table.add(
                    "    %-5s below 1e6, not faster than %s: %d%s"
                    % (
                        s,
                        h,
                        len(slow),
                        " (%s)" % ", ".join("%s %.2f" % (n, r) for r, n in slow[:12])
                        if slow
                        else "",
                    )
                )
        if h in ("HS", "HSL") or set_name == "large9":
            table.add("  per instance:")
            table.add(
                "    %-24s %10s %10s %6s" % ("instance", "nnz", h, "limit")
                + "".join("%9s %6s" % (s, "/" + h) for s in sides)
            )
            for n in have:
                line = "    %-24s %10d %10.3f %6s" % (
                    n,
                    nnz[n],
                    highs[n][h]["core"],
                    "yes" if highs[n][h]["limit"] else "no",
                )
                for s in sides:
                    if s in minima[n]:
                        line += "%9.3f %6s" % (
                            minima[n][s]["seconds"],
                            ratio(minima[n][s]["seconds"], highs[n][h]["core"]),
                        )
                    else:
                        line += "%9s %6s" % ("-", "-")
                table.add(line)


def write_instances_csv(path, minima, highs, names, nnz):
    """One line per instance: the smallest seconds of every side and part."""
    sides = [s for s in ENGINE if any(s in minima[n] for n in names)]
    hsides = [h for h in HIGHS if any(h in highs.get(n, {}) for n in names)]
    head = ["instance", "nnz", "class"]
    for s in sides:
        head += ["%s_passes" % s] + [
            "%s_%s" % (s, "total" if p == "seconds" else p[2:]) for p in PARTS
        ]
    for h in hsides:
        head += [
            "%s_core" % h,
            "%s_presolve" % h,
            "%s_read" % h,
            "%s_passes" % h,
            "%s_limit" % h,
            "%s_rows" % h,
            "%s_cols" % h,
            "%s_nnz" % h,
        ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for n in names:
            row = [n, nnz[n], size_class(nnz[n])]
            for s in sides:
                m = minima[n].get(s)
                row += (
                    [m["passes"]] + ["%.6f" % m[p] for p in PARTS]
                    if m
                    else [""] * (1 + len(PARTS))
                )
            for h in hsides:
                m = highs.get(n, {}).get(h)
                row += (
                    [
                        "%.6f" % m["core"],
                        "%.6f" % m["presolve"],
                        "%.3f" % m["read"],
                        m["passes"],
                        int(m["limit"]),
                        m["rows"],
                        m["cols"],
                        m["nnz"],
                    ]
                    if m
                    else [""] * 8
                )
            w.writerow(row)


def time_tables(root, out_dir, table):
    """Questions 1, 2, 3 and 7."""
    for set_name in SETS:
        runs = load_set(root, "time", set_name)
        if not runs:
            continue
        minima = engine_minima(runs)
        highs = highs_minima(runs)
        names = [n for n in runs if minima.get(n)]
        nnz = {n: next(iter(minima[n].values()))["nnz0"] for n in names}
        names.sort(key=lambda n: nnz[n])
        table.add("")
        table.add("=" * 100)
        table.add("%s: %d instances. %s" % (SET_NAME[set_name], len(names), machine_line(runs)))
        sides = [s for s in ENGINE if any(s in minima[n] for n in names)]
        table.add(
            "  passes per side: "
            + ", ".join(
                "%s %d to %d"
                % (
                    s,
                    min(minima[n][s]["passes"] for n in names if s in minima[n]),
                    max(minima[n][s]["passes"] for n in names if s in minima[n]),
                )
                for s in sides
            )
            + "; "
            + ", ".join(
                "%s %d to %d"
                % (
                    h,
                    min(highs[n][h]["passes"] for n in names if h in highs[n]),
                    max(highs[n][h]["passes"] for n in names if h in highs[n]),
                )
                for h in HIGHS
                if any(h in highs[n] for n in names)
            )
        )
        unstable = [
            (n, s) for n in names for s in sides if s in minima[n] and len(minima[n][s]["hashes"]) > 1
        ]
        table.add(
            "  the hash of every side is the same in every pass: %s"
            % ("yes" if not unstable else "NO: %s" % unstable[:10])
        )
        loads = defaultdict(list)
        for sides_of in runs.values():
            for rs in sides_of.values():
                for r in rs:
                    if r["load1"]:
                        loads[int(r["pass"])].append(float(r["load1"]))
        table.add(
            "  1-minute load per pass: "
            + ", ".join(
                "pass %d %.2f to %.2f" % (p, min(v), max(v)) for p, v in sorted(loads.items())
            )
        )
        table.add("")
        table.add("  %-12s %5s" % ("class", "n") + "".join("%11s" % s for s in sides))
        for name, members in class_rows(names, nnz):
            line = "  %-12s %5d" % (name, len(members))
            for s in sides:
                if all(s in minima[n] for n in members):
                    line += "%11.4f" % sum(minima[n][s]["seconds"] for n in members)
                else:
                    line += "%11s" % "-"
            table.add(line)
        if set_name == "bench240m":
            mac = mac_runs()
            for side, label in (("F15", "all4"), ("F224", "batch_rp"), ("B", "all_batch")):
                ref = mac.get(label, {})
                both = [n for n in names if side in minima[n] and n in ref]
                same = [n for n in both if key_of(minima[n][side]["row"]) == ref[n]]
                table.add(
                    "  %s on this node against the Mac run of M0 (%s, label %s): %d of %d "
                    "instances with equal status, sizes and hash"
                    % (side, MAC_PROBE, label, len(same), len(both))
                )
        if set_name.endswith("m"):
            for a, b in (("F15", "O"), ("F224", "O"), ("B", "O"), ("B", "F224"), ("O", "P"), ("B", "P")):
                pair_table(
                    table, "T8 %s" % SET_NAME[set_name], minima, names, nnz, a, b
                )
            apart = [s for s in ("P", "O", "F15", "F224", "B") if s in sides]
            parts_table(
                table,
                "T8 %s" % SET_NAME[set_name],
                minima,
                names,
                apart,
                [("F15", "O"), ("F224", "O"), ("B", "O")],
            )
            large = [n for n in names if nnz[n] >= 1e6]
            if large and len(large) != len(names):
                parts_table(
                    table,
                    "T8 %s, from 1e6 nonzeros" % SET_NAME[set_name],
                    minima,
                    large,
                    apart,
                    [("F15", "O"), ("F224", "O"), ("B", "O")],
                )
            write_instances_csv(
                os.path.join(out_dir, "time_%s_instances.csv" % set_name),
                minima,
                highs,
                names,
                nnz,
            )
            continue
        pair_table(table, "T1a %s" % SET_NAME[set_name], minima, names, nnz, "B", "P")
        pair_table(table, "T1b %s" % SET_NAME[set_name], minima, names, nnz, "B", "O")
        pair_table(table, "T1c %s" % SET_NAME[set_name], minima, names, nnz, "O", "P")
        pair_table(table, "T2 %s" % SET_NAME[set_name], minima, names, nnz, "T", "P")
        if "B7" in sides:
            pair_table(table, "T7a %s" % SET_NAME[set_name], minima, names, nnz, "B7", "P")
            pair_table(table, "T7b %s" % SET_NAME[set_name], minima, names, nnz, "F232", "P")
            pair_table(table, "T7c %s" % SET_NAME[set_name], minima, names, nnz, "F232", "O")
            pair_table(table, "T7d %s" % SET_NAME[set_name], minima, names, nnz, "B7", "F232")
        four = [s for s in ("P", "O", "B", "T") if s in sides]
        parts_table(
            table,
            "T1d %s" % SET_NAME[set_name],
            minima,
            names,
            four,
            [("B", "O"), ("B", "P"), ("T", "P")],
        )
        large = [n for n in names if nnz[n] >= 1e6]
        if large and len(large) != len(names):
            parts_table(
                table,
                "T1e %s, from 1e6 nonzeros" % SET_NAME[set_name],
                minima,
                large,
                four,
                [("B", "O"), ("B", "P"), ("T", "P")],
            )
            parts_table(
                table,
                "T1f %s, below 1e5 nonzeros" % SET_NAME[set_name],
                minima,
                [n for n in names if nnz[n] < 1e5],
                four,
                [("B", "O"), ("B", "P"), ("T", "P")],
            )
        if "B7" in sides:
            parts_table(
                table,
                "T7e %s" % SET_NAME[set_name],
                minima,
                names,
                ["P", "O", "B7", "F232", "B"],
                [("B7", "P"), ("F232", "O"), ("B7", "F232")],
            )
            table.add("")
            table.add("T7f. Per instance: smallest seconds and ratios.")
            table.add(
                "  %-24s %10s" % ("instance", "nnz")
                + "".join("%9s" % s for s in sides)
                + "%8s%8s%8s%8s%8s" % ("B/P", "B/O", "T/P", "B7/P", "F232/O")
            )
            for n in names:
                m = minima[n]
                line = "  %-24s %10d" % (n, nnz[n]) + "".join(
                    "%9.3f" % m[s]["seconds"] if s in m else "%9s" % "-" for s in sides
                )
                for a, b in (("B", "P"), ("B", "O"), ("T", "P"), ("B7", "P"), ("F232", "O")):
                    line += "%8s" % (
                        ratio(m[a]["seconds"], m[b]["seconds"]) if a in m and b in m else "-"
                    )
                table.add(line)
        highs_tables(table, set_name, minima, highs, names, nnz)
        write_instances_csv(
            os.path.join(out_dir, "time_%s_instances.csv" % set_name), minima, highs, names, nnz
        )


def key_of(row):
    """Return status, sizes and hash of a line."""
    return (row["status"], int(row["rows"]), int(row["cols"]), int(row["nnz"]), row["hash"])


def load_stored_engine(stored, rel):
    """Return {instance: (status, rows, cols, nnz, hash)} of a stored engine run."""
    path = Path(stored) / rel
    out = {}
    if path.is_file():
        with open(path) as f:
            for row in json.load(f)["instances"]:
                red = row.get("reduced") or {}
                if "hash" in row:
                    out[row["name"]] = (
                        row["status"],
                        red.get("rows"),
                        red.get("cols"),
                        red.get("nnz"),
                        row["hash"],
                    )
    return out


def load_stored_highs(stored, rel):
    """Return {instance: (rows, cols, nnz, reached limit)} of a stored HiGHS run."""
    path = Path(stored) / rel
    out = {}
    if path.is_file():
        with open(path) as f:
            for row in json.load(f)["instances"]:
                out[row["name"]] = (
                    row.get("rows_after"),
                    row.get("cols_after"),
                    row.get("nnz_after"),
                    bool(row.get("reached_time_limit")),
                )
    return out


def mac_runs():
    """Return {label: {instance: (status, rows, cols, nnz, hash)}} of the Mac run of M0."""
    mac = defaultdict(dict)
    mac_path = PROJECT_DIR / MAC_PROBE
    if mac_path.is_file():
        with open(mac_path) as f:
            for row in csv.DictReader(f):
                if row["set"] == "b240" and row["kind"] == "default":
                    mac[row["label"]][row["instance"]] = (
                        row["status"],
                        int(row["rows"]),
                        int(row["cols"]),
                        int(row["nnz"]),
                        row["hash"],
                    )
    return mac


def reductions(root, out_dir, stored, table):
    """Questions 4 and 5."""
    mac = mac_runs()
    large_rows = []
    for set_name in SETS:
        check = load_set(root, "check", set_name)
        timed = load_set(root, "time", set_name)
        if not check:
            continue
        first = {}
        for n, sides in check.items():
            first[n] = {s: rs[-1] for s, rs in sides.items() if rs[-1]["hash"]}
        names = sorted(first, key=lambda n: int(next(iter(first[n].values()))["nnz0"]))
        nnz = {n: int(next(iter(first[n].values()))["nnz0"]) for n in names}
        sides = [s for s in ENGINE + ["BA"] if any(s in first[n] for n in names)]
        errors = [
            (n, s, rs[-1]["error"]) for n, ss in check.items() for s, rs in ss.items() if rs[-1]["error"]
        ]
        table.add("")
        table.add("=" * 100)
        table.add(
            "%s: %d instances, untimed check pass (%s). Sides: %s. Runs with an error: %d%s"
            % (
                SET_NAME[set_name],
                len(names),
                machine_line(check),
                " ".join(sides),
                len(errors),
                " %s" % errors[:5] if errors else "",
            )
        )
        # The timed passes give the same results as the check pass.
        if timed:
            off = []
            for n, ss in timed.items():
                for s, rs in ss.items():
                    if s in first.get(n, {}):
                        for r in rs:
                            if r["hash"] and key_of(r) != key_of(first[n][s]):
                                off.append((n, s, r["pass"]))
            table.add(
                "  every timed run gives the status, sizes and hash of the check pass: %s"
                % ("yes" if not off else "NO: %s" % off[:10])
            )

        def compare(a, b, label, detail=True):
            both = [n for n in names if a in first[n] and b in first[n]]
            if not both:
                return
            ka = {n: key_of(first[n][a]) for n in both}
            kb = {n: key_of(first[n][b]) for n in both}
            differ = [n for n in both if ka[n] != kb[n]]
            status = [n for n in both if ka[n][0] != kb[n][0]]
            table.add("")
            table.add(
                "  %s: %d instances; status, sizes and hash equal on %d; hashes differ on %d%s; "
                "statuses differ on %d%s"
                % (
                    label,
                    len(both),
                    len(both) - len(differ),
                    len(differ),
                    " (%s)" % " ".join(differ) if differ and detail else "",
                    len(status),
                    " (%s)"
                    % ", ".join("%s: %s -> %s" % (n, kb[n][0], ka[n][0]) for n in status)
                    if status
                    else "",
                )
            )
            if not detail:
                return
            for k, what in ((1, "rows"), (2, "columns"), (3, "nonzeros")):
                more = [(n, ka[n][k] - kb[n][k]) for n in both if ka[n][k] > kb[n][k]]
                less = [(n, ka[n][k] - kb[n][k]) for n in both if ka[n][k] < kb[n][k]]
                table.add(
                    "    %s of %s against %s: larger on %d%s; smaller on %d%s"
                    % (
                        what,
                        a,
                        b,
                        len(more),
                        " (%s)" % ", ".join("%s %+d" % x for x in more) if more else "",
                        len(less),
                        " (%s)" % ", ".join("%s %+d" % x for x in less) if less else "",
                    )
                )
            fa = [n for n in both if first[n][a]["fixed_point"] == "1"]
            fb = [n for n in both if first[n][b]["fixed_point"] == "1"]
            lost = sorted(set(fb) - set(fa))
            won = sorted(set(fa) - set(fb))
            table.add(
                "    fixed points: %s %d, %s %d of %d; a fixed point in %s only: %d%s; in %s only: %d%s"
                % (
                    b,
                    len(fb),
                    a,
                    len(fa),
                    len(both),
                    b,
                    len(lost),
                    " (%s)" % " ".join(lost) if lost else "",
                    a,
                    len(won),
                    " (%s)" % " ".join(won) if won else "",
                )
            )
            for field, what in (("stopped", "stopped"), ("limited", "limited")):
                if not all(first[n][s][field] != "" for n in both for s in (a, b)):
                    continue
                ta = sum(int(first[n][a][field]) for n in both)
                tb = sum(int(first[n][b][field]) for n in both)
                ia = [n for n in both if int(first[n][a][field]) > 0]
                ib = [n for n in both if int(first[n][b][field]) > 0]
                change = [
                    "%s %s->%s" % (n, first[n][b][field], first[n][a][field])
                    for n in both
                    if first[n][a][field] != first[n][b][field]
                ]
                table.add(
                    "    calls that %s: %s %d on %d instances, %s %d on %d instances; "
                    "instances where the count differs: %d%s"
                    % (
                        "stopped on their budget" if what == "stopped" else "reported limited",
                        b,
                        tb,
                        len(ib),
                        a,
                        ta,
                        len(ia),
                        len(change),
                        " (%s)" % ", ".join(change[:40]) if change else "",
                    )
                )
            # Limited calls per family.
            fam_a, fam_b = defaultdict(int), defaultdict(int)
            for n in both:
                for s, fam in ((a, fam_a), (b, fam_b)):
                    for item in first[n][s]["counters"].split():
                        k, v = item.split("=")
                        fam[k] += int(v)
            keys = sorted(set(fam_a) | set(fam_b))
            if keys:
                table.add(
                    "    per family (%s | %s): " % (b, a)
                    + ", ".join("%s %d | %d" % (k, fam_b[k], fam_a[k]) for k in keys)
                )
            table.add(
                "    rounds (sum): %s %d, %s %d; findings (sum over families): %s %d, %s %d"
                % (
                    b,
                    sum(int(first[n][b]["rounds"]) for n in both),
                    a,
                    sum(int(first[n][a]["rounds"]) for n in both),
                    b,
                    sum(int(first[n][b]["findings_" + f] or 0) for n in both for f in FAMILIES),
                    a,
                    sum(int(first[n][a]["findings_" + f] or 0) for n in both for f in FAMILIES),
                )
            )

        compare("O", "P", "O against P (the off position gives the engine it was built on)", False)
        compare("B", "O", "Q4. B (mode 239) against O")
        compare("BA", "B", "the assertion build of B against the release build of B", False)
        compare("T", "P", "T (today's engine) against P")
        compare("F232", "O", "F232 against O", False)
        compare("B7", "P", "B7 against P", False)
        compare("B7", "F232", "B7 against F232 (two builds of one batch form)", False)
        for side in ("P", "T"):
            ref = load_stored_engine(stored, STORED_ENGINE[side].get(set_name, ""))
            both = [n for n in names if side in first[n] and n in ref]
            if both:
                same = [n for n in both if key_of(first[n][side]) == ref[n]]
                table.add(
                    "  %s against the stored run %s: %d of %d instances with equal status, "
                    "sizes and hash%s"
                    % (
                        side,
                        STORED_ENGINE[side][set_name],
                        len(same),
                        len(both),
                        ""
                        if len(same) == len(both)
                        else "; differ: %s" % " ".join(n for n in both if n not in same),
                    )
                )
        if set_name == "bench240" and mac:
            for side, label in (("B", "all_batch"), ("O", "base")):
                ref = mac.get(label, {})
                both = [n for n in names if side in first[n] and n in ref]
                same = [n for n in both if key_of(first[n][side]) == ref[n]]
                table.add(
                    "  %s on this node against the Mac run of M0 (%s, label %s, set b240, kind "
                    "default): %d of %d instances with equal status, sizes and hash%s"
                    % (
                        side,
                        MAC_PROBE,
                        label,
                        len(same),
                        len(both),
                        ""
                        if len(same) == len(both)
                        else "; differ: %s" % " ".join(n for n in both if n not in same),
                    )
                )
        # The HiGHS sizes: stored HA, and the HA and H1 of this node.
        highs = highs_minima(timed) if timed else {}
        ha_ref = load_stored_highs(stored, STORED_HA.get(set_name, ""))
        if highs and ha_ref:
            both = [n for n in names if "HA" in highs.get(n, {}) and n in ha_ref]
            same = [
                n
                for n in both
                if (highs[n]["HA"]["rows"], highs[n]["HA"]["cols"], highs[n]["HA"]["nnz"])
                == ha_ref[n][:3]
            ]
            table.add(
                "  HA on this node against the stored run %s: %d of %d instances with equal "
                "sizes%s"
                % (
                    STORED_HA[set_name],
                    len(same),
                    len(both),
                    ""
                    if len(same) == len(both)
                    else "; differ: %s" % " ".join(n for n in both if n not in same),
                )
            )
        with open(os.path.join(out_dir, "reductions_%s.csv" % set_name), "w", newline="") as f:
            w = csv.writer(f)
            head = ["instance", "nnz", "class", "rows0", "cols0"]
            fields = ["status", "rows", "cols", "nnz", "hash", "rounds", "fixed_point", "stopped", "limited"]
            fields += ["findings_" + fam for fam in FAMILIES]
            for s in sides:
                head += ["%s_%s" % (s, k) for k in fields]
            head += ["HA_stored_rows", "HA_stored_cols", "HA_stored_nnz", "HA_stored_limit"]
            head += ["HA_rows", "HA_cols", "HA_nnz", "H1_rows", "H1_cols", "H1_nnz"]
            w.writerow(head)
            for n in names:
                any_row = next(iter(first[n].values()))
                row = [n, nnz[n], size_class(nnz[n]), any_row["rows0"], any_row["cols0"]]
                for s in sides:
                    r = first[n].get(s)
                    row += [r[k] for k in fields] if r else [""] * len(fields)
                row += list(ha_ref.get(n, ("", "", "", "")))
                for h in ("HA", "H1"):
                    m = highs.get(n, {}).get(h)
                    row += [m["rows"], m["cols"], m["nnz"]] if m else ["", "", ""]
                w.writerow(row)
        # Question 5.
        large = [n for n in names if nnz[n] >= 1e6 and n in ha_ref]
        if large and set_name != "status4":
            table.add("")
            table.add(
                "  Q5. %s, from 1e6 nonzeros (%d instances): rows, columns, nonzeros left by P, "
                "B, T and by HiGHS with all its cheap rules (stored run %s). A '+' marks a size "
                "above that of HA."
                % (SET_NAME[set_name], len(large), STORED_HA[set_name])
            )
            table.add(
                "    %-26s %9s |%29s |%32s |%32s |%32s"
                % ("instance", "nnz", "HA rows cols nnz", "P", "B", "T")
            )
            more = {s: {"any": [], "rows": [], "cols": [], "nnz": []} for s in ("P", "B", "T")}
            sums = defaultdict(int)
            for n in large:
                ha = ha_ref[n]
                line = "    %-26s %9d |%8d %8d %10d%s |" % (
                    n,
                    nnz[n],
                    ha[0],
                    ha[1],
                    ha[2],
                    "L" if ha[3] else " ",
                )
                sums["HA"] += ha[2]
                for s in ("P", "B", "T"):
                    r = first[n].get(s)
                    if not r:
                        line += "%32s |" % "-"
                        continue
                    v = (int(r["rows"]), int(r["cols"]), int(r["nnz"]))
                    sums[s] += v[2]
                    flags = ["+" if v[k] > ha[k] else " " for k in range(3)]
                    line += "%8d%s %8d%s %10d%s |" % (v[0], flags[0], v[1], flags[1], v[2], flags[2])
                    if "+" in flags:
                        more[s]["any"].append(n)
                    for k, what in enumerate(("rows", "cols", "nnz")):
                        if v[k] > ha[k]:
                            more[s][what].append(n)
                table.add(line)
                large_rows.append((set_name, n))
            for s in ("P", "B", "T"):
                table.add(
                    "    %s leaves more than HA in rows, columns or nonzeros on %d of %d (rows %d, "
                    "columns %d, nonzeros %d): %s"
                    % (
                        s,
                        len(more[s]["any"]),
                        len(large),
                        len(more[s]["rows"]),
                        len(more[s]["cols"]),
                        len(more[s]["nnz"]),
                        " ".join(more[s]["any"]),
                    )
                )
            table.add(
                "    sum of the nonzeros left: HA %d, P %d, B %d, T %d"
                % (sums["HA"], sums["P"], sums["B"], sums["T"])
            )
            table.add(
                "    instances where B and T leave other sizes: %s"
                % (
                    ", ".join(
                        "%s (B %s %s %s, T %s %s %s)"
                        % (
                            n,
                            first[n]["B"]["rows"],
                            first[n]["B"]["cols"],
                            first[n]["B"]["nnz"],
                            first[n]["T"]["rows"],
                            first[n]["T"]["cols"],
                            first[n]["T"]["nnz"],
                        )
                        for n in large
                        if "B" in first[n]
                        and "T" in first[n]
                        and key_of(first[n]["B"])[1:4] != key_of(first[n]["T"])[1:4]
                    )
                    or "none"
                )
            )


def differ_tables(root, table):
    """The strength notes of the instances whose hashes differ between O and B."""
    for set_name in SETS:
        path = Path(root) / "cap" / ("differ_%s.jsonl" % set_name)
        if not path.is_file():
            continue
        notes = []
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "strength" in r:
                    notes.append(r["strength"])
        if not notes:
            continue
        table.add("")
        table.add(
            "  Q4, strength. %s: gprs_strength (build m0b_cap, cap 16) on the %d instances "
            "whose hashes differ between O (a) and B (b). Bounds and sides: tighter in O | "
            "tighter in B; rounding = at most 1e-9 relative."
            % (SET_NAME[set_name], len(notes))
        )
        table.add(
            "    %-26s %-10s %12s %12s %14s %14s %12s %10s %10s"
            % (
                "instance",
                "verdict",
                "col lower",
                "col upper",
                "row sides",
                "coef smaller",
                "rows only",
                "cols only",
                "rounding",
            )
        )
        verdicts = defaultdict(int)
        for s in sorted(notes, key=lambda x: x["n"]):
            verdicts[s["verdict"]] += 1
            if s["verdict"] == "identical":
                table.add("    %-26s identical" % s["n"])
                continue
            sides_a = (
                s["row_lower"]["tighter_a"]
                + s["row_upper"]["tighter_a"]
                + s["scaled_row_lower"]["tighter_a"]
                + s["scaled_row_upper"]["tighter_a"]
            )
            sides_b = (
                s["row_lower"]["tighter_b"]
                + s["row_upper"]["tighter_b"]
                + s["scaled_row_lower"]["tighter_b"]
                + s["scaled_row_upper"]["tighter_b"]
            )
            rounding = sum(
                s[k]["rounding"]
                for k in ("col_lower", "col_upper", "row_lower", "row_upper", "cost")
            )
            table.add(
                "    %-26s %-10s %12s %12s %14s %14s %12s %10s %10d"
                % (
                    s["n"],
                    s["verdict"],
                    "%d | %d" % (s["col_lower"]["tighter_a"], s["col_lower"]["tighter_b"]),
                    "%d | %d" % (s["col_upper"]["tighter_a"], s["col_upper"]["tighter_b"]),
                    "%d | %d" % (sides_a, sides_b),
                    "%d | %d"
                    % (s["coefficients_smaller_in_a"], s["coefficients_smaller_in_b"]),
                    "%d | %d" % (s["rows_only_a"], s["rows_only_b"]),
                    "%d | %d" % (s["cols_only_a"], s["cols_only_b"]),
                    rounding,
                )
            )
        table.add(
            "    verdicts: " + ", ".join("%s %d" % kv for kv in sorted(verdicts.items()))
        )


def cap_name(cap):
    """Return the name of a cap value."""
    return "none" if str(cap) == "0" else str(cap)


def cap_tables(root, out_dir, table):
    """Question 6."""
    root = Path(root)
    probe = read_table(root / "cap" / "probe.runs.csv")
    timed = read_table(root / "cap" / "time.runs.csv")
    strength = []
    path = root / "cap" / "strength.jsonl"
    if path.is_file():
        with open(path) as f:
            for line in f:
                try:
                    strength.append(json.loads(line))
                except ValueError:
                    pass
    if not probe:
        return
    caps = ["16", "32", "64", "256", "0"]
    by = {(r["instance"], r["side"], r["cap"]): r for r in probe if r["hash"]}
    seconds = defaultdict(list)
    loads = []
    for r in timed:
        if r["seconds"]:
            seconds[(r["instance"], r["side"], r["cap"])].append(float(r["seconds"]))
            loads.append(float(r["load1"]))
    notes = {}
    for s in strength:
        if "strength" in s:
            notes[(s["instance"], s["mode_a"], str(s["cap_a"]), s["mode_b"], str(s["cap_b"]))] = s[
                "strength"
            ]

    def note(key):
        s = notes.get(key)
        if s is None:
            return None
        if s["verdict"] == "identical":
            return {"verdict": "identical", "a_bounds": 0, "b_bounds": 0, "a_coef": 0, "b_coef": 0}
        return {
            "verdict": s["verdict"],
            "a_bounds": s["col_lower"]["tighter_a"] + s["col_upper"]["tighter_a"],
            "b_bounds": s["col_lower"]["tighter_b"] + s["col_upper"]["tighter_b"],
            "a_coef": s["coefficients_smaller_in_a"],
            "b_coef": s["coefficients_smaller_in_b"],
            "a_lower": s["col_lower"]["tighter_a"],
            "a_upper": s["col_upper"]["tighter_a"],
        }

    table.add("")
    table.add("=" * 100)
    table.add(
        "Q6. The cap of explicit propagation steps (build m0b_cap: the family-probe engine with "
        "the switch GPRS_STEP_CAP; O = GPRS_PROBE unset, B = GPRS_PROBE=239). Sizes, hash, "
        "findings and limited calls from one untimed run; seconds: the smallest of %s timed runs "
        "(one process at a time, 1-minute load %s)."
        % (
            "%d to %d" % (min(map(len, seconds.values())), max(map(len, seconds.values())))
            if seconds
            else "no",
            "%.2f to %.2f" % (min(loads), max(loads)) if loads else "-",
        )
    )
    table.add(
        "  'O>B bounds/coef': column bounds and coefficients that are tighter in O than in B at "
        "the same cap (gprs_strength, O(cap) against B(cap)); 'B>O': tighter in B. "
        "'O16>B': the same against O with cap 16, the engine's order and cap."
    )
    rows_out = []
    instances = []
    for r in probe:
        if r["instance"] not in instances:
            instances.append(r["instance"])
    for n in instances:
        table.add("")
        any_row = next(r for r in probe if r["instance"] == n and r["hash"])
        table.add("  %s (%s rows, %s columns, %s nonzeros)" % (n, any_row["rows0"], any_row["cols0"], any_row["nnz0"]))
        table.add(
            "    %-4s %5s %-9s %8s %8s %9s %-16s %9s %9s %10s %7s %7s %5s %8s | %8s %8s %8s %8s | %8s %8s"
            % (
                "side",
                "cap",
                "status",
                "rows",
                "cols",
                "nnz",
                "hash",
                "tight.f",
                "prop.f",
                "prop.work",
                "lim.pr",
                "lim.all",
                "fixed",
                "seconds",
                "O>B bnd",
                "B>O bnd",
                "O>B coef",
                "B>O coef",
                "O16>B bd",
                "O16>B cf",
            )
        )
        for side in ("O", "B"):
            for cap in caps:
                r = by.get((n, side, cap))
                if r is None:
                    continue
                sec = seconds.get((n, side, cap))
                same = note((n, 0, cap, 239, cap))
                ref = note((n, 0, "16", 239, cap)) if cap != "16" else same
                own = note((n, 0 if side == "O" else 239, "16", 0 if side == "O" else 239, cap))
                line = "    %-4s %5s %-9s %8s %8s %9s %-16s %9s %9s %10s %7s %7s %5s %8s |" % (
                    side,
                    cap_name(cap),
                    r["status"],
                    r["rows"],
                    r["cols"],
                    r["nnz"],
                    r["hash"],
                    r["findings_tightening"],
                    r["findings_propagation"],
                    r["work_propagation"],
                    r["limited_propagation"],
                    r["limited"],
                    r["fixed_point"],
                    "%.4f" % min(sec) if sec else "-",
                )
                if side == "B" and same:
                    line += " %8d %8d %8d %8d |" % (
                        same["a_bounds"],
                        same["b_bounds"],
                        same["a_coef"],
                        same["b_coef"],
                    )
                    if ref:
                        line += " %8d %8d" % (ref["a_bounds"], ref["a_coef"])
                elif side == "O" and own:
                    line += " against O16: %s, O16 tighter on %d bounds and %d coefficients, O(cap) on %d and %d" % (
                        own["verdict"],
                        own["a_bounds"],
                        own["a_coef"],
                        own["b_bounds"],
                        own["b_coef"],
                    )
                table.add(line)
                rows_out.append(
                    [n, side, cap_name(cap)]
                    + [r[k] for k in ("status", "rows", "cols", "nnz", "hash", "rounds", "fixed_point")]
                    + [r["findings_tightening"], r["findings_propagation"], r["work_propagation"]]
                    + [r["limited_propagation"], r["limited"], r["stopped"]]
                    + ["%.6f" % min(sec) if sec else "", len(sec) if sec else 0, r["seconds"]]
                    + (
                        [same["verdict"], same["a_bounds"], same["b_bounds"], same["a_coef"], same["b_coef"]]
                        if same
                        else [""] * 5
                    )
                    + ([ref["verdict"], ref["a_bounds"], ref["b_bounds"], ref["a_coef"], ref["b_coef"]] if ref else [""] * 5)
                )
    with open(os.path.join(out_dir, "cap_instances.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["instance", "side", "cap", "status", "rows", "cols", "nnz", "hash", "rounds"]
            + ["fixed_point", "findings_tightening", "findings_propagation", "work_propagation"]
            + ["limited_propagation", "limited_all", "stopped_all", "seconds_min", "timed_runs"]
            + ["seconds_untimed"]
            + ["same_cap_verdict", "O_tighter_bounds", "B_tighter_bounds", "O_smaller_coef", "B_smaller_coef"]
            + ["O16_verdict", "O16_tighter_bounds", "Bcap_tighter_bounds", "O16_smaller_coef", "Bcap_smaller_coef"]
        )
        w.writerows(rows_out)
    for label, name in (("The 240", "sweep"), ("The 31", "sweep_dev31"), ("The nine", "sweep_large9")):
        sweep = read_table(root / "cap" / (name + ".runs.csv"))
        if sweep:
            set_name = {"sweep": "bench240"}.get(name, name[len("sweep_") :])
            check = load_set(root, "check", set_name)
            sweep_table(table, out_dir, label, name, sweep, caps, check)


def sweep_table(table, out_dir, label, name, sweep, caps, check):
    """One set with every side and cap against cap 16 of the same side."""
    sw = {(r["instance"], r["side"], r["cap"]): r for r in sweep if r["hash"]}
    for side in ("O", "B"):
        both = [
            n
            for n in check
            if side in check[n] and check[n][side][-1]["hash"] and (n, side, "16") in sw
        ]
        same = [n for n in both if key_of(check[n][side][-1]) == key_of(sw[(n, side, "16")])]
        table.add(
            "  %s: the cap build with cap 16, side %s, gives the status, sizes and hash of the "
            "check pass (build m0b_probe) on %d of %d instances"
            % (label, side, len(same), len(both))
        )
    errors = [r for r in sweep if r["error"]]
    names = sorted({k[0] for k in sw})
    table.add("")
    table.add(
        "  %s, one untimed pass per side and cap (several processes at a time; the seconds are "
        "rough): against cap 16 of the same side. %d runs, %d with an error%s."
        % (label, len(sweep), len(errors), " (%s)" % ", ".join("%s %s %s" % (r["instance"], r["side"], cap_name(r["cap"])) for r in errors[:8]) if errors else "")
    )
    table.add(
        "    %-4s %5s %5s %7s %7s %-34s %-34s %9s %9s %10s %10s %9s"
        % (
            "side",
            "cap",
            "runs",
            "hash!=",
            "status",
            "larger: rows cols nnz (sum nnz)",
            "smaller: rows cols nnz (sum nnz)",
            "lim.prop",
            "inst.lim",
            "tight.f",
            "prop.f",
            "seconds",
        )
    )
    sweep_rows = []
    for side in ("O", "B"):
        for cap in caps:
            have = [n for n in names if (n, side, cap) in sw and (n, side, "16") in sw]
            if not have:
                continue
            a = {n: sw[(n, side, cap)] for n in have}
            b = {n: sw[(n, side, "16")] for n in have}
            differ = [n for n in have if a[n]["hash"] != b[n]["hash"]]
            status = [n for n in have if a[n]["status"] != b[n]["status"]]
            larger = [sum(1 for n in have if int(a[n][k]) > int(b[n][k])) for k in ("rows", "cols", "nnz")]
            smaller = [sum(1 for n in have if int(a[n][k]) < int(b[n][k])) for k in ("rows", "cols", "nnz")]
            up = sum(max(0, int(a[n]["nnz"]) - int(b[n]["nnz"])) for n in have)
            down = sum(max(0, int(b[n]["nnz"]) - int(a[n]["nnz"])) for n in have)
            lim = sum(int(a[n]["limited_propagation"] or 0) for n in have)
            ilim = sum(1 for n in have if int(a[n]["limited_propagation"] or 0) > 0)
            tf = sum(int(a[n]["findings_tightening"]) for n in have)
            pf = sum(int(a[n]["findings_propagation"]) for n in have)
            sec = sum(float(a[n]["seconds"]) for n in have)
            table.add(
                "    %-4s %5s %5d %7d %7d %-34s %-34s %9d %9d %10d %10d %9.2f"
                % (
                    side,
                    cap_name(cap),
                    len(have),
                    len(differ),
                    len(status),
                    "%d %d %d (+%d)" % (larger[0], larger[1], larger[2], up),
                    "%d %d %d (-%d)" % (smaller[0], smaller[1], smaller[2], down),
                    lim,
                    ilim,
                    tf,
                    pf,
                    sec,
                )
            )
            for n in differ:
                sweep_rows.append(
                    [side, cap_name(cap), n]
                    + [b[n][k] for k in ("status", "rows", "cols", "nnz", "hash", "limited_propagation", "findings_tightening", "findings_propagation", "seconds")]
                    + [a[n][k] for k in ("status", "rows", "cols", "nnz", "hash", "limited_propagation", "findings_tightening", "findings_propagation", "seconds")]
                )
    table.add("")
    table.add("    instances whose hash differs from cap 16 (side cap: instance rows/cols/nnz at 16 -> at the cap):")
    for row in sweep_rows:
        table.add(
            "      %s %-5s %-26s %s %s/%s/%s -> %s %s/%s/%s; limited propagation calls %s -> %s; tightening findings %s -> %s; seconds %s -> %s"
            % (row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[12], row[13], row[14], row[15], row[8], row[17], row[9], row[18], row[11], row[20])
        )
    lim16 = [
        (n, side, sw[(n, side, "16")]["limited_propagation"])
        for side in ("O", "B")
        for n in names
        if (n, side, "16") in sw and int(sw[(n, side, "16")]["limited_propagation"] or 0) > 0
    ]
    table.add(
        "    instances with a limited propagation call at cap 16: %s"
        % (", ".join("%s %s %s" % x for x in lim16) or "none")
    )
    with open(os.path.join(out_dir, "cap_%s.csv" % name), "w", newline="") as f:
        w = csv.writer(f)
        fields = ["status", "rows", "cols", "nnz", "hash", "limited_propagation", "findings_tightening", "findings_propagation", "seconds_untimed"]
        w.writerow(["side", "cap", "instance"] + ["cap16_" + k for k in fields] + ["cap_" + k for k in fields])
        w.writerows(sweep_rows)


def main():
    """Write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root")
    parser.add_argument("out")
    parser.add_argument("--stored", default=str(PROJECT_DIR))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    table = Table()
    table.add(
        "Timing run of the complete scratch batch engine (branch m0b/batch-time). Sides: P = "
        "aa757b81f, O = 6c685e571 with GPRS_PROBE unset, B = the same build with GPRS_PROBE=239, "
        "T = 1913c9b88, B7 = aec7746f6 with GPRS_BATCH=7, F232 = 6c685e571 with GPRS_PROBE=232; "
        "H1 = HiGHS Stage 1 reference, HA = HiGHS with all its cheap rules, HS = stock HiGHS."
    )
    time_tables(args.root, args.out, table)
    table.write(os.path.join(args.out, "time_tables.txt"))
    table = Table()
    reductions(args.root, args.out, args.stored, table)
    differ_tables(args.root, table)
    table.write(os.path.join(args.out, "reductions_tables.txt"))
    table = Table()
    cap_tables(args.root, args.out, table)
    table.write(os.path.join(args.out, "cap_tables.txt"))


if __name__ == "__main__":
    main()
