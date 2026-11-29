# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reduce the results of device/bench/m0_kernels_node.sh.

Usage: m0_kernels_summary.py <result dir> <instance list> <out dir>

The result dir holds pass<N>/<instance>.json (m0_kernels), pass<N>/<instance>.engine.json
(gprs_presolve of the project branch, same pass) and special.json. Written to the out dir:

  records.csv  one line per instance and measurement: the smallest time of each pass, reduced
               over the passes to the smallest, the median and the largest (the spread)
  engine.csv   the engine's seconds per pass: whole presolve, state build, every family
  checks.json  per instance the number of comparisons, the failed ones and every comparison
               that found a difference
  machine.json host, load and GPU of every run
  tables.txt   the tables of the report

A time is seconds of one machine: every table names the host the passes ran on.
"""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SIZE_CLASSES = (
    ("below 2e5", 0, 2e5),
    ("2e5 to 1e6", 2e5, 1e6),
    ("1e6 to 1e7", 1e6, 1e7),
    ("from 1e7 (the nine)", 1e7, 1e30),
)


def size_class(nnz):
    """Return the name of the size class of an instance."""
    for name, low, high in SIZE_CLASSES:
        if low <= nnz < high:
            return name
    return "?"


def load_runs(result_dir, instances):
    """Return {instance: [run json per pass]} and {instance: [engine json per pass]}."""
    runs, engines = defaultdict(list), defaultdict(list)
    for pass_dir in sorted(result_dir.glob("pass*")):
        if not pass_dir.is_dir():
            continue
        number = int(pass_dir.name[4:])
        for name in instances:
            path = pass_dir / (name + ".json")
            if path.is_file():
                run = json.load(open(path))
                run["pass"] = number
                runs[name].append(run)
            path = pass_dir / (name + ".engine.json")
            if path.is_file():
                engine = json.load(open(path))
                engine["pass"] = number
                engines[name].append(engine)
    return runs, engines


def reduce_records(runs):
    """Return {(part, name, variant): record} over the passes of one instance."""
    by_key = defaultdict(list)
    order = []
    for run in runs:
        for record in run["records"]:
            key = (record["part"], record["name"], record["variant"])
            if key not in by_key:
                order.append(key)
            by_key[key].append(record)
    reduced = {}
    for key in order:
        records = by_key[key]
        best = [r["min_s"] for r in records]
        first = dict(records[0])
        first["passes"] = len(records)
        first["best_s"] = min(best)
        first["median_s"] = statistics.median(best)
        first["worst_s"] = max(best)
        reduced[key] = first
    return reduced


def fit(points):
    """Fit seconds = fixed + slope * units with relative errors; None with too few points."""
    points = [(x, y) for x, y in points if y > 0]
    if len(points) < 3 or len({x for x, _ in points}) < 3:
        return None
    sw = sx = sy = sxx = sxy = 0.0
    for x, y in points:
        w = 1.0 / (y * y)
        sw += w
        sx += w * x
        sy += w * y
        sxx += w * x * x
        sxy += w * x * y
    det = sw * sxx - sx * sx
    if det == 0:
        return None
    slope = (sw * sxy - sx * sy) / det
    fixed = (sy - slope * sx) / sw
    return fixed, slope


def us(seconds):
    return "%.1f" % (seconds * 1e6)


def per_unit(record, key="best_s"):
    if not record or record["units"] <= 0:
        return "-"
    return "%.3f" % (record[key] * 1e9 / record["units"])


def spread(record):
    if not record or record["best_s"] <= 0:
        return "-"
    return "%.2f" % (record["worst_s"] / record["best_s"])


def table(title, header, rows):
    """Return a plain text table."""
    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    lines = [
        title,
        "  ".join(h.ljust(widths[i]) for i, h in enumerate(header)),
    ]
    for row in rows:
        lines.append(
            "  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row))
        )
    return "\n".join(lines) + "\n"


def main():
    result_dir, list_path, out_dir = (
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    instances = {}
    for line in open(list_path):
        fields = line.split()
        if fields and fields[0] != "#":
            instances[fields[1]] = {
                "set": fields[0],
                "rows": int(fields[2]),
                "cols": int(fields[3]),
                "nnz": int(fields[4]),
            }
    runs, engines = load_runs(result_dir, instances)
    for name in ("special", "special_small"):
        path = result_dir / (name + ".json")
        if path.is_file():
            run = json.load(open(path))
            run["pass"] = 0
            runs[name].append(run)
            instances[name] = {
                "set": "special",
                "rows": run["rows"],
                "cols": run["cols"],
                "nnz": run["nnz"],
            }
    names = sorted(
        runs,
        key=lambda n: (instances[n]["set"] == "special", instances[n]["nnz"]),
    )
    reduced = {name: reduce_records(runs[name]) for name in names}

    # records.csv
    with open(out_dir / "records.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "instance",
                "set",
                "rows",
                "cols",
                "nnz",
                "part",
                "name",
                "variant",
                "unit",
                "units",
                "passes",
                "best_s",
                "median_s",
                "worst_s",
                "extra",
            ]
        )
        for name in names:
            info = instances[name]
            for (part, what, variant), r in reduced[name].items():
                extra = {
                    k: v
                    for k, v in r.items()
                    if k
                    not in (
                        "part",
                        "name",
                        "variant",
                        "unit",
                        "units",
                        "reps",
                        "min_s",
                        "med_s",
                        "max_s",
                        "passes",
                        "best_s",
                        "median_s",
                        "worst_s",
                    )
                }
                writer.writerow(
                    [
                        name,
                        info["set"],
                        info["rows"],
                        info["cols"],
                        info["nnz"],
                        part,
                        what,
                        variant,
                        r["unit"],
                        "%.10g" % r["units"],
                        r["passes"],
                        "%.6g" % r["best_s"],
                        "%.6g" % r["median_s"],
                        "%.6g" % r["worst_s"],
                        json.dumps(extra) if extra else "",
                    ]
                )

    # engine.csv
    families = []
    for name in names:
        for engine in engines.get(name, []):
            for family in engine.get("rules", {}):
                if family not in families:
                    families.append(family)
    with open(out_dir / "engine.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["instance", "pass", "seconds", "state_seconds", "storage_seconds"]
            + [family + "_seconds" for family in families]
            + [
                "parallel_rows_calls",
                "parallel_rows_work",
                "parallel_rows_first_work",
                "tightening_calls",
                "tightening_work",
                "tightening_first_work",
            ]
        )
        for name in names:
            for engine in engines.get(name, []):
                rules = engine["rules"]
                outside = engine["seconds_outside_rules"]
                writer.writerow(
                    [
                        name,
                        engine["pass"],
                        engine["seconds"],
                        outside["state"],
                        outside["storage"],
                    ]
                    + [rules[family]["seconds"] for family in families]
                    + [
                        rules["parallel_rows"][k]
                        for k in ("calls", "work", "first_work")
                    ]
                    + [
                        rules["tightening"][k]
                        for k in ("calls", "work", "first_work")
                    ]
                )

    # checks.json, machine.json
    checks, machine = {}, {}
    total_checks = total_failed = 0
    for name in names:
        seen = {}
        count = failed = 0
        for run in runs[name]:
            for check in run["checks"]:
                count += 1
                if check["differ"] != 0:
                    failed += check["required"]
                    entry = seen.setdefault(
                        check["name"], dict(check, passes=[])
                    )
                    entry["passes"].append(run["pass"])
        checks[name] = {
            "comparisons": count,
            "failed": failed,
            "runs": len(runs[name]),
            "with_a_difference": list(seen.values()),
        }
        total_checks += count
        total_failed += failed
        machine[name] = [
            {
                "pass": run["pass"],
                "begin": run["machine_begin"],
                "end": run["machine_end"],
                "gpu": run["gpu"],
                "harness": run["harness"],
                "device_bytes_peak": run["device_bytes_peak"],
                "state_build": run["state_build"],
            }
            for run in runs[name]
        ]
    json.dump(checks, open(out_dir / "checks.json", "w"), indent=1)
    json.dump(machine, open(out_dir / "machine.json", "w"), indent=1)

    hosts = sorted(
        {
            run["machine_begin"]["hostname"]
            for name in names
            for run in runs[name]
        }
    )
    loads = [
        float(run["machine_begin"]["load"].split()[0])
        for name in names
        for run in runs[name]
    ]
    passes = sorted(
        {
            run["pass"]
            for name in names
            for run in runs[name]
            if run["pass"] > 0
        }
    )
    out = []
    out.append(
        "M0 device kernels. Hosts of the runs: %s. Passes: %s. One-minute load at the "
        "start of a run: %.1f to %.1f. GPU: %s.\n"
        % (
            ", ".join(hosts),
            passes,
            min(loads),
            max(loads),
            runs[names[0]][0]["gpu"],
        )
    )
    out.append("Comparisons: %d, failed: %d.\n" % (total_checks, total_failed))
    out.append(
        "Times are the smallest of each pass, then the smallest over the passes; "
        "'spread' is the largest pass over the smallest.\n"
    )

    real = [n for n in names if instances[n]["set"] != "special"]

    def rec(name, part, what, variant):
        return reduced[name].get((part, what, variant))

    # 1. The fold of all rows.
    rows = []
    for name in real:
        g = rec(name, "1_fold", "all_rows", "groups+block")
        t = rec(name, "1_fold", "all_rows", "threads+block")
        a = rec(name, "1_fold", "all_rows", "groups+block_atomic")
        h = rec(name, "1_fold", "all_rows", "host")
        if not g:
            continue
        rows.append(
            [
                name,
                instances[name]["nnz"],
                us(g["best_s"]),
                per_unit(g),
                spread(g),
                per_unit(t),
                per_unit(a),
                per_unit(h),
                spread(h),
                "%.1f" % (h["best_s"] / g["best_s"]) if h else "-",
            ]
        )
    out.append(
        table(
            "1. Activity fold of all rows (device: lane groups + block of 256; host: the engine's fold)",
            [
                "instance",
                "nnz",
                "us",
                "ns/nnz",
                "spread",
                "threads ns/nnz",
                "atomic ns/nnz",
                "host ns/nnz",
                "host spread",
                "host/device",
            ],
            rows,
        )
    )

    # Per length class: fit over the instances.
    rows = []
    for c in range(8):
        for variant in (
            "groups",
            "threads",
            "block",
            "block_atomic",
            "chunks_of_8192",
        ):
            points, rates = [], []
            for name in real:
                r = rec(name, "1_fold", "class_%d" % c, variant)
                if r:
                    points.append((r["units"], r["best_s"]))
                    if r["units"] >= 1e5:
                        rates.append(r["best_s"] * 1e9 / r["units"])
            if not points:
                continue
            f = fit(points)
            rows.append(
                [
                    "class %d" % c,
                    variant,
                    len(points),
                    "%.1f" % (f[0] * 1e6) if f else "-",
                    "%.4f" % (f[1] * 1e9) if f else "-",
                    "%.4f" % statistics.median(rates) if rates else "-",
                    "%.4f" % min(rates) if rates else "-",
                    "%.4f" % max(rates) if rates else "-",
                    len(rates),
                ]
            )
    out.append(
        table(
            "1b. Fold per length class: fit seconds = fixed + slope * nnz over the instances, and "
            "ns/nnz where the class holds at least 1e5 nonzeros",
            [
                "class",
                "variant",
                "instances",
                "fixed us",
                "slope ns/nnz",
                "median ns/nnz",
                "min",
                "max",
                "instances >= 1e5",
            ],
            rows,
        )
    )

    rows = []
    for name in names:
        b = rec(name, "1_fold", "longest_row", "block")
        if not b:
            continue
        a = rec(name, "1_fold", "longest_row", "block_atomic")
        k = rec(name, "1_fold", "longest_row", "chunks_of_8192")
        rows.append(
            [
                name,
                int(b["units"]),
                us(b["best_s"]),
                per_unit(b),
                us(a["best_s"]),
                us(k["best_s"]) if k else "-",
                per_unit(k) if k else "-",
            ]
        )
        for target in (100000, 1000000):
            b = rec(name, "1_fold", "row_of_%d" % target, "block")
            if b:
                a = rec(name, "1_fold", "row_of_%d" % target, "block_atomic")
                rows.append(
                    [
                        name + " row of %d" % target,
                        int(b["units"]),
                        us(b["best_s"]),
                        per_unit(b),
                        us(a["best_s"]),
                        "-",
                        "-",
                    ]
                )
    out.append(
        table(
            "1c. The longest row alone (one block of 256 threads; chunks: one block per 8,192 "
            "entries, another order)",
            [
                "instance",
                "entries",
                "block us",
                "ns/entry",
                "atomic us",
                "chunks us",
                "chunks ns/entry",
            ],
            rows,
        )
    )

    # 2. Subset fold.
    rows = []
    for k in (100, 1000, 10000, 100000, 1000000):
        for label, low, high in SIZE_CLASSES:
            members = [
                n
                for n in real
                if low <= instances[n]["nnz"] < high
                and rec(n, "2_subset_fold", "rows_%d" % k, "compact+lists")
            ]
            if not members:
                continue
            cells = [k, label, len(members)]
            for variant in (
                "compact+lists",
                "compact+thread_lists",
                "flag_test",
                "compaction_only",
                "host",
            ):
                values = [
                    rec(n, "2_subset_fold", "rows_%d" % k, variant)["best_s"]
                    for n in members
                ]
                cells.append(us(statistics.median(values)))
            entries = [
                rec(n, "2_subset_fold", "rows_%d" % k, "host")["entries"]
                for n in members
            ]
            cells.append("%.0f" % statistics.median(entries))
            rows.append(cells)
    out.append(
        table(
            "2. Fold of a marked subset of rows: median over the instances of a size class, "
            "microseconds",
            [
                "rows",
                "instances of",
                "count",
                "compact+lists",
                "compact+thread lists",
                "flag test",
                "compaction only",
                "host (engine fold)",
                "median entries",
            ],
            rows,
        )
    )
    for variant in ("compact+lists", "flag_test", "host"):
        points = []
        for name in real:
            for k in (100, 1000, 10000, 100000, 1000000):
                r = rec(name, "2_subset_fold", "rows_%d" % k, variant)
                if r and variant != "flag_test":
                    points.append((r["entries"] + 8 * r["units"], r["best_s"]))
        f = fit(points)
        if f:
            out.append(
                "  %s: seconds = %.1f us + %.3f ns * (entries + 8 * rows), %d points\n"
                % (variant, f[0] * 1e6, f[1] * 1e9, len(points))
            )

    # 3. Tightening scan.
    rows = []
    for name in real:
        g = rec(name, "3_tightening_scan", "all_rows", "groups+block")
        if not g:
            continue
        t = rec(name, "3_tightening_scan", "all_rows", "threads+block")
        m = rec(name, "3_tightening_scan", "all_rows_map", "host")
        y = rec(name, "3_tightening_scan", "all_rows_today", "host")
        rows.append(
            [
                name,
                instances[name]["nnz"],
                us(g["best_s"]),
                per_unit(g),
                spread(g),
                per_unit(t),
                per_unit(y),
                per_unit(m),
                "%.1f" % (y["best_s"] / g["best_s"]),
            ]
        )
    out.append(
        table(
            "3. Scan of row tightening over all rows (host today: running sums and the search "
            "along the row; host map: the lane form the device computes)",
            [
                "instance",
                "nnz",
                "us",
                "ns/nnz",
                "spread",
                "threads ns/nnz",
                "host today ns/nnz",
                "host map ns/nnz",
                "host today/device",
            ],
            rows,
        )
    )
    rows = []
    for what, variants in (
        ("classes_0_5", ("groups", "threads")),
        ("class_6", ("block",)),
        ("class_7", ("block",)),
    ):
        for variant in variants:
            points, rates = [], []
            for name in real:
                r = rec(name, "3_tightening_scan", what, variant)
                if r:
                    points.append((r["units"], r["best_s"]))
                    if r["units"] >= 1e5:
                        rates.append(r["best_s"] * 1e9 / r["units"])
            f = fit(points)
            if points:
                rows.append(
                    [
                        what,
                        variant,
                        len(points),
                        "%.1f" % (f[0] * 1e6) if f else "-",
                        "%.4f" % (f[1] * 1e9) if f else "-",
                        "%.4f" % statistics.median(rates) if rates else "-",
                        "%.4f" % min(rates) if rates else "-",
                        "%.4f" % max(rates) if rates else "-",
                    ]
                )
    out.append(
        table(
            "3b. Scan per length class",
            [
                "classes",
                "variant",
                "instances",
                "fixed us",
                "slope ns/nnz",
                "median ns/nnz",
                "min",
                "max",
            ],
            rows,
        )
    )

    # 4. Parallel rows.
    rows = []
    for name in real:
        total = rec(name, "4_parallel_rows", "step_total", "device")
        if not total:
            continue
        parts = [
            rec(name, "4_parallel_rows", what, "device")
            for what in ("select_keyed", "sort", "buckets", "leader_round")
        ]
        keys = rec(name, "4_parallel_rows", "keys", "groups+block")
        chunk_keys = rec(
            name, "4_parallel_rows", "keys", "groups+block+chunks"
        )
        thread_keys = rec(name, "4_parallel_rows", "keys", "threads+block")
        host = sum(
            rec(name, "4_parallel_rows", what, "host")["best_s"]
            for what in ("keys", "sort", "buckets", "leader_round")
        )
        family = [e["rules"]["parallel_rows"] for e in engines.get(name, [])]
        family_s = min(f["seconds"] for f in family) if family else None
        family_spread = (
            max(f["seconds"] for f in family) / family_s
            if family and family_s > 0
            else None
        )
        rows.append(
            [
                name,
                instances[name]["nnz"],
                int(total["keyed_rows"]),
                int(total["pairs"]),
                int(total["parallel_pairs"]),
                us(keys["best_s"]),
                us(chunk_keys["best_s"]) if chunk_keys else "-",
                us(thread_keys["best_s"]),
            ]
            + [us(p["best_s"]) for p in parts]
            + [
                us(total["best_s"]),
                spread(total),
                us(host),
                us(family_s) if family else "-",
                "%.2f" % family_spread if family_spread else "-",
                family[0]["calls"] if family else "-",
                "%.1f" % (family_s / total["best_s"]) if family else "-",
            ]
        )
    out.append(
        table(
            "4. Parallel rows on the input matrix, microseconds (host steps: the same step by one "
            "thread; engine family: seconds of the whole family in the presolve run of the same "
            "pass, all its calls, on the state its calls find)",
            [
                "instance",
                "nnz",
                "keyed rows",
                "pairs",
                "parallel",
                "keys",
                "keys, long rows by chunks",
                "keys, threads",
                "select",
                "sort",
                "buckets",
                "leader round",
                "step total",
                "spread",
                "host steps",
                "engine family",
                "family spread",
                "calls",
                "family/step",
            ],
            rows,
        )
    )

    rows = []
    for name in names:
        b = rec(name, "4_parallel_rows", "keys_class_7", "block")
        c = rec(name, "4_parallel_rows", "keys_class_7", "chunks")
        fb = rec(name, "1_fold", "class_7", "block")
        fc = rec(name, "1_fold", "class_7", "chunks_of_8192")
        sb = rec(name, "3_tightening_scan", "class_7", "block")
        if not (b and c and fb and fc):
            continue
        rows.append(
            [
                name,
                int(b["rows"]),
                int(b["units"]),
                us(fb["best_s"]),
                us(fc["best_s"]),
                "%.1f" % (fb["best_s"] / fc["best_s"]),
                us(b["best_s"]),
                us(c["best_s"]),
                "%.1f" % (b["best_s"] / c["best_s"]),
                us(sb["best_s"]) if sb else "-",
            ]
        )
    out.append(
        table(
            "4b. Rows above 8,192 entries (class 7), microseconds: one block of 256 threads "
            "per row against one block per chunk of 8,192 entries. For the fold the chunks are "
            "another order (other bits); for the keys they give the same bits",
            [
                "instance",
                "long rows",
                "their nnz",
                "fold block",
                "fold chunks",
                "block/chunks",
                "keys block",
                "keys chunks",
                "block/chunks",
                "scan block",
            ],
            rows,
        )
    )

    # 5. The parts that grow with the model.
    rows = []
    for name in real:
        info = instances[name]
        cells = [name, info["rows"], info["cols"], info["nnz"]]
        for what, variant in (
            ("compact_mask_rows_all", "select_flagged"),
            ("compact_mask_rows_all", "by_class"),
            ("compact_mask_cols_all", "select_flagged"),
            ("compact_mask_rows_100", "select_flagged"),
            ("status_record", "block_atomics"),
            ("status_record", "warp_shuffles"),
            ("status_record", "host"),
            ("partition_rows", "device"),
            ("partition_cols", "device"),
            ("rebuild_compact_rows", "device"),
            ("rebuild_column_store", "device"),
            ("rebuild_partitions", "device"),
            ("rebuild_total", "device"),
        ):
            r = rec(name, "5_model_size", what, variant)
            cells.append(us(r["best_s"]) if r else "-")
        rows.append(cells)
    out.append(
        table(
            "5. Parts that grow with the model, microseconds",
            [
                "instance",
                "rows",
                "cols",
                "nnz",
                "mask rows all",
                "rows by class",
                "mask cols all",
                "mask rows 100",
                "status atomics",
                "status shuffles",
                "status host",
                "partition rows",
                "partition cols",
                "rebuild rows",
                "rebuild columns",
                "rebuild lists",
                "rebuild total",
            ],
            rows,
        )
    )
    rows = []
    for what, variant, unit in (
        ("compact_mask_rows_all", "select_flagged", "lines"),
        ("compact_mask_rows_all", "by_class", "lines"),
        ("compact_mask_cols_all", "select_flagged", "lines"),
        ("compact_mask_rows_100", "select_flagged", "lines"),
        ("status_record", "block_atomics", "lines"),
        ("status_record", "warp_shuffles", "lines"),
        ("status_record", "host", "lines"),
        ("partition_rows", "device", "lines"),
        ("partition_cols", "device", "lines"),
        ("rebuild_compact_rows", "device", "nnz"),
        ("rebuild_column_store", "device", "nnz"),
        ("rebuild_total", "device", "nnz"),
    ):
        points = [
            (r["units"], r["best_s"])
            for r in (rec(n, "5_model_size", what, variant) for n in real)
            if r
        ]
        f = fit(points)
        if f:
            rows.append(
                [
                    what,
                    variant,
                    len(points),
                    "%.1f" % (f[0] * 1e6),
                    "%.4f" % (f[1] * 1e9),
                    unit,
                ]
            )
    out.append(
        table(
            "5b. Fits seconds = fixed + slope * units over the instances",
            [
                "step",
                "variant",
                "instances",
                "fixed us",
                "slope ns/unit",
                "unit",
            ],
            rows,
        )
    )
    rows = []
    for name in real:
        for k in (100, 1000, 10000, 100000, 1000000):
            keys = [
                key
                for key in reduced[name]
                if key[0] == "5_model_size"
                and key[1].startswith("merge_")
                and key[2] == "per_column"
                and abs(reduced[name][key]["units"] - k) <= k / 2
            ]
            if not keys:
                continue
            what = keys[0][1]
            p = rec(name, "5_model_size", what, "per_column")
            pp = rec(name, "5_model_size", what, "per_column+partition")
            w = rec(name, "5_model_size", what, "whole_store_sort")
            wp = rec(name, "5_model_size", what, "whole_store_sort+partition")
            rows.append(
                [
                    name,
                    instances[name]["nnz"],
                    int(p["units"]),
                    int(p["touched_columns"]),
                    int(p["moved_entries"]),
                    us(p["best_s"]),
                    us(pp["best_s"]),
                    us(w["best_s"]),
                    us(wp["best_s"]),
                    "%.2f" % (w["best_s"] / p["best_s"]),
                ]
            )
    out.append(
        table(
            "5c. k entries get a new column: merge per column against a sort of the whole column "
            "store, microseconds",
            [
                "instance",
                "nnz",
                "k",
                "touched columns",
                "moved entries",
                "per column",
                "per column + partition",
                "whole store",
                "whole store + partition",
                "whole/per column",
            ],
            rows,
        )
    )

    # 6. Sort.
    rows = []
    for name in real:
        u = rec(name, "6_sort", "sort_pairs_unique_64_bit_keys", "device")
        c = rec(name, "6_sort", "sort_pairs_column_keys", "device")
        if u:
            rows.append(
                [
                    name,
                    instances[name]["nnz"],
                    us(u["best_s"]),
                    per_unit(u),
                    us(c["best_s"]),
                    per_unit(c),
                ]
            )
    out.append(
        table(
            "6. cub::DeviceRadixSort::SortPairs over all entries",
            [
                "instance",
                "nnz",
                "unique 64-bit keys us",
                "ns/nnz",
                "column keys us",
                "ns/nnz",
            ],
            rows,
        )
    )
    for what in ("sort_pairs_unique_64_bit_keys", "sort_pairs_column_keys"):
        f = fit(
            [
                (r["units"], r["best_s"])
                for r in (rec(n, "6_sort", what, "device") for n in real)
                if r
            ]
        )
        if f:
            out.append(
                "  %s: seconds = %.1f us + %.4f ns * nnz\n"
                % (what, f[0] * 1e6, f[1] * 1e9)
            )

    # Whole-kernel fits.
    rows = []
    for part, what, variant in (
        ("1_fold", "all_rows", "groups+block"),
        ("1_fold", "all_rows", "threads+block"),
        ("1_fold", "all_rows", "groups+block_atomic"),
        ("1_fold", "all_rows", "host"),
        ("3_tightening_scan", "all_rows", "groups+block"),
        ("3_tightening_scan", "all_rows", "threads+block"),
        ("3_tightening_scan", "all_rows_today", "host"),
        ("3_tightening_scan", "all_rows_map", "host"),
        ("4_parallel_rows", "keys", "groups+block"),
        ("4_parallel_rows", "keys", "threads+block"),
        ("4_parallel_rows", "keys", "host"),
        ("4_parallel_rows", "step_total", "device"),
    ):
        for label, low, high in SIZE_CLASSES + (("all", 0, 1e30),):
            members = [
                n
                for n in real
                if low <= instances[n]["nnz"] < high
                and rec(n, part, what, variant)
            ]
            if not members:
                continue
            rates = [
                rec(n, part, what, variant)["best_s"]
                * 1e9
                / rec(n, part, what, variant)["units"]
                for n in members
            ]
            times = [rec(n, part, what, variant)["best_s"] for n in members]
            f = (
                fit(
                    [
                        (
                            rec(n, part, what, variant)["units"],
                            rec(n, part, what, variant)["best_s"],
                        )
                        for n in members
                    ]
                )
                if label == "all"
                else None
            )
            rows.append(
                [
                    part,
                    what,
                    variant,
                    label,
                    len(members),
                    "%.3f" % statistics.median(rates),
                    "%.3f" % min(rates),
                    "%.3f" % max(rates),
                    us(statistics.median(times)),
                    "%.1f" % (f[0] * 1e6) if f else "",
                    "%.4f" % (f[1] * 1e9) if f else "",
                ]
            )
    out.append(
        table(
            "7. Per size class of the instance: ns per nonzero of the whole matrix (median, "
            "smallest, largest), median microseconds, and the fit over all instances",
            [
                "part",
                "step",
                "variant",
                "instances",
                "count",
                "median ns/nnz",
                "min",
                "max",
                "median us",
                "fit fixed us",
                "fit slope ns/nnz",
            ],
            rows,
        )
    )

    # Against the prices of the plan's time model (critique_performance/model.py): a cascade
    # step 200 us + 0.25 ns per work unit, parallel rows 1.5 ms + 0.30 ns per work unit, a
    # rebuild 0.8 ms + 0.6 ns per nonzero. The work of a row map over all rows is taken as
    # W = nonzeros + 8 * rows (PLAN.md section 4); the work of the parallel rows is the
    # engine's first_work of the family in the same pass.
    rows = []
    for name in real:
        info = instances[name]
        work = info["nnz"] + 8 * info["rows"]
        fold = rec(name, "1_fold", "all_rows", "groups+block")
        scan = rec(name, "3_tightening_scan", "all_rows", "groups+block")
        keys = rec(name, "4_parallel_rows", "keys", "groups+block")
        step = rec(name, "4_parallel_rows", "step_total", "device")
        rebuild = rec(name, "5_model_size", "rebuild_total", "device")
        if not (fold and scan and step and rebuild):
            continue
        family = [e["rules"]["parallel_rows"] for e in engines.get(name, [])]
        first_work = family[0]["first_work"] if family else 0
        cascade_price = 200e-6 + 0.25e-9 * work
        parallel_price = 1.5e-3 + 0.30e-9 * first_work
        rebuild_price = 0.8e-3 + 0.6e-9 * info["nnz"]
        rows.append(
            [
                name,
                info["nnz"],
                work,
                "%.4f" % (fold["best_s"] * 1e9 / work),
                "%.4f" % (scan["best_s"] * 1e9 / work),
                "%.4f" % (keys["best_s"] * 1e9 / work),
                us(cascade_price),
                "%.2f" % ((fold["best_s"] + scan["best_s"]) / cascade_price),
                first_work,
                us(parallel_price) if family else "-",
                "%.2f" % (step["best_s"] / parallel_price) if family else "-",
                us(rebuild_price),
                "%.2f" % (rebuild["best_s"] / rebuild_price),
            ]
        )
    out.append(
        table(
            "9. Against the prices of the plan's time model. W = nonzeros + 8 * rows. "
            "'fold+scan / price' is the measured fold of all rows plus the measured scan over "
            "the price of one cascade step of work W (200 us + 0.25 ns * W); 'step / price' is "
            "the measured parallel-rows step (no application) over 1.5 ms + 0.30 ns * the "
            "engine's first_work of the family; 'rebuild / price' is the measured rebuild "
            "over 0.8 ms + 0.6 ns * nnz",
            [
                "instance",
                "nnz",
                "W",
                "fold ns/W",
                "scan ns/W",
                "keys ns/W",
                "cascade price us",
                "fold+scan / price",
                "parallel first_work",
                "parallel price us",
                "step / price",
                "rebuild price us",
                "rebuild / price",
            ],
            rows,
        )
    )

    # The ratios of table 9 per size class, and the steps of the parallel rows per size class.
    rows = []
    for label, low, high in SIZE_CLASSES:
        members = [
            n
            for n in real
            if low <= instances[n]["nnz"] < high
            and rec(n, "5_model_size", "rebuild_total", "device")
        ]
        if not members:
            continue
        cascade, parallel, rebuild, steps = [], [], [], defaultdict(list)
        for name in members:
            info = instances[name]
            work = info["nnz"] + 8 * info["rows"]
            fold = rec(name, "1_fold", "all_rows", "groups+block")
            scan = rec(name, "3_tightening_scan", "all_rows", "groups+block")
            step = rec(name, "4_parallel_rows", "step_total", "device")
            total = rec(name, "5_model_size", "rebuild_total", "device")
            cascade.append(
                (fold["best_s"] + scan["best_s"]) / (200e-6 + 0.25e-9 * work)
            )
            family = [
                e["rules"]["parallel_rows"] for e in engines.get(name, [])
            ]
            if family:
                parallel.append(
                    step["best_s"]
                    / (1.5e-3 + 0.30e-9 * family[0]["first_work"])
                )
            rebuild.append(total["best_s"] / (0.8e-3 + 0.6e-9 * info["nnz"]))
            for what, variant in (
                ("keys", "groups+block"),
                ("select_keyed", "device"),
                ("sort", "device"),
                ("buckets", "device"),
                ("leader_round", "device"),
                ("step_total", "device"),
            ):
                steps[what].append(
                    rec(name, "4_parallel_rows", what, variant)["best_s"]
                )
        rows.append(
            [
                label,
                len(members),
                "%.3f" % statistics.median(cascade),
                "%.3f" % max(cascade),
                "%.3f" % statistics.median(parallel) if parallel else "-",
                "%.3f" % max(parallel) if parallel else "-",
                "%.3f" % statistics.median(rebuild),
                "%.3f" % max(rebuild),
            ]
            + [us(statistics.median(steps[w])) for w in steps]
        )
    out.append(
        table(
            "9b. Per size class: measured over the plan's price (median and largest over the "
            "instances), and the median microseconds of the steps of the parallel rows",
            [
                "instances",
                "count",
                "fold+scan/price",
                "max",
                "parallel step/price",
                "max",
                "rebuild/price",
                "max",
                "keys us",
                "select us",
                "sort us",
                "buckets us",
                "leader us",
                "step us",
            ],
            rows,
        )
    )

    # The spread between the passes.
    rows = []
    for part, what, variant in (
        ("1_fold", "all_rows", "groups+block"),
        ("1_fold", "all_rows", "host"),
        ("2_subset_fold", "rows_100", "compact+lists"),
        ("2_subset_fold", "rows_100", "host"),
        ("3_tightening_scan", "all_rows", "groups+block"),
        ("3_tightening_scan", "all_rows_today", "host"),
        ("4_parallel_rows", "step_total", "device"),
        ("4_parallel_rows", "keys", "host"),
        ("5_model_size", "status_record", "warp_shuffles"),
        ("5_model_size", "compact_mask_rows_all", "select_flagged"),
        ("5_model_size", "rebuild_total", "device"),
        ("6_sort", "sort_pairs_unique_64_bit_keys", "device"),
    ):
        values = sorted(
            r["worst_s"] / r["best_s"]
            for r in (rec(n, part, what, variant) for n in real)
            if r
        )
        if values:
            rows.append(
                [
                    part,
                    what,
                    variant,
                    len(values),
                    "%.3f" % statistics.median(values),
                    "%.3f" % values[int(0.9 * (len(values) - 1))],
                    "%.3f" % values[-1],
                ]
            )
    family = []
    for name in real:
        seconds = [
            e["rules"]["parallel_rows"]["seconds"]
            for e in engines.get(name, [])
        ]
        if len(seconds) > 1 and min(seconds) > 0:
            family.append(max(seconds) / min(seconds))
    if family:
        family.sort()
        rows.append(
            [
                "engine",
                "parallel_rows family seconds",
                "host",
                len(family),
                "%.3f" % statistics.median(family),
                "%.3f" % family[int(0.9 * (len(family) - 1))],
                "%.3f" % family[-1],
            ]
        )
    out.append(
        table(
            "10. Spread between the passes (largest pass over smallest pass), over the instances",
            [
                "part",
                "step",
                "variant",
                "instances",
                "median",
                "90%",
                "largest",
            ],
            rows,
        )
    )

    # Checks with a difference.
    rows = []
    for name in names:
        for check in checks[name]["with_a_difference"]:
            rows.append(
                [
                    name,
                    "FAILED" if check["required"] else "note",
                    check["name"],
                    check["differ"],
                    check["compared"],
                    check["note"],
                    ",".join(str(p) for p in check["passes"]),
                ]
            )
    out.append(
        table(
            "8. Comparisons that found a difference",
            [
                "instance",
                "kind",
                "comparison",
                "differ",
                "of",
                "note",
                "passes",
            ],
            rows,
        )
    )
    text = "\n".join(out)
    open(out_dir / "tables.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
