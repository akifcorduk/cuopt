# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of the runs of hybrid_step1_run.py: results, times, rule families.

Usage: hybrid_step1_table.py <run dir> <out dir> [--large <nnz>]
    [--switch <nnz>] [--highs <label>=<summary.json>,...]...

Reads <run dir>/pass<k>/<set>/<name>.<side>.json and writes into <out dir>:
  correctness.csv  per set, instance and pass: status, sizes and hash of both
                   sides, who built the state of the device side, the fallback
  timing.csv       per set and instance, the pass with the smallest total of
                   each side: totals, the state seconds and their split, the
                   context and warm-up seconds, the wall seconds of the tools
  families.csv     per set and instance, from the fastest host pass: seconds of
                   every rule family and of the parts outside the rules
  tables.txt       the same as text: the instances from --large nonzeros, the
                   sums per set, the family table, the result counts
  highs.csv        with --highs: per column the smallest presolve seconds of
                   HiGHS over the summaries of baseline/run_baseline.py
"hybrid with context" is the smallest over the passes of total + context +
warm-up of the device side. "switch" is computed, not run: the host seconds
below --switch nonzeros and the device seconds from there on.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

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
OUTSIDE = ("state", "start", "storage", "finish", "hash")
SPLIT = (
    "state_upload",
    "state_device_alloc",
    "state_device",
    "state_device_free",
    "state_download",
    "state_landing",
    "state_host",
)
# Of the object "state_build" of the device side.
BYTES = (
    "bytes_uploaded",
    "bytes_downloaded",
    "device_bytes_peak",
    "device_bytes_planned",
    "library_bytes",
    "host_bytes",
    "minor_faults",
)


def load(run):
    """Return {(set, name): {side: [report per pass or None]}} and passes."""
    passes = sorted(
        int(p.name[4:]) for p in run.glob("pass*") if p.name[4:].isdigit()
    )
    data = {}
    for index, k in enumerate(passes):
        for path in sorted((run / ("pass%d" % k)).glob("*/*.json")):
            name, side = path.name[: -len(".json")].rsplit(".", 1)
            if side not in ("host", "device"):
                continue
            with open(path) as f:
                report = json.load(f)
            sides = data.setdefault((path.parent.name, name), {})
            sides.setdefault(side, [None] * len(passes))[index] = report
    return data, passes


def result_of(report):
    """Return what two sides must agree on, or None for a failed run."""
    if report is None or report.get("exit_code") != 0:
        return None
    reduced = report["reduced"]
    return (
        report["status"],
        reduced["rows"],
        reduced["cols"],
        reduced["nnz"],
        report["hash"],
    )


def fastest(reports):
    """Return the report with the smallest seconds among the good ones."""
    good = [r for r in reports if result_of(r) is not None]
    return min(good, key=lambda r: r["seconds"]) if good else None


def context_of(report):
    """Return the context and warm-up seconds of a device report."""
    device = report["state_build"].get("device") or {}
    return device.get("context_seconds", 0.0), device.get(
        "warm_up_seconds", 0.0
    )


def highs_seconds(paths):
    """Return per instance the smallest presolve seconds of the summaries."""
    seconds = {}
    for path in paths:
        if not Path(path).is_file():
            continue
        with open(path) as f:
            summary = json.load(f)
        for r in summary["instances"]:
            value = r.get("presolve_seconds")
            if value is None:
                continue
            seconds[r["name"]] = min(value, seconds.get(r["name"], value))
    return seconds


def text_table(header, rows):
    """Return rows as an aligned text table."""
    cells = [header] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[k]) for r in cells) for k in range(len(header))]
    lines = []
    for r in cells:
        line = "  ".join(
            r[k].ljust(widths[k]) if k == 0 else r[k].rjust(widths[k])
            for k in range(len(header))
        )
        lines.append(line.rstrip())
    return "\n".join(lines)


def main():
    """Write the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("out")
    parser.add_argument("--large", type=int, default=1000000)
    parser.add_argument("--switch", type=int, default=1300000)
    parser.add_argument("--highs", action="append", default=[])
    args = parser.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data, passes = load(run)
    text = []

    # Results.
    counts = {}
    differing, fallbacks, failed = [], [], []
    with open(out / "correctness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "set instance pass nnz host_status host_rows host_cols host_nnz "
            "host_hash device_status device_rows device_cols device_nnz "
            "device_hash equal built_by fallback".split()
        )
        for (set_name, name), sides in sorted(data.items()):
            for index, k in enumerate(passes):
                host = sides.get("host", [None] * len(passes))[index]
                device = sides.get("device", [None] * len(passes))[index]
                if host is None and device is None:
                    continue
                a, b = result_of(host), result_of(device)
                c = counts.setdefault(
                    set_name,
                    {
                        "compared": 0,
                        "equal": 0,
                        "differing": 0,
                        "failed": 0,
                        "device_built": 0,
                        "fallbacks": 0,
                    },
                )
                c["compared"] += 1
                where = "%s/%s pass %d" % (set_name, name, k)
                if a is None or b is None:
                    c["failed"] += 1
                    failed.append(
                        "%s: host exit %s, device exit %s"
                        % (
                            where,
                            host and host.get("exit_code"),
                            device and device.get("exit_code"),
                        )
                    )
                    continue
                state = device["state_build"]
                equal = a == b
                c["equal" if equal else "differing"] += 1
                if not equal:
                    differing.append("%s: host %s, device %s" % (where, a, b))
                if state["built_by"] == "device":
                    c["device_built"] += 1
                else:
                    c["fallbacks"] += 1
                    fallbacks.append(
                        "%s: built by %s, fallback %s"
                        % (where, state["built_by"], state["fallback"])
                    )
                w.writerow(
                    [set_name, name, k, host["original"]["nnz"]]
                    + list(a)
                    + list(b)
                    + [int(equal), state["built_by"], state["fallback"]]
                )

    # Times.
    rows = []
    for (set_name, name), sides in sorted(data.items()):
        host = fastest(sides.get("host", []))
        device = fastest(sides.get("device", []))
        if host is None or device is None:
            continue
        with_context = min(
            r["seconds"] + sum(context_of(r))
            for r in sides["device"]
            if result_of(r) is not None
        )
        outside = device["seconds_outside_rules"]
        context, warm = context_of(device)
        row = {
            "set": set_name,
            "instance": name,
            "nnz": host["original"]["nnz"],
            "cpu_total": host["seconds"],
            "hybrid_total": device["seconds"],
            "hybrid_with_context": with_context,
            "cpu_state": host["seconds_outside_rules"]["state"],
            "gpu_state": outside["state"],
            "context": context,
            "warm_up": warm,
            "cpu_wall": min(
                r["tool_wall_seconds"]
                for r in sides["host"]
                if result_of(r) is not None
            ),
            "hybrid_wall": min(
                r["tool_wall_seconds"]
                for r in sides["device"]
                if result_of(r) is not None
            ),
            "built_by": device["state_build"]["built_by"],
            "host_passes": sum(
                result_of(r) is not None for r in sides["host"]
            ),
            "device_passes": sum(
                result_of(r) is not None for r in sides["device"]
            ),
        }
        for key in SPLIT:
            row[key] = outside[key]
        for key in BYTES:
            row[key] = device["state_build"][key]
        row["family"] = {
            name_: host["rules"][name_]["seconds"] for name_ in FAMILIES
        }
        row["outside"] = {
            key: host["seconds_outside_rules"][key] for key in OUTSIDE
        }
        rows.append(row)

    columns = (
        ["set", "instance", "nnz", "cpu_total", "hybrid_total"]
        + ["hybrid_with_context", "cpu_state", "gpu_state"]
        + list(SPLIT)
        + ["context", "warm_up", "cpu_wall", "hybrid_wall", "built_by"]
        + ["host_passes", "device_passes"]
        + list(BYTES)
    )
    with open(out / "timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for row in rows:
            w.writerow(
                [
                    ("%.6f" % row[c]) if isinstance(row[c], float) else row[c]
                    for c in columns
                ]
            )
    with open(out / "families.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["set", "instance", "nnz", "cpu_total"]
            + list(FAMILIES)
            + list(OUTSIDE)
        )
        for row in rows:
            w.writerow(
                [row["set"], row["instance"], row["nnz"]]
                + ["%.6f" % row["cpu_total"]]
                + ["%.6f" % row["family"][k] for k in FAMILIES]
                + ["%.6f" % row["outside"][k] for k in OUTSIDE]
            )

    def ratio(a, b):
        return "%.2f" % (a / b) if b > 0 else "-"

    def time_row(label, nnz, group):
        total = {
            key: sum(r[key] for r in group)
            for key in (
                "cpu_total",
                "hybrid_total",
                "hybrid_with_context",
                "cpu_state",
                "gpu_state",
            )
            + SPLIT
        }
        transfers = total["state_upload"] + total["state_download"]
        kernels = total["state_device"]
        memory = total["state_device_alloc"] + total["state_device_free"]
        return [
            label,
            nnz,
            "%.3f" % total["cpu_total"],
            "%.3f" % total["hybrid_total"],
            ratio(total["cpu_total"], total["hybrid_total"]),
            "%.3f" % total["hybrid_with_context"],
            ratio(total["cpu_total"], total["hybrid_with_context"]),
            "%.3f" % total["cpu_state"],
            "%.3f" % total["gpu_state"],
            ratio(total["cpu_state"], total["gpu_state"]),
            "%.3f" % kernels,
            "%.3f" % transfers,
            "%.3f" % memory,
            "%.3f" % total["state_landing"],
            "%.3f" % total["state_host"],
        ]

    time_header = [
        "instance",
        "nnz",
        "CPU total",
        "hybrid",
        "speedup",
        "hybrid+ctx",
        "speedup",
        "CPU state",
        "GPU state",
        "speedup",
        "kernels",
        "transfers",
        "dev mem",
        "landing",
        "host part",
    ]
    sets = sorted({r["set"] for r in rows})
    text.append(
        "Seconds, the smallest of the passes %s per instance and side. "
        "GPU state = kernels + transfers (upload, download) + dev mem "
        "(device allocation and free) + landing (making the host arrays) + "
        "host part (what the host still writes of the state)."
        % ", ".join(str(k) for k in passes)
    )
    for set_name in sets:
        group = [r for r in rows if r["set"] == set_name]
        large = sorted(
            (r for r in group if r["nnz"] >= args.large),
            key=lambda r: -r["nnz"],
        )
        text.append(
            "\n== %s: the %d instances from %d nonzeros (of %d)"
            % (set_name, len(large), args.large, len(group))
        )
        table = [time_row(r["instance"], r["nnz"], [r]) for r in large]
        table.append(time_row("SUM from %d" % args.large, "", large))
        table.append(time_row("SUM all %d" % len(group), "", group))
        switched = [
            dict(r, hybrid_total=r["cpu_total"], gpu_state=r["cpu_state"])
            if r["nnz"] < args.switch
            else r
            for r in group
        ]
        hybrid = sum(r["hybrid_total"] for r in switched)
        cpu = sum(r["cpu_total"] for r in group)
        text.append(text_table(time_header, table))
        text.append(
            "computed, not run: device from %d nonzeros, host below: "
            "CPU %.3f s, hybrid %.3f s, speedup %s (%d instances on the "
            "device)"
            % (
                args.switch,
                cpu,
                hybrid,
                ratio(cpu, hybrid),
                sum(r["nnz"] >= args.switch for r in group),
            )
        )
        slower = [
            r["instance"] for r in group if r["hybrid_total"] > r["cpu_total"]
        ]
        text.append(
            "hybrid slower than CPU on %d of %d instances%s"
            % (
                len(slower),
                len(group),
                "; the largest of them has %d nonzeros"
                % max(
                    r["nnz"]
                    for r in group
                    if r["hybrid_total"] > r["cpu_total"]
                )
                if slower
                else "",
            )
        )
        contexts = sorted(r["context"] + r["warm_up"] for r in group)
        if contexts:
            median = contexts[len(contexts) // 2]
            text.append(
                "context + warm-up seconds per process: median %.3f, "
                "smallest %.3f, largest %.3f (hybrid+ctx above pays it "
                "once per instance: every instance is a process)"
                % (median, contexts[0], contexts[-1])
            )
            for label, part in (
                ("from %d" % args.large, large),
                ("all %d" % len(group), group),
            ):
                cpu = sum(r["cpu_total"] for r in part)
                once = sum(r["hybrid_total"] for r in part) + median
                text.append(
                    "one context for the whole set (the median, once), %s: "
                    "CPU %.3f s, hybrid %.3f s, speedup %s"
                    % (label, cpu, once, ratio(cpu, once))
                )

    # The sums of each pass, over the instances with a good run of both sides
    # in every pass: how far the passes are apart.
    text.append(
        "\nSums per pass (seconds; instances with both sides in every pass):"
    )
    spread = []
    for set_name in sets:
        for label, low in (("from %d" % args.large, args.large), ("all", 0)):
            group = [
                sides
                for (s, _), sides in sorted(data.items())
                if s == set_name
                and all(
                    result_of(r) is not None for r in sides.get("host", [])
                )
                and all(
                    result_of(r) is not None for r in sides.get("device", [])
                )
                and len(sides.get("host", [])) == len(passes)
                and len(sides.get("device", [])) == len(passes)
                and sides["host"][0]["original"]["nnz"] >= low
            ]
            if not group:
                continue
            row = ["%s %s (%d)" % (set_name, label, len(group))]
            for index in range(len(passes)):
                cpu = sum(g["host"][index]["seconds"] for g in group)
                hybrid = sum(g["device"][index]["seconds"] for g in group)
                row += ["%.3f" % cpu, "%.3f" % hybrid, ratio(cpu, hybrid)]
            spread.append(row)
    spread_header = ["set"]
    for k in passes:
        spread_header += ["CPU p%d" % k, "hybrid p%d" % k, "speedup"]
    text.append(text_table(spread_header, spread))

    # Rule families of the CPU engine.
    short = [name[:9] for name in FAMILIES]
    family_header = (
        ["instance", "nnz", "total"] + short + list(OUTSIDE) + ["other"]
    )

    def family_row(label, nnz, group, share=False):
        total = sum(r["cpu_total"] for r in group)
        parts = [sum(r["family"][k] for r in group) for k in FAMILIES]
        parts += [sum(r["outside"][k] for r in group) for k in OUTSIDE]
        parts.append(total - sum(parts))
        if share:
            return (
                [label, nnz, "100%"]
                + ["%.1f%%" % (100.0 * p / total) for p in parts]
                if total > 0
                else [label, nnz, "-"] + ["-"] * len(parts)
            )
        return [label, nnz, "%.3f" % total] + ["%.3f" % p for p in parts]

    text.append(
        "\nCPU engine (host tool, fastest pass): seconds per rule family "
        "and outside the rules (state = the state build, start = the start "
        "step, storage = compaction and rebuilds, finish = reading the "
        "reduced model out, hash = the hash of the reduced model, other = "
        "the rest of the total)."
    )
    for set_name in sets:
        group = [r for r in rows if r["set"] == set_name]
        large = sorted(
            (r for r in group if r["nnz"] >= args.large),
            key=lambda r: -r["nnz"],
        )
        text.append(
            "\n== %s: the %d instances from %d nonzeros"
            % (set_name, len(large), args.large)
        )
        table = [family_row(r["instance"], r["nnz"], [r]) for r in large]
        table.append(family_row("SUM from %d" % args.large, "", large))
        table.append(family_row("share", "", large, True))
        table.append(family_row("SUM all %d" % len(group), "", group))
        table.append(family_row("share", "", group, True))
        text.append(text_table(family_header, table))

    # HiGHS: the presolve seconds of summaries of baseline/run_baseline.py.
    if args.highs:
        columns_h = []
        for item in args.highs:
            label, paths = item.split("=", 1)
            columns_h.append((label, highs_seconds(paths.split(","))))
        text.append(
            "\nHiGHS presolve seconds (the smallest over the summaries of a "
            "column) beside the CPU engine and the hybrid, per set; each sum "
            "is over the instances that have a time in its HiGHS column."
        )
        highs_rows = []
        for set_name in sets:
            group = sorted(
                (
                    r
                    for r in rows
                    if r["set"] == set_name and r["nnz"] >= args.large
                ),
                key=lambda r: -r["nnz"],
            )
            table, listed = [], []
            for r in group:
                values = [c[1].get(r["instance"]) for c in columns_h]
                if all(v is None for v in values):
                    continue
                listed.append((r, values))
                table.append(
                    [r["instance"], r["nnz"]]
                    + ["%.3f" % r["cpu_total"], "%.3f" % r["hybrid_total"]]
                    + ["-" if v is None else "%.3f" % v for v in values]
                )
                highs_rows.append(
                    [set_name, r["instance"], r["nnz"]]
                    + ["%.6f" % r["cpu_total"], "%.6f" % r["hybrid_total"]]
                    + ["" if v is None else "%.6f" % v for v in values]
                )
            if not table:
                continue
            # One sum per HiGHS column, over the instances that have its time.
            for k, column in enumerate(columns_h):
                have = [(r, v) for r, v in listed if v[k] is not None]
                if not have:
                    continue
                cells = ["-"] * len(columns_h)
                cells[k] = "%.3f" % sum(v[k] for _, v in have)
                table.append(
                    ["SUM of the %d with %s" % (len(have), column[0]), ""]
                    + ["%.3f" % sum(r["cpu_total"] for r, _ in have)]
                    + ["%.3f" % sum(r["hybrid_total"] for r, _ in have)]
                    + cells
                )
            text.append("\n== %s, from %d nonzeros" % (set_name, args.large))
            text.append(
                text_table(
                    ["instance", "nnz", "CPU total", "hybrid"]
                    + [c[0] for c in columns_h],
                    table,
                )
            )
        with open(out / "highs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["set", "instance", "nnz", "cpu_total", "hybrid_total"]
                + [c[0] for c in columns_h]
            )
            w.writerows(highs_rows)

    text.append("\nResults of the device side against the host side:")
    for set_name in sorted(counts):
        c = counts[set_name]
        text.append(
            "  %s: %d compared (instance x pass), %d equal, %d differing, "
            "%d failed runs, %d states built by the device, %d fallbacks"
            % (
                set_name,
                c["compared"],
                c["equal"],
                c["differing"],
                c["failed"],
                c["device_built"],
                c["fallbacks"],
            )
        )
    for title, lines in (
        ("differing", differing),
        ("fallbacks", fallbacks),
        ("failed runs", failed),
    ):
        text.append("%s: %s" % (title, "none" if not lines else ""))
        text.extend("  " + line for line in lines)

    with open(out / "tables.txt", "w") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))
    return 1 if differing or failed else 0


if __name__ == "__main__":
    sys.exit(main())
