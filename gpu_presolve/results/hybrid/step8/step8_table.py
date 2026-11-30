# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of hybrid step 8 from the timed passes of hybrid_step4_run.py.

Usage: step8_table.py <time dir>

Sides: a (CPU tool of the new build), e2 (base build, full hybrid), p0 (new
build, full hybrid without the parallel-rows sub-step), p (new build, full
hybrid). Seconds of a run: result_t::seconds (the phase plus the engine
where the phase ran). Per instance and side the fastest pass counts, and
its split. STEP8_PASSES=pass1[,pass2] in the environment reads those
passes only.
"""

import json
import os
import pathlib
import sys

SIDES = ("a", "e2", "p0", "p")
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


def seconds(report):
    """Return the seconds of a run: phase and engine where the phase ran."""
    d = report.get("device_rounds") or {}
    if d.get("ran"):
        return d["seconds"] + d["engine_seconds"]
    return report["seconds"]


def items(report):
    """Return the split of one run."""
    out = report["seconds_outside_rules"]
    d = report.get("device_rounds") or {}
    f = report.get("filters") or {}
    sb = report.get("state_build") or {}
    kernels = d.get("kernels") or {}
    by_device = sb.get("built_by") == "device"
    it = {
        "total": seconds(report),
        "call": report.get("call_seconds", 0.0),
        "state": out["state"],
        "state_transfers": (out["state_upload"] + out["state_download"])
        if by_device
        else 0.0,
        "state_kernels": out["state_device"] if by_device else 0.0,
        "state_host": out["state_host"] if by_device else out["state"],
        "phase": d.get("seconds", 0.0),
        "phase_upload": d.get("upload", 0.0),
        "phase_download": d.get("download", 0.0),
        "phase_kernels": sum(kernels.values()),
        "phase_parallel": kernels.get("parallel_rows", 0.0),
        "phase_compose": d.get("compose", 0.0),
        "phase_compaction": d.get("compaction", 0.0),
        "phase_alloc": d.get("alloc", 0.0),
        "filter_kernels": f.get("device_seconds", 0.0),
        "filter_download": f.get("download_seconds", 0.0),
        "filter_apply": f.get("apply_seconds", 0.0),
        "start": out["start"],
        "storage": out["storage"],
        "finish": out["finish"],
        "rules": sum(report["rules"][k]["seconds"] for k in FAMILIES),
        "records": d.get("parallel_records", 0),
        "calls": d.get("parallel_calls", 0),
        "kept": 1 if d.get("kept") else 0,
        "rounds": d.get("rounds", 0),
        "engine_nnz": (d.get("model") or {}).get("nnz", 0),
    }
    for family in FAMILIES:
        it[family] = report["rules"][family]["seconds"]
    it["phase_rest"] = it["phase"] - (
        it["phase_upload"]
        + it["phase_kernels"]
        + it["phase_compaction"]
        + it["phase_download"]
        + it["phase_compose"]
    )
    return it


def load(root):
    """Return {(set, name, side): split of the fastest pass} and the passes."""
    best = {}
    passes = set()
    only = os.environ.get("STEP8_PASSES", "").split(",")
    for path in sorted(pathlib.Path(root).glob("pass*/*/*.json")):
        if only != [""] and path.parent.parent.name not in only:
            continue
        name, side = path.name[:-5].rsplit(".", 1)
        report = json.load(open(path))
        if "seconds" not in report:
            print("NO RESULT", path)
            continue
        passes.add(path.parent.parent.name)
        key = (path.parent.name, name, side)
        it = items(report)
        it["nnz"] = report["original"]["nnz"]
        it["status"] = report["status"]
        it["reduced"] = json.dumps(report["reduced"], sort_keys=True)
        if key in best and (best[key]["status"], best[key]["reduced"]) != (
            it["status"],
            it["reduced"],
        ):
            print("RESULT DIFFERS BETWEEN PASSES", key)
        if key not in best or it["total"] < best[key]["total"]:
            best[key] = it
    return best, sorted(passes)


def groups(best):
    """Return [(label, set, names)] of the sets and their parts from 1e6 nonzeros."""
    out = []
    for set_name in ("nine", "dev", "bench"):
        names = sorted({n for (s, n, _) in best if s == set_name})
        if not names:
            continue
        side = sorted({sd for (s, _, sd) in best if s == set_name})[0]
        large = [
            n for n in names if best[(set_name, n, side)]["nnz"] >= 1000000
        ]
        out.append(("%s (%d)" % (set_name, len(names)), set_name, names))
        if large and len(large) != len(names):
            out.append(
                ("%s from 1e6 (%d)" % (set_name, len(large)), set_name, large)
            )
    return out


def total(best, set_name, names, side, key="total"):
    """Return the sum of an item over the instances, or None when a run is missing."""
    values = [best.get((set_name, n, side), {}).get(key) for n in names]
    return None if any(v is None for v in values) else sum(values)


def f3(x):
    return "       -" if x is None else "%8.3f" % x


def slower(best, set_name, names, side, base):
    """Return (count, seconds) of the instances where side is slower than base, and faster."""
    worse = [0, 0.0]
    better = [0, 0.0]
    for n in names:
        a = best.get((set_name, n, side), {}).get("total")
        b = best.get((set_name, n, base), {}).get("total")
        if a is None or b is None:
            continue
        if a > b:
            worse[0] += 1
            worse[1] += a - b
        elif a < b:
            better[0] += 1
            better[1] += b - a
    return worse, better


def main():
    best, passes = load(sys.argv[1])
    sides = [s for s in SIDES if any(k[2] == s for k in best)]
    print("passes: %s; runs %d" % (", ".join(passes), len(best)))
    print(
        "\n== totals (seconds; result_t::seconds, the smallest of the passes per instance)"
    )
    print(
        "%-22s" % "set"
        + "".join("%9s" % s for s in sides)
        + "    p vs a  p vs e2  p vs p0  p0 vs e2"
    )
    for label, set_name, names in groups(best):
        t = {s: total(best, set_name, names, s) for s in sides}
        line = "%-22s" % label + "".join(" " + f3(t[s]) for s in sides)
        if all(t.get(s) for s in SIDES):
            line += "   %6.2fx  %6.3fx  %6.3fx   %6.3fx" % (
                t["a"] / t["p"],
                t["e2"] / t["p"],
                t["p0"] / t["p"],
                t["e2"] / t["p0"],
            )
        print(line)
    print("\n== the call from entry to return (call_seconds)")
    print("%-22s" % "set" + "".join("%9s" % s for s in sides))
    for label, set_name, names in groups(best):
        print(
            "%-22s" % label
            + "".join(
                " " + f3(total(best, set_name, names, s, "call"))
                for s in sides
            )
        )

    print("\n== instances that get slower and faster (seconds in sum)")
    for label, set_name, names in groups(best):
        for side, base in (("p", "p0"), ("p", "e2"), ("p0", "e2")):
            if side not in sides or base not in sides:
                continue
            worse, better = slower(best, set_name, names, side, base)
            print(
                "%-22s %-2s against %-2s: slower %3d (%+.3f s), faster %3d (%+.3f s)"
                % (
                    label,
                    side,
                    base,
                    worse[0],
                    worse[1],
                    better[0],
                    -better[1],
                )
            )

    dev_sides = [s for s in sides if s != "a"]
    for label, set_name, names in groups(best):
        print("\n== split, %s" % label)
        print("%-26s" % "" + "".join("%9s" % s for s in dev_sides))
        for row, key in (
            ("total", "total"),
            ("device phase", "phase"),
            ("  upload", "phase_upload"),
            ("  kernels", "phase_kernels"),
            ("    of them parallel rows", "phase_parallel"),
            ("  compaction", "phase_compaction"),
            ("  download", "phase_download"),
            ("  composition", "phase_compose"),
            ("  rest", "phase_rest"),
            ("  (allocation calls)", "phase_alloc"),
            ("state build", "state"),
            ("  transfers", "state_transfers"),
            ("  kernels", "state_kernels"),
            ("  host part", "state_host"),
            ("filter kernels", "filter_kernels"),
            ("filter download", "filter_download"),
            ("applying the filters", "filter_apply"),
            ("start step", "start"),
            ("host rules", "rules"),
            ("  parallel rows", "parallel_rows"),
            ("  propagation", "propagation"),
            ("  singleton columns", "singleton_cols"),
            ("  doubleton", "doubleton"),
            ("  row rules", "row_rules"),
            ("  tightening", "tightening"),
            ("storage", "storage"),
            ("finish (output)", "finish"),
        ):
            print(
                "%-26s" % row
                + "".join(
                    " " + f3(total(best, set_name, names, s, key))
                    for s in dev_sides
                )
            )
        print(
            "%-26s" % "rows merged on the device"
            + "".join(
                " %8d" % (total(best, set_name, names, s, "records") or 0)
                for s in dev_sides
            )
        )
        print(
            "%-26s" % "phase kept (instances)"
            + "".join(
                " %8d" % (total(best, set_name, names, s, "kept") or 0)
                for s in dev_sides
            )
        )

    nine = sorted(
        {n for (s, n, _) in best if s == "nine"},
        key=lambda n: -best[("nine", n, sides[0])]["nnz"],
    )
    if nine:
        print("\n== the nine per instance")
        print(
            "%-20s %10s" % ("instance", "nnz")
            + "".join("%9s" % s for s in sides)
            + "   p vs a  p vs e2"
        )
    for n in nine:
        row = {s: best.get(("nine", n, s), {}).get("total") for s in sides}
        line = "%-20s %10d" % (n[:20], best[("nine", n, sides[0])]["nnz"])
        line += "".join(" " + f3(row[s]) for s in sides)
        if row.get("a") and row.get("p") and row.get("e2"):
            line += "  %6.2fx  %6.3fx" % (
                row["a"] / row["p"],
                row["e2"] / row["p"],
            )
        print(line)
    if nine and "p" in sides and "p0" in sides:
        print(
            "\n== the nine per instance: without (p0) and with (p) the sub-step: host "
            "parallel rows, the sub-step, the phase, the state build, the rounds, the rows "
            "merged on the device and the nonzeros of the model that the engine got"
        )
        print(
            "%-20s %17s %9s %5s %17s %17s %9s %9s %23s"
            % (
                "instance",
                "host rule p0 | p",
                "sub-step",
                "calls",
                "phase p0 | p",
                "state p0 | p",
                "rounds",
                "dev rows",
                "engine nnz p0 | p",
            )
        )
        for n in nine:
            a, b = best[("nine", n, "p0")], best[("nine", n, "p")]
            print(
                "%-20s %7.3f | %7.3f %9.3f %5d %7.3f | %7.3f %7.3f | %7.3f %4d | %2d %9d %10d | %10d"
                % (
                    n[:20],
                    a["parallel_rows"],
                    b["parallel_rows"],
                    b["phase_parallel"],
                    b["calls"],
                    a["phase"],
                    b["phase"],
                    a["state"],
                    b["state"],
                    a["rounds"],
                    b["rounds"],
                    b["records"],
                    a["engine_nnz"],
                    b["engine_nnz"],
                )
            )
    # The sub-step by size class of the 240: what it costs where it finds nothing.
    for set_name in ("bench", "dev"):
        names = sorted({n for (s, n, _) in best if s == set_name})
        if not names or "p" not in sides or "p0" not in sides:
            continue
        print(
            "\n== %s by nonzeros: p0 | p, the sub-step, the host rule p0 | p"
            % set_name
        )
        for low, high in ((0, 1e5), (1e5, 1e6), (1e6, 1e7), (1e7, 1e12)):
            part = [
                n
                for n in names
                if low <= best[(set_name, n, "p")]["nnz"] < high
            ]
            if not part:
                continue
            print(
                "%8.0e to %8.0e (%3d): %8.3f | %8.3f   sub-step %7.3f   host rule %7.3f | "
                "%7.3f   merged rows %d on %d instances"
                % (
                    low,
                    high,
                    len(part),
                    total(best, set_name, part, "p0"),
                    total(best, set_name, part, "p"),
                    total(best, set_name, part, "p", "phase_parallel"),
                    total(best, set_name, part, "p0", "parallel_rows"),
                    total(best, set_name, part, "p", "parallel_rows"),
                    total(best, set_name, part, "p", "records"),
                    sum(
                        1
                        for n in part
                        if best[(set_name, n, "p")]["records"] > 0
                    ),
                )
            )


main()
