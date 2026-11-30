# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of hybrid step 7 from the passes of hybrid_step4_run.py.

Usage: step7_table.py <time dir> [<parts dir>]

Seconds of a run: result_t::seconds (the phase plus the engine where the
phase ran). Per instance and side the fastest pass counts, and its split.
STEP7_PASSES=pass1[,pass2] in the environment reads those passes only.
"""

import json
import os
import pathlib
import sys

GIB = float(2**30)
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
# The HiGHS Stage 1 reference on 2u2g-spr-0417 without the malloc setting (stored run).
HIGHS = {"nine": 522.242, "bench": 130.562, "bench from 1e6": 100.209}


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
    t = report.get("transfer") or {}
    by_device = sb.get("built_by") == "device"
    it = {
        "total": seconds(report),
        "call": report.get("call_seconds", 0.0),
        "release": out.get("state_release", 0.0),
        "state": out["state"],
        "state_transfers": (out["state_upload"] + out["state_download"])
        if by_device
        else 0.0,
        "state_upload": out["state_upload"] if by_device else 0.0,
        "state_download": out["state_download"] if by_device else 0.0,
        "state_kernels": out["state_device"] if by_device else 0.0,
        "state_landing": out["state_landing"] if by_device else 0.0,
        "state_host": out["state_host"] if by_device else out["state"],
        "phase": d.get("seconds", 0.0),
        "phase_upload": d.get("upload", 0.0),
        "phase_download": d.get("download", 0.0),
        "phase_kernels": sum((d.get("kernels") or {}).values()),
        "phase_compose": d.get("compose", 0.0),
        "phase_compaction": d.get("compaction", 0.0),
        "filter_kernels": f.get("device_seconds", 0.0),
        "filter_download": f.get("download_seconds", 0.0),
        "filter_apply": f.get("apply_seconds", 0.0),
        "start": out["start"],
        "storage": out["storage"],
        "finish": out["finish"],
        "rules": sum(report["rules"][k]["seconds"] for k in FAMILIES),
        "b_phase_up": d.get("bytes_uploaded", 0),
        "b_phase_down": d.get("bytes_downloaded", 0),
        "b_state_up": sb.get("bytes_uploaded", 0) if by_device else 0,
        "b_state_down": sb.get("bytes_downloaded", 0) if by_device else 0,
        "b_filter": f.get("bytes_downloaded", 0),
    }
    for family in FAMILIES:
        it[family] = report["rules"][family]["seconds"]
    for key in (
        "setup",
        "up",
        "down",
        "wait",
        "finish",
        "helper_pages",
        "helper_stage",
        "helper_work",
        "lock",
        "unlock",
        "bytes_up",
        "bytes_down",
        "bytes_up_staged",
        "bytes_down_locked",
        "bytes_prepared",
        "bytes_locked",
    ):
        it["t_" + key] = t.get(key, 0)
    it["transfers"] = (
        it["phase_upload"]
        + it["phase_download"]
        + it["state_transfers"]
        + it["filter_download"]
    )
    it["b_transfers"] = (
        it["b_phase_up"]
        + it["b_phase_down"]
        + it["b_state_up"]
        + it["b_state_down"]
        + it["b_filter"]
    )
    return it


def load(root):
    """Return {(set, name, side): (split of the fastest pass, nnz)} and the passes."""
    best = {}
    passes = set()
    only = os.environ.get("STEP7_PASSES", "").split(",")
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
    for set_name, label in (
        ("nine", "nine"),
        ("dev", "dev"),
        ("bench", "bench"),
    ):
        names = sorted({n for (s, n, _) in best if s == set_name})
        if not names:
            continue
        side = sorted({sd for (s, _, sd) in best if s == set_name})[0]
        large = [
            n for n in names if best[(set_name, n, side)]["nnz"] >= 1000000
        ]
        out.append(("%s (%d)" % (label, len(names)), set_name, names))
        if len(large) != len(names):
            out.append(
                ("%s from 1e6 (%d)" % (label, len(large)), set_name, large)
            )
    return out


def total(best, set_name, names, side, key="total"):
    """Return the sum of an item over the instances, or None when a run is missing."""
    values = [best.get((set_name, n, side), {}).get(key) for n in names]
    return None if any(v is None for v in values) else sum(values)


def f3(x):
    return "       -" if x is None else "%8.3f" % x


def rate(b, s):
    return "%6.2f GiB %7.3f s %6.1f GiB/s" % (
        b / GIB,
        s,
        b / GIB / s if s > 0 else 0.0,
    )


def main():
    best, passes = load(sys.argv[1])
    sides = [
        s
        for s in ("a", "a2", "e0", "e0t", "e1", "e2", "e3")
        if any(k[2] == s for k in best)
    ]
    print("passes: %s; runs %d" % (", ".join(passes), len(best)))
    print(
        "\n== totals (seconds; result_t::seconds, the smallest of the passes per instance)"
    )
    print(
        "%-22s" % "set"
        + "".join("%9s" % s for s in sides)
        + "   e2 vs a  vs a2  vs e0  vs e1"
    )
    for label, set_name, names in groups(best):
        t = {s: total(best, set_name, names, s) for s in sides}
        line = "%-22s" % label + "".join(" " + f3(t[s]) for s in sides)
        if all(t.get(s) for s in ("a", "a2", "e0", "e1", "e2")):
            line += "   %6.2fx %5.2fx %5.2fx %5.2fx" % (
                t["a"] / t["e2"],
                t["a2"] / t["e2"],
                t["e0"] / t["e2"],
                t["e1"] / t["e2"],
            )
        print(line)
    print(
        "\n== the call from entry to return (call_seconds; the new build's sides)"
    )
    print("%-22s" % "set" + "".join("%9s" % s for s in sides))
    for label, set_name, names in groups(best):
        print(
            "%-22s" % label
            + "".join(
                " "
                + f3(
                    total(best, set_name, names, s, "call")
                    if s not in ("e0", "e0t")
                    else None
                )
                for s in sides
            )
        )
    print("\n== release after the timed part (state_release)")
    for label, set_name, names in groups(best):
        print(
            "%-22s" % label
            + "".join(
                " " + f3(total(best, set_name, names, s, "release"))
                for s in sides
            )
        )
    # The reference was run on 2u2g-spr-0417: STEP7_HIGHS=1 says that the passes are its.
    with_highs = bool(os.environ.get("STEP7_HIGHS"))
    if with_highs:
        print(
            "\n== against the HiGHS Stage 1 reference of 2u2g-spr-0417 without the malloc setting"
        )
    for label, set_name, names in groups(best) if with_highs else []:
        ref = HIGHS.get(label.split(" (")[0])
        e2 = total(best, set_name, names, "e2")
        if ref and e2:
            print(
                "%-22s HiGHS %8.3f  e2 %8.3f  %5.1fx   e0 %5.1fx"
                % (
                    label,
                    ref,
                    e2,
                    ref / e2,
                    ref / total(best, set_name, names, "e0"),
                )
            )

    for label, set_name, names in groups(best):
        if not (
            label.startswith("nine")
            or "from 1e6" in label
            or label.startswith("bench (")
        ):
            continue
        dev_sides = [s for s in sides if s.startswith("e")]
        print("\n== transfers, %s" % label)
        for kind, b, s in (
            ("phase upload", "b_phase_up", "phase_upload"),
            ("phase download", "b_phase_down", "phase_download"),
            ("state build upload", "b_state_up", "state_upload"),
            ("state build download", "b_state_down", "state_download"),
            ("filter download", "b_filter", "filter_download"),
            ("all", "b_transfers", "transfers"),
        ):
            print(
                "%-22s" % kind
                + " | ".join(
                    "%s %s"
                    % (
                        sd,
                        rate(
                            total(best, set_name, names, sd, b),
                            total(best, set_name, names, sd, s),
                        ),
                    )
                    for sd in dev_sides
                )
            )
        print("the layer (new build):")
        for key in (
            "setup",
            "up",
            "down",
            "wait",
            "finish",
            "helper_pages",
            "helper_stage",
            "helper_work",
            "lock",
            "unlock",
        ):
            print(
                "  %-20s" % key
                + "".join(
                    "  %s %7.3f"
                    % (sd, total(best, set_name, names, sd, "t_" + key))
                    for sd in dev_sides
                    if sd not in ("e0", "e0t")
                )
            )
        for key in (
            "bytes_up_staged",
            "bytes_down_locked",
            "bytes_prepared",
            "bytes_locked",
        ):
            print(
                "  %-20s" % key
                + "".join(
                    "  %s %7.2f GiB"
                    % (sd, total(best, set_name, names, sd, "t_" + key) / GIB)
                    for sd in dev_sides
                    if sd not in ("e0", "e0t")
                )
            )
        print("\n== split, %s" % label)
        print("%-26s" % "" + "".join("%9s" % s for s in dev_sides))
        for row, key in (
            ("total", "total"),
            ("device phase", "phase"),
            ("  upload", "phase_upload"),
            ("  kernels", "phase_kernels"),
            ("  compaction", "phase_compaction"),
            ("  download", "phase_download"),
            ("  composition", "phase_compose"),
            ("state build", "state"),
            ("  transfers", "state_transfers"),
            ("  kernels", "state_kernels"),
            ("  landing", "state_landing"),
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
            ("storage", "storage"),
            ("finish (output)", "finish"),
            ("release (after)", "release"),
        ):
            print(
                "%-26s" % row
                + "".join(
                    " " + f3(total(best, set_name, names, s, key))
                    for s in dev_sides
                )
            )

    print("\n== the nine per instance")
    print(
        "%-20s %10s" % ("instance", "nnz")
        + "".join("%9s" % s for s in sides)
        + "  e2 vs a  e2 vs e0"
    )
    nine = sorted(
        {n for (s, n, _) in best if s == "nine"},
        key=lambda n: -best[("nine", n, sides[0])]["nnz"],
    )
    for n in nine:
        row = {s: best.get(("nine", n, s), {}).get("total") for s in sides}
        line = "%-20s %10d" % (n[:20], best[("nine", n, sides[0])]["nnz"])
        line += "".join(" " + f3(row[s]) for s in sides)
        if row.get("a") and row.get("e2") and row.get("e0"):
            line += "  %6.2fx  %6.2fx" % (
                row["a"] / row["e2"],
                row["e0"] / row["e2"],
            )
        print(line)
    print(
        "\n== the nine per instance: transfers in seconds (e0 | e1 | e2 | e3) and bytes of e2"
    )
    for n in nine:
        print(
            "%-20s" % n[:20]
            + " | ".join(
                "%7.3f" % best[("nine", n, s)]["transfers"]
                for s in ("e0", "e1", "e2", "e3")
                if ("nine", n, s) in best
            )
            + "   %6.2f GiB"
            % (
                best[("nine", n, "e2")]["b_transfers"] / GIB
                if ("nine", n, "e2") in best
                else 0
            )
        )

    if len(sys.argv) > 2 and pathlib.Path(sys.argv[2]).is_dir():
        parts, passes = load(sys.argv[2])
        psides = []
        for path in sorted(
            pathlib.Path(sys.argv[2]).glob("pass1/nine/*.json")
        ):
            side = path.name[:-5].rsplit(".", 1)[1]
            if side not in psides:
                psides.append(side)
        names = sorted({n for (s, n, _) in parts if s == "nine"})
        print(
            "\n== the parts of the locked mode, nine (passes %s)"
            % ", ".join(passes)
        )
        rows = (
            ("total", "total"),
            ("call", "call"),
            ("phase upload", "phase_upload"),
            ("phase kernels", "phase_kernels"),
            ("phase compaction", "phase_compaction"),
            ("phase download", "phase_download"),
            ("state transfers", "state_transfers"),
            ("state kernels", "state_kernels"),
            ("state landing", "state_landing"),
            ("state host part", "state_host"),
            ("filter kernels", "filter_kernels"),
            ("filter download", "filter_download"),
            ("all transfers", "transfers"),
            ("host rules", "rules"),
            ("finish (output)", "finish"),
            ("release (after)", "release"),
            ("layer setup", "t_setup"),
            ("layer wait", "t_wait"),
            ("layer finish", "t_finish"),
            ("helper pages", "t_helper_pages"),
            ("helper stage", "t_helper_stage"),
            ("helper work", "t_helper_work"),
            ("lock", "t_lock"),
            ("unlock", "t_unlock"),
        )
        print("%-18s" % "" + "".join("%14s" % s[:13] for s in psides))
        for row, key in rows:
            print(
                "%-18s" % row
                + "".join(
                    "      " + f3(total(parts, "nine", names, s, key))
                    for s in psides
                )
            )


main()
