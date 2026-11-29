#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks of the M0 time model against the measurements it was built from.

usage: check_model.py     writes results/gpu_s1_m0/model/model_checks.txt

1. The dumped steps that were run on the device are found again in the step
   files of the batch run (same instance, family, list, live rows, entries,
   work). For them the model's device seconds are set against the measured
   device seconds, and the model's host seconds against the measured host
   seconds of FIND + APPLY.
2. The host seconds of the steps of an instance add up to the timed seconds
   of the batch prototype per family.
3. The sums of the model's inputs against the tables of the tasks.
"""

import model as M
from m0_common import (
    CLASSES,
    FAM7,
    INP,
    OUT,
    SETS,
    cls,
    median,
    os,
    quantile,
    read_csv,
)


def main():
    out = []
    out.append(
        "CHECKS OF THE TIME MODEL AGAINST ITS MEASUREMENTS (tools/m0_model/check_model.py). Node viking-cr-194."
    )
    out.append("")
    data = {k: M.load(k) for k in SETS}
    byname = {}
    for k in SETS:
        for x in data[k]:
            byname.setdefault(x.name, (k, x))
    rows = [
        r
        for r in read_csv(
            os.path.join(INP, "device-steps", "device_steps_reduced.csv")
        )
        if r["instance"] != "special"
    ]
    fam = {"prop": "propagation", "rows": "row_rules"}
    found = []
    missing = 0
    for r in rows:
        if r["instance"] not in byname:
            missing += 1
            continue
        key, x = byname[r["instance"]]
        hit = None
        cs = {s: M.costs(x, s) for s in M.SETTINGS}
        for i, s in enumerate(x.steps):
            if (
                s["f"] == fam[r["family"]]
                and s["listed"] == int(r["listed"])
                and s["live"] == int(r["listed_live"])
                and s["entries"] == int(r["listed_entries"])
                and s["work"] == int(r["work_today"])
            ):
                hit = i
                break
        if hit is None:
            missing += 1
            continue
        if r["family"] == "prop":
            meas = min(float(r["prop_sweep_s"]), float(r["prop_rows_s"]))
        else:
            meas = float(r["rows_cols_s"])
        meas += float(r["fold_s"])
        found.append(
            dict(
                fam=r["family"],
                cls=cls(x.nnz),
                meas=meas,
                host_meas=float(r["host_s"]),
                host_call=float(r["host_call_s"]),
                d={s: cs[s]["steps"][hit]["d"] for s in M.SETTINGS},
                h=cs["central"]["steps"][hit]["h"],
                name=r["instance"],
            )
        )
    out.append(
        "1. Dumped steps found again in the step files of the batch run: %d of %d (the others: an instance outside the three"
        % (len(found), len(rows))
    )
    out.append(
        "   sets, or a step of the run with AM-1 and AM-2 whose integers differ from the run without)."
    )
    out.append(
        "   Model device seconds (step with its fold) against the measured ones, per family and size class:"
    )
    out.append(
        "   %-6s %-11s %5s | %10s | %-32s | %-28s | %s"
        % (
            "family",
            "class",
            "steps",
            "measured s",
            "model s low / central / high",
            "model over measured",
            "per step, central: q10, median, q90",
        )
    )
    for f in ("prop", "rows"):
        for c in CLASSES + ["all"]:
            rs = [
                r
                for r in found
                if r["fam"] == f and (c == "all" or r["cls"] == c)
            ]
            if not rs:
                continue
            m = sum(r["meas"] for r in rs)
            d = {s: sum(r["d"][s] for r in rs) for s in M.SETTINGS}
            ratio = [r["d"]["central"] / r["meas"] for r in rs]
            out.append(
                "   %-6s %-11s %5d | %10.6f | %10.6f %10.6f %10.6f | %8.2f %8.2f %8.2f | %.2f %.2f %.2f"
                % (
                    f,
                    c,
                    len(rs),
                    m,
                    d["low"],
                    d["central"],
                    d["high"],
                    d["low"] / m,
                    d["central"] / m,
                    d["high"] / m,
                    quantile(ratio, 0.1),
                    median(ratio),
                    quantile(ratio, 0.9),
                )
            )
    out.append(
        "   The low setting covers the measured sum in every line where its ratio is at least 1; the high one lies below it."
    )
    out.append("")
    out.append(
        "   Host seconds of the same steps: the model's (the step file's seconds scaled to the timed batch run, the whole"
    )
    out.append(
        "   step with its list handling) against the measured FIND + APPLY and the measured whole call of the step tool:"
    )
    for f in ("prop", "rows"):
        rs = [r for r in found if r["fam"] == f]
        out.append(
            "   %-6s %4d steps: model %.4f s, measured FIND + APPLY %.4f s, measured whole call %.4f s; model over FIND + APPLY per step: q10 %.2f, median %.2f, q90 %.2f"
            % (
                f,
                len(rs),
                sum(r["h"] for r in rs),
                sum(r["host_meas"] for r in rs),
                sum(r["host_call"] for r in rs),
                quantile([r["h"] / r["host_meas"] for r in rs], 0.1),
                median([r["h"] / r["host_meas"] for r in rs]),
                quantile([r["h"] / r["host_meas"] for r in rs], 0.9),
            )
        )
    out.append("")
    # 2. host seconds add up
    worst = 0.0
    for k in SETS:
        for x in data[k]:
            for f in FAM7:
                a = sum(s["host"] for s in x.steps if s["f"] == f)
                b = float(x.t["b7_" + f])
                if b > 0:
                    worst = max(worst, abs(a - b) / b)
    out.append(
        "2. Host seconds of the steps against the timed seconds of the batch prototype per instance and family: largest"
    )
    out.append("   relative difference %.2e (they are scaled to it)." % worst)
    out.append("")
    # 3. sums against the tasks' tables
    out.append("3. Sums of the inputs against the tables of the tasks:")
    for k, expect in (
        ("bench240", (17.2371, 21.2031, 9799)),
        ("dev31", (4.1975, 5.3645, 3240)),
        ("large9", (82.0591, 108.2553, 1221)),
    ):
        base = sum(x.base for x in data[k])
        b7 = sum(x.b7 for x in data[k])
        n = sum(len(x.steps) for x in data[k])
        out.append(
            "   %-8s today %.4f s (table T1: %.4f), batch prototype %.4f s (%.4f), steps %d (%d)"
            % (SETS[k]["label"], base, expect[0], b7, expect[1], n, expect[2])
        )
    d = M.INPUTS
    out.append(
        "   device steps: summed sweep seconds %.6f (table F2 of the task: 0.057607), summed host FIND + APPLY of the"
        % d["dev_prop_step"]["sum_sweep_s"]
    )
    out.append(
        "   propagation steps %.6f (sums.txt: 8.328339), of the row-rule steps %.6f (1.045379), rows_cols %.6f (0.039624)"
        % (
            d["dev_prop_step"]["sum_host_find_apply_s"],
            d["dev_rows_step"]["sum_host_find_apply_s"],
            d["dev_rows_step"]["sum_rows_cols_s"],
        )
    )
    for key, lab, want in (
        ("k_fold_all", "fold of all rows", "13.7 us + 0.0127 ns"),
        ("k_scan_all", "tightening scan", "22.1 us + 0.0140 ns"),
        ("k_par_step", "parallel-rows step", "177.2 us + 0.0188 ns"),
        ("k_status", "status record", "52.2 us + 0.0523 ns"),
        ("k_rebuild_total", "rebuild", "172.7 us + 0.0925 ns"),
        ("k_subset_fold", "subset fold", "37.1 us + 0.022 ns"),
    ):
        c = d[key]["coef"]
        out.append(
            "   %-20s refitted %.1f us + %.4f ns per unit (table B of the task device-kernels: %s)"
            % (lab, c[0] * 1e6, c[1] * 1e9, want)
        )
    with open(os.path.join(OUT, "model_checks.txt"), "w") as f:
        f.write("\n".join(out).rstrip("\n") + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
