#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derive the inputs of the M0 time model from the result files of the M0 tasks.

usage: fit_inputs.py            writes results/gpu_s1_m0/model/measured_inputs.{json,txt}

Every input carries its machine, its instance set and its kind (measured, recomputed from
stored data, old figure of the design round). Lines are fitted by least squares with weights
1 / seconds (between the absolute and the relative error); 'calib' is the summed measured
seconds over the summed line, 'q10' and 'q90' are quantiles of measured over the calibrated
line. The model uses line * calib in the central setting, * q90 in the low (unfavourable)
and * q10 in the high (favourable) setting. Kernel, copy and state build lines are fitted on
the relative error (weights 1 / seconds^2) and are not calibrated: one instance with a very
long row would carry the sum.
"""

import glob
import json

from m0_common import (
    CLASSES,
    FAM7,
    G,
    INP,
    OUT,
    SETS,
    cls,
    fnum,
    median,
    os,
    predict,
    quantile,
    read_csv,
    solve,
    stored_summary,
)

V = "node viking-cr-194 (28 CPUs of a shared Xeon 8480CL, one H200)"
E = "node ipp2-0047 (EPYC 7413, 48 CPUs, quiet)"
P = "a shared viking node with one H200 (28 CPUs allowed, load 26 to 42; stored runs, host name not in the files)"


def fitw(xs, ys, power=1.0, nonneg=True):
    k = len(xs[0])
    active = list(range(k))
    while True:
        a = [[0.0] * len(active) for _ in active]
        b = [0.0] * len(active)
        for x, y in zip(xs, ys):
            w = 1.0 / (y**power)
            for i, ii in enumerate(active):
                b[i] += w * x[ii] * y
                for j, jj in enumerate(active):
                    a[i][j] += w * x[ii] * x[jj]
        c = solve(a, b)
        if nonneg and any(v < 0 for v in c):
            del active[min(range(len(active)), key=lambda i: c[i])]
            continue
        out = [0.0] * k
        for i, ii in enumerate(active):
            out[ii] = c[i]
        return out


def line(
    name,
    terms,
    xs,
    ys,
    machine,
    iset,
    source,
    kind="measured",
    classes=None,
    note="",
    power=1.0,
    calibrate=True,
):
    c = fitw(xs, ys, power=power)
    pred = [predict(c, x) for x in xs]
    calib = sum(ys) / sum(pred) if calibrate else 1.0
    r = [y / (p * calib) for y, p in zip(ys, pred)]
    d = dict(
        name=name,
        terms=terms,
        coef=c,
        calib=calib,
        n=len(ys),
        q10=quantile(r, 0.1),
        q25=quantile(r, 0.25),
        q50=quantile(r, 0.5),
        q75=quantile(r, 0.75),
        q90=quantile(r, 0.9),
        machine=machine,
        instance_set=iset,
        source=source,
        kind=kind,
        note=note,
        fit="weights 1 / seconds^%g, %s"
        % (
            power,
            "calibrated to the summed seconds"
            if calibrate
            else "not calibrated",
        ),
        sum_ratio=sum(ys) / sum(pred),
    )
    if classes:
        by = {}
        for cl, y, p in zip(classes, ys, pred):
            s = by.setdefault(cl, [0.0, 0.0, 0])
            s[0] += y
            s[1] += p * calib
            s[2] += 1
        d["class_sum_ratio"] = {
            cl: [by[cl][2], by[cl][0] / by[cl][1]]
            for cl in CLASSES
            if cl in by
        }
    return d


SMALL_STEP = 20000  # listed entries; below it a device step is its fixed cost


def field(r, k):
    return float(r[k])


def step_line(
    name, terms, rs, xs, ys, machine, iset, source, classes, note=""
):
    """A device step line: fitted on the relative error, calibrated apart for small and large steps.

    Small steps (at most SMALL_STEP listed entries) are the many steps below 1e6 nonzeros and cost
    their fixed part; large steps carry the summed seconds from 1e6 nonzeros. For each group:
    calib = summed measured over summed line (central), q10 and q90 of measured over line.
    """
    d = line(
        name,
        terms,
        xs,
        ys,
        machine,
        iset,
        source,
        classes=classes,
        note=note,
        power=2.0,
        calibrate=False,
    )
    pred = [predict(d["coef"], x) for x in xs]
    for grp, pick in (
        ("small", lambda r: float(r["listed_entries"]) <= SMALL_STEP),
        ("large", lambda r: float(r["listed_entries"]) > SMALL_STEP),
    ):
        sel = [i for i, r in enumerate(rs) if pick(r)]
        ratio = [ys[i] / pred[i] for i in sel]
        d[grp] = dict(
            n=len(sel),
            calib=sum(ys[i] for i in sel) / sum(pred[i] for i in sel),
            q10=quantile(ratio, 0.1),
            q50=median(ratio),
            q90=quantile(ratio, 0.9),
        )
    d["small_step_entries"] = SMALL_STEP
    d["fit"] = (
        "weights 1 / seconds^2; calibrated apart for steps up to %d listed entries and above"
        % SMALL_STEP
    )
    return d


def step_central(d, x, entries):
    g = d["small"] if entries <= SMALL_STEP else d["large"]
    return predict(d["coef"], x) * g["calib"]


def device_steps(inputs):
    rows = [
        r
        for r in read_csv(
            os.path.join(INP, "device-steps", "device_steps_reduced.csv")
        )
        if r["instance"] != "special"
    ]
    f = field
    src = "m0/device-steps b6907c1ac: results/gpu_s1_m0/device-steps/json (218 step files without the special model)"
    iset = "218 dumped steps: the ten named instances, five between 5e4 and 1e5, the 30 from 1e6, three of the nine"
    pr = [r for r in rows if r["family"] == "prop"]
    rr = [r for r in rows if r["family"] == "rows"]

    def cl(rs):
        return [cls(f(r, "slots")) for r in rs]

    def has(r):
        return 1.0 if f(r, "findings") > 0 else 0.0

    inputs["dev_prop_step"] = step_line(
        "device propagation step, sweep form, with the fold of the marked rows after it",
        [
            "1",
            "rows + cols + slots of the state",
            "entries of the listed rows",
            "1 if findings > 0",
            "findings",
        ],
        pr,
        [
            (
                1.0,
                f(r, "rows") + f(r, "cols") + f(r, "slots"),
                f(r, "listed_entries"),
                has(r),
                f(r, "findings"),
            )
            for r in pr
        ],
        [f(r, "prop_sweep_s") + f(r, "fold_s") for r in pr],
        V,
        iset,
        src,
        cl(pr),
    )
    best = [
        min(f(r, "prop_sweep_s"), f(r, "prop_cols_s"), f(r, "prop_rows_s"))
        for r in pr
    ]
    inputs["dev_prop_step"]["sum_sweep_s"] = sum(
        f(r, "prop_sweep_s") for r in pr
    )
    inputs["dev_prop_step"]["sum_fold_s"] = sum(f(r, "fold_s") for r in pr)
    inputs["dev_prop_step"]["sum_fastest_form_s"] = sum(best)
    inputs["dev_prop_step"]["sum_host_find_apply_s"] = sum(
        f(r, "host_s") for r in pr
    )
    inputs["dev_prop_step_rows"] = step_line(
        "device propagation step, row-driven form (candidates of the listed rows sorted by column), with the fold after it",
        [
            "1",
            "rows + cols of the state",
            "entries of the listed rows",
            "1 if findings > 0",
            "findings",
        ],
        pr,
        [
            (
                1.0,
                f(r, "rows") + f(r, "cols"),
                f(r, "listed_entries"),
                has(r),
                f(r, "findings"),
            )
            for r in pr
        ],
        [f(r, "prop_rows_s") + f(r, "fold_s") for r in pr],
        V,
        iset,
        src,
        cl(pr),
        note="the reduction per column is serial in this form of the task device-steps; a group reduction would be faster on wide steps",
    )
    # the form with the smaller line, against the fastest form measured
    sw, rw = inputs["dev_prop_step"], inputs["dev_prop_step_rows"]
    pick = 0.0
    right = 0
    for r in pr:
        a = step_central(
            sw,
            (
                1.0,
                f(r, "rows") + f(r, "cols") + f(r, "slots"),
                f(r, "listed_entries"),
                has(r),
                f(r, "findings"),
            ),
            f(r, "listed_entries"),
        )
        b = step_central(
            rw,
            (
                1.0,
                f(r, "rows") + f(r, "cols"),
                f(r, "listed_entries"),
                has(r),
                f(r, "findings"),
            ),
            f(r, "listed_entries"),
        )
        t = f(r, "prop_sweep_s") if a <= b else f(r, "prop_rows_s")
        pick += t
        right += t == min(f(r, "prop_sweep_s"), f(r, "prop_rows_s"))
    inputs["dev_prop_form_choice"] = dict(
        name="propagation form by the smaller of the two lines (sweep, row-driven), on the measured steps",
        summed_seconds_of_the_choice=pick,
        summed_seconds_always_sweep=sum(f(r, "prop_sweep_s") for r in pr),
        summed_seconds_always_rows=sum(f(r, "prop_rows_s") for r in pr),
        summed_seconds_faster_of_the_two=sum(
            min(f(r, "prop_sweep_s"), f(r, "prop_rows_s")) for r in pr
        ),
        steps_where_the_choice_is_the_faster_form=right,
        steps=len(pr),
        machine=V,
        instance_set=iset,
        source=src,
        kind="measured",
    )
    inputs["dev_rows_step"] = step_line(
        "device row-rule step, form rows_cols, with the fold of the marked rows after it",
        [
            "1",
            "rows of the state",
            "live listed rows",
            "entries of the listed rows",
            "1 if findings > 0",
            "findings",
        ],
        rr,
        [
            (
                1.0,
                f(r, "rows"),
                f(r, "listed_live"),
                f(r, "listed_entries"),
                has(r),
                f(r, "findings"),
            )
            for r in rr
        ],
        [f(r, "rows_cols_s") + f(r, "fold_s") for r in rr],
        V,
        iset,
        src,
        cl(rr),
    )
    inputs["dev_rows_step"]["sum_rows_cols_s"] = sum(
        f(r, "rows_cols_s") for r in rr
    )
    inputs["dev_rows_step"]["sum_fold_s"] = sum(f(r, "fold_s") for r in rr)
    inputs["dev_rows_step"]["sum_host_find_apply_s"] = sum(
        f(r, "host_s") for r in rr
    )
    # small steps: the fixed cost as measured, per class
    small = {}
    for fam, rs, key in (
        ("prop", pr, "prop_sweep_s"),
        ("rows", rr, "rows_cols_s"),
    ):
        for with_f in (0, 1):
            v = [
                f(r, key) + f(r, "fold_s")
                for r in rs
                if f(r, "listed_entries") <= 20000
                and (f(r, "findings") > 0) == bool(with_f)
            ]
            small["%s_%s" % (fam, "findings" if with_f else "no_findings")] = (
                dict(
                    n=len(v), smallest=min(v), median=median(v), largest=max(v)
                )
            )
    inputs["dev_small_step_with_fold"] = dict(
        name="device step plus fold, steps with at most 20,000 listed entries (seconds)",
        values=small,
        machine=V,
        instance_set=iset,
        source=src,
        kind="measured",
    )
    # host FIND + APPLY of the batch prototype on the same states
    hp = [
        f(r, "host_s") / f(r, "work_today")
        for r in pr
        if f(r, "work_today") >= 20000
    ]
    hr = [
        f(r, "host_s") / max(1.0, f(r, "listed_live"))
        for r in rr
        if f(r, "listed_live") >= 10000
    ]
    inputs["host_step_batch_proto"] = dict(
        name="host FIND + APPLY of the batch prototype on the dumped states",
        prop_ns_per_work_unit=dict(
            n=len(hp),
            q10=quantile(hp, 0.1) * 1e9,
            median=median(hp) * 1e9,
            q90=quantile(hp, 0.9) * 1e9,
            summed=sum(
                f(r, "host_s") for r in pr if f(r, "work_today") >= 20000
            )
            / sum(
                f(r, "work_today") for r in pr if f(r, "work_today") >= 20000
            )
            * 1e9,
        ),
        rows_ns_per_listed_row=dict(
            n=len(hr),
            q10=quantile(hr, 0.1) * 1e9,
            median=median(hr) * 1e9,
            q90=quantile(hr, 0.9) * 1e9,
        ),
        machine=V + ", one thread",
        instance_set=iset,
        source=src,
        kind="measured",
    )
    # spread between passes
    passes = {}
    for p in (1, 2, 3, 4, 5):
        for r in read_csv(
            os.path.join(INP, "device-steps", "steps_pass%d.csv" % p)
        ):
            if r["instance"] == "special":
                continue
            k = (r["instance"], r["family"], r["call"], r["step"])
            for col in ("host_us", "prop_sweep_us", "rows_cols_us"):
                if r.get(col):
                    passes.setdefault((k, col), []).append(float(r[col]))
    sp = {}
    for col in ("host_us", "prop_sweep_us", "rows_cols_us"):
        for need in (5, 2):
            v = [
                max(x) / min(x) - 1
                for (k, c), x in passes.items()
                if c == col and len(x) >= need
            ]
            sp["%s_%d_passes" % (col, need)] = dict(
                n=len(v),
                median=median(v),
                q90=quantile(v, 0.9),
                largest=max(v),
            )
    inputs["dev_step_pass_spread"] = dict(
        name="smallest time of a step: largest pass over smallest pass, less 1",
        values=sp,
        machine=V,
        instance_set="steps with 5 passes (named and mid) and with at least 2 (plus the 30)",
        source="m0/device-steps b6907c1ac: steps.csv and pass2..pass5/steps.csv",
        kind="measured",
    )


def handover(inputs):
    h = read_csv(os.path.join(INP, "device-steps", "device_handover.csv"))
    f = field
    src = "m0/device-steps b6907c1ac: hand-over blocks of 49 step files (one per instance)"
    iset = "49 instances: 5 mid, 10 named, 30 from 1e6 (28 of the 240 class 1e6 to 1e7, square41, square47), three of the nine, the special model"
    c = fitw(
        [(f(r, "slots"), f(r, "rows"), f(r, "cols")) for r in h],
        [f(r, "bytes") for r in h],
        power=2.0,
    )
    inputs["state_bytes"] = dict(
        name="bytes of the device state of the task device-steps",
        terms=["slots", "rows", "cols"],
        coef=c,
        machine="none (a count)",
        instance_set=iset,
        source=src,
        kind="recomputed",
        note="the plan's formula is 40 per nonzero, 100 per row, 90 per column",
    )
    for k, label in (
        (
            "down_pageable_s",
            "device to host, pageable host memory that exists",
        ),
        ("up_pageable_s", "host to device, pageable"),
        ("down_pinned_s", "device to host, pinned"),
        ("up_pinned_s", "host to device, pinned"),
    ):
        d = line(
            "whole-state copy: " + label,
            ["1", "bytes"],
            [(1.0, f(r, "bytes")) for r in h],
            [f(r, k) for r in h],
            V,
            iset,
            src,
            power=2.0,
            calibrate=False,
        )
        d["GB_per_s"] = 1e-9 / d["coef"][1] / d["calib"]
        inputs["handover_" + k[:-2]] = d
    touch = [
        (f(r, "down_pageable_create_s") - f(r, "down_pageable_s"))
        / f(r, "bytes")
        * 1e9
        for r in h
    ]
    shows = [t for t in touch if t > 0.2]
    pin = [
        (f(r, "down_pinned_create_s") - f(r, "down_pinned_s"))
        / f(r, "bytes")
        * 1e9
        for r in h
    ]
    inputs["host_copy_creation"] = dict(
        name="creating the host copy inside the call, seconds per GB on top of the copy",
        pageable_first_touch=dict(
            n=len(shows),
            of=len(touch),
            q10=quantile(shows, 0.1),
            median=median(shows),
            q90=quantile(shows, 0.9),
        ),
        pinned_alloc=dict(
            n=len(pin),
            q10=quantile(pin, 0.1),
            median=median(pin),
            q90=quantile(pin, 0.9),
        ),
        machine=V,
        instance_set=iset,
        source=src,
        kind="measured",
        note="pageable: only the instances where the creation shows (malloc returned untouched memory)",
    )
    m = [r for r in h if r["launch_sync_s"]]
    inputs["dev_fixed_costs"] = dict(
        name="fixed costs of the device (seconds, median over the instances of the smallest of 200)",
        launch_and_wait=median([f(r, "launch_sync_s") for r in m]),
        launch_and_readback=median([f(r, "launch_readback_s") for r in m]),
        eight_launches_and_readback=median(
            [f(r, "step_launches_s") for r in m]
        ),
        machine=V,
        instance_set="%d instances" % len(m),
        source=src,
        kind="measured",
    )


def kernels(inputs):
    rec = [
        r
        for r in read_csv(os.path.join(INP, "device-kernels", "records.csv"))
        if r["set"] != "special"
    ]
    src = "m0/device-kernels d8ff363de: results/gpu_s1_m0/device-kernels/node_b8e8cec67992/records.csv (smallest of five passes)"
    iset = "50 instances: the 31, the nine, ten of the 240"

    def sel(part, name, variant):
        return [
            r
            for r in rec
            if r["part"] == part
            and r["name"] == name
            and r["variant"] == variant
        ]

    def simple(key, label, part, name, variant, unit_label, units=None):
        rs = sel(part, name, variant)
        xs = [
            (1.0, float(r["units"]) if units is None else units(r)) for r in rs
        ]
        d = line(
            label,
            ["1", unit_label],
            xs,
            [float(r["best_s"]) for r in rs],
            V,
            iset,
            src,
            classes=[cls(float(r["nnz"])) for r in rs],
            power=2.0,
            calibrate=False,
        )
        d["pass_spread_median"] = median(
            [float(r["worst_s"]) / float(r["best_s"]) for r in rs]
        )
        inputs[key] = d

    simple(
        "k_fold_all",
        "fold of all rows (lane groups and blocks)",
        "1_fold",
        "all_rows",
        "groups+block",
        "nonzeros",
    )
    simple(
        "k_fold_all_host",
        "fold of all rows, the engine on the host",
        "1_fold",
        "all_rows",
        "host",
        "nonzeros",
    )
    simple(
        "k_scan_all",
        "tightening scan of all rows (lane groups and blocks)",
        "3_tightening_scan",
        "all_rows",
        "groups+block",
        "nonzeros",
    )
    simple(
        "k_scan_all_host_today",
        "tightening scan of all rows, host, today's form",
        "3_tightening_scan",
        "all_rows_today",
        "host",
        "nonzeros",
    )
    simple(
        "k_par_step",
        "parallel-rows step without application (keys, select, two sorts, buckets, one leader round)",
        "4_parallel_rows",
        "step_total",
        "device",
        "nonzeros",
    )
    simple(
        "k_par_keys_host",
        "parallel-rows keys on the host",
        "4_parallel_rows",
        "keys",
        "host",
        "nonzeros",
    )
    simple(
        "k_compact_rows",
        "mask compaction over all rows (select flagged)",
        "5_model_size",
        "compact_mask_rows_all",
        "select_flagged",
        "lines",
    )
    simple(
        "k_compact_rows_by_class",
        "mask compaction over all rows by length class",
        "5_model_size",
        "compact_mask_rows_all",
        "by_class",
        "lines",
    )
    simple(
        "k_compact_cols",
        "mask compaction over all columns (select flagged)",
        "5_model_size",
        "compact_mask_cols_all",
        "select_flagged",
        "lines",
    )
    simple(
        "k_status",
        "status record by reductions over all lines (warp shuffles)",
        "5_model_size",
        "status_record",
        "warp_shuffles",
        "lines",
    )
    simple(
        "k_partition_rows",
        "partition of the rows by length class",
        "5_model_size",
        "partition_rows",
        "device",
        "lines",
    )
    simple(
        "k_partition_cols",
        "partition of the columns by length class",
        "5_model_size",
        "partition_cols",
        "device",
        "lines",
    )
    simple(
        "k_rebuild_rows",
        "rebuild: row store compacted",
        "5_model_size",
        "rebuild_compact_rows",
        "device",
        "nonzeros",
    )
    simple(
        "k_rebuild_cols",
        "rebuild: column store by the radix sort",
        "5_model_size",
        "rebuild_column_store",
        "device",
        "nonzeros",
    )
    simple(
        "k_rebuild_total",
        "rebuild of both stores with the partitions",
        "5_model_size",
        "rebuild_total",
        "device",
        "nonzeros",
    )
    simple(
        "k_sort_unique",
        "radix sort of pairs with unique 64-bit keys",
        "6_sort",
        "sort_pairs_unique_64_bit_keys",
        "device",
        "nonzeros",
    )
    simple(
        "k_sort_colkeys",
        "radix sort of pairs with column keys",
        "6_sort",
        "sort_pairs_column_keys",
        "device",
        "nonzeros",
    )
    # fold of a marked subset: work unit = entries + 8 per row
    rs = [
        r
        for r in rec
        if r["part"] == "2_subset_fold" and r["variant"] == "compact+lists"
    ]

    def unit(r):
        return json.loads(r["extra"])["entries"] + 8 * float(r["units"])

    d = line(
        "fold of a marked subset of rows (compaction by class, lists, read-back)",
        ["1", "entries + 8 per row"],
        [(1.0, unit(r)) for r in rs],
        [float(r["best_s"]) for r in rs],
        V,
        iset + ", 100 to 1,000,000 marked rows",
        src,
        classes=[cls(float(r["nnz"])) for r in rs],
        power=2.0,
        calibrate=False,
    )
    inputs["k_subset_fold"] = d
    rs = [
        r
        for r in rec
        if r["part"] == "2_subset_fold" and r["variant"] == "host"
    ]
    hs = sum(float(r["best_s"]) for r in rs) / sum(unit(r) for r in rs)
    inputs["k_subset_fold_host"] = dict(
        name="fold of a marked subset, the engine on the host",
        ns_per_unit=hs * 1e9,
        n=len(rs),
        machine=V + ", one thread",
        instance_set=iset,
        source=src,
        kind="measured",
    )
    # scan of the short classes (lane groups), per listed nonzero
    rs = sel("3_tightening_scan", "classes_0_5", "groups")
    inputs["k_scan_short"] = line(
        "tightening scan, rows up to 64 entries (lane groups)",
        ["1", "nonzeros of the class"],
        [(1.0, float(r["units"])) for r in rs],
        [float(r["best_s"]) for r in rs],
        V,
        iset,
        src,
        power=2.0,
        calibrate=False,
    )
    # merge of k new entries into the column store
    mer = {}
    for r in rec:
        if (
            r["part"] == "5_model_size"
            and r["name"].startswith("merge_")
            and r["variant"] in ("per_column", "whole_store_sort")
        ):
            mer.setdefault((r["instance"], r["name"]), {})[r["variant"]] = (
                float(r["best_s"]),
                float(r["nnz"]),
                json.loads(r["extra"]) if r["extra"] else {},
            )
    xs, ys, ws, wy = [], [], [], []
    for (inst, name), v in mer.items():
        if "per_column" in v:
            t, nnz, ex = v["per_column"]
            moved = ex.get("moved_entries", ex.get("moved", None))
            if moved is not None:
                xs.append((1.0, float(moved)))
                ys.append(t)
        if "whole_store_sort" in v:
            t, nnz, ex = v["whole_store_sort"]
            ws.append((1.0, nnz))
            wy.append(t)
    if xs:
        inputs["k_merge_per_column"] = line(
            "merge of new entries, per touched column",
            ["1", "moved entries"],
            xs,
            ys,
            V,
            iset,
            src,
            power=2.0,
            calibrate=False,
        )
    inputs["k_merge_whole_store"] = line(
        "merge of new entries by a sort of the whole column store",
        ["1", "nonzeros"],
        ws,
        wy,
        V,
        iset,
        src,
        power=2.0,
        calibrate=False,
    )
    return rec


def state_build(inputs):
    files = sorted(
        glob.glob(
            os.path.join(
                G,
                "results",
                "stage1",
                "device",
                "state_build_m1",
                "*.review.json",
            )
        )
    )
    files = [f for f in files if os.path.basename(f).count(".") == 2]
    rows = []
    for fn in files:
        d = json.load(open(fn))
        v = [
            x
            for x in d["variants"]
            if x["transpose"] == "radix_sort" and x["transfer"] == "pageable"
        ][0]
        b = dict(zip(d["run_columns"], v["best"]))
        rows.append(
            dict(
                name=d["instance"],
                nnz=d["nnz"],
                rows=d["rows"],
                cols=d["cols"],
                host=d["host"]["state_build_seconds"],
                host_fold=d["host"]["fold_all_rows_seconds"],
                alloc=b["alloc_seconds"],
                upload=b["upload_seconds"],
                device=b["device_seconds"],
                download=b["download_seconds"],
                up_bytes=d["transfer_bytes"]["upload"],
                down_bytes=d["transfer_bytes"]["download"],
                load=d["system"]["loadavg_start"].split()[0],
            )
        )
    src = "results/stage1/device/state_build_m1/*.review.json of the project branch (variant radix_sort, pageable)"
    iset = "%d instances of the testbed: %s" % (
        len(rows),
        ", ".join(r["name"] for r in rows),
    )
    inputs["sb_device"] = line(
        "device state build: device seconds after the upload (transpose with twins, locks, scans)",
        ["1", "nonzeros", "rows + cols"],
        [(1.0, r["nnz"], r["rows"] + r["cols"]) for r in rows],
        [r["device"] for r in rows],
        P,
        iset,
        src,
        kind="recomputed from stored data",
        power=2.0,
        calibrate=False,
    )
    inputs["sb_alloc"] = line(
        "device state build: allocation of the device arrays",
        ["1", "nonzeros"],
        [(1.0, r["nnz"]) for r in rows],
        [r["alloc"] for r in rows],
        P,
        iset,
        src,
        kind="recomputed from stored data",
        power=2.0,
        calibrate=False,
    )
    c = fitw(
        [(r["nnz"], r["rows"], r["cols"]) for r in rows],
        [r["up_bytes"] for r in rows],
        power=2.0,
    )
    inputs["sb_upload_bytes"] = dict(
        name="bytes uploaded by the device state build",
        terms=["nonzeros", "rows", "cols"],
        coef=c,
        machine="none (a count)",
        instance_set=iset,
        source=src,
        kind="recomputed from stored data",
    )
    c = fitw(
        [(r["nnz"], r["rows"], r["cols"]) for r in rows],
        [r["down_bytes"] for r in rows],
        power=2.0,
    )
    inputs["sb_download_bytes"] = dict(
        name="bytes downloaded by the device state build (the whole host state)",
        terms=["nonzeros", "rows", "cols"],
        coef=c,
        machine="none (a count)",
        instance_set=iset,
        source=src,
        kind="recomputed from stored data",
    )
    up = [r["up_bytes"] / r["upload"] / 1e9 for r in rows if r["nnz"] >= 1e6]
    inputs["sb_upload_rate"] = dict(
        name="upload of the input from pageable memory, GB/s (instances from 1e6 nonzeros)",
        n=len(up),
        q10=quantile(up, 0.1),
        median=median(up),
        q90=quantile(up, 0.9),
        machine=P,
        instance_set=iset,
        source=src,
        kind="recomputed from stored data",
    )
    ratio = [
        r["host"] / (r["alloc"] + r["upload"] + r["device"]) for r in rows
    ]
    inputs["sb_host_over_device"] = dict(
        name="host state build over device state build without the download, same runs",
        values={r["name"]: round(x, 1) for r, x in zip(rows, ratio)},
        machine=P,
        instance_set=iset,
        source=src,
        kind="recomputed from stored data",
    )


def host_engine(inputs):
    """Today's engine and the batch prototype on the node: seconds per class, ns per work unit."""
    out = {}
    for key, spec in SETS.items():
        t = read_csv(os.path.join(INP, "prototype-node", spec["times"]))
        st, _ = stored_summary(spec["stored"])
        per = {}
        for r in t:
            c = cls(float(r["nnz"]))
            a = per.setdefault(c, dict(n=0, base=0.0, b7=0.0, s7=0.0, h1=0.0))
            a["n"] += 1
            a["base"] += float(r["base_total"])
            a["b7"] += float(r["b7_total"])
            a["s7"] += float(r["s7_total"])
            a["h1"] += fnum(r.get("h1_core"), 0.0)
        fam = {}
        for f in FAM7:
            w = sum(st[r["instance"]]["rules"][f]["work"] for r in t)
            fam[f] = dict(
                base_ns=sum(float(r["base_" + f]) for r in t) / w * 1e9,
                b7_seconds=sum(float(r["b7_" + f]) for r in t),
                base_seconds=sum(float(r["base_" + f]) for r in t),
                work_today=w,
            )
        out[key] = dict(per_class=per, per_family=fam, passes=spec["passes"])
    inputs["host_engine"] = dict(
        name="today's engine (base) and the batch prototype (b7; s7 = split build) on the node: sum of the smallest seconds",
        values=out,
        machine=V + ", load 15 to 43",
        instance_set="the 240 (5 passes), the 31 (5 passes), the nine (2 passes)",
        source="m0/prototype-node aec7746f6: time_<set>_instances.csv; work counts of the stored runs s1c_m1sw",
        kind="measured",
    )
    # the second series on the 240: lists alone (b4), rounds alone (b3)
    x = read_csv(
        os.path.join(INP, "prototype-node", "time_bench240x_instances.csv")
    )
    per = {}
    for r in x:
        c = cls(float(r["nnz"]))
        a = per.setdefault(c, dict(base=0.0, b3=0.0, b4=0.0, b7=0.0))
        for k in a:
            a[k] += float(r[k + "_total"])
    inputs["host_batch_parts"] = dict(
        name="the batch position taken apart on the 240: ratio to base of ascending lists alone (b4), batch rounds alone (b3), both (b7)",
        values={
            c: dict(
                b3=per[c]["b3"] / per[c]["base"],
                b4=per[c]["b4"] / per[c]["base"],
                b7=per[c]["b7"] / per[c]["base"],
            )
            for c in CLASSES
            if c in per
        },
        machine=V + ", load 30 to 31",
        instance_set="the 240, five passes",
        source="m0/prototype-node aec7746f6: time_bench240x_instances.csv",
        kind="measured",
    )


def probes(inputs):
    """Ratios of the host probes (state without history) on the quiet node."""
    vals = {}
    for key, fn in (
        ("bench240", "node_ipp2-0047_bench240.brief.txt"),
        ("dev31", "node_ipp2-0047_dev31.brief.txt"),
        ("large9", "node_ipp2-0047_nine.brief.txt"),
    ):
        lines = open(os.path.join(INP, "probe-state", fn)).read().splitlines()
        head = lines[1].split()
        tab = {}
        for ln in lines[2:]:
            for c in CLASSES + ["all"]:
                if ln.startswith(c):
                    v = ln[len(c) :].split()
                    tab[c] = dict(zip(head[2:], [float(z) for z in v[2:]]))
                    tab[c]["base_s"] = float(v[1])
            if ln.startswith("per family"):
                break
        vals[key] = tab
    inputs["host_probes"] = dict(
        name="host probes of the state without history, ratio to the probe build's base (lazy fold per side, lists by a mask scan, lane row sums, sorted storage, all four)",
        values=vals,
        machine=E,
        instance_set="the 240 and the 31 (three passes), the nine (one pass)",
        source="m0/probe-state 5a1d65328: node_ipp2-0047_*.brief.txt",
        kind="measured",
        note="ratios only; no second of this machine enters the model",
    )


OLD = {
    "old_cascade_step": dict(
        name="cascade round of the design round's model",
        value="200 us (150 us dual fixing) + 0.25 ns per work unit",
        kind="old figure",
        source="critique_performance/model.py",
    ),
    "old_parallel_rows": dict(
        name="parallel-rows call",
        value="1.5 ms + 0.30 ns per work unit",
        kind="old figure",
        source="critique_performance/model.py",
    ),
    "old_doubleton": dict(
        name="doubleton call",
        value="with findings 2.0 ms + 0.30 ns per work unit + 0.3 ns per nonzero; without 0.1 ms + 0.10 ns per work unit",
        kind="old figure",
        source="critique_performance/model.py",
    ),
    "old_singleton": dict(
        name="singleton-column list",
        value="with findings 0.7 ms, without 0.15 ms, + 0.25 ns per work unit",
        kind="old figure",
        source="critique_performance/model.py",
    ),
    "old_hash": dict(
        name="sum hash on the device",
        value="0.1 ms + 0.1 ns per reduced nonzero",
        kind="old figure",
        source="critique_performance/model.py",
    ),
    "old_output": dict(
        name="output on the device",
        value="0.3 ms + 0.3 ns per nonzero + download of 12 bytes per reduced nonzero",
        kind="old figure",
        source="critique_performance/model.py",
    ),
}


def main():
    inputs = {}
    device_steps(inputs)
    handover(inputs)
    kernels(inputs)
    state_build(inputs)
    host_engine(inputs)
    probes(inputs)
    for k, v in OLD.items():
        v.update(
            machine="none (an assumption of the design round)",
            instance_set="none",
        )
        inputs[k] = v
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "measured_inputs.json"), "w") as f:
        json.dump(inputs, f, indent=1, sort_keys=True)
        f.write("\n")
    w = []
    w.append(
        "INPUTS OF THE M0 TIME MODEL (tools/m0_model/fit_inputs.py). Lines: seconds = sum of coefficient * term;"
    )
    w.append(
        "fitted with weights 1 / seconds; calib = summed measured over summed line; q10, q50, q90 = quantiles of"
    )
    w.append(
        "measured over the calibrated line. The model uses line * calib (central), * q90 (low), * q10 (high)."
    )
    w.append("")
    for k in sorted(inputs):
        d = inputs[k]
        w.append("%s: %s" % (k, d["name"]))
        w.append("    kind: %s | machine: %s" % (d["kind"], d["machine"]))
        w.append("    instance set: %s" % d["instance_set"])
        w.append("    source: %s" % d["source"])
        if "coef" in d and "calib" in d:
            terms = []
            for c, t in zip(d["coef"], d["terms"]):
                terms.append(
                    ("%.1f us" % (c * 1e6))
                    if t.startswith("1")
                    else ("%.4f ns * %s" % (c * 1e9, t))
                )
            w.append("    line: " + " + ".join(terms))
            w.append(
                "    n %d, %s, calib %.3f, measured over calibrated line: q10 %.2f, q25 %.2f, q50 %.2f, q75 %.2f, q90 %.2f; summed measured over summed line %.2f"
                % (
                    d["n"],
                    d["fit"],
                    d["calib"],
                    d["q10"],
                    d["q25"],
                    d["q50"],
                    d["q75"],
                    d["q90"],
                    d["sum_ratio"],
                )
            )
            for grp in ("small", "large"):
                if grp in d:
                    g = d[grp]
                    w.append(
                        "    %s steps (%s %d listed entries): n %d, summed measured over summed line %.2f (central), measured over line q10 %.2f (high), q50 %.2f, q90 %.2f (low)"
                        % (
                            grp,
                            "up to" if grp == "small" else "above",
                            d["small_step_entries"],
                            g["n"],
                            g["calib"],
                            g["q10"],
                            g["q50"],
                            g["q90"],
                        )
                    )
            if "class_sum_ratio" in d:
                w.append(
                    "    summed measured over summed calibrated line per class: "
                    + "; ".join(
                        "%s (%d) %.2f" % (c, v[0], v[1])
                        for c, v in d["class_sum_ratio"].items()
                    )
                )
            if "GB_per_s" in d:
                w.append("    rate %.1f GB/s" % d["GB_per_s"])
        elif "coef" in d:
            w.append(
                "    "
                + " + ".join(
                    "%.3f * %s" % (c, t) for c, t in zip(d["coef"], d["terms"])
                )
            )
        else:
            for kk, vv in d.items():
                if kk not in (
                    "name",
                    "kind",
                    "machine",
                    "instance_set",
                    "source",
                    "note",
                ):
                    w.append("    %s: %s" % (kk, json.dumps(vv)))
        if d.get("note"):
            w.append("    note: " + d["note"])
        w.append("")
    with open(os.path.join(OUT, "measured_inputs.txt"), "w") as f:
        f.write("\n".join(w).rstrip("\n") + "\n")
    print("\n".join(w))


if __name__ == "__main__":
    main()
