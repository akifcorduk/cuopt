#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The time model of the Stage 1 GPU plan with the measured inputs of milestone M0 (AM-33 (h)).

A model, not a run: no engine step of the plan exists on a device. What is measured and what
is not is written into every line of costs() below and into measured_inputs.txt.

Machine of every second: node viking-cr-194 (28 CPUs of a shared Xeon 8480CL, one H200):
today's engine, the batch prototype, HiGHS, the device steps and the device kernels were all
timed there in M0. Two inputs come from other machines and are marked: the device seconds of
the state build (stored runs on a shared viking node with an H200) and two ratios of host
probes (ipp2-0047). No second of another machine enters a ratio.

Per instance the model takes
  - today's seconds per part and family (project branch's build, smallest of the passes),
  - the batch prototype's seconds per part and family (GPRS_BATCH=7),
  - the step file of the batch run: one line per step with list, live rows, entries, work,
    findings and host seconds (scaled per family to the timed batch run),
and prices every step on the host and on the device. A policy (the plan's hybrid rule or a
variant) chooses the executor of each step.

Settings: 'central' uses the calibrated lines; 'low' is the unfavourable end of the spread of
the measurements (device lines at the 90% quantile of measured over line, host path at its
high end, parts without a measurement at the old figure); 'high' is the favourable end
(10% quantile, host path at its low end, parts without a measurement at a quarter of the old
figure, which is what the measured parts cost against their old prices).
"""

import json

from m0_common import (
    CASC,
    CLASSES,
    FAM7,
    INP,
    OUT,
    SETS,
    cls,
    fnum,
    os,
    predict,
    read_csv,
    stored_summary,
)

INPUTS = json.load(open(os.path.join(OUT, "measured_inputs.json")))
SETTINGS = ("low", "central", "high")
GIB = 2.0**30


def L(key, x, setting):
    """A measured line at a setting."""
    d = INPUTS[key]
    m = {"low": d["q90"], "central": 1.0, "high": d["q10"]}[setting]
    return predict(d["coef"], x) * d["calib"] * m


def LS(key, x, entries, setting):
    """A measured device step line: small and large steps are calibrated apart."""
    d = INPUTS[key]
    g = d["small"] if entries <= d["small_step_entries"] else d["large"]
    return (
        predict(d["coef"], x)
        * {"low": g["q90"], "central": g["calib"], "high": g["q10"]}[setting]
    )


def U(old_seconds, setting):
    """A part without a measurement: the old figure; a quarter of it in the high setting."""
    return old_seconds * (0.25 if setting == "high" else 1.0)


FIX = INPUTS["dev_fixed_costs"]
TOUCH = INPUTS["host_copy_creation"]["pageable_first_touch"]
B3 = {c: v["b3"] for c, v in INPUTS["host_batch_parts"]["values"].items()}


def touch(setting):
    return {
        "low": TOUCH["q90"],
        "central": TOUCH["median"],
        "high": TOUCH["q10"],
    }[setting]


def state_bytes(x):
    c = INPUTS["state_bytes"]["coef"]
    return c[0] * x["nnz"] + c[1] * x["rows"] + c[2] * x["cols"]


class Instance:
    def __init__(self, name, t, st, steps, stack_bytes):
        self.name = name
        self.nnz, self.rows, self.cols = st["nnz"], st["rows"], st["cols"]
        self.red = st["reduced"]
        self.cls = cls(self.nnz)
        self.rebuilds = st["rebuilds"]
        self.stack_bytes = stack_bytes
        self.explicit_rounds = st.get("explicit", {}).get("rounds", 0)
        self.t = t
        self.base = float(t["base_total"])
        self.b7 = float(t["b7_total"])
        self.h1 = fnum(t.get("h1_core"))
        self.hs = fnum(t.get("hs_core"))
        self.hs_limit = t.get("hs_limit_reached") not in (None, "", "0")
        self.steps = steps
        # host seconds of a step: the trace seconds scaled per family to the timed batch run
        tot = {}
        for s in steps:
            tot[s["f"]] = tot.get(s["f"], 0.0) + s["sec"]
        for s in steps:
            timed = float(t["b7_" + s["f"]])
            s["host"] = (
                s["sec"] * timed / tot[s["f"]]
                if tot[s["f"]] > 0
                else timed / max(1, sum(1 for q in steps if q["f"] == s["f"]))
            )

    def part(self, side, p):
        return float(self.t["%s_%s" % (side, p)])

    def host_path(self, setting):
        """Seconds of the whole call on the host with the batch engine."""
        if setting == "central":
            return self.b7
        if setting == "high":
            return self.base * B3[self.cls]
        return self.b7 * (1.11 if self.nnz >= 1e7 else 1.02)

    def host_scale(self, setting):
        return self.host_path(setting) / self.b7


def load(key):
    spec = SETS[key]
    times = {
        r["instance"]: r
        for r in read_csv(os.path.join(INP, "prototype-node", spec["times"]))
    }
    st, _ = stored_summary(spec["stored"])
    steps = {}
    for r in read_csv(os.path.join(INP, "prototype-node", spec["steps"])):
        steps.setdefault(r["instance"], []).append(
            dict(
                f=r["family"],
                call=int(r["call"]),
                step=int(r["step"]),
                kind=r["kind"],
                listed=int(r["listed"]),
                live=int(r["live"]),
                entries=int(r["entries"]),
                work=int(r["work"]),
                findings=int(r["findings"]),
                sec=float(r["seconds"]),
                nnzb=int(r["nnz_before"]),
            )
        )
    undo = {
        r["instance"]: int(r["stack_bytes"])
        for r in read_csv(
            os.path.join(INP, "prototype-node", "undo_%s.csv" % key)
        )
    }
    out = []
    for name in times:
        ss = sorted(steps.get(name, []), key=lambda s: (s["call"], s["step"]))
        out.append(Instance(name, times[name], st[name], ss, undo[name]))
    return out


def step_work_before(s):
    """W of the hybrid rule: 8 per live listed line plus its entries; the work count for a call."""
    if s["entries"] >= 0:
        return 8 * s["live"] + s["entries"]
    return s["work"]


def dev_step(x, s, setting):
    """Device seconds of one step: (seconds, seconds of it that rest on an old figure or a proxy)."""
    if s["work"] == 0:
        return 0.0, 0.0  # an empty list: the driver launches nothing
    f = s["f"]
    fnd = s["findings"]
    has = 1.0 if fnd > 0 else 0.0
    slots = x.nnz if setting == "low" else s["nnzb"]
    lines = x.rows + x.cols
    ent = max(0, s["entries"])
    rs = INPUTS["dev_rows_step"]

    # the apply phases of a row-rule step with findings (measured there) stand in for an apply that is not measured
    def apply_proxy():
        return U(
            rs["coef"][4] * rs["small"]["calib"] + rs["coef"][5] * fnd, setting
        )

    if f == "propagation":
        # measured: a real propagation step with its fold, 109 dumped steps
        # the form is the smaller of two lines in integers known before the step (H6 as measured)
        sweep = LS(
            "dev_prop_step", (1.0, lines + slots, ent, has, fnd), ent, setting
        )
        rowsf = LS(
            "dev_prop_step_rows", (1.0, lines, ent, has, fnd), ent, setting
        )
        return min(sweep, rowsf), 0.0
    if f == "row_rules":
        # measured: a real row-rule step with its fold, 109 dumped steps
        return LS(
            "dev_rows_step",
            (1.0, x.rows, s["live"], ent, has, fnd),
            ent,
            setting,
        ), 0.0
    if f == "tightening":
        # measured: list compaction by class, the scan, the read-back, the fold of the changed rows
        # proxy: the edit of the rows (scale, sides, coefficients) priced as the apply phases of a row-rule step
        ent = max(0, s["entries"])
        m = (
            L("k_compact_rows_by_class", (1.0, x.rows), setting)
            + L("k_scan_short", (1.0, ent), setting)
            + FIX["launch_and_readback"]
        )
        u = 0.0
        if has:
            m += L("k_subset_fold", (1.0, ent + 8 * s["live"]), setting)
            u = apply_proxy()
        else:
            m += FIX["launch_and_wait"] + FIX["launch_and_readback"]
        old = 200e-6 + 0.25e-9 * s["work"]
        if setting == "low" and old > m + u:
            return old, old
        return m + u, u
    if f == "dual_fixing":
        # measured: compaction of the column mask, launches; proxy: the map itself, the fixings, the records
        m = (
            L("k_compact_cols", (1.0, x.cols), setting)
            + FIX["launch_and_readback"]
        )
        u = U(0.005e-9 * s["live"], setting)
        if has:
            marked = min(
                s["nnzb"],
                fnd
                * (s["nnzb"] / max(1, x.cols))
                * (s["nnzb"] / max(1, x.rows)),
            )
            m += L("k_subset_fold", (1.0, marked), setting) + L(
                "k_compact_cols", (1.0, x.cols), setting
            )
            u += apply_proxy()
        old = 150e-6 + 0.25e-9 * s["work"]
        if setting == "low" and old > m + u:
            return old, old
        return m + u, u
    if f == "parallel_rows":
        if s["work"] == 0:
            return 0.0, 0.0
        # measured: keys, selection, two sorts, buckets, one leader round on the input matrix
        # proxy: the merge step and the subtraction step (two apply phases, a fold, a column merge)
        m = L("k_par_step", (1.0, s["nnzb"]), setting)
        u = 0.0
        if has:
            moved = min(s["nnzb"], fnd * s["nnzb"] / max(1, x.cols))
            m += L(
                "k_subset_fold",
                (1.0, min(s["nnzb"], fnd * s["nnzb"] / max(1, x.rows))),
                setting,
            )
            m += L("k_merge_per_column", (1.0, moved), setting)
            u = 2 * apply_proxy()
        old = 1.5e-3 + 0.30e-9 * s["work"]
        if setting == "low" and old > m + u:
            return old, old
        return m + u, u
    if f == "doubleton":
        if s["work"] == 0:
            return 0.0, 0.0
        # no measurement of the alias pipeline: the old figure; the re-sort term is the measured column merge
        if has:
            moved = min(s["nnzb"], 2 * fnd * s["nnzb"] / max(1, x.cols))
            merge = min(
                L("k_merge_whole_store", (1.0, s["nnzb"]), setting),
                L("k_merge_per_column", (1.0, moved), setting),
            )
            u = U(2.0e-3 + 0.30e-9 * s["work"], setting)
            return u + merge, u
        u = U(0.1e-3 + 0.10e-9 * s["work"], setting)
        return u, u
    if f == "singleton_cols":
        if s["work"] == 0:
            return 0.0, 0.0
        # no measurement: the old figure
        u = U((0.7e-3 if has else 0.15e-3) + 0.25e-9 * s["work"], setting)
        return u, u
    return (
        0.0,
        0.0,
    )  # families without rule work: an empty list needs no device step


STATE_ARRAYS = 49  # arrays of a whole-state hand-over in the task device-steps
INPUT_ARRAYS = (
    9  # row starts, indices, values, two sides, two bounds, cost, type
)
STACK_ARRAYS = 8  # record arrays per kind, the order array, the pool
REDUCED_ARRAYS = 9  # the reduced model, as the input


def copy(key, nbytes, arrays, setting):
    """A copy between host and device.

    The measured line is of a whole state of 49 arrays; its fixed part is
    taken per array (0.63 ms down and 0.44 ms up for 49 arrays into pageable
    memory; the stored state build uploads the 9 input arrays of a small
    model in 0.11 ms).
    """
    d = INPUTS[key]
    m = {"low": d["q90"], "central": 1.0, "high": d["q10"]}[setting]
    return (d["coef"][0] * arrays / STATE_ARRAYS + d["coef"][1] * nbytes) * m


def costs(x, setting):
    """Everything the policies need for one instance at one setting."""
    c = {}
    up_bytes = predict(
        INPUTS["sb_upload_bytes"]["coef"], (x.nnz, x.rows, x.cols)
    )
    # device state build. Stored H200 runs: allocation and device seconds; this node: the upload line,
    # the fold of all rows, the two partitions
    c["upload"] = copy("handover_up_pageable", up_bytes, INPUT_ARRAYS, setting)
    c["stored_other_machine"] = L("sb_alloc", (1.0, x.nnz), setting) + L(
        "sb_device", (1.0, x.nnz, x.rows + x.cols), setting
    )
    c["build"] = (
        c["stored_other_machine"]
        + L("k_fold_all", (1.0, x.nnz), setting)
        + L("k_partition_rows", (1.0, x.rows), setting)
        + L("k_partition_cols", (1.0, x.cols), setting)
    )
    # start step and the switch to explicit bounds: two maps and a compaction each (a proxy from measured launches)
    c["start"] = (1 + x.explicit_rounds) * (
        2 * FIX["launch_and_readback"]
        + L("k_compact_cols", (1.0, x.cols), setting)
    )
    c["rebuild"] = x.rebuilds * L(
        "k_rebuild_total", (1.0, x.nnz), setting
    )  # measured kernel, on the input size
    rec_bytes = float(
        x.stack_bytes
    )  # measured size of the record stack of today's engine
    c["flush"] = (
        copy("handover_down_pageable", rec_bytes, STACK_ARRAYS, setting)
        + rec_bytes / GIB * touch(setting)
        if rec_bytes
        else 0.0
    )
    out_measured = (
        L("k_rebuild_total", (1.0, x.red["nnz"]), setting)
        + L("k_compact_rows", (1.0, x.rows), setting)
        + L("k_compact_cols", (1.0, x.cols), setting)
    )
    out_old = 0.3e-3 + 0.3e-9 * x.nnz
    c["output"] = (
        max(out_measured, out_old) if setting == "low" else out_measured
    )  # proxy: the measured rebuild
    c["hash"] = U(0.1e-3 + 0.1e-9 * x.red["nnz"], setting)  # old figure
    red_bytes = predict(
        INPUTS["sb_upload_bytes"]["coef"],
        (x.red["nnz"], x.red["rows"], x.red["cols"]),
    )
    c["delivery"] = copy(
        "handover_down_pageable", red_bytes, REDUCED_ARRAYS, setting
    ) + red_bytes / GIB * touch(setting)
    c["unmeasured_fixed"] = c["hash"] + c["start"] + c["output"]
    B = state_bytes(dict(nnz=x.nnz, rows=x.rows, cols=x.cols))
    c["B"] = B
    c["down"] = copy("handover_down_pageable", B, STATE_ARRAYS, setting)
    c["up"] = copy("handover_up_pageable", B, STATE_ARRAYS, setting)
    c["create"] = B / GIB * touch(setting)
    hs = x.host_scale(setting)
    c["host_path"] = x.host_path(setting)
    c["host_tail"] = (
        x.part("b7", "storage") + x.part("b7", "finish") + x.part("b7", "hash")
    ) * hs
    c["host_head"] = (x.part("b7", "state") + x.part("b7", "start")) * hs
    steps = []
    for s in x.steps:
        d, u = dev_step(x, s, setting)
        steps.append(
            dict(
                f=s["f"],
                W=step_work_before(s),
                work=s["work"],
                d=d,
                u=u,
                h=s["host"] * hs,
                findings=s["findings"],
                live=s["live"],
                entries=s["entries"],
                call=s["call"],
                step=s["step"],
            )
        )
    c["steps"] = steps
    return c


DRIVER = 2e-6  # host seconds of the driver per device step (an assumption: a few comparisons)

PLAN = dict(
    devmin=1e5,
    cap=16 * 2**20,
    t_down={f: (2e4 if f in CASC else 2e5) for f in FAM7},
    t_up=2e5,
    low_steps=2,
    copy="created",
    delivery="host",
)


def run_policy(x, c, rule):
    """Seconds of one instance under a hybrid rule. rule keys as in PLAN; cap None means no cap."""
    r = dict(
        host=0.0,
        dev=0.0,
        xfer=0.0,
        unmeasured=0.0,
        work=0,
        work_dev=0,
        dev_steps=0,
        host_steps=0,
        switches=0,
        host_path=c["host_path"],
        on_device=0,
        stored=0.0,
    )
    for s in c["steps"]:
        r["work"] += s["work"]
    if x.nnz < rule["devmin"]:
        r["host"] = c["host_path"]
        r["host_steps"] = len(c["steps"])
        r["total"] = r["host"]
        return r
    r["on_device"] = 1
    r["stored"] = c["stored_other_machine"]
    r["dev"] += c["build"] + c["start"]
    r["xfer"] += c["upload"]
    r["unmeasured"] += c["start"]
    cap = rule.get("cap")
    mirror = cap is None or c["B"] <= cap
    on = True
    low = 0
    low_cost = 0.0
    created = False
    rent = rule.get("rent")
    for s in c["steps"]:
        td = rule["t_down"].get(s["f"], 0.0)
        if s["work"] == 0:
            # a call without a list: no device step; on the host it costs what the batch run measured
            if not on:
                r["host"] += s["h"]
            continue
        if on:
            if mirror and s["W"] < td:
                low += 1
                if rent is None:
                    go = low >= rule["low_steps"]
                else:
                    # rent or buy: the low steps since the last large step have cost the device
                    # rent times the price of the hand-over (prices from the driver's own lines)
                    price = c["down"] + (
                        c["create"]
                        if rule["copy"] == "created" and not created
                        else 0.0
                    )
                    go = low_cost >= rent * price
                    low_cost += s["d"]
                if go:
                    on = False
                    low = 0
                    low_cost = 0.0
                    r["switches"] += 1
                    r["xfer"] += c["down"]
                    if rule["copy"] == "created" and not created:
                        r["xfer"] += c["create"]
                        created = True
            else:
                low = 0
                low_cost = 0.0
        else:
            if s["W"] >= rule["t_up"]:
                on = True
                r["switches"] += 1
                r["xfer"] += c["up"]
        if on:
            r["dev"] += s["d"]
            r["unmeasured"] += s["u"]
            r["work_dev"] += s["work"]
            if s["d"] > 0:
                r["dev_steps"] += 1
                r["host"] += DRIVER
        else:
            r["host"] += s["h"]
            r["host_steps"] += 1
    if (not on) and x.red["nnz"] >= rule["t_up"]:
        on = True
        r["switches"] += 1
        r["xfer"] += c["up"]
    r["xfer"] += c["flush"]
    if on:
        r["dev"] += c["rebuild"] + c["output"] + c["hash"]
        r["unmeasured"] += c["output"] + c["hash"]
        if rule["delivery"] == "host":
            r["xfer"] += c["delivery"]
    else:
        r["host"] += c["host_tail"]
    r["total"] = r["host"] + r["dev"] + r["xfer"]
    return r


def aggregate(insts, setting, rule):
    per = {}
    rows = []
    for x in insts:
        c = costs(x, setting)
        r = run_policy(x, c, rule)
        a = per.setdefault(
            x.cls,
            dict(
                n=0,
                today=0.0,
                total=0.0,
                host=0.0,
                dev=0.0,
                xfer=0.0,
                unmeasured=0.0,
                work=0,
                work_dev=0,
                host_path=0.0,
                switches=0,
                dev_steps=0,
                host_steps=0,
                on_device=0,
                stored=0.0,
                slow6=[],
                slow_today=[],
            ),
        )
        a["n"] += 1
        a["today"] += x.base
        for k in (
            "total",
            "host",
            "dev",
            "xfer",
            "stored",
            "unmeasured",
            "work",
            "work_dev",
            "host_path",
            "switches",
            "dev_steps",
            "host_steps",
            "on_device",
        ):
            a[k] += r[k]
        if r["total"] > r["host_path"] + max(0.05 * r["host_path"], 0.002):
            a["slow6"].append((r["total"] / r["host_path"], x.name))
        if r["total"] > x.base + max(0.05 * x.base, 0.002):
            a["slow_today"].append((r["total"] / x.base, x.name))
        rows.append((x, r))
    return per, rows


HEAD = (
    "%-11s %4s %8s | %-26s | %-23s | %-23s | %-23s | %-23s | %6s | %-23s | %8s | %s"
    % (
        "class",
        "n",
        "today s",
        "hybrid s   low  cent  high",
        "today over hybrid",
        "host executor s",
        "copies and first touch s",
        "device s",
        "work %",
        "unmeasured s",
        "stored s",
        "criterion 6 broken, low/central/high",
    )
)


def class_table(label, insts, rule, out):
    out.append(label)
    out.append(HEAD)
    res = {s: aggregate(insts, s, rule) for s in SETTINGS}
    keys = (
        "today",
        "total",
        "host",
        "xfer",
        "dev",
        "work",
        "work_dev",
        "unmeasured",
        "stored",
        "n",
    )
    tot = {s: {k: 0.0 for k in keys} for s in SETTINGS}
    tot_slow = {s: 0 for s in SETTINGS}

    def row(name, a, slow):
        return (
            "%-11s %4d %8.3f | %8.3f %8.3f %8.3f | %7.2f %7.2f %7.2f | %7.3f %7.3f %7.3f | %7.3f %7.3f %7.3f | %7.3f %7.3f %7.3f | %6.1f | %7.3f %7.3f %7.3f | %8.3f | %s"
            % (
                name,
                a["central"]["n"],
                a["central"]["today"],
                a["low"]["total"],
                a["central"]["total"],
                a["high"]["total"],
                a["low"]["today"] / a["low"]["total"],
                a["central"]["today"] / a["central"]["total"],
                a["high"]["today"] / a["high"]["total"],
                a["low"]["host"],
                a["central"]["host"],
                a["high"]["host"],
                a["low"]["xfer"],
                a["central"]["xfer"],
                a["high"]["xfer"],
                a["low"]["dev"],
                a["central"]["dev"],
                a["high"]["dev"],
                100.0
                * a["central"]["work_dev"]
                / max(1, a["central"]["work"]),
                a["low"]["unmeasured"],
                a["central"]["unmeasured"],
                a["high"]["unmeasured"],
                a["central"]["stored"],
                slow,
            )
        )

    for cl in CLASSES:
        if cl not in res["central"][0]:
            continue
        a = {s: res[s][0][cl] for s in SETTINGS}
        for s in SETTINGS:
            for k in keys:
                tot[s][k] += a[s][k]
            tot_slow[s] += len(a[s]["slow6"])
        out.append(
            row(
                cl,
                a,
                "%d / %d / %d" % tuple(len(a[s]["slow6"]) for s in SETTINGS),
            )
        )
    out.append(
        row("all", tot, "%d / %d / %d" % tuple(tot_slow[s] for s in SETTINGS))
    )
    out.append("")
    return res


def rule_with(**kw):
    r = dict(PLAN)
    r.update(kw)
    return r


# T_down per family at the break-even of thresholds.txt 1b (the 240, central), rounded
BREAK_EVEN_W = dict(
    row_rules=20000,
    propagation=5000,
    tightening=20000,
    dual_fixing=20000,
    parallel_rows=16000,
    doubleton=85000,
    singleton_cols=24000,
)
RENT = rule_with(cap=None, t_down=BREAK_EVEN_W, rent=1.0)


def main():
    out = []
    out.append(
        "TIME MODEL OF THE STAGE 1 GPU PLAN WITH THE MEASURED INPUTS OF M0 (tools/m0_model/model.py). A model, not a run."
    )
    out.append(
        "Seconds: node viking-cr-194 (28 CPUs of a shared Xeon 8480CL, one H200). today = the project branch's engine,"
    )
    out.append(
        "smallest of five alternating passes (the nine: two). hybrid = modelled seconds of the plan's engine under the rule named."
    )
    out.append(
        "low / central / high: unfavourable end, calibrated lines, favourable end of the spread of the measurements."
    )
    out.append(
        "hybrid = host executor + copies and first touch + device. host executor: steps and whole calls that the host runs, and"
    )
    out.append(
        "the driver. copies and first touch: upload of the input, download of the record stack and of the reduced model with the"
    )
    out.append(
        "first touch of the host memory they land in, whole-state hand-overs (all of it is host time by AM-30). device: kernels."
    )
    out.append(
        "work %: share of the rule work on the device (work units of the step file; the same in every setting)."
    )
    out.append(
        "unmeasured: seconds of the hybrid that rest on an old figure or a proxy (alias pipeline, singleton columns, hash, the"
    )
    out.append(
        "apply part of tightening, dual fixing and parallel rows, start step, output). Result in host memory unless said."
    )
    out.append(
        "criterion 6 broken: instances slower than the host path of the same engine by more than the larger of 5% and 2 ms."
    )
    out.append(
        "stored s: of the device seconds (central), the allocation and the device seconds of the state build, which come from"
    )
    out.append(
        "stored runs on another shared viking node with an H200; every other second is of viking-cr-194. Not in any figure:"
    )
    out.append(
        "the creation of the device context (0.68 s once per process in the stored runs)."
    )
    out.append("")
    allres = {}
    data = {k: load(k) for k in SETS}
    rules = [
        (
            "R0 the plan's rule: device from 1e5 nonzeros, hand-back up to 16 MiB after 2 low steps (T_down 2e4 cascade, 2e5 structural), return at 2e5, host copy created in the call",
            PLAN,
        ),
        ("R1 device from 1e5 nonzeros, no hand-back", rule_with(cap=0)),
        (
            "R2 device from 2e5 nonzeros, no hand-back",
            rule_with(cap=0, devmin=2e5),
        ),
        (
            "R3 device from 5e4 nonzeros, no hand-back",
            rule_with(cap=0, devmin=5e4),
        ),
        (
            "R4 device from 1e6 nonzeros, no hand-back",
            rule_with(cap=0, devmin=1e6),
        ),
        (
            "R5 device for every instance, no hand-back",
            rule_with(cap=0, devmin=0),
        ),
        (
            "R6 as R1, result left in device arrays (no download)",
            rule_with(cap=0, delivery="device"),
        ),
        (
            "R7 the plan's rule with a warm pool (the host copy is not created in the call)",
            rule_with(copy="warm"),
        ),
        (
            "R8 hand-back by rent or buy: T_down at the break-even of each family (thresholds.txt 1b), the state goes down when the low steps since the last large step have cost the device the price of the hand-over; no size cap; copy created in the call",
            RENT,
        ),
    ]
    for key in SETS:
        for label, rule in rules:
            res = class_table(
                "%s | %s" % (SETS[key]["label"], label), data[key], rule, out
            )
            allres[(key, label[:2])] = res
    with open(os.path.join(OUT, "model_tables.txt"), "w") as f:
        f.write("\n".join(out).rstrip("\n") + "\n")
    print("\n".join(out))
    # per instance, rules R0 and R1, every setting
    for key in SETS:
        with open(os.path.join(OUT, "model_%s_instances.csv" % key), "w") as f:
            f.write(
                "instance,nnz,class,today_s,highs_stage1_ref_s,highs_stock_s,highs_stock_limit_reached"
            )
            for rl in ("R0", "R1"):
                for s in SETTINGS:
                    f.write(
                        ",%s_%s_total_s,%s_%s_host_s,%s_%s_unmeasured_s,%s_%s_work_on_device,%s_%s_switches,%s_%s_host_path_s"
                        % ((rl, s) * 6)
                    )
            f.write("\n")
            for i, x in enumerate(data[key]):
                f.write(
                    "%s,%d,%s,%.6f,%s,%s,%d"
                    % (
                        x.name,
                        x.nnz,
                        x.cls,
                        x.base,
                        "" if x.h1 is None else "%.6f" % x.h1,
                        "" if x.hs is None else "%.6f" % x.hs,
                        1 if x.hs_limit else 0,
                    )
                )
                for rl in ("R0", "R1"):
                    for s in SETTINGS:
                        xx, r = allres[(key, rl)][s][1][i]
                        assert xx is x
                        f.write(
                            ",%.6f,%.6f,%.6f,%.4f,%d,%.6f"
                            % (
                                r["total"],
                                r["host"],
                                r["unmeasured"],
                                r["work_dev"] / max(1, r["work"]),
                                r["switches"],
                                r["host_path"],
                            )
                        )
                f.write("\n")


if __name__ == "__main__":
    main()
