#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thresholds of the hybrid rule from the measured break-evens (M0, AM-33 (h)).

usage: thresholds.py     writes results/gpu_s1_m0/model/thresholds.txt

Seconds: node viking-cr-194 (see model.py). Four questions:
  1. the work of a step from which the device step is faster than the host
     step, per family (T_down);
  2. the model size from which the device is used at all (device_min_nnz);
  3. whether a hand-back of the state to the host pays once the copy and
     the creation of the host memory are counted;
  4. the forest threshold.
For each the instances that decide it.
"""

import json

import model as M
from m0_common import (
    CASC,
    FAM7,
    INP,
    OUT,
    SETS,
    median,
    os,
    quantile,
    read_csv,
)

MIB = 2.0**20
SETTINGS = M.SETTINGS
PROVISIONAL = {f: (2e4 if f in CASC else 2e5) for f in FAM7}
KEY = {}  # the key numbers, written to thresholds.json for criteria.py


def paired_break_even(out):
    """Host against device on the dumped steps: both sides measured."""
    rows = [
        r
        for r in read_csv(
            os.path.join(INP, "device-steps", "device_steps_reduced.csv")
        )
        if r["instance"] != "special"
    ]
    out.append(
        "1a. MEASURED, both sides, on the dumped states (218 steps: the ten named instances, five between 5e4 and"
    )
    out.append(
        "    1e5, the 30 from 1e6, three of the nine; node viking-cr-194). Host = FIND + APPLY of the batch prototype,"
    )
    out.append(
        "    one thread; device = the step (propagation: the faster of sweep and row-driven) plus the fold after it."
    )
    out.append(
        "    W = 8 per live listed row + entries of the listed rows (the hybrid rule's unit, known before the step)."
    )
    for fam, label in (("prop", "propagation"), ("rows", "row rules")):
        rs = [r for r in rows if r["family"] == fam]
        pts = []
        for r in rs:
            w = 8 * float(r["listed_live"]) + float(r["listed_entries"])
            if fam == "prop":
                d = min(float(r["prop_sweep_s"]), float(r["prop_rows_s"]))
            else:
                d = float(r["rows_cols_s"])
            d += float(r["fold_s"])
            pts.append((w, float(r["host_s"]), d, r))
        pts.sort(key=lambda t: t[0])
        best = None
        for k in range(len(pts) + 1):
            t = sum(p[1] for p in pts[:k]) + sum(p[2] for p in pts[k:])
            if best is None or t < best[0]:
                best = (t, k)
        thr = pts[best[1]][0] if best[1] < len(pts) else float("inf")
        host_wins = [p for p in pts if p[1] < p[2]]
        dev_wins = [p for p in pts if p[1] >= p[2]]
        out.append(
            "    %-11s %3d steps: the host is faster on %d (largest W %d), the device on %d (smallest W %d)."
            % (
                label,
                len(pts),
                len(host_wins),
                max(p[0] for p in host_wins),
                len(dev_wins),
                min(p[0] for p in dev_wins),
            )
        )
        out.append(
            "                threshold on W with the smallest summed seconds: %d (sum %.6f s; always device %.6f s; always host %.6f s;"
            % (
                thr,
                best[0],
                sum(p[2] for p in pts),
                sum(p[1] for p in pts),
            )
        )
        out.append(
            "                the faster of the two each %.6f s). Provisional T_down 20,000 over this threshold: %.1f."
            % (sum(min(p[1], p[2]) for p in pts), 2e4 / thr)
        )
        # interval of thresholds within 1% of the best sum
        ok = []
        for k in range(len(pts) + 1):
            t = sum(p[1] for p in pts[:k]) + sum(p[2] for p in pts[k:])
            if t <= 1.01 * best[0] and k < len(pts):
                ok.append(pts[k][0])
        KEY.setdefault("paired", {})[fam] = dict(
            steps=len(pts),
            threshold=thr,
            within_1_percent=[min(ok), max(ok)],
            host_faster_steps=len(host_wins),
            largest_w_host_faster=max(p[0] for p in host_wins),
            smallest_w_device_faster=min(p[0] for p in dev_wins),
        )
        out.append(
            "                thresholds within 1%% of the smallest sum: W from %d to %d."
            % (min(ok), max(ok))
        )
        near = sorted(pts, key=lambda p: abs(p[1] - p[2]) / max(p[1], p[2]))[
            :6
        ]
        out.append(
            "                steps nearest to the break-even (W, host us, device us): "
            + "; ".join(
                "%s c%s s%s W %d, %.0f, %.0f"
                % (
                    p[3]["instance"],
                    p[3]["call"],
                    p[3]["step"],
                    p[0],
                    p[1] * 1e6,
                    p[2] * 1e6,
                )
                for p in near
            )
        )
    out.append("")


def family_thresholds(data, out):
    """Per family: the threshold on W that minimises the summed seconds of the recorded steps."""
    out.append(
        "1b. FROM THE STEP FILES OF THE BATCH RUN (every step of every instance; host seconds of the batch prototype on the"
    )
    out.append(
        "    node, device seconds from the model's lines). Per family the threshold T on W such that steps below T on the host"
    )
    out.append(
        "    and the others on the device give the smallest summed seconds, hand-overs not counted (the break-even of the"
    )
    out.append(
        "    family). 'gain' is that sum against every step on the device: the most a hand-back could save for the family."
    )
    out.append(
        "    Device lines: row rules and propagation measured; tightening, dual fixing and parallel rows measured in parts;"
    )
    out.append(
        "    doubleton and singleton columns are the old figures (marked *)."
    )
    out.append(
        "    %-9s %-15s %7s | %-32s | %-32s | %-26s | %s"
        % (
            "set",
            "family",
            "steps",
            "break-even W  low / central / high",
            "gain s        low / central / high",
            "provisional T_down / break-even",
            "instances with the largest gain (central)",
        )
    )
    result = {}
    for key in SETS:
        for f in FAM7:
            thr = {}
            gain = {}
            top = []
            nsteps = 0
            for setting in SETTINGS:
                pts = []
                for x in data[key]:
                    c = M.costs(x, setting)
                    for s in c["steps"]:
                        if s["f"] == f and s["work"] > 0:
                            pts.append((s["W"], s["h"], s["d"], x.name))
                pts.sort(key=lambda t: t[0])
                nsteps = len(pts)
                # prefix scan for the best threshold
                tot_d = sum(p[2] for p in pts)
                best = (tot_d, 0)
                run = tot_d
                for k, p in enumerate(pts):
                    run += p[1] - p[2]
                    if run < best[0] - 1e-12:
                        best = (run, k + 1)
                thr[setting] = (
                    pts[best[1]][0] if best[1] < len(pts) else float("inf")
                )
                if best[1] == 0:
                    thr[setting] = 0
                gain[setting] = tot_d - best[0]
                if setting == "central":
                    per = {}
                    for p in pts[: best[1]]:
                        per[p[3]] = per.get(p[3], 0.0) + p[2] - p[1]
                    top = sorted(per.items(), key=lambda t: -t[1])[:4]
            result[(key, f)] = thr
            KEY.setdefault("family", {}).setdefault(key, {})[f] = dict(
                steps=nsteps,
                break_even=dict(thr),
                gain=dict(gain),
                provisional=PROVISIONAL[f],
            )
            out.append(
                "    %-9s %-15s %7d | %10.0f %10.0f %10.0f | %10.4f %10.4f %10.4f | %8.1f %8.1f %8.1f | %s"
                % (
                    SETS[key]["label"],
                    f + ("*" if f in ("doubleton", "singleton_cols") else ""),
                    nsteps,
                    thr["low"],
                    thr["central"],
                    thr["high"],
                    gain["low"],
                    gain["central"],
                    gain["high"],
                    PROVISIONAL[f] / max(1.0, thr["low"]),
                    PROVISIONAL[f] / max(1.0, thr["central"]),
                    PROVISIONAL[f] / max(1.0, thr["high"]),
                    ", ".join("%s %.4f" % t for t in top),
                )
            )
    out.append("")
    return result


def size_threshold(data, out):
    out.append(
        "2. THE SIZE FROM WHICH THE DEVICE IS USED AT ALL (device_min_nnz). Per instance: the host path of the same engine"
    )
    out.append(
        "   (the batch prototype on the node) against every step on the device, result in host memory, no hand-back."
    )
    bands = [
        (0, 2e4),
        (2e4, 5e4),
        (5e4, 1e5),
        (1e5, 2e5),
        (2e5, 5e5),
        (5e5, 1e6),
        (1e6, 1e7),
        (1e7, 1e12),
    ]
    rule = M.rule_with(cap=0, devmin=0)
    per = {}
    for key in ("bench240", "dev31"):
        for setting in SETTINGS:
            rows = []
            for x in data[key]:
                c = M.costs(x, setting)
                r = M.run_policy(x, c, rule)
                rows.append(
                    (x.nnz, x.name, c["host_path"], r["total"], x.base)
                )
            per[(key, setting)] = sorted(rows)
    for key in ("bench240", "dev31"):
        out.append(
            "   %s: instances where the device is faster than the host path / all; summed seconds host path -> device (central);"
            % SETS[key]["label"]
        )
        out.append(
            "   %-14s %4s | %-22s | %-26s | %s"
            % (
                "nonzeros",
                "n",
                "device faster low/cen/high",
                "host path s -> device s",
                "today s",
            )
        )
        for lo, hi in bands:
            cnt = []
            for setting in SETTINGS:
                rs = [r for r in per[(key, setting)] if lo <= r[0] < hi]
                cnt.append(sum(1 for r in rs if r[3] < r[2]))
            rs = [r for r in per[(key, "central")] if lo <= r[0] < hi]
            if not rs:
                continue
            out.append(
                "   %-14s %4d | %6d %6d %6d   | %9.3f -> %9.3f     | %.3f"
                % (
                    "%.0e to %.0e" % (lo, hi) if hi < 1e12 else "from 1e7",
                    len(rs),
                    cnt[0],
                    cnt[1],
                    cnt[2],
                    sum(r[2] for r in rs),
                    sum(r[3] for r in rs),
                    sum(r[4] for r in rs),
                )
            )
        for setting in SETTINGS:
            rs = per[(key, setting)]
            best = None
            for thr in [0] + [r[0] for r in rs] + [1e12]:
                t = sum(r[2] if r[0] < thr else r[3] for r in rs)
                if best is None or t < best[0] - 1e-12:
                    best = (t, thr)
            grid = {}
            for thr in (0, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6):
                grid[thr] = sum(r[2] if r[0] < thr else r[3] for r in rs)
            host_wins_above = [r for r in rs if r[3] >= r[2]]
            dev_wins_below = [r for r in rs if r[3] < r[2]]
            # the same with the rent-or-buy hand-back (model.RENT) on the device side
            rent_rule = dict(M.RENT, devmin=0)
            rr = []
            for x in data[key]:
                c = M.costs(x, setting)
                rr.append(
                    (
                        x.nnz,
                        c["host_path"],
                        M.run_policy(x, c, rent_rule)["total"],
                    )
                )
            rr.sort()
            best_r = None
            for thr in [0] + [r[0] for r in rr] + [1e12]:
                t = sum(r[1] if r[0] < thr else r[2] for r in rr)
                if best_r is None or t < best_r[0] - 1e-12:
                    best_r = (t, thr)
            grid_r = {
                thr: sum(r[1] if r[0] < thr else r[2] for r in rr)
                for thr in (0, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6)
            }
            KEY.setdefault("size", {}).setdefault(key, {})[setting] = dict(
                no_hand_back=dict(
                    best=best[1],
                    seconds=best[0],
                    grid={"%g" % k: v for k, v in grid.items()},
                ),
                rent_or_buy=dict(
                    best=best_r[1],
                    seconds=best_r[0],
                    grid={"%g" % k: v for k, v in grid_r.items()},
                ),
            )
            out.append(
                "   %-7s smallest summed seconds at device_min_nnz = %d (%.3f s); at 0: %.3f, 2e4: %.3f, 5e4: %.3f, 1e5: %.3f, 2e5: %.3f, 5e5: %.3f, 1e6: %.3f"
                % (
                    setting,
                    best[1],
                    best[0],
                    grid[0],
                    grid[2e4],
                    grid[5e4],
                    grid[1e5],
                    grid[2e5],
                    grid[5e5],
                    grid[1e6],
                )
            )
            out.append(
                "           with the rent-or-buy hand-back (3c): smallest at %d (%.3f s); at 0: %.3f, 2e4: %.3f, 5e4: %.3f, 1e5: %.3f, 2e5: %.3f, 5e5: %.3f, 1e6: %.3f"
                % (
                    best_r[1],
                    best_r[0],
                    grid_r[0],
                    grid_r[2e4],
                    grid_r[5e4],
                    grid_r[1e5],
                    grid_r[2e5],
                    grid_r[5e5],
                    grid_r[1e6],
                )
            )
            out.append(
                "           largest instances where the host path wins: %s"
                % "; ".join(
                    "%s %d nnz (host %.1f ms, device %.1f ms)"
                    % (r[1], r[0], r[2] * 1e3, r[3] * 1e3)
                    for r in host_wins_above[-5:]
                )
            )
            out.append(
                "           smallest instances where the device wins:   %s"
                % "; ".join(
                    "%s %d nnz (host %.1f ms, device %.1f ms)"
                    % (r[1], r[0], r[2] * 1e3, r[3] * 1e3)
                    for r in dev_wins_below[:5]
                )
            )
        out.append("")
    # criterion 6 at the candidate thresholds: instances that the device makes slower than the host path
    out.append(
        "   Instances from the threshold that every-step-on-the-device makes slower than the host path by more than the larger"
    )
    out.append("   of 5% and 2 ms (criterion 6), low / central / high:")
    for key in ("bench240", "dev31"):
        for thr in (5e4, 1e5, 2e5, 5e5):
            line = []
            names = {}
            for setting in SETTINGS:
                bad = [
                    r
                    for r in per[(key, setting)]
                    if r[0] >= thr and r[3] > r[2] + max(0.05 * r[2], 0.002)
                ]
                line.append(len(bad))
                names[setting] = bad
            out.append(
                "   %-8s device_min_nnz %7d: %d / %d / %d   central: %s"
                % (
                    SETS[key]["label"],
                    thr,
                    line[0],
                    line[1],
                    line[2],
                    ", ".join(
                        "%s (%d nnz, x%.2f)" % (r[1], r[0], r[3] / r[2])
                        for r in names["central"]
                    )
                    or "none",
                )
            )
    out.append("")
    return per


def best_tail(x, c, copy):
    """The best single hand-back: steps before k on the device, the rest and the output on the host."""
    steps = [s for s in c["steps"]]
    head = c["upload"] + c["build"] + c["start"]
    nd = sum(1 for s in steps if s["d"] > 0)
    all_dev = (
        head
        + sum(s["d"] for s in steps)
        + M.DRIVER * nd
        + c["rebuild"]
        + c["flush"]
        + c["output"]
        + c["hash"]
        + c["delivery"]
    )
    down = c["down"] + (c["create"] if copy == "created" else 0.0)
    suffix_h = [0.0] * (len(steps) + 1)
    for i in range(len(steps) - 1, -1, -1):
        suffix_h[i] = suffix_h[i + 1] + steps[i]["h"]
    best = (all_dev, len(steps))
    run = head
    for k in range(len(steps) + 1):
        t = run + down + suffix_h[k] + c["host_tail"] + c["flush"]
        if t < best[0]:
            best = (t, k)
        if k < len(steps):
            run += steps[k]["d"] + (M.DRIVER if steps[k]["d"] > 0 else 0.0)
    return all_dev, best[0], best[1], len(steps)


def hand_back(data, out):
    dn = M.INPUTS["handover_down_pageable"]["coef"]
    up = M.INPUTS["handover_up_pageable"]["coef"]
    tc = M.INPUTS["host_copy_creation"]["pageable_first_touch"]
    sb = M.INPUTS["state_bytes"]["coef"]
    out.append(
        "3. DOES A HAND-BACK OF THE STATE TO THE HOST PAY? Measured (49 instances): a whole-state copy down costs"
    )
    out.append(
        "   %.2f ms + bytes at %.1f GB/s into pageable memory that exists, up %.2f ms + bytes at %.1f GB/s; creating the host"
        % (dn[0] * 1e3, 1e-9 / dn[1], up[0] * 1e3, 1e-9 / up[1])
    )
    out.append(
        "   copy in the call adds %.2f s per GB (first touch; %.2f to %.2f). State bytes = %.0f per nonzero + %.0f per row"
        % (tc["median"], tc["q10"], tc["q90"], sb[0], sb[1])
    )
    out.append("   + %.0f per column." % sb[2])
    out.append(
        "   3a. The best single hand-back per instance (steps up to k on the device, then the state goes down and the host"
    )
    out.append(
        "       finishes, output and hash included), against every step on the device. Instances from 1e5 nonzeros."
    )
    out.append(
        "       'pays' = saves more than the larger of 5% and 2 ms of the all-device seconds."
    )
    bands = [
        (0, 4),
        (4, 8),
        (8, 16),
        (16, 32),
        (32, 64),
        (64, 128),
        (128, 1e9),
    ]
    summary = {}
    for key in SETS:
        for copy in ("created", "warm"):
            for setting in SETTINGS:
                rows = []
                for x in data[key]:
                    if x.nnz < 1e5:
                        continue
                    c = M.costs(x, setting)
                    a, b, k, n = best_tail(x, c, copy)
                    rows.append(
                        (
                            c["B"] / MIB,
                            x.name,
                            a,
                            b,
                            k,
                            n,
                            x.nnz,
                            c["host_path"],
                        )
                    )
                summary[(key, copy, setting)] = rows
    for key in SETS:
        out.append(
            "       %s (%d instances from 1e5 nonzeros)"
            % (SETS[key]["label"], len(summary[(key, "created", "central")]))
        )
        out.append(
            "       %-14s %4s | %-34s | %-34s | %s"
            % (
                "state MiB",
                "n",
                "copy created: pays low/cen/high, saved s",
                "warm pool: pays low/cen/high, saved s",
                "all-device s (central)",
            )
        )
        for lo, hi in bands:
            cells = []
            n = 0
            alld = 0.0
            for copy in ("created", "warm"):
                cnt = []
                saved = []
                for setting in SETTINGS:
                    rs = [
                        r
                        for r in summary[(key, copy, setting)]
                        if lo <= r[0] < hi
                    ]
                    n = len(rs)
                    cnt.append(
                        sum(
                            1
                            for r in rs
                            if r[2] - r[3] > max(0.05 * r[2], 0.002)
                        )
                    )
                    saved.append(sum(r[2] - r[3] for r in rs))
                    if setting == "central":
                        alld = sum(r[2] for r in rs)
                cells.append(
                    "%2d %2d %2d   %6.3f %6.3f %6.3f"
                    % (cnt[0], cnt[1], cnt[2], saved[0], saved[1], saved[2])
                )
            if n == 0:
                continue
            out.append(
                "       %-14s %4d | %-34s | %-34s | %.3f"
                % (
                    "%g to %g" % (lo, hi) if hi < 1e9 else "from 128",
                    n,
                    cells[0],
                    cells[1],
                    alld,
                )
            )
        for copy in ("created", "warm"):
            rs = [
                r
                for r in summary[(key, copy, "central")]
                if r[2] - r[3] > max(0.05 * r[2], 0.002)
            ]
            rs.sort(key=lambda r: -(r[2] - r[3]))
            out.append(
                "       %s, central, instances where it pays (state MiB, all-device ms -> with the hand-back ms, device steps before it / all): %s"
                % (
                    "copy created" if copy == "created" else "warm pool",
                    "; ".join(
                        "%s %.1f MiB %.1f -> %.1f (%d / %d)"
                        % (r[1], r[0], r[2] * 1e3, r[3] * 1e3, r[4], r[5])
                        for r in rs[:12]
                    )
                    or "none",
                )
            )
            big = max((r[0] for r in rs), default=0.0)
            out.append("       largest state where it pays: %.1f MiB" % big)
            KEY.setdefault("hand_back", {}).setdefault(key, {})[copy] = dict(
                largest_state_mib_where_it_pays=big,
                instances=[r[1] for r in rs],
            )
    out.append("")
    # 3b: the plan's rule on a grid
    out.append(
        "   3b. The plan's rule (two low steps -> down, return at 200,000) on a grid, summed seconds of the instances from"
    )
    out.append(
        "       1e5 nonzeros; T_down of the cascade families / of the structural families; copy created in the call."
    )
    grid_td = [
        (0, 0),
        (2e3, 2e4),
        (5e3, 5e4),
        (1e4, 1e5),
        (2e4, 2e5),
        (5e4, 5e5),
        (1e5, 1e6),
    ]
    caps = [(16, "16 MiB"), (64, "64 MiB"), (128, "128 MiB"), (None, "no cap")]
    for key in ("bench240", "dev31"):
        insts = [x for x in data[key] if x.nnz >= 1e5]
        for setting in SETTINGS:
            cs = [(x, M.costs(x, setting)) for x in insts]
            out.append(
                "       %s, %s: host path %.3f s, today %.3f s"
                % (
                    SETS[key]["label"],
                    setting,
                    sum(c["host_path"] for x, c in cs),
                    sum(x.base for x in insts),
                )
            )
            out.append(
                "       %-18s" % "T_down casc/struct"
                + "".join("%20s" % lab for cap, lab in caps)
                + "   (seconds; instances slower than the host path by more than max(5%, 2 ms))"
            )
            for tdc, tds in grid_td:
                cells = []
                for cap, lab in caps:
                    rule = M.rule_with(
                        cap=None if cap is None else cap * MIB,
                        t_down={f: (tdc if f in CASC else tds) for f in FAM7},
                    )
                    if tdc == 0:
                        rule["cap"] = 0
                    tot = 0.0
                    slow = 0
                    for x, c in cs:
                        r = M.run_policy(x, c, rule)
                        tot += r["total"]
                        slow += r["total"] > c["host_path"] + max(
                            0.05 * c["host_path"], 0.002
                        )
                    cells.append("%12.3f (%3d)" % (tot, slow))
                    KEY.setdefault("plan_rule_grid", {}).setdefault(
                        key, {}
                    ).setdefault(setting, {})[
                        "%g/%g/%s" % (tdc, tds, lab)
                    ] = dict(seconds=tot, criterion6_broken=slow)
                out.append(
                    "       %-18s"
                    % ("no hand-back" if tdc == 0 else "%g / %g" % (tdc, tds))
                    + "".join("%20s" % c for c in cells)
                )
    out.append("")
    # 3c: rent or buy
    out.append(
        "   3c. Another trigger, rent or buy: T_down per family at its break-even (row rules 20,000, propagation 5,000,"
    )
    out.append(
        "       tightening 20,000, dual fixing 20,000, parallel rows 16,000, doubleton 85,000, singleton columns 24,000); the"
    )
    out.append(
        "       state goes down when the low steps since the last large step have cost the device 'rent' times the price of"
    )
    out.append(
        "       the hand-over (copy down plus the creation of the host copy); no size cap; return at 200,000. The prices are"
    )
    out.append(
        "       the driver's own lines in integers, so the rule reads nothing from the machine. Summed seconds of the"
    )
    out.append(
        "       instances from 1e5 nonzeros (instances slower than the host path by more than max(5%, 2 ms))."
    )
    for key in ("bench240", "dev31"):
        insts = [x for x in data[key] if x.nnz >= 1e5]
        out.append(
            "       %-8s %-8s %14s %14s %14s %14s %14s %14s | %s"
            % (
                SETS[key]["label"],
                "setting",
                "no hand-back",
                "rent 0.25",
                "rent 0.5",
                "rent 1",
                "rent 2",
                "rent 4",
                "instances that go down at rent 1 (state MiB, switches)",
            )
        )
        for setting in SETTINGS:
            cs = [(x, M.costs(x, setting)) for x in insts]
            cells = []
            went = []
            for rent in (None, 0.25, 0.5, 1.0, 2.0, 4.0):
                rule = (
                    M.rule_with(cap=0)
                    if rent is None
                    else dict(M.RENT, rent=rent)
                )
                tot = 0.0
                slow = 0
                for x, c in cs:
                    r = M.run_policy(x, c, rule)
                    tot += r["total"]
                    slow += r["total"] > c["host_path"] + max(
                        0.05 * c["host_path"], 0.002
                    )
                    if rent == 1.0 and r["switches"]:
                        went.append(
                            "%s (%.1f, %d)"
                            % (x.name, c["B"] / MIB, r["switches"])
                        )
                cells.append("%8.3f (%2d)" % (tot, slow))
            out.append(
                "       %-8s %-8s %14s %14s %14s %14s %14s %14s | %s"
                % ("", setting, *cells, ", ".join(went) or "none")
            )
    out.append("")
    return summary


def forest(data, out):
    out.append(
        "4. THE FOREST THRESHOLD (forest_device_min_edges, forest_level_cap). Nothing in M0 measures a device forest:"
    )
    out.append(
        "   no Boruvka round, no composition by level, no expansion was run. What M0 gives is the host side on the node:"
    )
    for key in SETS:
        tot_s = 0.0
        tot_a = 0
        per = []
        for x in data[key]:
            a = sum(s["findings"] for s in x.steps if s["f"] == "doubleton")
            s = x.part("base", "doubleton")
            if a > 0:
                tot_s += s
                tot_a += a
                per.append(s / a * 1e9)
        out.append(
            "   %-8s today's doubleton family: %.3f s for %d aliases, %.0f ns per alias in the sum (median over instances %.0f, tenth %.0f, nine tenths %.0f); the whole family, not the forest alone."
            % (
                SETS[key]["label"],
                tot_s,
                tot_a,
                tot_s / max(1, tot_a) * 1e9,
                median(per),
                quantile(per, 0.1),
                quantile(per, 0.9),
            )
        )
    out.append(
        "   The plan's figure for the forest part is 37 ns per alias (Mac, read); with about a millisecond of launches for a"
    )
    out.append(
        "   device forest the break-even is near 27,000 edges (AM-26). Both figures are unmeasured on the node. The threshold"
    )
    out.append("   stays provisional until M9 measures a device forest.")
    out.append("")


def main():
    data = {k: M.load(k) for k in SETS}
    out = []
    out.append(
        "THRESHOLDS OF THE HYBRID RULE FROM MEASURED BREAK-EVENS (tools/m0_model/thresholds.py)"
    )
    out.append(
        "Seconds: node viking-cr-194 (28 CPUs of a shared Xeon 8480CL, one H200). low / central / high as in model_tables.txt."
    )
    out.append("")
    paired_break_even(out)
    family_thresholds(data, out)
    size_threshold(data, out)
    hand_back(data, out)
    forest(data, out)
    with open(os.path.join(OUT, "thresholds.txt"), "w") as f:
        f.write("\n".join(out).rstrip("\n") + "\n")
    with open(os.path.join(OUT, "thresholds.json"), "w") as f:
        json.dump(KEY, f, indent=1, sort_keys=True)
        f.write("\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
