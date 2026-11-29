#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owner's time gates against HiGHS, today and in the model (M0).

usage: gates.py     writes results/gpu_s1_m0/model/gates.txt and gates_<set>.csv

Decision of 2026-11-28: from 1e6 nonzeros the presolve has to beat HiGHS
(faster than its presolve and at least its reductions); below, the HiGHS
time rule (t <= 1.2 t(HiGHS) + 0.02 s) is reported and is no hard gate.

Seconds: engine and HiGHS on node viking-cr-194 in the same passes (task
prototype-node). HiGHS seconds are its core seconds. Two references:
  h1  the HiGHS Stage 1 reference (the rule set of the built stage)
  hs  stock HiGHS, its whole presolve, run with a time limit; where the
      limit was reached its seconds are a lower bound
Reduced sizes are counts of stored runs (machine independent).
Modelled seconds: the plan's rule R0 of model.py at low, central, high.
"""

import glob
import json

import model as M
from m0_common import G, OUT, SETS, os, stored_summary

LINES = (5e4, 1e5, 2e5, 1e6)
KEY = {}  # the key numbers, written to gates.json


def highs_sizes(key):
    """Reduced sizes of the two HiGHS references per instance (stored runs)."""
    h1, hs = {}, {}
    if key == "bench240":
        for name, dst in (("highs_stage1c", h1), ("highs_stock", hs)):
            d = json.load(
                open(
                    os.path.join(
                        G, "results", "bench240", name, "summary.json"
                    )
                )
            )
            for r in d["instances"]:
                dst[r["name"]] = dict(
                    rows=r["rows_after"],
                    cols=r["cols_after"],
                    nnz=r["nnz_after"],
                    limit=bool(r.get("reached_time_limit")),
                    status=r.get("status"),
                )
        return h1, hs
    sub = "stage1c" if key == "dev31" else "stage1c_large"
    stock = "stock" if key == "dev31" else "stock_large"
    for dst, pat in (
        (h1, os.path.join(G, "results", "stage1", "refs", sub, "*.json")),
        (hs, os.path.join(G, "results", "stage0", stock, "*.json")),
    ):
        for fn in glob.glob(pat):
            if fn.endswith(".run.json"):
                continue
            d = json.load(open(fn))
            if "presolved" not in d or not d.get("presolve", {}).get(
                "has_model", True
            ):
                continue
            p = d["presolved"]
            dst[d["instance"]] = dict(
                rows=p["rows"],
                cols=p["cols"],
                nnz=p["nnz"],
                limit=bool(d["presolve"].get("reached_time_limit")),
                status=d["presolve"].get("status"),
            )
    return h1, hs


def cheap_sizes(key):
    """Reduced sizes of HiGHS with all its cheap rules (the ladder's top)."""
    rel = {
        "bench240": ("bench240", "highs_cheap_all"),
        "dev31": ("stage1c", "refs", "cheap_dev"),
        "large9": ("stage1c", "refs", "cheap_large"),
    }[key]
    d = json.load(open(os.path.join(G, "results", *rel, "summary.json")))
    return {
        r["name"]: dict(
            rows=r["rows_after"],
            cols=r["cols_after"],
            nnz=r["nnz_after"],
            limit=bool(r.get("reached_time_limit")),
            status=r.get("status"),
        )
        for r in d["instances"]
    }


def collect(key):
    insts = M.load(key)
    st, _ = stored_summary(SETS[key]["stored"])
    h1s, hss = highs_sizes(key)
    hcs = cheap_sizes(key)
    rows = []
    res = {}
    for setting in M.SETTINGS:
        for x in insts:
            c = M.costs(x, setting)
            res[(x.name, setting)] = (
                M.run_policy(x, c, M.PLAN)["total"],
                c["host_path"],
            )
    for x in insts:
        red = st[x.name]["reduced"]
        rows.append(
            dict(
                name=x.name,
                nnz=x.nnz,
                today=x.base,
                batch_host=x.b7,
                low=res[(x.name, "low")][0],
                central=res[(x.name, "central")][0],
                high=res[(x.name, "high")][0],
                h1=x.h1,
                hs=x.hs,
                hs_limit=x.hs_limit,
                red=red,
                status=st[x.name]["status"],
                h1_red=h1s.get(x.name),
                hs_red=hss.get(x.name),
                hc_red=hcs.get(x.name),
            )
        )
    return rows


SIDES = (
    ("today", "today's engine"),
    ("batch_host", "batch prototype on the host"),
    ("low", "model, low"),
    ("central", "model, central"),
    ("high", "model, high"),
)


def more(a, b):
    """True when a leaves more than b in rows, columns or nonzeros."""
    return (
        a["nnz"] > b["nnz"] or a["rows"] > b["rows"] or a["cols"] > b["cols"]
    )


def report(key, rows, out):
    lab = SETS[key]["label"]
    out.append(
        "%s (%d instances; %d from 1e6 nonzeros)"
        % (lab, len(rows), sum(1 for r in rows if r["nnz"] >= 1e6))
    )
    for ref, rlab in (
        ("h1", "HiGHS Stage 1 reference"),
        ("hs", "stock HiGHS"),
    ):
        have = [r for r in rows if r[ref] is not None]
        miss = [r["name"] for r in rows if r[ref] is None]
        lim = [r for r in have if ref == "hs" and r["hs_limit"]]
        out.append(
            "  against the %s (same machine, same passes): %d instances timed%s%s"
            % (
                rlab,
                len(have),
                ("; not timed: " + ", ".join(miss) if miss else ""),
                (
                    "; at the time limit (HiGHS takes at least that long) on %d"
                    % len(lim)
                    if lim
                    else ""
                ),
            )
        )
        out.append(
            "    %-10s %4s | %-28s | %s"
            % (
                "from nnz",
                "n",
                "side",
                "not faster than HiGHS | largest engine over HiGHS (instance) | sum engine s / sum HiGHS s",
            )
        )
        seen = None
        for line in LINES:
            rs = [r for r in have if r["nnz"] >= line]
            if not rs or len(rs) == seen:
                continue  # the same instances as the line before
            seen = len(rs)
            for side, slab in SIDES:
                bad = [r for r in rs if r[side] >= r[ref]]
                worst = max(rs, key=lambda r: r[side] / r[ref])
                KEY.setdefault(key, {}).setdefault(ref, {}).setdefault(
                    "%g" % line, {}
                )[side] = dict(
                    n=len(rs),
                    not_faster=[r["name"] for r in bad],
                    largest_ratio=worst[side] / worst[ref],
                    largest_ratio_instance=worst["name"],
                    engine_seconds=sum(r[side] for r in rs),
                    highs_seconds=sum(r[ref] for r in rs),
                )
                out.append(
                    "    %-10.0e %4d | %-28s | %3d %-40s | %.2f (%s) | %.3f / %.1f"
                    % (
                        line,
                        len(rs),
                        slab,
                        len(bad),
                        (
                            "["
                            + ", ".join(
                                "%s %.3f>%.3f" % (r["name"], r[side], r[ref])
                                for r in bad[:3]
                            )
                            + "]"
                            if bad
                            else ""
                        ),
                        worst[side] / worst[ref],
                        worst["name"],
                        sum(r[side] for r in rs),
                        sum(r[ref] for r in rs),
                    )
                )
        # the time rule below 1e6 (reported, no hard gate)
        below = [r for r in have if 5e4 <= r["nnz"] < 1e6]
        if below:
            cells = []
            for side, slab in SIDES:
                bad = [r for r in below if r[side] > 1.2 * r[ref] + 0.02]
                cells.append(
                    "%s %d%s"
                    % (
                        slab,
                        len(bad),
                        (
                            " ("
                            + ", ".join(
                                "%s %.2f of the allowance"
                                % (
                                    r["name"],
                                    r[side] / (1.2 * r[ref] + 0.02),
                                )
                                for r in bad
                            )
                            + ")"
                            if bad
                            else ""
                        ),
                    )
                )
            out.append(
                "    time rule t <= 1.2 t(HiGHS) + 0.02 s, the %d instances from 5e4 to 1e6 nonzeros, above it: %s"
                % (len(below), "; ".join(cells))
            )
    # reductions
    out.append(
        "  reductions (stored runs; the engine at its defaults against the stored HiGHS runs; 'leaves more' = more rows,"
    )
    out.append(
        "  columns or nonzeros than HiGHS). The batch order changes sizes on 2 of 240 instances (both smaller), on none of"
    )
    out.append(
        "  the 31 and the nine, so the modelled engine has today's sizes."
    )
    for ref, rlab in (
        ("h1_red", "HiGHS Stage 1 reference (the rule set that is built)"),
        (
            "hc_red",
            "HiGHS with all its cheap rules (where Stage 1 ends by the decision of 2026-11-28; not timed on this machine)",
        ),
        ("hs_red", "stock HiGHS (its whole presolve)"),
    ):
        have = [r for r in rows if r[ref] is not None]
        out.append(
            "    against the %s: %d instances with a stored reduced model%s"
            % (
                rlab,
                len(have),
                (
                    " (%d of them stopped at HiGHS's time limit)"
                    % sum(1 for r in have if r[ref]["limit"])
                    if any(r[ref]["limit"] for r in have)
                    else ""
                ),
            )
        )
        seen = None
        for line in LINES:
            rs = [r for r in have if r["nnz"] >= line]
            if not rs or len(rs) == seen:
                continue
            seen = len(rs)
            bad = [r for r in rs if more(r["red"], r[ref])]
            bad.sort(key=lambda r: -(r["red"]["nnz"] / max(1, r[ref]["nnz"])))
            nn = sum(1 for r in rs if r["red"]["nnz"] > r[ref]["nnz"])
            KEY.setdefault(key, {}).setdefault(ref, {})["%g" % line] = dict(
                n=len(rs),
                engine_leaves_more=[r["name"] for r in bad],
                more_nonzeros=nn,
            )
            out.append(
                "      from %-7.0e n %3d: the engine leaves more on %d (more nonzeros on %d); summed nonzeros engine %d, HiGHS %d (%.4f)"
                % (
                    line,
                    len(rs),
                    len(bad),
                    nn,
                    sum(r["red"]["nnz"] for r in rs),
                    sum(r[ref]["nnz"] for r in rs),
                    sum(r["red"]["nnz"] for r in rs)
                    / max(1, sum(r[ref]["nnz"] for r in rs)),
                )
            )
            if min(r["nnz"] for r in rs) >= 1e6 and bad:
                out.append(
                    "        the instances (engine nonzeros / HiGHS nonzeros): "
                    + "; ".join(
                        "%s %d / %d (%.3f)"
                        % (
                            r["name"],
                            r["red"]["nnz"],
                            r[ref]["nnz"],
                            r["red"]["nnz"] / max(1, r[ref]["nnz"]),
                        )
                        for r in bad
                    )
                )
    out.append("")


def write_csv(key, rows):
    with open(os.path.join(OUT, "gates_%s.csv" % key), "w") as f:
        f.write(
            "instance,nnz,today_s,batch_host_s,model_low_s,model_central_s,model_high_s,highs_stage1_ref_s,"
            "highs_stock_s,highs_stock_limit_reached,engine_rows,engine_cols,engine_nnz,"
            "highs_stage1_ref_rows,highs_stage1_ref_cols,highs_stage1_ref_nnz,highs_stock_rows,highs_stock_cols,highs_stock_nnz\n"
        )
        for r in sorted(rows, key=lambda r: r["nnz"]):
            a, b = r["h1_red"], r["hs_red"]
            f.write(
                "%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%s,%d,%d,%d,%d,%s,%s\n"
                % (
                    r["name"],
                    r["nnz"],
                    r["today"],
                    r["batch_host"],
                    r["low"],
                    r["central"],
                    r["high"],
                    "" if r["h1"] is None else "%.6f" % r["h1"],
                    "" if r["hs"] is None else "%.6f" % r["hs"],
                    1 if r["hs_limit"] else 0,
                    r["red"]["rows"],
                    r["red"]["cols"],
                    r["red"]["nnz"],
                    ",,"
                    if a is None
                    else "%d,%d,%d" % (a["rows"], a["cols"], a["nnz"]),
                    ",,"
                    if b is None
                    else "%d,%d,%d" % (b["rows"], b["cols"], b["nnz"]),
                )
            )


def main():
    out = []
    out.append(
        "THE OWNER'S GATES AGAINST HiGHS, TODAY AND IN THE MODEL (tools/m0_model/gates.py)"
    )
    out.append(
        "Seconds: node viking-cr-194, engine and HiGHS in the same alternating passes (task prototype-node; the nine: HiGHS"
    )
    out.append(
        "once, after the engine passes). HiGHS seconds are its core seconds. model = the plan's rule R0 of model_tables.txt"
    )
    out.append(
        "(result in host memory). batch prototype on the host = GPRS_BATCH=7, measured. Sizes are counts of stored runs."
    )
    out.append("")
    for key in SETS:
        rows = collect(key)
        report(key, rows, out)
        write_csv(key, rows)
    with open(os.path.join(OUT, "gates.txt"), "w") as f:
        f.write("\n".join(out).rstrip("\n") + "\n")
    with open(os.path.join(OUT, "gates.json"), "w") as f:
        json.dump(KEY, f, indent=1, sort_keys=True)
        f.write("\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
