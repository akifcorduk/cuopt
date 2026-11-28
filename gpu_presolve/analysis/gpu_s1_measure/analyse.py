# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tables of width, depth, tail and plain shares from the traces. Usage:
analyse.py <level 1 dir> <level 2 dir> <label> <output prefix>
"""

import csv
import statistics
import sys
from collections import defaultdict
from parse_traces import load, FAMILIES, STUBS

CLASSES = ["a_lt5e4", "b_5e4_5e5", "c_5e5_1e6", "d_ge1e6"]
CLASS_NAME = {
    "a_lt5e4": "below 5e4",
    "b_5e4_5e5": "5e4 to 5e5",
    "c_5e5_1e6": "5e5 to 1e6",
    "d_ge1e6": "1e6 and above",
    "all": "all",
}
OUTSIDE = [
    "postsolve_init",
    "state_build",
    "start_step",
    "compact_pass",
    "compact_phase",
    "rebuild",
    "make_explicit",
    "absorb_fixed_terms",
    "remove_empty_rows",
    "finish",
    "hash",
]


def pct(a, b):
    return "%5.1f%%" % (100.0 * a / b) if b else "    - "


def quant(v, q):
    if not v:
        return 0
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main():
    l1, l2, label, prefix = sys.argv[1:5]
    data = load(l1, l2)
    out = open(prefix + "tables.txt", "w")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        out.write(s + "\n")

    for t in data:
        t["gens_of"] = defaultdict(list)
        for g in t["gens"]:
            t["gens_of"][g["call"]].append(g)
        t["by_family"] = defaultdict(list)
        for c in t["calls"]:
            t["by_family"][c["family"]].append(c)
        t["rule_seconds"] = sum(c["seconds"] for c in t["calls"])
        t["outside"] = defaultdict(float)
        for p in t["parts"]:
            if p["name"] in OUTSIDE:
                t["outside"][p["name"]] += p["seconds"]
        t["engine_seconds"] = t["rule_seconds"] + sum(t["outside"].values())
        t["total_reported"] = [
            p["seconds"] for p in t["parts"] if p["name"] == "total"
        ][0]
        t["rounds"] = max([c["round"] for c in t["calls"]] + [0])

    sets = {"all": data}
    for k in CLASSES:
        sets[k] = [t for t in data if t["class"] == k]
    P(
        "Instance set: %s. %d instances; by nonzeros: %s"
        % (
            label,
            len(data),
            ", ".join(
                "%s: %d" % (CLASS_NAME[k], len(sets[k])) for k in CLASSES
            ),
        )
    )
    P(
        "Seconds are of this machine (Apple M3 Pro, arm64, release build, 2 jobs in parallel, load average about 8 on 11 cores from other work), the smallest of 5 repetitions per record (call, list, part)."
    )
    P(
        "Engine seconds (sum of all calls and all parts outside the rules): %.3f; reported total of the same runs: %.3f"
        % (
            sum(t["engine_seconds"] for t in data),
            sum(t["total_reported"] for t in data),
        )
    )
    P("")

    # ---------- Table 0: where the seconds are
    P(
        "TABLE 0. Engine seconds by part and size class (sums over the instances of the class; share of the class)."
    )
    hdr = "%-22s" % "part" + "".join(
        "%22s" % CLASS_NAME[k] for k in CLASSES + ["all"]
    )
    P(hdr)
    rows0 = []
    for fam in FAMILIES + ["stubs"]:
        rows0.append(
            (
                fam,
                lambda t, fam=fam: sum(
                    c["seconds"]
                    for c in t["calls"]
                    if (
                        c["family"] == fam
                        if fam != "stubs"
                        else c["family"] in STUBS
                    )
                ),
            )
        )
    for name in OUTSIDE:
        rows0.append((name, lambda t, name=name: t["outside"][name]))
    rows0.append(("ENGINE", lambda t: t["engine_seconds"]))
    for name, f in rows0:
        line = "%-22s" % name
        for k in CLASSES + ["all"]:
            tot = sum(t["engine_seconds"] for t in sets[k])
            v = sum(f(t) for t in sets[k])
            line += "%12.4f s %s" % (v, pct(v, tot))
        P(line)
    P("")

    # ---------- Table 1: per family, calls
    for setname in ["all", "d_ge1e6"]:
        S = sets[setname]
        P(
            "TABLE 1 (%s, %d instances). Calls of each family: counts, and the share of the first call and of the first three calls."
            % (CLASS_NAME[setname], len(S))
        )
        P(
            "%-15s %6s %7s %5s %5s %12s %10s %13s %9s | first call: %6s %6s %6s %6s | first 3: %6s %6s | median first-call work share"
            % (
                "family",
                "inst",
                "calls",
                "med",
                "max",
                "items",
                "findings",
                "work",
                "seconds",
                "items",
                "find",
                "work",
                "secs",
                "work",
                "secs",
            )
        )
        for fam in FAMILIES:
            ncalls = [
                len(t["by_family"][fam]) for t in S if t["by_family"][fam]
            ]
            calls = [c for t in S for c in t["by_family"][fam]]
            first = [t["by_family"][fam][0] for t in S if t["by_family"][fam]]
            first3 = [c for t in S for c in t["by_family"][fam][:3]]
            tot = lambda cs, k: sum(c[k] for c in cs)  # noqa: E731
            shares = [
                t["by_family"][fam][0]["work"]
                / max(1, sum(c["work"] for c in t["by_family"][fam]))
                for t in S
                if t["by_family"][fam]
            ]
            P(
                "%-15s %6d %7d %5d %5d %12d %10d %13d %9.4f |             %s %s %s %s |          %s %s | %5.1f%%"
                % (
                    fam,
                    len(ncalls),
                    len(calls),
                    statistics.median(ncalls) if ncalls else 0,
                    max(ncalls) if ncalls else 0,
                    tot(calls, "items"),
                    tot(calls, "findings"),
                    tot(calls, "work"),
                    tot(calls, "seconds"),
                    pct(tot(first, "items"), tot(calls, "items")),
                    pct(tot(first, "findings"), tot(calls, "findings")),
                    pct(tot(first, "work"), tot(calls, "work")),
                    pct(tot(first, "seconds"), tot(calls, "seconds")),
                    pct(tot(first3, "work"), tot(calls, "work")),
                    pct(tot(first3, "seconds"), tot(calls, "seconds")),
                    100 * statistics.median(shares) if shares else 0,
                )
            )
        P("")

    # ---------- Table 1b: testing against applying
    P(
        "TABLE 1b. How much of a family is testing and how much is applying. Calls without a finding (a bound that propagation only records is not a finding); visits that made a finding (units) among the rows and columns examined; work units spent in those visits among the work of the family (the doubleton rule spends its budget when it collects, not when it substitutes: no figure)."
    )
    P(
        "%-14s %-15s %7s | calls without a finding: %7s %8s %8s | %12s %10s %8s | work in finding visits %8s, of it in visits at chain level 1 %8s"
        % (
            "size class",
            "family",
            "calls",
            "calls",
            "seconds",
            "work",
            "examined",
            "units",
            "share",
            "",
            "",
        )
    )
    for k in CLASSES + ["all"]:
        S = sets[k]
        for fam in FAMILIES:
            calls = [c for t in S for c in t["by_family"][fam]]
            if not calls:
                continue
            W = sum(c["work"] for c in calls)
            T = sum(c["seconds"] for c in calls)
            none = [c for c in calls if c["findings"] == 0]
            us = [
                t["units"][c["call"]]
                for t in S
                for c in t["by_family"][fam]
                if c["call"] in t["units"]
            ]
            U = sum(u["units"] for u in us)
            I = sum(c["items"] for c in calls)  # noqa: E741
            uw = sum(u["unit_work"] for u in us)
            l1 = sum(u["level_work"][0] for u in us)
            P(
                "%-14s %-15s %7d |                         %s  %s  %s | %12d %10d  %s |                        %s                                     %s"
                % (
                    CLASS_NAME[k],
                    fam,
                    len(calls),
                    pct(len(none), len(calls)),
                    pct(sum(c["seconds"] for c in none), T),
                    pct(sum(c["work"] for c in none), W),
                    I,
                    U,
                    pct(U, I),
                    pct(uw, W) if fam != "doubleton" else "    - ",
                    pct(l1, uw) if fam != "doubleton" else "    - ",
                )
            )
        P("")

    # ---------- Table 2a: width by batches and chain levels
    RULES = [
        ("merge_f", "merge"),
        ("claims_f", "reservation"),
        ("strict_f", "strict"),
    ]
    for setname in ["all", "d_ge1e6"]:
        S = sets[setname]
        P(
            "TABLE 2a (%s, %d instances). Width of the calls that made a finding, summed over the calls of the family. Share of the units that are at chain level 1, and that the greedy pass puts into the first batch, the first 3 and the first 10 batches under each sharing rule (order-keeping: a unit is never placed before a unit whose write it read). Last three columns: first batch when the order is not kept."
            % (CLASS_NAME[setname], len(S))
        )
        P(
            "%-15s %6s %9s %10s | level 1 %7s %7s | merge: %7s %7s %7s | reservation: %7s %7s %7s | strict: %7s %7s %7s | order not kept, batch 1: %7s %7s %7s"
            % (
                "family",
                "calls",
                "units",
                "findings",
                "units",
                "find",
                "batch1",
                "first3",
                "first10",
                "batch1",
                "first3",
                "first10",
                "batch1",
                "first3",
                "first10",
                "merge",
                "reserv",
                "strict",
            )
        )
        for fam in FAMILIES:
            us = [
                t["units"][c["call"]]
                for t in S
                for c in t["by_family"][fam]
                if c["call"] in t["units"]
            ]
            if not us:
                continue
            U = sum(u["units"] for u in us)
            W = sum(u["weight"] for u in us)
            line = "%-15s %6d %9d %10d |         %s  %s |       " % (
                fam,
                len(us),
                U,
                W,
                pct(sum(u["level_units"][0] for u in us), U),
                pct(sum(u["level_weight"][0] for u in us), W),
            )
            for i, (rule, _) in enumerate(RULES):
                line += " %s  %s  %s |%s" % (
                    pct(sum(u[rule]["b1"] for u in us), U),
                    pct(sum(u[rule]["le3"] for u in us), U),
                    pct(sum(u[rule]["le10"] for u in us), U),
                    ["             ", "        ", "                        "][
                        i
                    ],
                )
            line += " %s  %s  %s" % tuple(
                pct(sum(u[r]["b1"] for u in us), U)
                for r in ("merge", "claims", "strict")
            )
            P(line)
        P("")
        P(
            "TABLE 2b (%s). Batches that a call with a finding needs: share of the calls that need 1, at most 3, at most 10, more than 64; median, 90th percentile and largest count (65 stands for more than 64)."
            % CLASS_NAME[setname]
        )
        P(
            "%-15s %-28s %6s %7s %7s %7s %7s %5s %5s %5s"
            % (
                "family",
                "rule",
                "calls",
                "1",
                "<=3",
                "<=10",
                ">64",
                "med",
                "p90",
                "max",
            )
        )
        for fam in FAMILIES:
            us = [
                t["units"][c["call"]]
                for t in S
                for c in t["by_family"][fam]
                if c["call"] in t["units"]
            ]
            if not us:
                continue
            for rule, name in [
                ("chain", "chain length"),
                ("merge_f", "merge, order kept"),
                ("claims_f", "reservation, order kept"),
                ("strict_f", "strict, order kept"),
                ("strict", "strict, order not kept"),
            ]:
                if rule == "chain":
                    b = [u["max_level"] for u in us]
                    over = [x > 64 for x in b]
                else:
                    b = [
                        u[rule]["batches"] + (1 if u[rule]["over"] else 0)
                        if not u[rule]["over"]
                        else 65
                        for u in us
                    ]
                    over = [u[rule]["over"] > 0 for u in us]
                n = len(us)
                P(
                    "%-15s %-28s %6d %s  %s  %s  %s %5d %5d %5d"
                    % (
                        fam,
                        name,
                        n,
                        pct(sum(x == 1 for x in b), n),
                        pct(sum(x <= 3 for x in b), n),
                        pct(sum(x <= 10 for x in b), n),
                        pct(sum(over), n),
                        statistics.median(b),
                        quant(b, 0.9),
                        max(b),
                    )
                )
        P("")
        P(
            "TABLE 2d (%s). The same per instance (instances with a finding of the family): median and quartiles over the instances of the share of the units at chain level 1 and in the first batch (merge rule, order kept); instances that hold half of the units of the family."
            % CLASS_NAME[setname]
        )
        P(
            "%-15s %5s | level 1 share: %6s %6s %6s %6s | merge batch 1 share: %6s %6s %6s %6s | reservation batch 1 share: %6s %6s | instances holding half of the units"
            % (
                "family",
                "inst",
                "min",
                "q25",
                "med",
                "q75",
                "min",
                "q25",
                "med",
                "q75",
                "q25",
                "med",
            )
        )
        for fam in FAMILIES:
            per = []
            for t in S:
                us = [
                    t["units"][c["call"]]
                    for c in t["by_family"][fam]
                    if c["call"] in t["units"]
                ]
                if us:
                    U = sum(u["units"] for u in us)
                    per.append(
                        (
                            U,
                            sum(u["level_units"][0] for u in us) / U,
                            sum(u["merge_f"]["b1"] for u in us) / U,
                            sum(u["claims_f"]["b1"] for u in us) / U,
                            t["name"],
                        )
                    )
            if not per:
                continue
            per.sort(key=lambda x: -x[0])
            tot = sum(x[0] for x in per)
            acc, top = 0, []
            for x in per:
                if acc >= tot / 2:
                    break
                acc += x[0]
                top.append("%s %d" % (x[4], x[0]))
            l1 = [x[1] for x in per]
            b1 = [x[2] for x in per]
            r1 = [x[3] for x in per]
            P(
                "%-15s %5d |                %5.1f%% %5.1f%% %5.1f%% %5.1f%% |                      %5.1f%% %5.1f%% %5.1f%% %5.1f%% |                            %5.1f%% %5.1f%% | %d: %s"
                % (
                    fam,
                    len(per),
                    100 * min(l1),
                    100 * quant(l1, 0.25),
                    100 * statistics.median(l1),
                    100 * quant(l1, 0.75),
                    100 * min(b1),
                    100 * quant(b1, 0.25),
                    100 * statistics.median(b1),
                    100 * quant(b1, 0.75),
                    100 * quant(r1, 0.25),
                    100 * statistics.median(r1),
                    len(top),
                    "; ".join(top[:6]) + (" ..." if len(top) > 6 else ""),
                )
            )
        P("")

    # ---------- Table 2c: frontiers
    for setname in ["all", "d_ge1e6"]:
        S = sets[setname]
        P(
            "TABLE 2c (%s). Lists (generations) of the families that serve their list until it stays empty: by the number of rows (for the singleton columns: rows and columns) the list holds when it is taken."
            % CLASS_NAME[setname]
        )
        P(
            "%-15s %-22s %8s %8s %8s %8s %8s %8s"
            % (
                "family",
                "list size",
                "lists",
                "listed",
                "visited",
                "work",
                "seconds",
                "findings",
            )
        )
        for fam in [
            "row_rules",
            "propagation",
            "tightening",
            "singleton_cols",
        ]:
            gs = []
            for t in S:
                for c in t["by_family"][fam]:
                    for g in t["gens_of"][c["call"]]:
                        gs.append((t, c, g))
            if not gs:
                continue
            tot = {
                k: sum(g[k] for _, _, g in gs)
                for k in ("listed", "items", "work", "seconds", "findings")
            }

            def line(name, sel):
                sub = [g for t, c, g in gs if sel(t, c, g)]
                P(
                    "%-15s %-22s %8d %s  %s  %s  %s  %s"
                    % (
                        fam,
                        name,
                        len(sub),
                        pct(sum(g["listed"] for g in sub), tot["listed"]),
                        pct(sum(g["items"] for g in sub), tot["items"]),
                        pct(sum(g["work"] for g in sub), tot["work"]),
                        pct(sum(g["seconds"] for g in sub), tot["seconds"]),
                        pct(sum(g["findings"] for g in sub), tot["findings"]),
                    )
                )

            first_call = {
                id(t): t["by_family"][fam][0]["call"]
                for t in S
                if t["by_family"][fam]
            }
            line(
                "first list, first call",
                lambda t, c, g: g["gen"] == 0
                and c["call"] == first_call[id(t)],
            )
            line("first list, any call", lambda t, c, g: g["gen"] == 0)
            line("later lists", lambda t, c, g: g["gen"] > 0)
            line("below 100", lambda t, c, g: g["listed"] < 100)
            line("100 to 999", lambda t, c, g: 100 <= g["listed"] < 1000)
            line("1,000 to 9,999", lambda t, c, g: 1000 <= g["listed"] < 10000)
            line("10,000 and above", lambda t, c, g: g["listed"] >= 10000)
            P(
                "%-15s %-22s %8d   totals: listed %d, visited %d, work %d, seconds %.4f, findings %d"
                % (
                    fam,
                    "all",
                    len(gs),
                    tot["listed"],
                    tot["items"],
                    tot["work"],
                    tot["seconds"],
                    tot["findings"],
                )
            )
        P("")

    # ---------- Table 2e: frontier sequences
    P(
        'TABLE 2e. Frontiers of bound propagation and of row tightening in the order they occur, for the largest instance of each size class and the three instances with the most lists in one propagation call. One entry per list: live rows / their live entries; "|" starts a new call; calls without a live row are left out; at most 14 lists per call and 8 calls are printed (the CSV has all).'
    )
    picks = []
    for k in CLASSES:
        if sets[k]:
            picks.append(max(sets[k], key=lambda t: t["nnz"]))
    picks += sorted(
        data,
        key=lambda t: -max(
            [c["gens"] for c in t["by_family"]["propagation"]] + [0]
        ),
    )[:3]
    seen = set()
    for t in picks:
        if t["name"] in seen:
            continue
        seen.add(t["name"])
        for fam in ("propagation", "tightening"):
            parts = []
            for c in t["by_family"][fam]:
                gs = [g for g in t["gens_of"][c["call"]]]
                if not gs or all(g["live"] == 0 for g in gs):
                    continue
                txt = " ".join(
                    "%d/%d" % (g["live"], g["nnz"]) for g in gs[:14]
                )
                if len(gs) > 14:
                    txt += " ... (%d lists, last %d/%d)" % (
                        len(gs),
                        gs[-1]["live"],
                        gs[-1]["nnz"],
                    )
                parts.append("r%d: %s" % (c["round"], txt))
            more = (
                " | ... (%d calls with a live row)" % len(parts)
                if len(parts) > 8
                else ""
            )
            P(
                "  %s (%d rows, %d nonzeros), %s: %s%s"
                % (
                    t["name"],
                    t["nrows"],
                    t["nnz"],
                    fam,
                    " | ".join(parts[:8]),
                    more,
                )
            )
    P("")

    # ---------- Table 3: depth
    S = data
    P(
        "TABLE 3a (all %d). Depth per call with a finding: chain length (longest sequence of units of one call in which each read a cell that the one before wrote) and lists per call."
        % len(S)
    )
    P(
        "%-15s %6s | chain: %5s %5s %5s %6s  calls>3 %6s calls>10 %6s inst>10 %4s | lists per call (all calls): %5s %5s %5s %6s"
        % (
            "family",
            "calls",
            "med",
            "p90",
            "p99",
            "max",
            "",
            "",
            "",
            "med",
            "p90",
            "p99",
            "max",
        )
    )
    for fam in FAMILIES:
        ch = [
            (t["units"][c["call"]]["max_level"], t["name"])
            for t in S
            for c in t["by_family"][fam]
            if c["call"] in t["units"]
        ]
        if not ch:
            continue
        b = [x for x, _ in ch]
        gens = [c["gens"] for t in S for c in t["by_family"][fam]]
        P(
            "%-15s %6d |        %5d %5d %5d %6d          %s          %s      %4d |                             %5d %5d %5d %6d"
            % (
                fam,
                len(b),
                statistics.median(b),
                quant(b, 0.9),
                quant(b, 0.99),
                max(b),
                pct(sum(x > 3 for x in b), len(b)),
                pct(sum(x > 10 for x in b), len(b)),
                len({n for x, n in ch if x > 10}),
                statistics.median(gens),
                quant(gens, 0.9),
                quant(gens, 0.99),
                max(gens),
            )
        )
    P("")
    P(
        "TABLE 3b (all %d). Units by chain level, summed over the calls of the family: level 1 needs nothing of the same call, level k read what a unit of level k-1 wrote."
        % len(S)
    )
    P(
        "%-15s %10s %8s %8s %8s %8s %8s %8s %8s %8s"
        % ("family", "units", "1", "2", "3", "4", "5", "6", "7", "8+")
    )
    for fam in FAMILIES:
        us = [
            t["units"][c["call"]]
            for t in S
            for c in t["by_family"][fam]
            if c["call"] in t["units"]
        ]
        if not us:
            continue
        U = sum(u["units"] for u in us)
        P(
            "%-15s %10d " % (fam, U)
            + " ".join(
                "  %s" % pct(sum(u["level_units"][k] for u in us), U)
                for k in range(8)
            )
        )
    P("")
    # alias forest
    dep = [
        (t, c, t["depth"][c["call"]])
        for t in S
        for c in t["by_family"]["doubleton"]
        if c["call"] in t["depth"]
    ]
    hist = [sum(d["hist"][k] for _, _, d in dep) for k in range(8)]
    maps = sum(hist)
    P(
        "TABLE 3c (all %d). Alias forest of the doubleton rule: %d calls with a substitution on %d instances, %d substituted columns."
        % (len(S), len(dep), len({t["name"] for t, _, _ in dep}), maps)
    )
    P(
        "  substituted columns by the number of tree edges to their root: "
        + ", ".join(
            "%s: %d (%s)" % (n, h, pct(h, maps).strip())
            for n, h in zip(
                [
                    "1",
                    "2",
                    "3-4",
                    "5-8",
                    "9-16",
                    "17-64",
                    "65-1024",
                    "above 1024",
                ],
                hist,
            )
        )
    )
    per_inst = defaultdict(int)
    for t, c, d in dep:
        per_inst[t["name"]] = max(per_inst[t["name"]], d["max"])
    v = list(per_inst.values())
    P(
        "  largest depth per instance: median %d, 90th percentile %d, largest %d; instances with depth 1: %d, 2: %d, 3 to 8: %d, 9 to 64: %d, above 64: %d"
        % (
            statistics.median(v),
            quant(v, 0.9),
            max(v),
            sum(x == 1 for x in v),
            sum(x == 2 for x in v),
            sum(3 <= x <= 8 for x in v),
            sum(9 <= x <= 64 for x in v),
            sum(x > 64 for x in v),
        )
    )
    grp = [(c["extra"][2], c["extra"][3], c["extra"][4]) for t, c, d in dep]
    P(
        "  roots (trees with a substitution): %d; largest tree of a call: median %d, largest %d columns"
        % (
            sum(g[1] for g in grp),
            statistics.median([g[2] for g in grp]),
            max(g[2] for g in grp),
        )
    )
    dcalls = [
        len(t["by_family"]["doubleton"])
        for t in S
        if t["by_family"]["doubleton"]
    ]
    P(
        "  doubleton calls per instance: median %d, largest %d; calls with a substitution per instance (those that have one): median %d, largest %d"
        % (
            statistics.median(dcalls),
            max(dcalls),
            statistics.median(
                [
                    sum(1 for tt, _, _ in dep if tt is t)
                    for t in S
                    if any(tt is t for tt, _, _ in dep)
                ]
            ),
            max(sum(1 for tt, _, _ in dep if tt is t) for t in S),
        )
    )
    P("")
    rounds = [t["rounds"] for t in S]
    passes = []
    for t in S:
        per_round = defaultdict(int)
        for c in t["calls"]:
            if c["pass"] > 0:
                per_round[c["round"]] = max(per_round[c["round"]], c["pass"])
        t["max_passes"] = max(per_round.values()) if per_round else 0
        t["sum_passes"] = sum(per_round.values())
        passes.append(t["max_passes"])
    P(
        "TABLE 3d (all %d). Driver rounds per instance: median %d, 90th percentile %d, largest %d; histogram: %s"
        % (
            len(S),
            statistics.median(rounds),
            quant(rounds, 0.9),
            max(rounds),
            ", ".join(
                "%d rounds: %d" % (r, rounds.count(r))
                for r in sorted(set(rounds))
            ),
        )
    )
    P(
        "  Cascade passes (row rules, propagation, tightening, dual fixing) in one round, largest per instance: median %d, 90th percentile %d, largest %d; histogram: %s"
        % (
            statistics.median(passes),
            quant(passes, 0.9),
            max(passes),
            ", ".join(
                "%d: %d" % (r, passes.count(r)) for r in sorted(set(passes))
            ),
        )
    )
    for k in CLASSES:
        r = [t["rounds"] for t in sets[k]]
        p = [t["max_passes"] for t in sets[k]]
        if r:
            P(
                "  %-14s rounds median %d, largest %d; cascade passes in a round median %d, largest %d"
                % (
                    CLASS_NAME[k],
                    statistics.median(r),
                    max(r),
                    statistics.median(p),
                    max(p),
                )
            )
    P("")
    P(
        "TABLE 3e. The ten instances with the longest chain in one call (all families)."
    )
    best = []
    for t in S:
        m = None
        for c in t["calls"]:
            u = t["units"].get(c["call"])
            if u and (m is None or u["max_level"] > m[0]):
                m = (u["max_level"], c, u)
        if m:
            best.append((m[0], t, m[1], m[2]))
    best.sort(key=lambda x: -x[0])
    P(
        "%-28s %10s %-15s %5s %5s %7s %9s %9s %7s %7s %9s"
        % (
            "instance",
            "nnz",
            "family",
            "call",
            "round",
            "chain",
            "units",
            "findings",
            "lists",
            "rounds",
            "forest",
        )
    )
    for lv, t, c, u in best[:10]:
        fd = max([d["max"] for d in t["depth"].values()] + [0])
        P(
            "%-28s %10d %-15s %5d %5d %7d %9d %9d %7d %7d %9d"
            % (
                t["name"],
                t["nnz"],
                c["family"],
                c["call"],
                c["round"],
                lv,
                u["units"],
                u["weight"],
                c["gens"],
                t["rounds"],
                fd,
            )
        )
    P("")
    P(
        "TABLE 3f. The ten instances with the deepest alias forest, the ten with the most lists in one call, and the ten with the most rounds and cascade passes."
    )
    fd = sorted(
        ((max([d["max"] for d in t["depth"].values()] + [0]), t) for t in S),
        key=lambda x: -x[0],
    )[:10]
    P(
        "  alias forest depth: "
        + "; ".join("%s %d" % (t["name"], d) for d, t in fd)
    )
    gl = sorted(
        (
            (
                max(
                    [(c["gens"], c["family"]) for c in t["calls"]] + [(0, "")]
                ),
                t,
            )
            for t in S
        ),
        key=lambda x: -x[0][0],
    )[:10]
    P(
        "  lists in one call: "
        + "; ".join("%s %d (%s)" % (t["name"], g[0], g[1]) for g, t in gl)
    )
    rr = sorted(S, key=lambda t: (-t["rounds"], -t["sum_passes"]))[:10]
    P(
        "  rounds (cascade passes summed over the rounds): "
        + "; ".join(
            "%s %d (%d)" % (t["name"], t["rounds"], t["sum_passes"])
            for t in rr
        )
    )
    pp = sorted(S, key=lambda t: -t["max_passes"])[:10]
    P(
        "  cascade passes in one round: "
        + "; ".join("%s %d" % (t["name"], t["max_passes"]) for t in pp)
    )
    P("")

    # ---------- Table 4: tail
    P(
        'TABLE 4a. Tail by calls: share of the work units and of the seconds of a family that lies in calls with fewer than 100, 1,000 and 10,000 items examined, per size class. "all rules" is the seven families together; the last column pair is that tail as a share of the engine seconds (rules and everything outside them).'
    )
    P(
        "%-14s %-15s %7s %14s %10s | work: %7s %7s %7s | seconds: %7s %7s %7s | calls: %7s %7s %7s"
        % (
            "size class",
            "family",
            "calls",
            "work",
            "seconds",
            "<100",
            "<1e3",
            "<1e4",
            "<100",
            "<1e3",
            "<1e4",
            "<100",
            "<1e3",
            "<1e4",
        )
    )
    for k in CLASSES + ["all"]:
        S = sets[k]
        eng = sum(t["engine_seconds"] for t in S)
        for fam in FAMILIES + ["all rules"]:
            calls = [
                c
                for t in S
                for c in t["calls"]
                if (
                    c["family"] == fam
                    if fam != "all rules"
                    else c["family"] in FAMILIES
                )
            ]
            if not calls:
                continue
            W = sum(c["work"] for c in calls)
            T = sum(c["seconds"] for c in calls)
            line = "%-14s %-15s %7d %14d %10.4f |      " % (
                CLASS_NAME[k],
                fam,
                len(calls),
                W,
                T,
            )
            for key, tot in (("work", W), ("seconds", T)):
                for lim in (100, 1000, 10000):
                    line += " %s" % pct(
                        sum(c[key] for c in calls if c["items"] < lim), tot
                    )
                line += " |         "
            for lim in (100, 1000, 10000):
                line += " %s" % pct(
                    sum(1 for c in calls if c["items"] < lim), len(calls)
                )
            if fam == "all rules":
                line += " | of engine seconds: <1e3 %s <1e4 %s" % (
                    pct(
                        sum(c["seconds"] for c in calls if c["items"] < 1000),
                        eng,
                    ),
                    pct(
                        sum(c["seconds"] for c in calls if c["items"] < 10000),
                        eng,
                    ),
                )
            P(line)
        P("")
    P(
        "TABLE 4b. Tail by lists (generations) for the four families that serve their list until it stays empty: share of the work and seconds of the family in lists of fewer than 100, 1,000 and 10,000 rows (singleton columns: rows and columns)."
    )
    P(
        "%-14s %-15s %8s | work: %7s %7s %7s | seconds: %7s %7s %7s"
        % (
            "size class",
            "family",
            "lists",
            "<100",
            "<1e3",
            "<1e4",
            "<100",
            "<1e3",
            "<1e4",
        )
    )
    for k in CLASSES + ["all"]:
        S = sets[k]
        for fam in [
            "row_rules",
            "propagation",
            "tightening",
            "singleton_cols",
        ]:
            gs = [
                g
                for t in S
                for c in t["by_family"][fam]
                for g in t["gens_of"][c["call"]]
            ]
            if not gs:
                continue
            W = sum(g["work"] for g in gs)
            T = sum(g["seconds"] for g in gs)
            line = "%-14s %-15s %8d |      " % (CLASS_NAME[k], fam, len(gs))
            for key, tot in (("work", W), ("seconds", T)):
                for lim in (100, 1000, 10000):
                    line += " %s" % pct(
                        sum(g[key] for g in gs if g["listed"] < lim), tot
                    )
                line += " |         "
            P(line)
        P("")
    P(
        "TABLE 4d. Tail by the work of a call: share of the work units and of the seconds of a family in calls that spend fewer than 1,000, 20,000 (the provisional threshold of DESIGN.md 2.1 for a frontier sweep on the GPU) and 100,000 work units."
    )
    P(
        "%-14s %-15s %7s | work: %7s %7s %7s | seconds: %7s %7s %7s | calls: %7s %7s %7s"
        % (
            "size class",
            "family",
            "calls",
            "<1e3",
            "<2e4",
            "<1e5",
            "<1e3",
            "<2e4",
            "<1e5",
            "<1e3",
            "<2e4",
            "<1e5",
        )
    )
    for k in CLASSES + ["all"]:
        S = sets[k]
        eng = sum(t["engine_seconds"] for t in S)
        for fam in FAMILIES + ["all rules"]:
            calls = [
                c
                for t in S
                for c in t["calls"]
                if (
                    c["family"] == fam
                    if fam != "all rules"
                    else c["family"] in FAMILIES
                )
            ]
            if not calls:
                continue
            W = sum(c["work"] for c in calls)
            T = sum(c["seconds"] for c in calls)
            line = "%-14s %-15s %7d |      " % (CLASS_NAME[k], fam, len(calls))
            for key, tot in (("work", W), ("seconds", T)):
                for lim in (1000, 20000, 100000):
                    line += " %s" % pct(
                        sum(c[key] for c in calls if c["work"] < lim), tot
                    )
                line += " |         "
            for lim in (1000, 20000, 100000):
                line += " %s" % pct(
                    sum(1 for c in calls if c["work"] < lim), len(calls)
                )
            if fam == "all rules":
                line += " | of engine seconds: <2e4 %s <1e5 %s" % (
                    pct(
                        sum(c["seconds"] for c in calls if c["work"] < 20000),
                        eng,
                    ),
                    pct(
                        sum(c["seconds"] for c in calls if c["work"] < 100000),
                        eng,
                    ),
                )
            P(line)
        P("")
    P(
        "TABLE 4c. The ten instances with the largest tail: share of the seconds of the seven families in calls with fewer than 1,000 items; instances of at least 5e4 nonzeros (%d), then all."
        % len([t for t in data if t["nnz"] >= 5e4])
    )

    def tail(t, lim=1000):
        calls = [c for c in t["calls"] if c["family"] in FAMILIES]
        T = sum(c["seconds"] for c in calls)
        W = sum(c["work"] for c in calls)
        return (
            sum(c["seconds"] for c in calls if c["items"] < lim) / T
            if T
            else 0,
            sum(c["work"] for c in calls if c["items"] < lim) / W if W else 0,
            T,
            sum(1 for c in calls if c["items"] < lim),
            len(calls),
        )

    def tail_work(t, lim=20000):
        calls = [c for c in t["calls"] if c["family"] in FAMILIES]
        T = sum(c["seconds"] for c in calls)
        W = sum(c["work"] for c in calls)
        return (
            sum(c["seconds"] for c in calls if c["work"] < lim) / T
            if T
            else 0,
            sum(c["work"] for c in calls if c["work"] < lim) / W if W else 0,
            T,
            sum(1 for c in calls if c["work"] < lim),
            len(calls),
        )

    for name, sel in (
        ("at least 5e4 nonzeros", [t for t in data if t["nnz"] >= 5e4]),
        ("all", data),
    ):
        for what, fn in (
            ("calls with fewer than 1,000 items", tail),
            ("calls with fewer than 20,000 work units", tail_work),
        ):
            P("  %s, %s:" % (name, what))
            P(
                "  %-28s %9s %9s %10s %9s %9s %10s %10s %7s %7s %7s %7s"
                % (
                    "instance",
                    "rows",
                    "cols",
                    "nnz",
                    "sec share",
                    "work share",
                    "rule sec",
                    "engine sec",
                    "calls",
                    "small",
                    "rounds",
                    "passes",
                )
            )
            for t in sorted(sel, key=lambda t: -fn(t)[0])[:10]:
                a = fn(t)
                P(
                    "  %-28s %9d %9d %10d %8.1f%% %8.1f%% %10.5f %10.5f %7d %7d %7d %7d"
                    % (
                        t["name"],
                        t["nrows"],
                        t["ncols"],
                        t["nnz"],
                        100 * a[0],
                        100 * a[1],
                        a[2],
                        t["engine_seconds"],
                        a[4],
                        a[3],
                        t["rounds"],
                        t["sum_passes"],
                    )
                )
    P("")

    # ---------- Table 5: plain parts
    P(
        "TABLE 5. Share of the engine seconds in parts that are one map, sort or scan over the whole matrix, per size class (sum over the instances of the class over the sum of their engine seconds; in brackets the median of the shares of the instances)."
    )

    def first_gen(t, fam):
        cs = t["by_family"][fam]
        if not cs:
            return 0.0
        g = t["gens_of"][cs[0]["call"]]
        return g[0]["seconds"] if g else 0.0

    comps = [
        (
            "state build (with postsolve init)",
            lambda t: t["outside"]["state_build"]
            + t["outside"]["postsolve_init"],
        ),
        ("first propagation sweep", lambda t: first_gen(t, "propagation")),
        (
            "parallel-row keys, all calls",
            lambda t: sum(
                c["secs"][0] for c in t["by_family"]["parallel_rows"]
            ),
        ),
        ("output (reduced model)", lambda t: t["outside"]["finish"]),
        ("hash of the reduced model", lambda t: t["outside"]["hash"]),
    ]
    ext = [
        (
            "parallel-row key sort and bucket links, all calls",
            lambda t: sum(
                c["secs"][1] for c in t["by_family"]["parallel_rows"]
            ),
        ),
        ("start step", lambda t: t["outside"]["start_step"]),
        ("first sweep of the row rules", lambda t: first_gen(t, "row_rules")),
        (
            "first sweep of row tightening",
            lambda t: first_gen(t, "tightening"),
        ),
        (
            "first call of dual fixing",
            lambda t: t["by_family"]["dual_fixing"][0]["seconds"]
            if t["by_family"]["dual_fixing"]
            else 0.0,
        ),
        (
            "first pass of the singleton columns",
            lambda t: first_gen(t, "singleton_cols"),
        ),
        (
            "first collection of doubleton rows",
            lambda t: t["by_family"]["doubleton"][0]["secs"][0]
            if t["by_family"]["doubleton"]
            else 0.0,
        ),
        (
            "rebuilds, compaction, absorbing fixed terms",
            lambda t: t["outside"]["rebuild"]
            + t["outside"]["compact_pass"]
            + t["outside"]["compact_phase"]
            + t["outside"]["absorb_fixed_terms"],
        ),
        ("make_explicit", lambda t: t["outside"]["make_explicit"]),
    ]
    other = [
        (
            "parallel-row keys, first call only",
            lambda t: t["by_family"]["parallel_rows"][0]["secs"][0]
            if t["by_family"]["parallel_rows"]
            else 0.0,
        ),
        (
            "parallel-row comparisons in buckets, first call",
            lambda t: t["by_family"]["parallel_rows"][0]["secs"][2]
            if t["by_family"]["parallel_rows"]
            else 0.0,
        ),
    ]
    P(
        "%-52s" % "part"
        + "".join("%24s" % CLASS_NAME[k] for k in CLASSES + ["all"])
    )

    def row(name, f):
        line = "%-52s" % name
        for k in CLASSES + ["all"]:
            S = sets[k]
            tot = sum(t["engine_seconds"] for t in S)
            v = sum(f(t) for t in S)
            med = (
                statistics.median([f(t) / t["engine_seconds"] for t in S])
                if S
                else 0
            )
            line += "        %s (%5.1f%%)" % (pct(v, tot), 100 * med)
        P(line)

    for name, f in comps:
        row(name, f)
    row("THE FIVE NAMED PARTS", lambda t: sum(f(t) for _, f in comps))
    for name, f in ext:
        row(name, f)
    row(
        "THE FIVE AND THE FURTHER WHOLE-MATRIX PARTS",
        lambda t: sum(f(t) for _, f in comps + ext),
    )
    for name, f in other:
        row(name, f)
    row("all rule calls", lambda t: t["rule_seconds"])
    row(
        "everything outside the rule calls",
        lambda t: t["engine_seconds"] - t["rule_seconds"],
    )
    line = "%-52s" % "engine seconds"
    for k in CLASSES + ["all"]:
        line += "%24.4f" % sum(t["engine_seconds"] for t in sets[k])
    P(line)
    P("")

    # per instance csv
    with open(prefix + "instances.csv", "w", newline="") as f:
        w = csv.writer(f)
        head = [
            "instance",
            "rows",
            "cols",
            "nnz",
            "size_class",
            "rounds",
            "max_cascade_passes_in_a_round",
            "engine_seconds",
            "rule_seconds",
            "tail_seconds_share_calls_lt1000_items",
            "tail_work_share_calls_lt1000_items",
            "tail_seconds_share_calls_lt20000_work",
            "tail_work_share_calls_lt20000_work",
            "five_plain_parts_share",
            "plain_extended_share",
            "longest_chain",
            "longest_chain_family",
            "forest_depth_max",
            "max_lists_in_a_call",
        ]
        for fam in FAMILIES:
            head += [
                fam + "_" + x
                for x in (
                    "calls",
                    "items",
                    "findings",
                    "work",
                    "seconds",
                    "first_call_work_share",
                    "first3_work_share",
                    "first_call_seconds_share",
                    "units",
                    "chain_level1_units",
                    "merge_ordered_batch1_units",
                    "reservation_ordered_batch1_units",
                    "strict_ordered_batch1_units",
                    "max_chain",
                    "max_merge_ordered_batches",
                )
            ]
        w.writerow(head)
        for t in data:
            a = tail(t)
            aw = tail_work(t)
            ch = max(
                [
                    (t["units"][c["call"]]["max_level"], c["family"])
                    for c in t["calls"]
                    if c["call"] in t["units"]
                ]
                + [(0, "")]
            )
            row_ = [
                t["name"],
                t["nrows"],
                t["ncols"],
                t["nnz"],
                t["class"],
                t["rounds"],
                t["max_passes"],
                "%.6f" % t["engine_seconds"],
                "%.6f" % t["rule_seconds"],
                "%.4f" % a[0],
                "%.4f" % a[1],
                "%.4f" % aw[0],
                "%.4f" % aw[1],
                "%.4f" % (sum(f(t) for _, f in comps) / t["engine_seconds"]),
                "%.4f"
                % (sum(f(t) for _, f in comps + ext) / t["engine_seconds"]),
                ch[0],
                ch[1],
                max([d["max"] for d in t["depth"].values()] + [0]),
                max([c["gens"] for c in t["calls"]] + [0]),
            ]
            for fam in FAMILIES:
                cs = t["by_family"][fam]
                W = sum(c["work"] for c in cs)
                T = sum(c["seconds"] for c in cs)
                us = [
                    t["units"][c["call"]]
                    for c in cs
                    if c["call"] in t["units"]
                ]
                row_ += [
                    len(cs),
                    sum(c["items"] for c in cs),
                    sum(c["findings"] for c in cs),
                    W,
                    "%.6f" % T,
                    "%.4f" % (cs[0]["work"] / W) if W else "",
                    "%.4f" % (sum(c["work"] for c in cs[:3]) / W) if W else "",
                    "%.4f" % (cs[0]["seconds"] / T) if T else "",
                    sum(u["units"] for u in us),
                    sum(u["level_units"][0] for u in us),
                    sum(u["merge_f"]["b1"] for u in us),
                    sum(u["claims_f"]["b1"] for u in us),
                    sum(u["strict_f"]["b1"] for u in us),
                    max([u["max_level"] for u in us] + [0]),
                    max(
                        [
                            65
                            if u["merge_f"]["over"]
                            else u["merge_f"]["batches"]
                            for u in us
                        ]
                        + [0]
                    ),
                ]
            w.writerow(row_)
    out.close()


if __name__ == "__main__":
    main()
