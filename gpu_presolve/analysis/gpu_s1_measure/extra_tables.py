# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Further figures from the CSV files: calls without a finding as a share of the engine seconds,
work outside the finding visits, and the calls and lists that take the host less than one fixed
device step (77 to 93 microseconds in STAGE0_REPORT.md section 6; 85 is used).
"""

import csv
import collections
import sys

prefix = sys.argv[1]
FAMILIES = [
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "singleton_cols",
]
NAME = {
    "a_lt5e4": "below 5e4",
    "b_5e4_5e5": "5e4 to 5e5",
    "c_5e5_1e6": "5e5 to 1e6",
    "d_ge1e6": "1e6 and above",
    "all": "all",
}
calls = list(csv.DictReader(open(prefix + "calls.csv")))
gens = list(csv.DictReader(open(prefix + "generations.csv")))
inst = {
    r["instance"]: r for r in csv.DictReader(open(prefix + "instances.csv"))
}
out = open(prefix + "extra_tables.txt", "w")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.write(s + "\n")


STEP = 85e-6
P(
    "TABLE 6. Calls of the seven families without a finding, work outside the visits that made a finding, and what takes the host less than one fixed device step (85 microseconds: 8 empty launches, a synchronisation, a read-back and a compaction, STAGE0_REPORT.md section 6, measured on an H200; the host seconds are of the machine that ran the traces)."
)
P(
    "%-14s %5s %10s | no-finding calls, share of engine seconds %7s | work outside finding visits (6 families, without doubleton) %7s | calls below one step: %6s %7s %10s %12s %14s | lists below one step: %6s %7s %10s %12s"
    % (
        "size class",
        "inst",
        "engine s",
        "",
        "",
        "calls",
        "share",
        "host s",
        "x 85 us = s",
        "of engine s",
        "lists",
        "share",
        "host s",
        "x 85 us = s",
    )
)
for k in ["a_lt5e4", "b_5e4_5e5", "c_5e5_1e6", "d_ge1e6", "all"]:
    cs = [
        c
        for c in calls
        if (k == "all" or c["size_class"] == k) and c["family"] in FAMILIES
    ]
    gs = [g for g in gens if (k == "all" or g["size_class"] == k)]
    eng = sum(
        float(i["engine_seconds"])
        for i in inst.values()
        if k == "all" or i["size_class"] == k
    )
    n = sum(1 for i in inst.values() if k == "all" or i["size_class"] == k)
    if n == 0 or eng == 0 or not cs:
        # A set without an instance of this size class (the testbed sets).
        continue
    nof = sum(float(c["seconds"]) for c in cs if c["findings"] == "0")
    six = [c for c in cs if c["family"] != "doubleton"]
    W = sum(int(c["work"]) for c in six)
    uw = sum(int(c["work_in_units"]) for c in six)
    small = [c for c in cs if float(c["seconds"]) < STEP]
    smallg = [g for g in gs if float(g["seconds"]) < STEP]
    P(
        "%-14s %5d %10.4f |                                         %6.1f%% |                                                             %6.1f%% |                       %6d %6.1f%% %10.4f %12.4f %13.1f%% |                       %6d %6.1f%% %10.4f %12.4f"
        % (
            NAME[k],
            n,
            eng,
            100 * nof / eng,
            100 * (W - uw) / max(W, 1),
            len(small),
            100 * len(small) / len(cs),
            sum(float(c["seconds"]) for c in small),
            len(small) * STEP,
            100 * len(small) * STEP / eng,
            len(smallg),
            100 * len(smallg) / max(len(gs), 1),
            sum(float(g["seconds"]) for g in smallg),
            len(smallg) * STEP,
        )
    )
P("")
P(
    "TABLE 7. The ten instances where calls below one fixed device step (85 microseconds of host time) are most numerous against the engine seconds of the instance: what those calls would cost at one step each."
)
per = collections.defaultdict(lambda: [0, 0.0])
for c in calls:
    if c["family"] in FAMILIES and float(c["seconds"]) < STEP:
        per[c["instance"]][0] += 1
        per[c["instance"]][1] += float(c["seconds"])
rows = []
for name, (cnt, sec) in per.items():
    e = float(inst[name]["engine_seconds"])
    rows.append((cnt * STEP / e, name, cnt, sec, e))
rows.sort(reverse=True)
P(
    "  %-28s %10s %7s %12s %12s %12s %8s"
    % (
        "instance",
        "nnz",
        "calls",
        "host s",
        "x 85 us = s",
        "engine s",
        "ratio",
    )
)
for ratio, name, cnt, sec, e in rows[:10]:
    P(
        "  %-28s %10s %7d %12.6f %12.6f %12.6f %8.2f"
        % (name, inst[name]["nnz"], cnt, sec, cnt * STEP, e, ratio)
    )
big = [r for r in rows if int(inst[r[1]]["nnz"]) >= 50000]
P("  of the instances with at least 5e4 nonzeros:")
for ratio, name, cnt, sec, e in big[:10]:
    P(
        "  %-28s %10s %7d %12.6f %12.6f %12.6f %8.2f"
        % (name, inst[name]["nnz"], cnt, sec, cnt * STEP, e, ratio)
    )
P("")
P(
    "TABLE 8. Engine seconds by the chain length of the call (seven families): calls without a finding, and calls whose longest chain is 1, 2 to 3, 4 to 10, 11 to 64, above 64. Share of the engine seconds of the class, number of calls, number of instances. The rest of the engine seconds is outside the calls of the families."
)
for k in ["a_lt5e4", "b_5e4_5e5", "c_5e5_1e6", "d_ge1e6", "all"]:
    eng = sum(
        float(i["engine_seconds"])
        for i in inst.values()
        if k == "all" or i["size_class"] == k
    )
    rs = [
        c
        for c in calls
        if c["family"] in FAMILIES and (k == "all" or c["size_class"] == k)
    ]
    if eng == 0:
        continue
    parts = []
    for lo, hi, name in (
        (0, 0, "no finding"),
        (1, 1, "chain 1"),
        (2, 3, "chain 2-3"),
        (4, 10, "chain 4-10"),
        (11, 64, "chain 11-64"),
        (65, 10**9, "chain above 64"),
    ):
        sel = [c for c in rs if lo <= int(c["chain"]) <= hi]
        parts.append(
            "%s: %.1f%% (%d calls, %d instances)"
            % (
                name,
                100 * sum(float(c["seconds"]) for c in sel) / eng,
                len(sel),
                len({c["instance"] for c in sel}),
            )
        )
    P("  %-14s %s" % (NAME[k], "; ".join(parts)))
for fam in FAMILIES:
    sel = [c for c in calls if c["family"] == fam and int(c["chain"]) > 3]
    eng = sum(float(i["engine_seconds"]) for i in inst.values())
    P(
        "  %-15s calls with a chain above 3: %d on %d instances, %.4f s = %.2f%% of the engine seconds of the set"
        % (
            fam,
            len(sel),
            len({c["instance"] for c in sel}),
            sum(float(c["seconds"]) for c in sel),
            100 * sum(float(c["seconds"]) for c in sel) / eng,
        )
    )
out.close()
