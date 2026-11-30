# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The 240 benchmark instances: full hybrid against the CPU engine and the HiGHS Stage 1
# reference, per size class and per instance. Seconds: smallest of three passes (gprs), one
# pass (HiGHS). Node 2u2g-spr-0417.
import csv
import math
import sys

C = sys.argv[1]
t = {}
for r in csv.DictReader(open(C + "/timing.csv")):
    if r["set"] != "bench":
        continue
    t.setdefault(r["instance"], {"nnz": int(r["nnz"])})[r["side"]] = float(
        r["total"]
    )
    if r["side"] == "rounds":
        t[r["instance"]]["context"] = float(r["context"])
h = {}
for v in ("tunable", "plain"):
    for part in ("large", "small"):
        for r in csv.DictReader(
            open("%s/highs/bench_%s_%s.csv" % (C, part, v))
        ):
            h.setdefault(r["name"], {})[v] = float(r["presolve_seconds"])
            if int(r["reached_time_limit"]):
                print("TIME LIMIT", r["name"], v)
names = sorted(t, key=lambda n: t[n]["nnz"])
miss = [n for n in names if n not in h or len(h[n]) < 2]
print("instances", len(names), "HiGHS missing", miss)
classes = [
    ("below 1e5", 0, 1e5),
    ("1e5 to 1e6", 1e5, 1e6),
    ("from 1e6", 1e6, 1e18),
    ("all 240", 0, 1e18),
]


def gm(x):
    return math.exp(sum(math.log(v) for v in x) / len(x))


print(
    "%-11s %4s | %8s %8s %8s %8s %8s | %9s %9s | %6s %6s %6s | %s"
    % (
        "nonzeros",
        "n",
        "cpu",
        "cpu_huge",
        "hybrid",
        "step4",
        "full",
        "HiGHS tun",
        "HiGHS pl",
        "x cpu",
        "x huge",
        "x HiGHS",
        "full faster than cpu / cpu_huge / HiGHS tun (count)",
    )
)
for label, lo, hi in classes:
    ns = [n for n in names if lo <= t[n]["nnz"] < hi]
    s = {
        k: sum(t[n][k] for n in ns)
        for k in ("cpu", "cpu_huge", "hybrid", "rounds4", "rounds")
    }
    ht, hp = sum(h[n]["tunable"] for n in ns), sum(h[n]["plain"] for n in ns)

    def f(k, ns=ns):
        return sum(
            1
            for n in ns
            if t[n]["rounds"] < (t[n][k] if k in t[n] else h[n]["tunable"])
        )

    print(
        "%-11s %4d | %8.3f %8.3f %8.3f %8.3f %8.3f | %9.3f %9.3f | %6.2f %6.2f %6.1f | %d / %d / %d"
        % (
            label,
            len(ns),
            s["cpu"],
            s["cpu_huge"],
            s["hybrid"],
            s["rounds4"],
            s["rounds"],
            ht,
            hp,
            s["cpu"] / s["rounds"],
            s["cpu_huge"] / s["rounds"],
            ht / s["rounds"],
            f("cpu"),
            f("cpu_huge"),
            f("highs"),
        )
    )
print()
print("geometric mean of the per-instance ratio (other / full hybrid):")
for label, lo, hi in classes:
    ns = [n for n in names if lo <= t[n]["nnz"] < hi]
    print(
        "  %-11s cpu %.2f  cpu_huge %.2f  HiGHS tunable %.2f"
        % (
            label,
            gm([t[n]["cpu"] / t[n]["rounds"] for n in ns]),
            gm([t[n]["cpu_huge"] / t[n]["rounds"] for n in ns]),
            gm([max(h[n]["tunable"], 1e-6) / t[n]["rounds"] for n in ns]),
        )
    )
print()
print(
    "a size switch (computed from these runs, not run): CPU with huge pages below T nonzeros, full hybrid from T"
)
for T in (0, 20000, 50000, 100000, 200000, 500000, 1000000):
    tot = sum(
        t[n]["rounds"] if t[n]["nnz"] >= T else t[n]["cpu_huge"] for n in names
    )
    ctx = sum(t[n]["context"] for n in names if t[n]["nnz"] >= T)
    print(
        "  T=%8d: %.3f s, device instances %3d, their context %.2f s"
        % (T, tot, sum(1 for n in names if t[n]["nnz"] >= T), ctx)
    )
best = sum(min(t[n]["rounds"], t[n]["cpu_huge"]) for n in names)
print("  per-instance best of the two: %.3f s" % best)
print()
slow = sorted(
    (
        (t[n]["rounds"] - h[n]["tunable"], n)
        for n in names
        if t[n]["rounds"] > h[n]["tunable"]
    ),
    reverse=True,
)
print(
    "full hybrid slower than HiGHS tunable on %d instances, sum of the excess %.3f s; largest:"
    % (len(slow), sum(d for d, _ in slow))
)
for d, n in slow[:6]:
    print(
        "  %-28s nnz %8d  full %.4f  HiGHS %.4f  cpu_huge %.4f"
        % (n, t[n]["nnz"], t[n]["rounds"], h[n]["tunable"], t[n]["cpu_huge"])
    )
slowc = sorted(
    (
        (t[n]["rounds"] - t[n]["cpu_huge"], n)
        for n in names
        if t[n]["rounds"] > t[n]["cpu_huge"]
    ),
    reverse=True,
)
print(
    "full hybrid slower than cpu_huge on %d instances, sum of the excess %.3f s; largest nnz among them %d; largest:"
    % (
        len(slowc),
        sum(d for d, _ in slowc),
        max(t[n]["nnz"] for _, n in slowc),
    )
)
for d, n in slowc[:6]:
    print(
        "  %-28s nnz %8d  full %.4f  cpu_huge %.4f"
        % (n, t[n]["nnz"], t[n]["rounds"], t[n]["cpu_huge"])
    )
big = sorted(
    (
        (h[n]["tunable"] / t[n]["rounds"], n)
        for n in names
        if t[n]["nnz"] >= 1e6
    ),
    reverse=True,
)
print(
    "from 1e6: ratio HiGHS tunable / full, smallest %.1f (%s), median %.1f, largest %.1f (%s)"
    % (big[-1][0], big[-1][1], big[len(big) // 2][0], big[0][0], big[0][1])
)
print(
    "context seconds over the 240 processes: %.2f"
    % sum(t[n]["context"] for n in names)
)
