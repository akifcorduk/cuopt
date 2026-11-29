# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sums over the device-step results next to the tables of steps_table.py.

Reads the JSON files that step_bench wrote (or their reduced copies) and
prints: the hand-over per size class with the cost of creating the host
memory; the spread inside the repetitions of a step; the whole host call
against FIND + APPLY; the summed seconds of the host and of every device
form per instance set; on which steps the host is faster than the device,
with the threshold on several integers that gives the smallest summed
seconds; the break-even of the row rules in listed rows.

Seconds are the smallest of the repetitions of a step. All seconds are of
the node named in the files. The model of the special cases is left out.

    steps_sums.py <dir with *.json>
"""

import glob
import json
import statistics
import sys

CLASSES = [
    (0, 5e4, "below 5e4"),
    (5e4, 1e5, "5e4 to 1e5"),
    (1e5, 2e5, "1e5 to 2e5"),
    (2e5, 1e6, "2e5 to 1e6"),
    (1e6, 1e7, "1e6 to 1e7"),
    (1e7, 1e30, "from 1e7"),
]
NINE = ("neos-4332810-sesia", "dlr2", "hawaiiv10-130")
SMALL = (
    "unitcal_7 momentum1 neos-827175 atlanta-ip irish-electricity snp-02-004-104 "
    "neos-3555904-turama neos-5093327-huahum neos-2987310-joes neos-1122047 "
    "air05 neos-1171737 istanbul-no-cutoff net12 radiationm18-12-05"
).split()
PROP_FORMS = ["prop_cols", "prop_sweep", "prop_rows"]
ROWS_FORMS = ["rows_cols", "rows_sweep"]
GB = 1e9


def size_class(slots):
    """Name of the size class of an instance with that many nonzeros."""
    for lo, hi, name in CLASSES:
        if lo <= slots < hi:
            return name
    return CLASSES[-1][2]


def med(values):
    """Median of the values."""
    return statistics.median(values)


def dev(d, form):
    """The device run of a form in a step result."""
    for f in d["forms"]:
        if f["executor"] == "device" and f["form"] == form:
            return f
    return None


def host_seconds(d):
    """Smallest FIND + APPLY of the host step."""
    return d["host_seconds"]["find_apply"]["smallest"]


def dev_seconds(d, form):
    """Smallest time of the device step in a form."""
    return dev(d, form)["seconds"]["step"]["smallest"]


def forms_of(family):
    """The device forms of a family."""
    return PROP_FORMS if family == "prop" else ROWS_FORMS


def table_handover(steps):
    """Hand-over per class, with the cost of creating the host memory."""
    seen = {}
    for d in steps:
        h = d.get("handover")
        if h and "down_pageable" in h:
            seen.setdefault(d["instance"], (d, h))
    print(
        "1. Hand-over of the whole state: median per class over its instances (ms, smallest of"
    )
    print(
        "   the repetitions; +: the host memory is created inside the time; touch and pin: the"
    )
    print(
        "   added seconds per GB of creating pageable memory (instances where the creation shows,"
    )
    print("   their number in brackets) and pinned memory)")
    print(
        "%-12s %3s %9s | %9s %9s %9s %9s | %10s %10s | %7s %7s | %10s %8s"
        % (
            "class",
            "n",
            "MiB",
            "down.page",
            "up.page",
            "down.pin",
            "up.pin",
            "down.page+",
            "down.pin+",
            "GB/s pg",
            "GB/s pn",
            "touch s/GB",
            "pin s/GB",
        )
    )
    rows = {}
    for d, h in seen.values():
        rows.setdefault(size_class(d["slots"]), []).append(h)
    for _, _, cls in CLASSES:
        got = rows.get(cls)
        if not got:
            continue
        touch = [
            (h["down_pageable_create"][0] - h["down_pageable"][0])
            / (h["bytes"] / GB)
            for h in got
            if h["down_pageable_create"][0] > 2 * h["down_pageable"][0]
        ]
        pin = [
            (h["down_pinned_create"][0] - h["down_pinned"][0])
            / (h["bytes"] / GB)
            for h in got
        ]
        cells = [
            1e3 * med(h[key][0] for h in got)
            for key in (
                "down_pageable",
                "up_pageable",
                "down_pinned",
                "up_pinned",
                "down_pageable_create",
                "down_pinned_create",
            )
        ]
        print(
            "%-12s %3d %9.1f | %9.3f %9.3f %9.3f %9.3f | %10.3f %10.3f | %7.1f %7.1f | %10s %8.3f"
            % (
                cls,
                len(got),
                med(h["bytes"] for h in got) / 2**20,
                *cells,
                med(h["bytes"] / GB / h["down_pageable"][0] for h in got),
                med(h["bytes"] / GB / h["down_pinned"][0] for h in got),
                ("%.3f (%d)" % (med(touch), len(touch))) if touch else "-",
                med(pin),
            )
        )
    print()


def table_spread(steps):
    """Median over smallest inside the repetitions of a step."""
    print(
        "2. Inside the repetitions of a step: the median over the smallest, less 1"
    )
    picks = (
        ("host", lambda d: d["host_seconds"]["find_apply"]),
        (
            "device prop_sweep",
            lambda d: (dev(d, "prop_sweep") or {})
            .get("seconds", {})
            .get("step"),
        ),
        (
            "device rows_cols",
            lambda d: (dev(d, "rows_cols") or {})
            .get("seconds", {})
            .get("step"),
        ),
    )
    for label, pick in picks:
        spread = sorted(
            s["median"] / s["smallest"] - 1
            for s in (pick(d) for d in steps)
            if s and s["smallest"] > 0
        )
        print(
            "%-18s %4d steps: median %.1f%%, nine tenths of the steps within %.1f%%, largest %.1f%%"
            % (
                label,
                len(spread),
                100 * med(spread),
                100 * spread[int(0.9 * (len(spread) - 1))],
                100 * spread[-1],
            )
        )
    ratio = sorted(
        d["host_seconds"]["call"]["smallest"] / host_seconds(d)
        for d in steps
        if host_seconds(d) > 0
    )
    print(
        "host: the whole call of the step over its FIND + APPLY: median %.2f, nine tenths of the "
        "steps within %.2f" % (med(ratio), ratio[int(0.9 * (len(ratio) - 1))])
    )
    print()


def table_sums(steps):
    """Summed seconds of the host and of every device form per set."""
    print(
        "3. Sums over the steps of a set (seconds): the host, every device form, the fastest form"
    )
    print("   of each step, the folds after the steps")
    groups = {}
    for d in steps:
        if d["instance"] in NINE:
            group = "nine"
        elif d["instance"] in SMALL:
            group = "named and mid"
        else:
            group = "the 30 from 1e6"
        groups.setdefault((group, d["family"]), []).append(d)
    for (group, family), got in sorted(groups.items()):
        forms = forms_of(family)
        host = sum(host_seconds(d) for d in got)
        line = "%-16s %-5s %3d steps: host %.6f" % (
            group,
            family,
            len(got),
            host,
        )
        for form in forms:
            total = sum(dev_seconds(d, form) for d in got)
            line += ", %s %.6f (host/device %.1f)" % (
                form,
                total,
                host / total,
            )
        best = sum(min(dev_seconds(d, form) for form in forms) for d in got)
        fold = sum(
            dev(d, forms[0])["seconds"]["fold"]["smallest"] for d in got
        )
        line += ", fastest form each %.6f, folds %.6f" % (best, fold)
        print(line)
    print()


def threshold(pairs):
    """The threshold with the smallest summed seconds: the device from it on."""
    best = None
    for t in sorted({p[0] for p in pairs} | {0}):
        wrong = sum((w >= t) != (dv < h) for w, h, dv in pairs)
        total = sum((dv if w >= t else h) for w, h, dv in pairs)
        if best is None or total < best[2]:
            best = (t, wrong, total)
    return best


def table_who_wins(steps):
    """Steps on which the host is faster, and thresholds on several integers."""
    print(
        "4. Host against device step by step (device: prop_sweep and rows_cols), and the threshold"
    )
    print(
        "   'device from this value on' with the smallest summed seconds, on several integers"
    )
    for family, form in (("prop", "prop_sweep"), ("rows", "rows_cols")):
        got = [d for d in steps if d["family"] == family]
        first = forms_of(family)[0]
        picks = (
            ("work units", lambda d, f=first: dev(d, f)["status"]["work"]),
            ("listed live rows", lambda d: d["listed_live"]),
            ("entries of the listed rows", lambda d: d["listed_entries"]),
            (
                "listed rows + findings",
                lambda d, f=first: d["listed_live"]
                + dev(d, f)["status"]["findings"],
            ),
        )
        for label, pick in picks:
            pairs = [
                (pick(d), host_seconds(d), dev_seconds(d, form)) for d in got
            ]
            host = [w for w, h, dv in pairs if h <= dv]
            device = [w for w, h, dv in pairs if dv < h]
            t, wrong, total = threshold(pairs)
            print(
                "%-5s by %-27s: host faster on %3d steps (largest %s), device on %3d (smallest "
                "%s); threshold %d, wrong on %d of %d steps, sum %.6f s"
                % (
                    family,
                    label,
                    len(host),
                    max(host) if host else "-",
                    len(device),
                    min(device) if device else "-",
                    t,
                    wrong,
                    len(pairs),
                    total,
                )
            )
        pairs = [(0, host_seconds(d), dev_seconds(d, form)) for d in got]
        print(
            "%-5s sums: the faster of the two each %.6f s, always host %.6f s, always device %.6f s"
            % (
                family,
                sum(min(h, dv) for _, h, dv in pairs),
                sum(h for _, h, dv in pairs),
                sum(dv for _, h, dv in pairs),
            )
        )
    print()


def table_rows_break_even(steps):
    """Break-even of the row rules in listed rows, per class."""
    print(
        "5. Row rules, form rows_cols, per class: host and device per listed live row on the steps"
    )
    print(
        "   with at least 10000 listed rows (medians, ns), the fixed cost a (median of the steps"
    )
    print(
        "   with at most 2000 listed entries; * of all classes), break-even rows a / (h - b)"
    )
    fixed = {}
    for d in steps:
        if d["family"] == "rows" and d["listed_entries"] <= 2000:
            fixed.setdefault(size_class(d["slots"]), []).append(
                dev_seconds(d, "rows_cols")
            )
    every = med([v for values in fixed.values() for v in values])
    for _, _, cls in CLASSES:
        big = [
            d
            for d in steps
            if d["family"] == "rows"
            and size_class(d["slots"]) == cls
            and d["listed_live"] >= 10000
        ]
        if not big:
            continue
        a = med(fixed[cls]) if cls in fixed else every
        h = med(host_seconds(d) / d["listed_live"] for d in big)
        b = med(
            max(0.0, dev_seconds(d, "rows_cols") - a) / d["listed_live"]
            for d in big
        )
        print(
            "%-12s %3d steps: a %.1f us%s, host %.2f ns/row, device %.2f ns/row, break-even %s rows"
            % (
                cls,
                len(big),
                1e6 * a,
                "" if cls in fixed else "*",
                1e9 * h,
                1e9 * b,
                ("%d" % (a / (h - b))) if h > b else "never",
            )
        )
    print()


def table_units(steps):
    """Host seconds per unit of the step's work function and of today's engine."""
    print(
        "6. Host seconds per work unit on the steps from 20000 units (ns): the unit of the step's"
    )
    print(
        "   function (8 per visited row + its live entries + findings) and the unit of today's engine"
    )
    for family in ("prop", "rows"):
        rows = []
        for d in steps:
            if d["family"] != family:
                continue
            status = dev(d, forms_of(family)[0])["status"]
            rows.append(
                (status["work"], status["work_today"], host_seconds(d))
            )
        for label, index in (("step function", 0), ("today's engine", 1)):
            big = [r for r in rows if r[index] >= 20000]
            per = sorted(1e9 * r[2] / r[index] for r in big)
            print(
                "%-5s unit of %-15s %3d steps: median %.2f, a tenth of the steps below %.2f, nine "
                "tenths below %.2f; summed seconds over summed units %.2f"
                % (
                    family,
                    label + ":",
                    len(big),
                    med(per),
                    per[int(0.1 * (len(per) - 1))],
                    per[int(0.9 * (len(per) - 1))],
                    1e9 * sum(r[2] for r in big) / sum(r[index] for r in big),
                )
            )
        ratio = sorted(r[1] / r[0] for r in rows if r[0] > 0)
        print(
            "%-5s today's units over the step function's: median %.2f, smallest %.2f, largest %.2f"
            % (family, med(ratio), ratio[0], ratio[-1])
        )


def main():
    """Print the sums."""
    directory = sys.argv[1]
    steps = []
    for path in sorted(glob.glob(directory + "/*.json")):
        if path.endswith(".fresh.json"):
            continue
        with open(path) as f:
            steps.append(json.load(f))
    steps = [d for d in steps if d["instance"] != "special"]
    loads = [float(d["load"].split()[0]) for d in steps if d["load"]]
    print(
        "node: %s (%s); load during the runs %.1f to %.1f; %d step files"
        % (
            steps[0]["host"],
            steps[0]["device"].split(",")[0],
            min(loads),
            max(loads),
            len(steps),
        )
    )
    print()
    table_handover(steps)
    table_spread(steps)
    table_sums(steps)
    table_who_wins(steps)
    table_rows_break_even(steps)
    table_units(steps)


if __name__ == "__main__":
    main()
