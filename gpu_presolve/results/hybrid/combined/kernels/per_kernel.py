# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Per-kernel table of the deck, from stored result files only.
#
# Usage: python3 -I per_kernel.py <combined/timing.csv> [<slotb_run_b.csv>]
#
# timing.csv: results/hybrid/combined/timing.csv of hybrid/main (node 2u2g-spr-0417, smallest of
# three passes per instance and side; sides cpu = a, cpu_huge = b, hybrid = c, rounds4 = d,
# rounds = e). Sides b to e ran with the process-wide malloc setting, side a without.
# slotb_run_b.csv: summary of the one-pass run on slot b (slotb_filters_state.sh, slotb_summary.py):
# CPU tool with --start-filters against the hybrid without a device phase, the nine.
#
# Reading A: seconds of the CPU engine in a family / seconds of the device kernels of that family.
# Reading B: the same numerator / (device kernels + what the host engine still spends in the
#            family after the device phase).
import csv
import sys

FAMILIES = [
    # label, CPU column(s), device kernel column(s) of the phase, host column(s) left in e
    ("start step", ["start"], ["phase_start"], ["start"]),
    (
        "row rules (empty, redundant, singleton, forcing)",
        ["row_rules"],
        ["phase_rows", "phase_forcing"],
        ["row_rules"],
    ),
    (
        "bound propagation",
        ["propagation"],
        ["phase_propagation"],
        ["propagation"],
    ),
    ("row tightening", ["tightening"], ["phase_tightening"], ["tightening"]),
    ("dual fixing", ["dual_fixing"], ["phase_dual_fixing"], ["dual_fixing"]),
    ("doubleton equations", ["doubleton"], ["phase_doubleton"], ["doubleton"]),
    (
        "singleton columns",
        ["singleton_cols"],
        ["phase_singletons"],
        ["singleton_cols"],
    ),
]
HOST_ONLY = [
    "parallel_rows",
    "simple_probing",
    "dual_cols",
    "parallel_cols",
    "storage",
    "finish",
    "other",
]
PHASE_SHARED = [
    "phase_refresh",
    "phase_compaction",
    "phase_upload",
    "phase_download",
    "phase_compose",
    "phase_other",
]


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            if k not in ("set", "instance", "side"):
                r[k] = float(v)
    return rows


def total(rows, set_name, side, cols, keep=None):
    return sum(
        sum(r[c] for c in cols)
        for r in rows
        if r["set"] == set_name
        and r["side"] == side
        and (keep is None or keep(r))
    )


def ratio(a, b):
    return "%7.1fx" % (a / b) if b > 0 else "      -"


def table(rows, set_name, label, keep=None):
    def t(side, cols):
        return total(rows, set_name, side, cols, keep)

    n = len(
        [
            r
            for r in rows
            if r["set"] == set_name
            and r["side"] == "cpu"
            and (keep is None or keep(r))
        ]
    )
    print(
        "== %s (%d instances), seconds summed over the instances; node 2u2g-spr-0417"
        % (label, n)
    )
    print(
        "   totals: a CPU %.3f, b CPU huge %.3f, c hybrid %.3f, d step 4 %.3f, e all %.3f"
        % tuple(
            t(s, ["total"])
            for s in ("cpu", "cpu_huge", "hybrid", "rounds4", "rounds")
        )
    )
    print(
        "   %-50s %8s %8s %9s %9s %8s %8s %8s %8s"
        % (
            "family",
            "a CPU",
            "b huge",
            "e kernel",
            "e host",
            "A (a)",
            "A (b)",
            "B (a)",
            "B (b)",
        )
    )
    sums = [0.0] * 4
    for name, cpu_cols, dev_cols, host_cols in FAMILIES:
        a, b = t("cpu", cpu_cols), t("cpu_huge", cpu_cols)
        k, h = t("rounds", dev_cols), t("rounds", host_cols)
        sums = [sums[0] + a, sums[1] + b, sums[2] + k, sums[3] + h]
        print(
            "   %-50s %8.3f %8.3f %9.3f %9.3f %s %s %s %s"
            % (
                name,
                a,
                b,
                k,
                h,
                ratio(a, k),
                ratio(b, k),
                ratio(a, k + h),
                ratio(b, k + h),
            )
        )
    a, b, k, h = sums
    print(
        "   %-50s %8.3f %8.3f %9.3f %9.3f %s %s %s %s"
        % (
            "the seven families together",
            a,
            b,
            k,
            h,
            ratio(a, k),
            ratio(b, k),
            ratio(a, k + h),
            ratio(b, k + h),
        )
    )
    shared = t("rounds", PHASE_SHARED)
    parts = ", ".join(
        "%s %.3f" % (c[6:], t("rounds", [c])) for c in PHASE_SHARED
    )
    print(
        "   shared work of the device phase in e: %.3f (%s)" % (shared, parts)
    )
    print(
        "   the seven families with the whole phase: CPU a %.3f, b %.3f against e %.3f (phase %.3f + host families %.3f): %s (a), %s (b)"
        % (
            a,
            b,
            t("rounds", ["phase"]) + h,
            t("rounds", ["phase"]),
            h,
            ratio(a, t("rounds", ["phase"]) + h).strip(),
            ratio(b, t("rounds", ["phase"]) + h).strip(),
        )
    )
    # state build: side c builds the state of the same model as the CPU sides
    sa, sb = t("cpu", ["state"]), t("cpu_huge", ["state"])
    ck, cs = t("hybrid", ["kernels"]), t("hybrid", ["state"])
    print(
        "   state build (same model: side c): CPU a %.3f, b %.3f; device kernels %.3f; with transfers %.3f, device memory %.3f and host part %.3f: %.3f"
        % (
            sa,
            sb,
            ck,
            t("hybrid", ["transfers"]),
            t("hybrid", ["dev_mem"]),
            t("hybrid", ["host_part"]),
            cs,
        )
    )
    print(
        "      A: %s (a), %s (b);  B: %s (a), %s (b)"
        % (
            ratio(sa, ck).strip(),
            ratio(sb, ck).strip(),
            ratio(sa, cs).strip(),
            ratio(sb, cs).strip(),
        )
    )
    print(
        "   start filters on the device in side c: kernels %.3f, download %.3f, applying on the host %.3f (the CPU sides here compute no filters)"
        % (
            t("hybrid", ["filter_device"]),
            t("hybrid", ["filter_download"]),
            t("hybrid", ["filter_apply"]),
        )
    )
    print(
        "   host only in e: "
        + ", ".join(
            "%s %.3f (a %.3f, b %.3f)"
            % (c, t("rounds", [c]), t("cpu", [c]), t("cpu_huge", [c]))
            for c in HOST_ONLY
        )
    )
    print()


def slot_b(path):
    rows = list(csv.DictReader(open(path)))
    sides = {}
    for r in rows:
        sides.setdefault(r["side"], []).append(r)
    print(
        "== state build and start filters, host against device, the nine; one pass on slot b (viking-prod-258: H200, Xeon Platinum 8480CL, 28 CPUs of a shared node)"
    )
    for side, rs in sorted(sides.items()):

        def f(c, rs=rs):
            return sum(float(r[c]) for r in rs)

        print(
            "   %-10s n=%d engine %.3f  state %.3f (host part %.3f, device kernels %.3f, upload %.3f, download %.3f)  filters %.3f (sort %.3f, device kernels %.3f, download %.3f)  applying %.3f"
            % (
                side,
                len(rs),
                f("seconds"),
                f("state"),
                f("state_host"),
                f("state_device"),
                f("state_upload"),
                f("state_download"),
                f("filters_seconds"),
                f("filters_sort"),
                f("filters_device"),
                f("filters_download"),
                f("filters_apply"),
            )
        )
    if not all(
        len(sides.get(s, [])) == 9 for s in ("cpuf", "cpuf_huge", "hybrid")
    ):
        print("   (not all nine instances on every side yet)")
        return

    def g(s, c):
        return sum(float(r[c]) for r in sides[s])

    for base in ("cpuf", "cpuf_huge"):
        print(
            "   against %s: state build A %s, B %s; start filters A %s, B (kernels + download) %s"
            % (
                base,
                ratio(g(base, "state"), g("hybrid", "state_device")).strip(),
                ratio(g(base, "state"), g("hybrid", "state")).strip(),
                ratio(
                    g(base, "filters_seconds"), g("hybrid", "filters_device")
                ).strip(),
                ratio(
                    g(base, "filters_seconds"),
                    g("hybrid", "filters_device")
                    + g("hybrid", "filters_download"),
                ).strip(),
            )
        )
    print()


rows = load(sys.argv[1])
table(rows, "nine", "nine largest")
table(rows, "bench", "the 240")
table(
    rows, "bench", "the 240 from 1e6 nonzeros", keep=lambda r: r["nnz"] >= 1e6
)
if len(sys.argv) > 2:
    slot_b(sys.argv[2])
