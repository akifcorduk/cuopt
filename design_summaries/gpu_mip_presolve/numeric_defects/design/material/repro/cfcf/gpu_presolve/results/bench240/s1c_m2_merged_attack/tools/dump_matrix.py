#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""dump_matrix.py: the identity matrix on the dumps, from my runs and the stored runs.

For each pair: the instances that differ in any field that both summaries report, the fields
(paths) that differ with the number of instances, and the instances. A path is put into one of
three groups: sizes and model (status, hash, reduced/*, fixed_point, rounds, rebuilds,
objective_nnz), counts (findings, records, removals, sub_rules, columns, col_from_rows,
column_counts, probing, parallel_rows/*, dual_findings, explicit), and effort (calls, work,
first_work).
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp_runs  # noqa: E402

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORED = os.path.join(
    S, "export", "merged", "gpu_presolve", "results", "bench240"
)


def mine(engine, build, dset, label):
    return os.path.join(
        S, "runs", "%s_%s" % (engine, build), dset, label, "summary.json"
    )


def stored(name, label):
    return os.path.join(STORED, name, label, "summary.json")


def group(path):
    leaf = path.rsplit("/", 1)[-1]
    if leaf in ("calls", "work", "first_work"):
        return "effort"
    if (
        path
        in (
            "/status",
            "/hash",
            "/fixed_point",
            "/rounds",
            "/rebuilds",
            "/same_hash",
        )
        or path.startswith("/reduced")
        or path.startswith("/objective_nnz")
    ):
        return "model"
    return "counts"


def compare(title, a, b, show=True):
    if not (os.path.exists(a) and os.path.exists(b)):
        print(
            "%-58s MISSING %s %s"
            % (title, os.path.exists(a), os.path.exists(b))
        )
        return None
    _, ra = cmp_runs.load(a)
    _, rb = cmp_runs.load(b)
    names = sorted(set(ra) & set(rb))
    by_path = defaultdict(list)
    inst = defaultdict(set)
    fields = set()
    for n in names:
        out, common = [], []
        cmp_runs.walk(ra[n], rb[n], "", out)
        cmp_runs.walk_keys(ra[n], rb[n], "", common)
        fields |= set(common)
        for p, va, vb in out:
            by_path[p].append((n, va, vb))
            inst[group(p)].add(n)
    model, counts, effort = (
        inst["model"],
        inst["counts"] - inst["model"],
        inst["effort"] - inst["model"] - inst["counts"],
    )
    print(
        "%-58s instances %d fields %d | differ: model %d %s, counts only %d %s, effort only %d"
        % (
            title,
            len(names),
            len(fields),
            len(model),
            sorted(model)[:9],
            len(counts),
            sorted(counts)[:6],
            len(effort),
        )
    )
    if show:
        eff = defaultdict(set)
        for p, rows in by_path.items():
            if group(p) == "effort":
                for n, _, _ in rows:
                    if n in effort:
                        eff[p].add(n)
        for p in sorted(eff):
            print(
                "      effort only: %s on %d instances %s"
                % (p, len(eff[p]), sorted(eff[p])[:4])
            )
        for p, rows in sorted(by_path.items()):
            if group(p) == "counts":
                c = [r for r in rows if r[0] in counts]
                if c:
                    print(
                        "      counts only: %s on %d instances, e.g. %s"
                        % (p, len(c), c[:2])
                    )
    return by_path


def main():
    for build in ["release", "assert"]:
        for dset in ["d240", "d17"]:
            print("==== %s build, %s" % (build, dset))
            for mode in ["", "_primal"]:
                m = lambda label: mine("merged", build, dset, label + mode)  # noqa: E731
                smode = "primal" if mode else "default"
                if dset == "d240":
                    compare(
                        "merged default%s vs stored s1c_m2_mac (sp alone)"
                        % mode,
                        m("default"),
                        stored("s1c_m2_mac", smode),
                    )
                    compare(
                        "merged default%s vs stored s1c_prow2_mac (pr alone)"
                        % mode,
                        m("default"),
                        stored("s1c_prow2_mac", smode),
                        show=False,
                    )
                    compare(
                        "merged base%s vs stored s1c_m1_mac (engine before)"
                        % mode,
                        m("base"),
                        stored("s1c_m1_mac", smode),
                    )
                    compare(
                        "merged base%s vs stored s1c_m1_switches default"
                        % mode,
                        m("base"),
                        stored(
                            "s1c_m1_switches",
                            "default_primal-only" if mode else "default",
                        ),
                    )
                    compare(
                        "merged default%s vs stored s1c_m2_merged" % mode,
                        m("default"),
                        stored("s1c_m2_merged", smode),
                    )
                    compare(
                        "merged base%s vs stored s1c_m2_merged base" % mode,
                        m("base"),
                        stored("s1c_m2_merged", "base" + mode),
                    )
                if build == "release":
                    compare(
                        "merged default%s vs my sp default" % mode,
                        m("default"),
                        mine("sp", "release", dset, "default" + mode),
                    )
                    compare(
                        "merged default%s vs my pr default" % mode,
                        m("default"),
                        mine("pr", "release", dset, "default" + mode),
                        show=False,
                    )
                    compare(
                        "merged off%s vs my pr off (e2)" % mode,
                        m("off"),
                        mine("pr", "release", dset, "off" + mode),
                    )
                    compare(
                        "merged off%s vs my pr default" % mode,
                        m("off"),
                        mine("pr", "release", dset, "default" + mode),
                    )
                    compare(
                        "merged prow_base%s vs my sp default (e5)" % mode,
                        m("prow_base"),
                        mine("sp", "release", dset, "default" + mode),
                    )
                    compare(
                        "merged base%s vs my sw default (e3)" % mode,
                        m("base"),
                        mine("sw", "release", dset, "default" + mode),
                    )
                    compare(
                        "merged base%s vs my sw off" % mode,
                        m("base"),
                        mine("sw", "release", dset, "off" + mode),
                    )
                else:
                    for label in ["default", "base", "off", "prow_base"]:
                        compare(
                            "assert %s%s vs release %s%s"
                            % (label, mode, label, mode),
                            m(label),
                            mine("merged", "release", dset, label + mode),
                        )
            if build == "release" and dset == "d240":
                compare(
                    "my sw default vs stored s1c_m1_mac default",
                    mine("sw", "release", dset, "default"),
                    stored("s1c_m1_mac", "default"),
                )
                compare(
                    "my sp default vs stored s1c_m2_mac default",
                    mine("sp", "release", dset, "default"),
                    stored("s1c_m2_mac", "default"),
                )
                compare(
                    "my pr default vs stored s1c_prow2_mac default",
                    mine("pr", "release", dset, "default"),
                    stored("s1c_prow2_mac", "default"),
                )
                compare(
                    "my pr unequal vs stored s1c_prow2_mac unequal",
                    mine("pr", "release", dset, "unequal"),
                    stored("s1c_prow2_mac", "unequal"),
                )
                compare(
                    "merged unequal vs my sp default",
                    mine("merged", "release", dset, "unequal"),
                    mine("sp", "release", dset, "default"),
                    show=False,
                )
                compare(
                    "merged smaller_index vs my sp default",
                    mine("merged", "release", dset, "smaller_index"),
                    mine("sp", "release", dset, "default"),
                    show=False,
                )
    print(
        "==== the 41 stored runs of the switches against the merged engine at the base setting"
    )
    root = os.path.join(STORED, "s1c_m1_switches")
    bad = 0
    for label in sorted(os.listdir(root)):
        r = compare(
            "sw__%s d240 vs stored" % label,
            mine("merged", "release", "d240", "sw__" + label),
            stored("s1c_m1_switches", label),
            show=False,
        )
        r17 = compare(
            "sw__%s d17 vs my d0b01d5e8" % label,
            mine("merged", "release", "d17", "sw__" + label),
            mine("sw", "release", "d17", "sw__" + label),
            show=False,
        )
        if r is None or any(
            group(p) != "effort"
            or "parallel_rows" not in p
            and "simple_probing" not in p
            for p in r
        ):
            bad += 1
            if r:
                print("   paths:", sorted(r)[:20])
        if r17:
            others = [
                p
                for p in r17
                if not (
                    group(p) == "effort"
                    and ("parallel_rows" in p or "simple_probing" in p)
                )
            ]
            if others:
                print(
                    "   d17 paths beyond calls and work of the two families:",
                    others[:20],
                )
    print(
        "stored switch runs not reproduced beyond effort of the two families: %d"
        % bad
    )
    print("==== the switch settings with both later works on (240): failures")
    for label in sorted(os.listdir(root)):
        p = mine("merged", "release", "d240", "on__" + label)
        if os.path.exists(p):
            d = json.load(open(p))
            st = defaultdict(int)
            for r in (
                d["instances"]
                if isinstance(d["instances"], list)
                else d["instances"].values()
            ):
                st[r.get("status")] += 1
            print(
                "  on__%-50s failures %s statuses %s"
                % (label, d.get("failures"), dict(st))
            )


main()
