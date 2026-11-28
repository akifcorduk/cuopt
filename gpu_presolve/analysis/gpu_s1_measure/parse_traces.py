# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reads the traces of the level 1 runs (seconds, smallest of the repetitions per record) and of
the level 2 run (footprints, live sizes of the lists) and writes the CSV files.
"""

import csv
import glob
import os
import sys

FAMILIES = [
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "singleton_cols",
]
STUBS = ["simple_probing", "dual_cols", "parallel_cols"]


def size_class(nnz):
    return (
        "a_lt5e4"
        if nnz < 5e4
        else "b_5e4_5e5"
        if nnz < 5e5
        else "c_5e5_1e6"
        if nnz < 1e6
        else "d_ge1e6"
    )


def read_trace(path):
    t = {"calls": [], "gens": [], "parts": [], "units": {}, "depth": {}}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split(",")
            k = p[0]
            if k == "H":
                t["name"] = p[1][:-4] if p[1].endswith(".csr") else p[1]
                t["nrows"], t["ncols"], t["nnz"], t["level"] = (
                    int(p[2]),
                    int(p[3]),
                    int(p[4]),
                    int(p[5]),
                )
            elif k == "C":
                c = {
                    "call": int(p[1]),
                    "family": p[2],
                    "round": int(p[3]),
                    "pass": int(p[4]),
                    "listed": int(p[5]),
                    "items": int(p[6]),
                    "findings": int(p[7]),
                    "records": int(p[8]),
                    "work": int(p[9]),
                    "seconds": float(p[10]),
                    "stopped": int(p[11]),
                    "limited": int(p[12]),
                    "rows_removed": int(p[13]),
                    "cols_removed": int(p[14]),
                    "nnz_removed": int(p[15]),
                    "rows_before": int(p[16]),
                    "cols_before": int(p[17]),
                    "nnz_before": int(p[18]),
                    "gens": int(p[19]),
                    "fanout": int(p[20]),
                    "extra": [int(x) for x in p[21:29]],
                    "secs": [float(x) for x in p[29:33]],
                }
                t["calls"].append(c)
            elif k == "G":
                t["gens"].append(
                    {
                        "call": int(p[1]),
                        "gen": int(p[2]),
                        "listed": int(p[3]),
                        "live": int(p[4]),
                        "nnz": int(p[5]),
                        "items": int(p[6]),
                        "findings": int(p[7]),
                        "work": int(p[8]),
                        "seconds": float(p[9]),
                    }
                )
            elif k == "P":
                t["parts"].append(
                    {
                        "name": p[1],
                        "round": int(p[2]),
                        "pass": int(p[3]),
                        "seconds": float(p[4]),
                        "a": int(p[5]),
                        "b": int(p[6]),
                        "c": int(p[7]),
                    }
                )
            elif k == "U":
                v = [int(x) for x in p[1:]]
                u = {
                    "units": v[1],
                    "weight": v[2],
                    "footprint": v[3],
                    "max_level": v[4],
                    "level_units": v[5:13],
                    "level_weight": v[13:21],
                }
                for name, o in (
                    ("claims", 21),
                    ("strict", 28),
                    ("merge", 35),
                    ("claims_f", 42),
                    ("strict_f", 49),
                    ("merge_f", 56),
                ):
                    u[name] = {
                        "batches": v[o],
                        "b1": v[o + 1],
                        "w_b1": v[o + 2],
                        "le3": v[o + 3],
                        "le10": v[o + 4],
                        "le64": v[o + 5],
                        "over": v[o + 6],
                    }
                u["max_on_line"], u["max_line_kind"] = v[63], v[64]
                u["unit_work"], u["level_work"] = v[65], v[66:74]
                t["units"][v[0]] = u
            elif k == "D":
                v = [int(x) for x in p[1:]]
                t["depth"][v[0]] = {"max": v[1], "sum": v[2], "hist": v[3:11]}
    return t


def load(l1_dir, l2_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(l2_dir, "*.rep0.json.trace"))):
        t2 = read_trace(path)
        name = os.path.basename(path)[: -len(".rep0.json.trace")]
        reps = [
            read_trace(q)
            for q in sorted(
                glob.glob(os.path.join(l1_dir, name + ".rep*.json.trace"))
            )
        ]
        assert reps, name
        for r in reps:
            assert (
                len(r["calls"]) == len(t2["calls"])
                and len(r["gens"]) == len(t2["gens"])
                and len(r["parts"]) == len(t2["parts"])
            ), name
            for a, b in zip(r["calls"], t2["calls"]):
                assert (
                    a["family"],
                    a["items"],
                    a["findings"],
                    a["work"],
                    a["listed"],
                ) == (
                    b["family"],
                    b["items"],
                    b["findings"],
                    b["work"],
                    b["listed"],
                ), name
        for i, c in enumerate(t2["calls"]):
            c["seconds"] = min(r["calls"][i]["seconds"] for r in reps)
            c["secs"] = [
                min(r["calls"][i]["secs"][k] for r in reps) for k in range(4)
            ]
        for i, g in enumerate(t2["gens"]):
            g["seconds"] = min(r["gens"][i]["seconds"] for r in reps)
        for i, p in enumerate(t2["parts"]):
            p["seconds"] = min(r["parts"][i]["seconds"] for r in reps)
        t2["name"] = name
        t2["class"] = size_class(t2["nnz"])
        out.append(t2)
    return out


if __name__ == "__main__":
    l1, l2, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    data = load(l1, l2)
    with open(prefix + "calls.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "instance",
                "nnz",
                "size_class",
                "call",
                "family",
                "call_of_family",
                "round",
                "cascade_pass",
                "listed",
                "items",
                "findings",
                "records",
                "work",
                "seconds",
                "stopped",
                "limited",
                "rows_removed",
                "cols_removed",
                "nnz_removed",
                "rows_before",
                "cols_before",
                "nnz_before",
                "generations",
                "activity_updates",
                "extra0",
                "extra1",
                "extra2",
                "extra3",
                "extra4",
                "extra5",
                "extra6",
                "extra7",
                "seconds_part0",
                "seconds_part1",
                "seconds_part2",
                "units",
                "unit_findings",
                "footprint",
                "chain",
                "chain_level1_units",
                "chain_level2_units",
                "chain_level3_units",
                "chain_level1_findings",
                "reservation_batches",
                "reservation_batch1_units",
                "reservation_first3_units",
                "reservation_first10_units",
                "reservation_first64_units",
                "reservation_beyond64_units",
                "strict_batches",
                "strict_batch1_units",
                "strict_first3_units",
                "strict_first10_units",
                "strict_first64_units",
                "strict_beyond64_units",
                "merge_batches",
                "merge_batch1_units",
                "merge_first3_units",
                "merge_first10_units",
                "merge_first64_units",
                "merge_beyond64_units",
                "reservation_ordered_batches",
                "reservation_ordered_batch1_units",
                "reservation_ordered_first3_units",
                "reservation_ordered_first10_units",
                "reservation_ordered_first64_units",
                "reservation_ordered_beyond64_units",
                "strict_ordered_batches",
                "strict_ordered_batch1_units",
                "strict_ordered_first3_units",
                "strict_ordered_first10_units",
                "strict_ordered_first64_units",
                "strict_ordered_beyond64_units",
                "merge_ordered_batches",
                "merge_ordered_batch1_units",
                "merge_ordered_first3_units",
                "merge_ordered_first10_units",
                "merge_ordered_first64_units",
                "merge_ordered_beyond64_units",
                "max_units_on_one_line",
                "that_line_is_column",
                "merge_ordered_batch1_findings",
                "reservation_ordered_batch1_findings",
                "strict_ordered_batch1_findings",
                "strict_batch1_findings",
                "work_in_units",
                "work_in_chain_level1_units",
                "forest_depth_max",
                "forest_depth_sum",
            ]
        )
        for t in data:
            nth = {}
            for c in t["calls"]:
                nth[c["family"]] = nth.get(c["family"], 0) + 1
                u = t["units"].get(c["call"])
                d = t["depth"].get(c["call"])
                row = (
                    [
                        t["name"],
                        t["nnz"],
                        t["class"],
                        c["call"],
                        c["family"],
                        nth[c["family"]],
                        c["round"],
                        c["pass"],
                        c["listed"],
                        c["items"],
                        c["findings"],
                        c["records"],
                        c["work"],
                        "%.9f" % c["seconds"],
                        c["stopped"],
                        c["limited"],
                        c["rows_removed"],
                        c["cols_removed"],
                        c["nnz_removed"],
                        c["rows_before"],
                        c["cols_before"],
                        c["nnz_before"],
                        c["gens"],
                        c["fanout"],
                    ]
                    + c["extra"]
                    + ["%.9f" % s for s in c["secs"][:3]]
                )
                if u:
                    row += [
                        u["units"],
                        u["weight"],
                        u["footprint"],
                        u["max_level"],
                        u["level_units"][0],
                        u["level_units"][1],
                        u["level_units"][2],
                        u["level_weight"][0],
                    ]
                    for k in (
                        "claims",
                        "strict",
                        "merge",
                        "claims_f",
                        "strict_f",
                        "merge_f",
                    ):
                        row += [
                            u[k]["batches"],
                            u[k]["b1"],
                            u[k]["le3"],
                            u[k]["le10"],
                            u[k]["le64"],
                            u[k]["over"],
                        ]
                    row += [u["max_on_line"], u["max_line_kind"]]
                    row += [
                        u["merge_f"]["w_b1"],
                        u["claims_f"]["w_b1"],
                        u["strict_f"]["w_b1"],
                        u["strict"]["w_b1"],
                    ]
                    row += [u["unit_work"], u["level_work"][0]]
                else:
                    row += [0] * 52
                row += [d["max"], d["sum"]] if d else [0, 0]
                w.writerow(row)
    with open(prefix + "generations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "instance",
                "nnz",
                "size_class",
                "call",
                "family",
                "call_of_family",
                "generation",
                "listed",
                "live_rows_or_listed_cols",
                "live_nnz_or_listed_rows",
                "visited",
                "findings",
                "work",
                "seconds",
            ]
        )
        for t in data:
            fam = {c["call"]: c["family"] for c in t["calls"]}
            nth, seen = {}, {}
            for c in t["calls"]:
                nth[c["family"]] = nth.get(c["family"], 0) + 1
                seen[c["call"]] = nth[c["family"]]
            for g in t["gens"]:
                w.writerow(
                    [
                        t["name"],
                        t["nnz"],
                        t["class"],
                        g["call"],
                        fam[g["call"]],
                        seen[g["call"]],
                        g["gen"],
                        g["listed"],
                        g["live"],
                        g["nnz"],
                        g["items"],
                        g["findings"],
                        g["work"],
                        "%.9f" % g["seconds"],
                    ]
                )
    with open(prefix + "parts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "instance",
                "nnz",
                "size_class",
                "part",
                "round",
                "cascade_pass",
                "seconds",
                "a",
                "b",
                "c",
            ]
        )
        for t in data:
            for p in t["parts"]:
                w.writerow(
                    [
                        t["name"],
                        t["nnz"],
                        t["class"],
                        p["name"],
                        p["round"],
                        p["pass"],
                        "%.9f" % p["seconds"],
                        p["a"],
                        p["b"],
                        p["c"],
                    ]
                )
    print(
        len(data),
        "instances,",
        sum(len(t["calls"]) for t in data),
        "calls,",
        sum(len(t["gens"]) for t in data),
        "generations,",
        sum(len(t["units"]) for t in data),
        "calls with units",
    )
