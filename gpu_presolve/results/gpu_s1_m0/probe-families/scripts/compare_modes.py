# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two runs of run_set.py: a base mode and a probe mode.

Usage: compare_modes.py <base.jsonl> <probe.jsonl> [--json FILE] [--label TEXT]
                        [--stored SUMMARY.json]

Prints, new over base: the hashes that differ; the geometric mean of rows,
columns and nonzeros of the reduced model (a size of zero counts as one, the
project's convention); every instance above 1.005 in a measure; the instances
that get smaller; rounds; fixed-point flags; calls, work, findings per family;
stopped and limited calls per family; the probe counters; and one line per
instance whose hash differs. The plan's gate for a default is: each geometric
mean at most 1.001 and every instance above 1.005 explained.
--stored compares the hashes of the base run with a summary of
tools/run_engine.py (the stored hashes of the project branch).
"""

import argparse
import json
import math
import sys

MEASURES = ("rows", "cols", "nnz")
FAMILIES = (
    "row_rules",
    "propagation",
    "tightening",
    "doubleton",
    "parallel_rows",
    "dual_fixing",
    "singleton_cols",
)


def load(path):
    """Return the records of a run by instance name."""
    records = {}
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            records[record["n"]] = record
    return records


def geomean(values):
    """Return the geometric mean of positive values."""
    values = list(values)
    return math.exp(sum(math.log(v) for v in values) / len(values))


def family_sum(records, family, index):
    """Return the sum of one statistic of a family over the records."""
    return sum(r["rules"].get(family, [0, 0, 0, 0])[index] for r in records)


def counter_sum(records, prefix):
    """Return the sums of the probe counters whose name starts with prefix."""
    sums = {}
    for record in records:
        for key, value in record["probe"].items():
            if key.startswith(prefix):
                sums[key] = sums.get(key, 0) + value
    return sums


def compare(base, probe):
    """Return the comparison of two runs as a dictionary."""
    names = sorted(n for n in base if n in probe)
    ok = [
        n for n in names if "error" not in base[n] and "error" not in probe[n]
    ]
    a = [base[n] for n in ok]
    b = [probe[n] for n in ok]
    result = {
        "instances": len(ok),
        "errors": [n for n in names if n not in ok],
        "only_one_side": sorted(set(base) ^ set(probe)),
        "status_differs": [
            [x["n"], x["status"], y["status"]]
            for x, y in zip(a, b)
            if x["status"] != y["status"]
        ],
        "hash_differs": [
            x["n"] for x, y in zip(a, b) if x["hash"] != y["hash"]
        ],
    }
    with_model = [
        (x, y)
        for x, y in zip(a, b)
        if x["status"] in ("reduced", "unchanged", "reduced_to_empty")
        and y["status"] in ("reduced", "unchanged", "reduced_to_empty")
    ]
    result["with_model"] = len(with_model)
    geo = {}
    above = []
    smaller = []
    larger = []
    for k, measure in enumerate(MEASURES):
        ratios = [
            max(y["red"][k], 1) / max(x["red"][k], 1) for x, y in with_model
        ]
        geo[measure] = geomean(ratios)
    for x, y in with_model:
        ratios = [max(y["red"][k], 1) / max(x["red"][k], 1) for k in range(3)]
        if max(ratios) > 1.005:
            above.append([x["n"], x["red"], y["red"]])
        if any(y["red"][k] > x["red"][k] for k in range(3)):
            larger.append([x["n"], x["red"], y["red"]])
        if any(y["red"][k] < x["red"][k] for k in range(3)):
            smaller.append([x["n"], x["red"], y["red"]])
    result["geomean_new_over_base"] = geo
    result["above_1.005"] = above
    result["larger"] = larger
    result["smaller"] = smaller
    result["size_sums"] = {
        measure: [
            sum(x["red"][k] for x, _ in with_model),
            sum(y["red"][k] for _, y in with_model),
        ]
        for k, measure in enumerate(MEASURES)
    }
    result["rounds"] = [
        sum(x["rounds"] for x in a),
        sum(y["rounds"] for y in b),
    ]
    result["rounds_differ"] = sum(
        1 for x, y in zip(a, b) if x["rounds"] != y["rounds"]
    )
    result["fixed_point"] = {
        "both": sum(
            1 for x, y in zip(a, b) if x["fixed_point"] and y["fixed_point"]
        ),
        "base_only": [
            x["n"]
            for x, y in zip(a, b)
            if x["fixed_point"] and not y["fixed_point"]
        ],
        "new_only": [
            x["n"]
            for x, y in zip(a, b)
            if y["fixed_point"] and not x["fixed_point"]
        ],
        "neither": sum(
            1
            for x, y in zip(a, b)
            if not x["fixed_point"] and not y["fixed_point"]
        ),
    }
    families = {}
    for family in FAMILIES:
        families[family] = {
            "calls": [family_sum(a, family, 0), family_sum(b, family, 0)],
            "work": [family_sum(a, family, 1), family_sum(b, family, 1)],
            "findings": [family_sum(a, family, 2), family_sum(b, family, 2)],
            "records": [family_sum(a, family, 3), family_sum(b, family, 3)],
        }
    result["families"] = families
    result["work"] = [
        sum(v["work"][0] for v in families.values()),
        sum(v["work"][1] for v in families.values()),
    ]
    result["stopped"] = [
        counter_sum(a, "stopped_"),
        counter_sum(b, "stopped_"),
    ]
    result["limited"] = [
        counter_sum(a, "limited_"),
        counter_sum(b, "limited_"),
    ]
    result["merges"] = [
        sum(x["merges"] for x in a),
        sum(y["merges"] for y in b),
    ]
    result["subtractions"] = [
        sum(x["subtractions"] for x in a),
        sum(y["subtractions"] for y in b),
    ]
    result["saved_row_refused"] = [
        sum(x["saved_row_refused"] for x in a),
        sum(y["saved_row_refused"] for y in b),
    ]
    result["seconds"] = [
        sum(x["seconds"] for x in a),
        sum(y["seconds"] for y in b),
    ]
    counters = [counter_sum(a, ""), counter_sum(b, "")]
    for side in counters:
        for key in list(side):
            if (
                key == "mode"
                or key.startswith("stopped_")
                or key.startswith("limited_")
            ):
                del side[key]
    result["counters"] = counters
    result["differing"] = [
        {
            "n": x["n"],
            "base": x["red"],
            "new": y["red"],
            "rounds": [x["rounds"], y["rounds"]],
            "fixed_point": [x["fixed_point"], y["fixed_point"]],
            "status": [x["status"], y["status"]],
        }
        for x, y in zip(a, b)
        if x["hash"] != y["hash"]
    ]
    return result


def show(result, label):
    """Print a comparison."""
    print("== %s" % label)
    print(
        "instances %d (with a reduced model on both sides %d), errors %d, on one side only %d"
        % (
            result["instances"],
            result["with_model"],
            len(result["errors"]),
            len(result["only_one_side"]),
        )
    )
    print("status differs: %s" % (result["status_differs"] or "none"))
    print("hash differs on %d" % len(result["hash_differs"]))
    geo = result["geomean_new_over_base"]
    print(
        "geometric mean new / base: rows %.6f, cols %.6f, nnz %.6f"
        % (geo["rows"], geo["cols"], geo["nnz"])
    )
    sums = result["size_sums"]
    print(
        "sums base -> new: rows %d -> %d, cols %d -> %d, nnz %d -> %d"
        % (
            sums["rows"][0],
            sums["rows"][1],
            sums["cols"][0],
            sums["cols"][1],
            sums["nnz"][0],
            sums["nnz"][1],
        )
    )
    print("above 1.005 in a measure: %d" % len(result["above_1.005"]))
    for name, old, new in result["above_1.005"]:
        print("   %s %s -> %s" % (name, old, new))
    print(
        "larger in a measure: %d, smaller in a measure: %d"
        % (len(result["larger"]), len(result["smaller"]))
    )
    print(
        "rounds %d -> %d (%d instances differ)"
        % (result["rounds"][0], result["rounds"][1], result["rounds_differ"])
    )
    fp = result["fixed_point"]
    print(
        "fixed point: both %d, neither %d, base only %s, new only %s"
        % (
            fp["both"],
            fp["neither"],
            fp["base_only"] or "none",
            fp["new_only"] or "none",
        )
    )
    print(
        "work %d -> %d (%.4f)"
        % (
            result["work"][0],
            result["work"][1],
            result["work"][1] / max(result["work"][0], 1),
        )
    )
    for family, v in result["families"].items():
        if v["calls"][0] == 0 and v["calls"][1] == 0:
            continue
        print(
            "   %-15s calls %d -> %d, work %d -> %d (%.4f), findings %d -> %d, records %d -> %d"
            % (
                family,
                v["calls"][0],
                v["calls"][1],
                v["work"][0],
                v["work"][1],
                v["work"][1] / max(v["work"][0], 1),
                v["findings"][0],
                v["findings"][1],
                v["records"][0],
                v["records"][1],
            )
        )
    print(
        "stopped calls: base %s, new %s"
        % (result["stopped"][0] or "none", result["stopped"][1] or "none")
    )
    print(
        "limited calls: base %s, new %s"
        % (result["limited"][0] or "none", result["limited"][1] or "none")
    )
    print(
        "merges %d -> %d, subtractions %d -> %d"
        % tuple(result["merges"] + result["subtractions"])
    )
    print("saved_row_refused %d -> %d" % tuple(result["saved_row_refused"]))
    print(
        "engine seconds (one run, shared machine) %.3f -> %.3f"
        % tuple(result["seconds"])
    )
    print("counters base: %s" % result["counters"][0])
    print("counters new: %s" % result["counters"][1])
    for d in result["differing"]:
        print(
            "   differs: %s %s -> %s, rounds %s, fixed point %s, status %s"
            % (
                d["n"],
                d["base"],
                d["new"],
                d["rounds"],
                d["fixed_point"],
                d["status"],
            )
        )


def main():
    """Compare and print."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("probe")
    parser.add_argument("--json")
    parser.add_argument("--label", default="")
    parser.add_argument("--stored")
    args = parser.parse_args()
    base = load(args.base)
    probe = load(args.probe)
    result = compare(base, probe)
    show(result, args.label or "%s against %s" % (args.probe, args.base))
    if args.stored:
        with open(args.stored) as f:
            stored = {row["name"]: row for row in json.load(f)["instances"]}
        both = [n for n in base if n in stored and "hash" in stored[n]]
        differ = [n for n in both if stored[n]["hash"] != base[n]["hash"]]
        result["stored"] = {
            "file": args.stored,
            "compared": len(both),
            "differ": differ,
        }
        print(
            "base hashes against %s: %d compared, %d differ %s"
            % (args.stored, len(both), len(differ), differ or "")
        )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
    sys.exit(0)


if __name__ == "__main__":
    main()
