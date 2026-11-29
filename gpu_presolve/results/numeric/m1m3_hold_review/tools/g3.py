#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""g3.py <planted dir with base/ and hold/> <seed>...: gate G3 on the planted seeds of the check.

From the files that tools/numeric/campaign.py run wrote for the base and for the hold tip
(--sets all): per option set the results, exact / tol / WRONG of both, and the results that are
right in the base (e or t) and wrong on the hold tip (W), each with the kind and the amounts
that the hold tip's wrong.tsv gives; the counters of the repair in the hold tip's totals.
Writes <planted dir>/turned.tsv.
"""

import json
import os
import sys
from collections import Counter

root, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
SETS = [
    "default",
    "primal",
    "off_row_rules",
    "off_propagation",
    "off_tightening",
    "off_doubleton",
    "off_parallel_rows",
    "off_dual_fixing",
    "off_simple_probing",
    "off_singleton_cols",
]


def verdicts(side, seed):
    words = []
    for line in open(os.path.join(root, side, "seed_%d.verdicts.txt" % seed)):
        words += line.split()
    return words


def wrong(side, seed):
    rows = {}
    with open(os.path.join(root, side, "seed_%d.wrong.tsv" % seed)) as f:
        next(f)
        for line in f:
            w = line.rstrip("\n").split("\t")
            rows[(int(w[0]), w[1])] = w[2:]
    return rows


count = {s: Counter() for s in ("base", "hold")}
per_set = {s: Counter() for s in SETS}
moves = Counter()
turned = []
models = results = 0
guards = Counter()
guard_results = Counter()
kinds = {s: Counter() for s in ("base", "hold")}
default_points = {s: 0 for s in ("base", "hold")}
for seed in seeds:
    vb, vh = verdicts("base", seed), verdicts("hold", seed)
    wh = wrong("hold", seed)
    assert len(vb) == len(vh), (seed, len(vb), len(vh))
    for side in ("base", "hold"):
        item = json.load(open(os.path.join(root, side, "seed_%d.json" % seed)))
        for k, v in item["kinds"].items():
            kinds[side][k] += v
        if side == "hold":
            for name, (r, s) in item["guards"].items():
                guards[name] += s
                guard_results[name] += r
        default_points[side] += sum(
            1
            for (k, s), w in wrong(side, seed).items()
            if s == "default" and "point_off" in w[0].split("+")
        )
    for k, (a, b) in enumerate(zip(vb, vh)):
        models += 1
        assert len(a) == len(b) == len(SETS), (seed, k, a, b)
        for s, (x, y) in enumerate(zip(a, b)):
            results += 1
            count["base"][x] += 1
            count["hold"][y] += 1
            if x != y:
                moves[x + "->" + y] += 1
            if x in "et" and y == "W":
                per_set[SETS[s]]["turned"] += 1
                w = wh.get((k, SETS[s]), ["?"] * 5)
                turned.append((seed, k, SETS[s], x, w[0], w[1], w[2], w[3]))
print("%d seeds, %d models, %d results" % (len(seeds), models, results))
for side in ("base", "hold"):
    c = count[side]
    print(
        "%-4s exact %d, tol %d, WRONG %d, not judged %d; point_off %d, verdict_hard %d, verdict_soft %d; "
        "models with a point off at the default options %d"
        % (
            side,
            c["e"],
            c["t"],
            c["W"],
            c["n"],
            kinds[side]["point_off"],
            kinds[side]["verdict_hard"],
            kinds[side]["verdict_soft"],
            default_points[side],
        )
    )
print("changed: %s" % ", ".join("%s %d" % kv for kv in sorted(moves.items())))
print(
    "right in the base and wrong on the hold tip: %d of %d results (%.2f per million); per set: %s"
    % (
        len(turned),
        results,
        1e6 * len(turned) / results,
        ", ".join("%s %d" % (s, per_set[s]["turned"]) for s in SETS),
    )
)
by_kind = Counter(t[4] for t in turned)
print(
    "by kind: %s" % ", ".join("%s %d" % kv for kv in sorted(by_kind.items()))
)
print(
    "counters of the hold tip, sum (results with one): %s"
    % ", ".join(
        "%s %d (%d)" % (n, guards[n], guard_results[n]) for n in sorted(guards)
    )
)
with open(os.path.join(root, "turned.tsv"), "w") as f:
    f.write("seed\tmodel\tset\tbase\tkinds\tstatus\tworst row\tworst bound\n")
    for t in turned:
        f.write("\t".join(str(x) for x in t) + "\n")
        print(
            "  seed %d model %d | %s | base %s | %s | status %s | worst row %s, bound %s"
            % t
        )
