#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""g3_triage.py <tools/numeric dir> <planted dir> <base gprs_numeric> <hold gprs_numeric>

Own triage of the results that are right in the base and wrong on the hold tip
(<planted dir>/turned.tsv of g3.py). Each model is written by campaign.py show and judged in
its option set (judge.py: judge_entries) by the base, by the hold tip as it is, by the hold tip
with each switch of M1 set back alone, with all three set back, and with the band of rounding.
For a point off: the row that the point misses most is taken out of the model, and the base and
the hold tip are judged on what is left ("hidden": the base still says "infeasible" there and
that is wrong; "lost": the base is right on what is left).
One line per result, then the counts.
"""

import copy
import os
import subprocess
import sys
from collections import Counter

tools, root, base_driver, hold_driver = sys.argv[1:5]
sys.path.insert(0, tools)
import catalogue as C  # noqa: E402
import judge as J  # noqa: E402

SWITCHES = [
    ("singleton_rounding", "--singleton-rounding column"),
    ("column_crossing", "--column-crossing column-tolerance"),
    ("rest_error", "--rest-error with-own-term"),
]
ALL = " ".join(f for _, f in SWITCHES)
os.makedirs(os.path.join(root, "models"), exist_ok=True)


def judged(driver, entry, name, flags=""):
    e = copy.deepcopy(entry)
    report, text = J.judge_entries(driver, [e], name, flags.split())
    r = report[0]["results"][0]
    return r, report[0]


counts = Counter()
with open(os.path.join(root, "turned.tsv")) as f:
    next(f)
    rows = [line.rstrip("\n").split("\t") for line in f]
for seed, index, name, was, kinds, status, row, bound in rows:
    path = os.path.join(root, "models", "planted_%s_%s.txt" % (seed, index))
    if not os.path.exists(path):
        text = subprocess.run(
            [
                sys.executable,
                os.path.join(tools, "campaign.py"),
                "show",
                seed,
                index,
            ],
            capture_output=True,
            text=True,
        ).stdout
        with open(path, "w") as out:
            out.write(text)
    entry = C.load_file(path)
    b, item = judged(base_driver, entry, name)
    h, _ = judged(hold_driver, entry, name)
    again = [
        s
        for s, flag in SWITCHES
        if judged(hold_driver, entry, name, flag)[0]["verdict"] != "WRONG"
    ]
    today, _ = judged(hold_driver, entry, name, ALL)
    pin, _ = judged(hold_driver, entry, name, "--implied-band rounding")
    kind = kinds
    detail = ""
    if "point_off" in kinds:
        wr = h.get("worst_row_violation", [0, None])
        wb = h.get("worst_bound_violation", [0, None])
        detail = "point off: row %s by %.6g, bound %s by %.6g" % (
            wr[1],
            wr[0],
            wb[1],
            wb[0],
        )
        if wr[0] >= wb[0] and wr[1] is not None:
            less = copy.deepcopy(entry)
            del less["model"]["rows"][wr[1]]
            b2, item2 = judged(base_driver, less, name)
            h2, _ = judged(hold_driver, less, name)
            hidden = b2["status"] == "infeasible" and b2["verdict"] == "WRONG"
            kind = "point hidden" if hidden else "point lost"
            detail += (
                " | without that row (exact %s, relaxed %s): base %s %s, hold %s %s"
                % (
                    item2["exact"],
                    item2["relaxed_1e-6"],
                    b2["status"],
                    b2["verdict"],
                    h2["status"],
                    h2["verdict"],
                )
            )
        else:
            kind = "point (a bound)"
    elif "verdict_hard" in kinds:
        kind = "verdict hard"
    elif "verdict_soft" in kinds:
        kind = "verdict soft"
    counts[kind] += 1
    counts["set " + name] += 1
    counts["right again with " + ("+".join(again) or "none alone")] += 1
    counts["today's position " + today["verdict"]] += 1
    counts["with the band of rounding " + pin["verdict"]] += 1
    print(
        "seed %s model %s | %s | %s | exact %s, relaxed %s | base %s %s | hold %s %s | right again with: %s | "
        "today's position %s | band of rounding %s | %s | %s | %s"
        % (
            seed,
            index,
            name,
            kinds,
            item["exact"],
            item["relaxed_1e-6"],
            b["status"],
            b["verdict"],
            h["status"],
            h["verdict"],
            ", ".join(again) or "none alone",
            today["verdict"],
            pin["verdict"],
            detail,
            "; ".join(h.get("wrong_because") or []),
            kind,
        )
    )
    sys.stdout.flush()
print(
    "%d results; %s"
    % (len(rows), "; ".join("%s: %d" % kv for kv in sorted(counts.items())))
)
