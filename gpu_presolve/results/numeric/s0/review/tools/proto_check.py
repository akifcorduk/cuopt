# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Would the pending catalogue tests pass on the prototypes of the design round?

proto_check.py <model_tests.tsv> <name=judge json> ...
For each pending test of a catalogue model: its checks evaluated on the stored judge results of
each prototype (the option set of the test; a test with the skew limit off is read at the
defaults of the prototypes, which are built on 897d43eb0 and have no limit). A test whose
checks no prototype passes although a prototype is right within the tolerance (verdict tol or
exact) points at an expected value that the repair does not give.
"""

import json
import re
import sys

tests = []
head = None
for line in open(sys.argv[1]):
    w = line.rstrip("\n").split("\t")
    if head is None:
        head = w
        continue
    tests.append(dict(zip(head, w)))
protos = []
for item in sys.argv[2:]:
    name, path = item.split("=", 1)
    data = json.load(open(path))
    protos.append((name, {" ".join(m["id"].split()): m for m in data}))


def set_name(options, model):
    if options == "defaults":
        return ["default"]
    m = re.match(r"off (\w+)$", options)
    if m:
        return ["off_" + m.group(1)]
    if options.startswith(("variant", "switches")):
        return ["seed"]
    if options.startswith("flags --parallel-skew-units inf"):
        return ["default"]
    if options.startswith("only"):
        return [
            "only_" + options.split()[1].replace(",", "_"),
            "dbl",
            "three",
            "four",
        ]
    return []


def passes(checks, exact, r):
    carries = "reduced_exact" in r
    reduced = r.get("reduced_exact", "")
    for check in checks.split():
        kind, _, arg = check.partition(":")
        if kind == "optimum":
            if not carries or r.get("deviates"):
                return False
        elif kind == "reduced":
            ok = carries and reduced.startswith("optimal ")
            if ok:
                ok = abs(float(reduced.split()[1]) - float(arg)) <= 1e-9 * max(
                    1, abs(float(arg))
                )
            if not ok:
                return False
        elif kind == "points":
            if "row_excess_over_1e-6" in r:
                return False
        elif kind == "feasible":
            if not carries or reduced == "infeasible":
                return False
        elif kind == "no_verdict":
            if r["status"] == "infeasible":
                return False
        elif kind == "infeasible":
            if not (r["status"] == "infeasible" or reduced == "infeasible"):
                return False
        elif kind == "unbounded":
            if not (
                r["status"] == "unbounded_or_infeasible"
                or reduced == "unbounded"
            ):
                return False
        elif kind == "structure":
            if r.get("structure_silent") is False:
                return False
    return True


print(
    "%-62s %-4s %-24s %s"
    % ("pending test", "ms", "checks", " | ".join(n for n, _ in protos))
)
for t in tests:
    if t["milestone"] in ("", "-", "enabled"):
        continue
    mid = " ".join(t["model"].split())
    cells = []
    for name, data in protos:
        m = data.get(mid)
        if m is None:
            cells.append("no model")
            continue
        sets = set_name(t["options"], mid)
        r = next((x for x in m["results"] if x["set"] in sets), None)
        if r is None:
            cells.append("no set")
            continue
        ok = passes(t["checks"], m["exact"], r)
        cells.append(
            "%s(%s%s)"
            % (
                "PASS" if ok else "fail",
                r["verdict"],
                "," + r["reduced_exact"].replace("optimal ", "")[:9]
                if "reduced_exact" in r
                else "," + r["status"][:6],
            )
        )
    print(
        "%-62s %-4s %-24s %s"
        % (t["test"], t["milestone"], t["checks"], " | ".join(cells))
    )
