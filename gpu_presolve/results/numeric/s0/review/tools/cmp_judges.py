# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two judge reports (JSON) result by result: every field."""

import json
import sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
ignore = set(sys.argv[3:])


def norm(s):
    return " ".join(s.split())


ka = {norm(m["id"]): m for m in a}
kb = {norm(m["id"]): m for m in b}
print(
    "models",
    len(ka),
    len(kb),
    "only a",
    sorted(set(ka) - set(kb)),
    "only b",
    sorted(set(kb) - set(ka)),
)
total = verdict_diff = any_diff = 0
fields = {}
for mid in sorted(set(ka) & set(kb)):
    ma, mb = ka[mid], kb[mid]
    for key in ("exact", "relaxed_1e-6", "tightened_1e-6", "exact_point"):
        if ma.get(key) != mb.get(key):
            print("MODEL FIELD", mid, key, ma.get(key), mb.get(key))
    ra = {r["set"]: r for r in ma["results"]}
    rb = {r["set"]: r for r in mb["results"]}
    if set(ra) != set(rb):
        print("SETS", mid, sorted(set(ra) ^ set(rb)))
    for s in sorted(set(ra) & set(rb)):
        total += 1
        x, y = ra[s], rb[s]
        if x["verdict"] != y["verdict"]:
            verdict_diff += 1
            print("VERDICT", mid, s, x["verdict"], y["verdict"])
        keys = (set(x) | set(y)) - ignore
        d = [k for k in sorted(keys) if x.get(k) != y.get(k)]
        if d:
            any_diff += 1
            for k in d:
                fields[k] = fields.get(k, 0) + 1
            if len(sys.argv) > 3 or True:
                print(
                    "DIFF",
                    mid,
                    s,
                    d,
                    [
                        (str(x.get(k))[:90], str(y.get(k))[:90])
                        for k in d
                        if k not in ("points", "crushed")
                    ][:3],
                )
print(
    "results compared",
    total,
    "verdicts that differ",
    verdict_diff,
    "results with any field that differs",
    any_diff,
    fields,
)
